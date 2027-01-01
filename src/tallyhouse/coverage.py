"""How much of your transcripts could be read, per lane, as data.

A file whose lines are JSON is not yet understood. A file counts
as parsed only if ALL hold:

  a) :func:`tallyhouse.records.load` did not raise and yielded >= 1 record
  b) ``Transcript.unknown_types`` is empty against the lane's list of known types
  c) :func:`tallyhouse.boundary.segment` produced >= 1 pause, OR the zero is
     legitimate (no assistant records at all, or no textual user records)
  d) :func:`tallyhouse.boundary.tag_shaped_human_prompts` == 0

Main transcripts and agent files hold different record types, so each has its
own list: ``records.KNOWN_RECORD_TYPES`` and ``SIDE_RECORD_TYPES`` below.
"""
from __future__ import annotations

import datetime as _dt
import heapq
import os
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING

from . import boundary
from .config import Config, resolve
from .errors import NoCorpus
from .preserve import recover_parent as _recover_parent
from .records import CENSUS_DATE, VALIDATED_VERSION_CEILING, Unlisted
from .records import blocked_at as _blocked_at
from .records import iter_json_lines as _iter_json_lines
from .records import load as _load_transcript
from .records import observed_version as _observed_version
from .records import orphan_roots as _orphan_roots
from .records import project_dir_of as _project_dir_of
from .records import record_type as _record_type
from .records import session_files as _session_files
from .records import text_or_none as _text
from .records import unlisted_hint as _unlisted_hint
from .records import version_parts as _version_parts
from .subagents import SidecarDamage
from .subagents import list_files as _list_files
from .subagents import read_meta as _read_meta
from .subagents import read_rows as _read_rows
from .subagents import session_root as _session_root
from .subagents import unreadable as _unreadable
from .voice import KNOWN_QUEUED_ORIGIN_KINDS, SIDE_QUEUED_ORIGIN_KINDS
from .voice import unknown_origin_kinds as _unknown_origin_kinds

if TYPE_CHECKING:
    # Type-only: the runtime import stays inside ``_stranded`` to keep the
    # module-level import graph acyclic per that function's docstring.
    from .fold import StrandedSlug

VALIDATED_CEILING = VALIDATED_VERSION_CEILING

# The record types of agent files, which are not those of a main transcript
# (``progress``, for one). Since CLI 2.1.302 they can hold the api-request trio
# (records.KNOWN_RECORD_TYPES has the shapes; content copies only) and
# `fork-context-ref` (`{"agentId", "parentSessionId", "parentLastUuid",
# "contextLength"}`), a pointer to the parent context a forked agent started
# from, with no content.
SIDE_RECORD_TYPES = frozenset({
    "assistant", "user", "progress", "attachment", "system",
    "api-request", "api-request-blob", "api-request-shape", "fork-context-ref",
})


class ScanLane(str, Enum):
    """Which SCAN PARTITION a file was counted in.

    Not to be confused with :class:`tallyhouse.voice.Lane` (MAIN/SIDECHAIN),
    which says whether a record is the session's own or an agent's — a different
    concept that happens to share a shape. Deliberately named differently, so
    a caller has to say which of the two it means.

    **Compare lanes with ``is``, never ``==``.** Both enums are ``str``
    mixins and both have a ``MAIN`` member valued ``"main"``, so
    ``voice.Lane.MAIN == ScanLane.MAIN`` is *True* and the two hash-collide
    (a ScanLane-keyed dict answers to a voice.Lane key). ``is`` is the only
    comparison that correctly disagrees across the two types. The collision
    is pinned by ``tests/test_public_api.py``
    (``test_cross_enum_equality_collides_so_only_is_may_be_trusted``) so it
    cannot quietly change under this docstring.
    """

    MAIN = "main"
    SUBAGENT = "subagent"


@dataclass(frozen=True)
class ParseFailure:
    path: Path
    lane: ScanLane
    reason: str
    detail: str = ""
    when: str | None = None
    when_source: str = "unknown"


@dataclass(frozen=True)
class SlugCoverage:
    """One project folder's part of the count, by the folder's name (the slug).
    A project that moved has two folders, and so two rows.
    """

    slug: str
    seen: int = 0
    parsed: int = 0
    unknown_schema: int = 0

    @property
    def ratio(self) -> float:
        """``parsed / seen``, or NaN when ``seen == 0``.

        NaN, not ``1.0``: a slug this scan never saw is not evidence of a
        clean parse — every comparison against NaN (``>=``, ``<``, …)
        evaluates False, so a zero-denominator row can never masquerade as a
        pass in a threshold check. Callers that render this for a human must
        special-case ``seen == 0`` explicitly (see :meth:`LaneCoverage.line`)
        rather than let ``NaN * 100`` print as literal text.
        """
        return self.parsed / self.seen if self.seen else float("nan")


@dataclass(frozen=True)
class LaneCoverage:
    lane: ScanLane
    seen: int = 0
    parsed: int = 0
    unknown_schema: int = 0
    unparsable_lines: int = 0
    unknown_types: dict[str, int] = field(default_factory=dict)
    #: The ``MAX_KEPT_FAILURES`` oldest failures (undated ones evicted first),
    #: in scan order. Bounded; ``failures_total`` is the exact count.
    failures: tuple[ParseFailure, ...] = ()
    oldest_failure: str | None = None
    by_slug: dict[str, SlugCoverage] = field(default_factory=dict)
    #: The newest CLI version any transcript in this lane claimed, by
    #: :func:`tallyhouse.records.version_parts` order (max-over-records);
    #: ``None`` for a lane that scanned nothing or saw no versioned record. Only
    #: the MAIN lane fills this — the subagent side-files carry no independent
    #: version. The value the CLI's ceiling WARN compares against
    #: :func:`tallyhouse.records.blessed_ceiling`.
    observed_version: str | None = None
    #: ``origin.kind`` → count for ``queued_command`` attachments whose kind is
    #: outside the lane's pinned set (``voice.KNOWN_QUEUED_ORIGIN_KINDS`` /
    #: ``voice.SIDE_QUEUED_ORIGIN_KINDS``). A message under such a kind gets
    #: voice None, so a non-empty map may be messages of the user not counted as theirs.
    #: Counted, not a parse failure: the file still counts as parsed.
    unknown_origin_kinds: dict[str, int] = field(default_factory=dict)
    #: Every failure the scan met, kept or not — ``len(failures)`` only below
    #: the cap.
    failures_total: int = 0
    #: Folders under a ``subagents/`` the scan could not list (a permission
    #: error), each also a ``unlisted_dir`` failure. The agent files inside
    #: are in no count here, so a non-zero value means the lane is SHORT by
    #: an unknown amount. Only the subagent lane fills it.
    unlisted_dirs: int = 0
    #: Transcripts (or agent files) counted in ``seen`` that could not be
    #: opened at all, in scan order: a permission error, or a symlink leading
    #: to no file. Every one, unlike the bounded ``failures``.
    unreadable_files: tuple[Path, ...] = ()
    #: Sidecar files under ``subagents/`` that did not parse whole, by path:
    #: a corrupt ``.meta.json``, an agent file or journal with torn rows. An
    #: agent file here can still count as parsed. Only the subagent lane
    #: fills it; an absent ``.meta.json`` is normal and never listed.
    damaged_files: tuple[SidecarDamage, ...] = ()
    #: Progress notes (``Record.note``: what Claude said between tool calls,
    #: reworded by the API), and how many more were stored without their text.
    #: Nobody can read those, so a search that finds nothing is no proof that
    #: Claude never said it.
    notes: int = 0
    notes_without_text: int = 0
    #: ``thinking`` blocks holding text that the known signs do not place: they
    #: are both missing, or they disagree (``boundary.UNPLACED``). Above 0 the
    #: format has moved: these may be notes, and are read as reasoning, which
    #: nothing shows. Counted, not a parse failure, like ``unknown_origin_kinds``.
    unplaced_thinking: int = 0

    @property
    def unknown_origin_prompts(self) -> int:
        """Total queued_command attachments with an unknown ``origin.kind``."""
        return sum(self.unknown_origin_kinds.values())

    @property
    def ratio(self) -> float:
        """``parsed / seen``, or NaN when ``seen == 0``.

        A lane that never scanned anything must not report a ratio
        that reads as a clean pass. NaN compares False against every
        threshold (``>=``, ``<``, …), so it can never be mistaken for success
        downstream; :meth:`line` renders it as an explicit ``n/a`` rather than
        letting ``NaN * 100`` leak into user-facing text.
        """
        return self.parsed / self.seen if self.seen else float("nan")

    def line(self) -> str:
        """One line, e.g.

        ``main: 120 seen / 118 parsed / 2 unknown-schema  (98.3333%) · oldest failure 2026-03-02``

        Every field in this string is also a plain attribute on this
        dataclass (``seen``, ``parsed``, ``unknown_schema``, ``oldest_failure``,
        ``ratio``) — read those; nothing here should ever
        need to be scraped back out of the rendered text.

        A ``seen == 0`` lane renders its fraction as ``n/a (0 seen)`` rather
        than a percentage — a zero-denominator lane is UNKNOWN, never a
        reported 100%.
        """
        tail = f" · oldest failure {self.oldest_failure}" if self.oldest_failure else ""
        pct = "n/a (0 seen)" if self.seen == 0 else f"{self.ratio * 100:.4f}%"
        return (
            f"{self.lane.value}: {self.seen:,} seen / {self.parsed:,} parsed / "
            f"{self.unknown_schema:,} unknown-schema  ({pct}){tail}"
        )

    def worst_slugs(self, n: int = 5) -> list[SlugCoverage]:
        """The ``n`` slugs with the lowest parse ratio, lowest first.

        Only considers slugs this lane actually saw (``seen > 0``): a slug
        with nothing to see says nothing, an empty scan of
        the whole lane does (:func:`coverage` raises ``NoCorpus``).
        """
        rows = [s for s in self.by_slug.values() if s.seen > 0]
        rows.sort(key=lambda s: (s.ratio, -s.seen))
        return rows[:n]


@dataclass(frozen=True)
class Coverage:
    """What :func:`coverage` counted: one :class:`LaneCoverage` for the main
    transcripts, one for the agent files (``seen == 0`` when that lane was not asked
    for), and what the scan could not look into."""

    main: LaneCoverage
    subagent: LaneCoverage
    scanned_at: str
    elapsed_s: float
    projects_dir: Path
    slugs_seen: int = 0
    slugs_with_transcripts: int = 0
    #: Session roots whose ``subagents/`` survived but whose main-lane file
    #: is gone (:func:`tallyhouse.records.orphan_roots`), in either layout.
    #: Their agent files are scanned in the subagent lane on a full run;
    #: ``0`` under ``sample`` means "not looked", not "none".
    orphan_roots: int = 0
    census_date: str = CENSUS_DATE
    validated_ceiling: str = VALIDATED_CEILING
    files_beyond_depth: tuple[Path, ...] = ()
    #: Which mode produced ``files_beyond_depth``: ``"full"`` (a real
    #: full-depth walk ran and every folder listed), ``"partial (…)"`` (it ran
    #: but ``depth_unlisted`` hid some folders) or ``"skipped (sample=<n>)"`` when
    #: ``coverage(sample=...)`` read only some files — the full-depth comparison
    #: would then list every file that was not read, so it is skipped. A sampled
    #: run must never look like a full run; this field says which kind of run
    #: produced the (possibly empty) tuple above.
    depth_tripwire_scope: str = "full"
    #: Folders anywhere under ``projects_dir`` the depth check could not list
    #: or enter, sorted: a ``.jsonl`` below one is not in
    #: ``files_beyond_depth``, and nobody looked.
    depth_unlisted: tuple[Path, ...] = ()
    #: The ``sample`` argument this scan was called with, or ``None`` for an
    #: unsampled (full) run — carried through so a caller can tell a
    #: small number of transcripts from a truncated view of a large one.
    sample: int | None = None
    #: Slugs whose recorded cwd is gone AND which no declared project claims:
    #: probably renamed, and projects.yaml does not say so. See
    #: :func:`tallyhouse.fold.stranded_slugs` — the gap returns a SHORT ANSWER,
    #: not an error, which is why it needs a detector at all.
    stranded_slugs: tuple[StrandedSlug, ...] = ()
    #: Set when :func:`tallyhouse.fold.stranded_slugs` raised during this scan.
    #: A failure there empties ``stranded_slugs`` and does not discard the rest
    #: of the scan, but it must stay VISIBLE. An empty ``stranded_slugs``
    #: tuple with this field set is "detection failed", never "none found";
    #: only ``None`` here means the detector actually ran clean.
    stranded_slugs_error: str | None = None
    #: Folders under ``projects_dir`` the enumeration could not list or enter (a
    #: permission error): a project folder, or a ``<x>/`` folder inside one.
    #: Sorted. Whatever they hold is in neither lane, so a non-empty tuple
    #: means BOTH lanes are short by an unknown amount. Not the subagent
    #: lane's ``unlisted_dirs``, which counts folders under ``subagents/``.
    unlisted_folders: tuple[Path, ...] = ()

    @property
    def ratio(self) -> float:
        return self.main.ratio

    # Shortcuts to the main lane. Properties, so that no number is stored twice.
    @property
    def seen(self) -> int:
        return self.main.seen

    @property
    def parsed(self) -> int:
        return self.main.parsed

    @property
    def unknown_schema(self) -> int:
        return self.main.unknown_schema

    @property
    def oldest_failure(self) -> str | None:
        return self.main.oldest_failure

    @property
    def unknown_origin_prompts(self) -> int:
        """Both lanes' queued_command attachments with an unknown ``origin.kind``."""
        return self.main.unknown_origin_prompts + self.subagent.unknown_origin_prompts

    @property
    def observed_version(self) -> str | None:
        """The newest CLI version the MAIN lane saw this scan (max-over-records),
        or ``None``. The value the ceiling WARN compares against
        :func:`tallyhouse.records.blessed_ceiling`."""
        return self.main.observed_version

    def line(self) -> str:
        return self.main.line()


#: How many failures one lane keeps. A CLI release that changes the format can
#: fail every file; the total and the oldest date stay exact.
MAX_KEPT_FAILURES = 1000


class _ThinkingTally:
    """One lane's progress notes and unplaced blocks, counted as it scans."""

    def __init__(self) -> None:
        self.notes = self.notes_without_text = self.unplaced_thinking = 0

    def add(self, rec: dict) -> None:
        for kind, text in boundary.thinking_parts(rec):
            if kind == boundary.UNPLACED:
                self.unplaced_thinking += 1
            elif kind == boundary.NOTE and text.strip():
                self.notes += 1
            elif kind == boundary.NOTE:
                self.notes_without_text += 1


class _Oldest:
    """Heap entry ordering failures so the heap root is the one to EVICT first.

    The key is ``(undated, when, seq)``: undated failures rank after every
    dated one, so they are the first out; among dated, the newest goes first.
    ``seq`` is the scan position, which makes the order total and
    deterministic. ``heapq`` is a min-heap, so ``__lt__`` is reversed to put
    the largest key (the worst keeper) at the root.
    """

    __slots__ = ("failure", "key")

    def __init__(self, key: tuple[int, str, int], failure: ParseFailure) -> None:
        self.key = key
        self.failure = failure

    def __lt__(self, other: _Oldest) -> bool:
        return self.key > other.key


class _FailureKeeper:
    """Running failure tally for one lane scan: exact total and oldest date,
    plus the ``MAX_KEPT_FAILURES`` oldest rows, in O(K) memory."""

    def __init__(self) -> None:
        self._cap = MAX_KEPT_FAILURES
        self._heap: list[_Oldest] = []
        self.total = 0
        self._oldest: str | None = None

    def add(self, failure: ParseFailure) -> None:
        seq = self.total
        self.total += 1
        when = failure.when
        if when and (self._oldest is None or when < self._oldest):
            self._oldest = when
        entry = _Oldest((0 if when else 1, when or "", seq), failure)
        if len(self._heap) < self._cap:
            heapq.heappush(self._heap, entry)
        elif self._heap and entry.key < self._heap[0].key:
            heapq.heapreplace(self._heap, entry)

    def oldest(self) -> str | None:
        """Oldest dated failure, else the "no date" text, else ``None``."""
        if self._oldest is not None:
            return self._oldest
        if self.total:
            return f"unknown ({self.total} failures carry no date)"
        return None

    def kept(self) -> tuple[ParseFailure, ...]:
        """The kept failures, re-sorted into scan order."""
        return tuple(e.failure for e in sorted(self._heap, key=lambda e: e.key[2]))


def _first_failure_date(path: Path) -> tuple[str | None, str]:
    """First record ``timestamp`` if any, else file mtime. Provenance is kept."""
    try:
        for rec, ok in _iter_json_lines(path):
            ts = _text(rec.get("timestamp")) if ok and rec else None
            if ts:
                return ts, "record_timestamp"
    except OSError:
        pass
    try:
        mtime = path.stat().st_mtime
        return _dt.datetime.fromtimestamp(mtime, tz=_dt.timezone.utc).isoformat(), "file_mtime"
    except OSError:
        return None, "unknown"


def _scan_main_lane(files: Iterable[Path], *, links: Collection[Path] = ()) -> LaneCoverage:
    """``links`` are the ``files`` already known to lead to no readable file.
    They are counted as seen, unreadable and failed, and never opened: such a
    link can lead to a named pipe, and the open would wait on it for ever."""
    seen = parsed = unparsable = 0
    unknown_schema = 0
    unknown_types: dict[str, int] = {}
    origin_kinds: dict[str, int] = {}
    failures = _FailureKeeper()
    unreadable: list[Path] = []
    # Counts per project folder.
    # [seen, parsed, unknown_schema] per slug (the transcript's parent dir name).
    slug_tally: dict[str, list[int]] = {}
    # The newest CLI version seen anywhere in the lane, kept as a running max so
    # memory scales with nothing. A too-new file is exactly one
    # whose records might be misread, so the version is read right after a
    # successful load — BEFORE any downstream `continue` drops it as a failure.
    max_version: str | None = None
    max_parts: list[int] = []
    thinking = _ThinkingTally()

    for f in files:
        seen += 1
        slug = _project_dir_of(f).name
        row = slug_tally.setdefault(slug, [0, 0, 0])
        row[0] += 1
        if f in links:
            unreadable.append(f)
            failures.add(ParseFailure(
                path=f, lane=ScanLane.MAIN,
                reason="broken_link" if f.is_symlink() else "not_a_regular_file",
                detail="leads to no readable file" if f.is_symlink() else "",
            ))
            continue
        try:
            t = _load_transcript(f)
        except Exception as exc:  # noqa: BLE001 — the failure itself is the finding
            if isinstance(exc, OSError):
                unreadable.append(f)
            when, src = _first_failure_date(f)
            failures.add(ParseFailure(
                path=f, lane=ScanLane.MAIN, reason=f"load_raised:{type(exc).__name__}",
                detail=str(exc), when=when, when_source=src,
            ))
            continue

        fv = _observed_version(t.records)
        if fv is not None:
            fp = _version_parts(fv)
            if fp > max_parts:
                max_version, max_parts = fv, fp

        unparsable += t.unparsable_lines
        # Before any `continue` below: a file failing on another count must
        # not hide a kind of user message with no voice.
        for k, v in _unknown_origin_kinds(t.records, known=KNOWN_QUEUED_ORIGIN_KINDS).items():
            origin_kinds[k] = origin_kinds.get(k, 0) + v
        for rec in t.records:
            thinking.add(rec)

        bad_unknown = t.unknown_types
        if bad_unknown:
            unknown_schema += 1
            row[2] += 1
            for k, v in bad_unknown.items():
                unknown_types[k] = unknown_types.get(k, 0) + v
            when, src = _first_failure_date(f)
            detail = "×".join(f"{k}×{v}" for k, v in sorted(bad_unknown.items()))
            failures.add(ParseFailure(
                path=f, lane=ScanLane.MAIN, reason="unknown_record_type",
                detail=detail, when=when, when_source=src,
            ))
            continue

        if not t.records:
            when, src = _first_failure_date(f)
            failures.add(ParseFailure(
                path=f, lane=ScanLane.MAIN, reason="zero_records",
                when=when, when_source=src,
            ))
            continue

        trust = t.boundary_rule == "promptSource"
        pauses = boundary.segment(t.records, trust_prompt_source=trust)
        bad_tags = boundary.tag_shaped_human_prompts(t.records, trust_prompt_source=trust)
        if bad_tags:
            when, src = _first_failure_date(f)
            failures.add(ParseFailure(
                path=f, lane=ScanLane.MAIN, reason="envelope_drift",
                detail=f"tag_shaped_human_prompts={bad_tags}", when=when, when_source=src,
            ))
            continue

        if not pauses:
            legit = (
                not t.has_assistant_records
                or not boundary.has_textual_user_records(t.records)
            )
            if not legit:
                when, src = _first_failure_date(f)
                failures.add(ParseFailure(
                    path=f, lane=ScanLane.MAIN, reason="classifier_failure",
                    when=when, when_source=src,
                ))
                continue

        parsed += 1
        row[1] += 1

    oldest = failures.oldest()
    by_slug = {
        slug: SlugCoverage(slug=slug, seen=row[0], parsed=row[1], unknown_schema=row[2])
        for slug, row in sorted(slug_tally.items())
    }
    return LaneCoverage(
        lane=ScanLane.MAIN, seen=seen, parsed=parsed, unknown_schema=unknown_schema,
        unparsable_lines=unparsable, unknown_types=dict(sorted(unknown_types.items())),
        failures=failures.kept(), oldest_failure=oldest,
        failures_total=failures.total, by_slug=by_slug,
        observed_version=max_version, unreadable_files=tuple(unreadable),
        unknown_origin_kinds=dict(sorted(origin_kinds.items())),
        notes=thinking.notes, notes_without_text=thinking.notes_without_text,
        unplaced_thinking=thinking.unplaced_thinking,
    )


def _scan_subagent_lane(session_dirs: Iterable[Path]) -> LaneCoverage:
    """Cheap scan of agent files: record types only, no boundary logic
    (the subagent schema has no pause concept).

    ``session_dirs`` must be SESSION roots (``<slug>/<sid>/``, i.e.
    :func:`tallyhouse.subagents.session_root` of a main-lane transcript path),
    not ``projects_dir`` itself — a session's ``subagents/`` tree lives one
    level below the slug directory, one level below that again below
    ``projects_dir``. With the wrong folder the scan finds no files and raises
    nothing, which would look like "no agent ever ran".
    """
    seen = parsed = 0
    unparsable_total = 0
    unlisted_dirs = 0
    unknown_schema = 0
    unknown_types: dict[str, int] = {}
    origin_kinds: dict[str, int] = {}
    failures = _FailureKeeper()
    unreadable: list[Path] = []
    damaged: list[SidecarDamage] = []
    blocked: set[Path] = set()
    slug_tally: dict[str, list[int]] = {}
    thinking = _ThinkingTally()

    for sdir in session_dirs:
        subagents_dir = sdir / "subagents"
        slug = _project_dir_of(sdir).name
        # A folder that cannot be listed is collected, not raised: the scan
        # counts what it can and says which folders it could not see into.
        unlisted: list[OSError] = []
        for jl in _list_files(subagents_dir, "*.json*", onerror=unlisted.append):
            if not _is_agent_file(jl):
                if (d := _sidecar_damage(jl)) is not None:
                    damaged.append(d)
                continue
            seen += 1
            row = slug_tally.setdefault(slug, [0, 0, 0])
            row[0] += 1
            kinds: dict[str, int] = {}
            try:
                rows, damage = _read_rows(jl)
                for rec in rows:
                    kind = _record_type(rec)
                    kinds[kind] = kinds.get(kind, 0) + 1
                    if rec.get("type") == "attachment":
                        for k, v in _unknown_origin_kinds(
                                [rec], known=SIDE_QUEUED_ORIGIN_KINDS).items():
                            origin_kinds[k] = origin_kinds.get(k, 0) + v
                    thinking.add(rec)
            except OSError as exc:
                unreadable.append(jl)
                when, src = _first_failure_date(jl)
                failures.add(ParseFailure(
                    path=jl, lane=ScanLane.SUBAGENT, reason="unreadable",
                    detail=exc.strerror or str(exc),
                    when=when, when_source=src,
                ))
                continue
            if damage is not None:
                unparsable_total += damage.lines
                damaged.append(damage)
            bad = {k: v for k, v in kinds.items() if k not in SIDE_RECORD_TYPES}
            if bad:
                unknown_schema += 1
                row[2] += 1
                for k, v in bad.items():
                    unknown_types[k] = unknown_types.get(k, 0) + v
                when, src = _first_failure_date(jl)
                failures.add(ParseFailure(
                    path=jl, lane=ScanLane.SUBAGENT, reason="unknown_record_type",
                    detail="×".join(f"{k}×{v}" for k, v in sorted(bad.items())),
                    when=when, when_source=src,
                ))
                continue
            if not kinds:
                when, src = _first_failure_date(jl)
                failures.add(ParseFailure(
                    path=jl, lane=ScanLane.SUBAGENT, reason="zero_records",
                    when=when, when_source=src,
                ))
                continue
            parsed += 1
            row[1] += 1
        for err in unlisted:
            # The folder that refused, once: every session in a project folder
            # that cannot be entered is stopped by the same one.
            where = _blocked_at(Path(err.filename) if err.filename else subagents_dir)
            if where in blocked:
                continue
            blocked.add(where)
            unlisted_dirs += 1
            when, src = _first_failure_date(where)
            failures.add(ParseFailure(
                path=where, lane=ScanLane.SUBAGENT, reason="unlisted_dir", detail=str(err),
                when=when, when_source=src,
            ))

    oldest = failures.oldest()
    by_slug = {
        slug: SlugCoverage(slug=slug, seen=row[0], parsed=row[1], unknown_schema=row[2])
        for slug, row in sorted(slug_tally.items())
    }
    return LaneCoverage(
        lane=ScanLane.SUBAGENT, seen=seen, parsed=parsed, unknown_schema=unknown_schema,
        unparsable_lines=unparsable_total, unlisted_dirs=unlisted_dirs,
        unreadable_files=tuple(unreadable),
        damaged_files=tuple(sorted(damaged, key=lambda d: d.path)),
        unknown_types=dict(sorted(unknown_types.items())), failures=failures.kept(),
        oldest_failure=oldest, failures_total=failures.total, by_slug=by_slug,
        unknown_origin_kinds=dict(sorted(origin_kinds.items())),
        notes=thinking.notes, notes_without_text=thinking.notes_without_text,
        unplaced_thinking=thinking.unplaced_thinking,
    )


def _is_agent_file(path: Path) -> bool:
    return fnmatchcase(path.name, "agent-*.jsonl")


def _sidecar_damage(path: Path) -> SidecarDamage | None:
    """What is wrong with a ``.meta.json`` or a journal; ``None`` for a sound
    one, and for any other file."""
    is_meta = fnmatchcase(path.name, "agent-*.meta.json")
    if not is_meta and path.name != "journal.jsonl":
        return None
    try:
        if is_meta:
            return SidecarDamage(path, "corrupt_meta") if _read_meta(path) is None else None
        return _read_rows(path)[1]
    except OSError as exc:
        return _unreadable(path, exc)


def _walk_jsonl(top: Path) -> tuple[set[Path], tuple[Path, ...]]:
    """Every ``.jsonl`` at any depth, and the folders that could not be
    listed or entered (``Path.rglob`` passes over those without a word). A
    folder that vanished during the walk is gone, not unlisted."""
    refused: set[Path] = set()

    def note(err: OSError) -> None:
        if not isinstance(err, (FileNotFoundError, NotADirectoryError)):
            refused.add(_blocked_at(Path(err.filename) if err.filename else top))

    return set(_list_files(top, "*.jsonl", onerror=note)), tuple(sorted(refused))


def _enterable(session_dirs: Iterable[Path], unlisted: Unlisted) -> list[Path]:
    """The ``subagents/`` folders that exist. One that cannot be looked up
    puts the folder that refused on ``unlisted``."""
    out: list[Path] = []
    for sdir in session_dirs:
        sub = sdir / "subagents"
        try:
            os.stat(sub)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as err:
            err.filename = str(_blocked_at(sub))
            unlisted(err)
            continue
        out.append(sub)
    return out


def _accounted(subagent_dirs: Sequence[Path]) -> set[Path]:
    """The ``.jsonl`` files under ``subagents/`` whose shape tallyhouse reads.
    Folders that cannot be listed are :func:`_walk_jsonl`'s to name."""
    return {
        f for sub in subagent_dirs
        for f in _list_files(sub, "*.jsonl", onerror=lambda _err: None)
        if _is_agent_file(f) or f.name == "journal.jsonl"
    }


def coverage(
    *,
    config: Config | None = None,
    lanes: tuple[str, ...] = ("main",),
    sample: int | None = None,
) -> Coverage:
    """Scan the transcripts of the main lane; pass ``lanes=("main", "subagent")`` for both.

    A lane that was not asked for answers ``seen == 0``. Not a pure stream: it holds
    the enumerated file lists (``main_files``, ``all_jsonl`` under a full run) and the per-slug tallies in memory for the
    call's duration, plus each lane's kept failures — at most
    ``MAX_KEPT_FAILURES`` of them (the oldest; ``failures_total`` and
    ``oldest_failure`` stay exact). What it does NOT do is accumulate parsed
    transcript *prose* — every file's records are folded into counters and
    dropped before the next file is read, so memory scales with the file
    COUNT, not with their size.
    """
    import time

    cfg = resolve(config)
    start = time.monotonic()

    slug_dirs = [p for p in cfg.projects_dir.iterdir() if p.is_dir()] if cfg.projects_dir.is_dir() else []
    main_files: list[Path] = []
    slugs_with_transcripts = 0
    unlisted = Unlisted()
    for d in slug_dirs:
        # Both layouts (live ``<sid>.jsonl`` and nested ``<sid>/<sid>.jsonl``)
        # come back from one call, each file ONCE; a mixed dir holding both
        # copies of a session counts two files, because this counts files on
        # disk — dedup by id is ``sessions()``'s job, not this one's.
        found = _session_files(d, onerror=unlisted)
        if found:
            slugs_with_transcripts += 1
        main_files.extend(found)
    # A transcript that is a link leading to no file is on disk and cannot be
    # read: it is counted and named as unreadable, without being opened.
    links = frozenset(unlisted.broken_links)
    main_files.extend(sorted(links))

    sampled = sample is not None
    if sampled:
        main_files = main_files[:sample]

    # No transcript at all means a wrong or empty folder, whichever lane was
    # asked for: raise.
    if not main_files:
        all_jsonl_for_hint, _ = _walk_jsonl(cfg.projects_dir)
        raise NoCorpus(
            f"no .jsonl transcripts found under {cfg.projects_dir}",
            hint="check --projects-dir / $CLAUDE_PROJECTS_DIR; "
                 f"{len(slug_dirs)} slug director{'y' if len(slug_dirs) == 1 else 'ies'} enumerated, "
                 f"{len(all_jsonl_for_hint)} .jsonl found at any depth under it"
                 + _unlisted_hint(unlisted.paths),
        )

    # ``main_set`` and ``session_dirs`` are built from the LIVE ``projects_dir``
    # files only: ``files_beyond_depth`` and the subagent lane both count what
    # physically sits under ``projects_dir``. A parent transcript recovered from
    # a preserve root is added to the MAIN-lane scan ONLY: it is a real, parseable
    # main-lane transcript, so it is counted. Its sidecars are counted once, from
    # the live orphan dir already in ``session_dirs`` below; the recovered file's
    # own backup ``subagents/`` are deliberately NOT added, so nothing
    # double-counts.
    orphan_dirs: list[Path] = [] if sampled else [
        r for d in slug_dirs for r in _orphan_roots(d, onerror=unlisted)]
    recovered_main: list[Path] = [] if sampled else [
        p for root in orphan_dirs
        if (p := _recover_parent(root.name, cfg.preserve_roots)) is not None
    ]

    main_set = set(main_files)
    main_cov = (
        _scan_main_lane(main_files + recovered_main, links=links)
        if "main" in lanes else LaneCoverage(lane=ScanLane.MAIN)
    )

    # Each once: a dead link beside surviving agent output is an orphan too.
    session_dirs = list(dict.fromkeys([_session_root(f) for f in main_files] + orphan_dirs))
    subagent_dirs = _enterable(session_dirs, unlisted)
    subagent_cov = (
        _scan_subagent_lane(session_dirs)
        if "subagent" in lanes else LaneCoverage(lane=ScanLane.SUBAGENT)
    )

    # files_beyond_depth: every .jsonl that neither lane opens. A file counts as
    # accounted for by its shape (``agent-*.jsonl`` under a session's
    # ``subagents/``), not by its depth: a transcript that lies one folder too
    # deep must show up here. No parsing, so it runs whatever ``lanes`` says.
    #
    # A workflow's `journal.jsonl` is a known shape, read by
    # ``subagents.read_journals``. It is no lane of its own, because its results
    # already come out through the subagent lane.
    #
    # With ``sample`` only some files are opened, so the comparison would list
    # all the others. It is skipped, and ``depth_tripwire_scope`` says so.
    #
    # A folder the walk cannot list or enter hides whatever is below it, so
    # the scope reads "partial" and ``depth_unlisted`` names it.
    depth_unlisted: tuple[Path, ...] = ()
    if sampled:
        beyond: tuple[Path, ...] = ()
        depth_tripwire_scope = f"skipped (sample={sample})"
    else:
        all_jsonl, depth_unlisted = _walk_jsonl(cfg.projects_dir)
        beyond = tuple(sorted(all_jsonl - main_set - _accounted(subagent_dirs)))
        n = len(depth_unlisted)
        depth_tripwire_scope = "full" if not n else (
            f"partial ({n} folder{'' if n == 1 else 's'} could not be listed or entered)")

    elapsed = time.monotonic() - start
    stranded, stranded_error = _stranded(cfg)
    return Coverage(
        main=main_cov,
        subagent=subagent_cov,
        scanned_at=_dt.datetime.now(tz=_dt.timezone.utc).isoformat(),
        elapsed_s=elapsed,
        projects_dir=cfg.projects_dir,
        slugs_seen=len(slug_dirs),
        slugs_with_transcripts=slugs_with_transcripts,
        orphan_roots=len(orphan_dirs),
        files_beyond_depth=beyond,
        depth_tripwire_scope=depth_tripwire_scope,
        depth_unlisted=depth_unlisted,
        sample=sample,
        stranded_slugs=stranded,
        stranded_slugs_error=stranded_error,
        unlisted_folders=unlisted.paths,
    )


def _stranded(cfg: Config) -> tuple[tuple[StrandedSlug, ...], str | None]:
    """Stranded-slug detection, isolated so it can never take a scan down.

    Imported locally to keep the module-level import graph acyclic (fold reads
    records, coverage reads both). A failure here degrades ``stranded_slugs``
    to "none detected" WITHOUT discarding an otherwise-completed scan — but
    the degradation must stay visible rather than reading as a clean
    "none found": the second element of the returned pair carries the error
    text whenever the detector itself failed, and is ``None`` only when it
    ran to completion (with or without hits). Callers (the CLI) are expected
    to print this alongside the slug denominator, same as an empty-but-clean
    result already does.
    """
    from .fold import config_error, stranded_slugs

    try:
        stranded = stranded_slugs(config=cfg)
        # With projects.yaml broken no project reads as declared, so every one
        # whose cwd is gone would be listed with "declare it in projects.yaml".
        broken = config_error(config=cfg)
        if broken is not None:
            return (), f"{cfg.projects_yaml} could not be used: {' '.join(broken.split())}"
        return stranded, None
    except Exception as exc:  # noqa: BLE001 — isolation is the point; see docstring
        return (), f"stranded-slug detection failed: {type(exc).__name__}: {exc}"
