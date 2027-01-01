"""Has the transcript format changed since this release? Behind ``tallyhouse census``.

Compares your transcripts with what this version of the package knows: record
types, kinds of message, and the newest CLI version checked. It reuses
:func:`tallyhouse.coverage.coverage` for the record types and adds a quick look
at the version in every file.

``Census.drift`` is True when an unknown record type exists, a
``queued_command`` attachment carries an ``origin.kind`` outside
``voice.KNOWN_QUEUED_ORIGIN_KINDS`` (words of the user that would not be counted
as theirs), a ``thinking`` block holds text that the known signs do not place (a
progress note that may go unseen), or any transcript exceeds the ceiling in
force. Main sessions only: ``coverage()`` counts both lanes.
``tallyhouse census`` exits :data:`~tallyhouse.errors.EXIT_DRIFT` on drift,
:data:`~tallyhouse.errors.EXIT_NOTHING_READ` when no transcript parsed and no
drift was seen (there is no verdict then), and 0 otherwise, so a cron line
can be exactly::

    tallyhouse census --json > /tmp/census.json || notify-send "tallyhouse drift"

A new type or kind is reported on every run until a release of tallyhouse knows it.
That cannot be switched off, on purpose. A newer version is reported until it is no
longer above the ceiling, which a release raises, and so does ``tallyhouse selftest
--bless`` with transcripts of your own.

``sample`` bounds only the coverage parse pass (unknown types); the version
sweep always reads every file. A transcript's version is the MAX any of its
records claims, so a session that spanned a CLI upgrade groups under the newest
version it touched.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .accessors import _may_exist
from .config import Config, resolve
from .coverage import coverage as _coverage
from .records import (
    Unlisted,
    blessed_ceiling,
    session_files,
    version_exceeds_ceiling,
    version_parts,
)

_VERSION_RE = re.compile(rb'"version"\s*:\s*"(\d+\.\d+\.\d+)"')


@dataclass(frozen=True)
class Census:
    """One census: what your transcripts show that this version does not know.

    ``unknown_types`` maps record type → record count for types absent from
    ``KNOWN_RECORD_TYPES``; ``above_ceiling`` maps CLI version → transcript
    count for versions exceeding ``ceiling_in_force``. Empty both ways means
    this version knows every type and version met. ``unknown_origin_kinds``
    maps ``origin.kind`` → count for main-lane ``queued_command`` attachments
    outside ``voice.KNOWN_QUEUED_ORIGIN_KINDS`` (bounded by ``sample`` too).
    """

    scanned: int
    unknown_types: dict[str, int] = field(default_factory=dict)
    above_ceiling: dict[str, int] = field(default_factory=dict)
    observed_version: str | None = None
    ceiling_in_force: str = ""
    sample: int | None = None
    unknown_origin_kinds: dict[str, int] = field(default_factory=dict)
    #: Folders under ``projects_dir`` neither pass could list (see
    #: :attr:`tallyhouse.Coverage.unlisted_folders`): their transcripts are
    #: in no count here. Sorted; not drift, which is about record shapes.
    unlisted_folders: tuple[Path, ...] = ()
    #: Transcripts the parse pass opened (``sample`` bounds it), and how many
    #: of them parsed: the main lane of :class:`tallyhouse.Coverage`.
    seen: int = 0
    parsed: int = 0
    #: ``(path, error)`` for every transcript that could not be read, a symlink
    #: leading to no readable file included, over all transcripts whatever
    #: ``sample`` says. Sorted. Not drift: the verdict covers the others.
    unreadable: tuple[tuple[Path, str], ...] = ()
    #: Main-lane ``thinking`` blocks with text that the known signs do not place
    #: (:attr:`tallyhouse.coverage.LaneCoverage.unplaced_thinking`; bounded by
    #: ``sample`` too).
    unplaced_thinking: int = 0

    @property
    def nothing_parsed(self) -> bool:
        """Transcripts were found and none parsed, so an absent ``drift``
        says nothing about them."""
        return self.seen > 0 and self.parsed == 0

    @property
    def drift(self) -> bool:
        return (bool(self.unknown_types) or bool(self.above_ceiling)
                or bool(self.unknown_origin_kinds) or self.unplaced_thinking > 0)


def _main_files(cfg: Config, unlisted: Unlisted | None = None) -> list[Path]:
    if not cfg.projects_dir.is_dir():
        return []
    files: list[Path] = []
    for d in sorted(p for p in cfg.projects_dir.iterdir() if p.is_dir()):
        files.extend(session_files(d, onerror=unlisted))
    return files


def _file_version(path: Path) -> str | None:
    """The newest CLI version any record in ``path`` claims, or ``None``.

    A bytes-level regex, deliberately not a parse: the census must be able to
    read a version out of files the parser cannot yet fully handle — that is
    the population it exists to count.

    JSON inside a tool result is escaped (``\\"version\\"``), so this pattern
    does not match it. An UNESCAPED nested ``"version"``, as in the input of a
    tool call, does match and can add a version to ``above_ceiling`` that no
    transcript claims. A version of any other form, such as ``2.2.0-dev.1``, is
    not seen. This reads every file a second time, after :func:`census`'s
    coverage() pass.

    Raises ``OSError`` for a file it cannot read: "claims no version" and
    "could not look" are different answers.
    """
    found = _VERSION_RE.findall(path.read_bytes())
    if not found:
        return None
    return max((v.decode() for v in found), key=version_parts)


def census(*, config: Config | None = None, sample: int | None = None) -> Census:
    """Compare your transcripts with what this version knows.

    One :func:`~tallyhouse.coverage.coverage` main-lane pass for unknown
    record types (``sample`` bounds it), plus a version sweep over every file
    for the above-ceiling grouping. Returns a :class:`Census`; ``census.drift``
    is the answer for a cron job.
    """
    cfg = resolve(config)
    cov = _coverage(config=cfg, lanes=("main",), sample=sample)
    ceiling = blessed_ceiling(cfg.state_dir)

    above: dict[str, int] = {}
    observed: str | None = cov.observed_version
    unlisted = Unlisted()
    files = _main_files(cfg, unlisted)
    # The parse pass also reads backup copies (preserve roots) and can fail
    # on more than an OSError, so its load failures count beside the sweep's.
    unreadable = {f.path: f"{f.reason.partition(':')[2]}: {f.detail}"
                  for f in cov.main.failures if f.reason.startswith("load_raised:")}
    for f in files:
        try:
            v = _file_version(f)
        except OSError as exc:
            unreadable[f] = f"{type(exc).__name__}: {exc}"
            continue
        if v is None:
            continue
        if observed is None or version_parts(v) > version_parts(observed):
            observed = v
        if version_exceeds_ceiling(v, ceiling):
            above[v] = above.get(v, 0) + 1

    # A dead link is a transcript nobody can read. Named here, not left to the
    # parse pass: that reaches the links last, so a sample can end before them.
    # Neither pass opens one: a link may lead to a pipe, and the open would
    # wait on it.
    for link in unlisted.broken_links:
        unreadable.setdefault(link, "BrokenLink: leads to no readable file"
                              if link.is_symlink() else "not a regular file")

    return Census(
        scanned=len(files) + len(unlisted.broken_links),
        unknown_types=dict(cov.main.unknown_types),
        above_ceiling=dict(sorted(above.items(), key=lambda kv: version_parts(kv[0]))),
        observed_version=observed,
        ceiling_in_force=ceiling,
        sample=sample,
        unknown_origin_kinds=dict(cov.main.unknown_origin_kinds),
        unplaced_thinking=cov.main.unplaced_thinking,
        unlisted_folders=tuple(sorted({*cov.unlisted_folders, *unlisted.paths})),
        seen=cov.main.seen,
        parsed=cov.main.parsed,
        # A file deleted while the census ran is gone, not unreadable; one
        # that refuses even an lstat() is still there.
        unreadable=tuple(sorted(
            (p, why) for p, why in unreadable.items() if _may_exist(p))),
    )
