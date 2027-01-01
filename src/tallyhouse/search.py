"""``grep()`` — a caller-supplied regex over voice-scoped records.

The question it answers is "have we discussed X? where did I say Y?". The
pattern is the caller's, applied verbatim; the package ships none. Scope is
structural: ``Voice.HUMAN`` by default (typed prompts and mid-turn messages,
never hook output, skill bodies or envelopes), any other voice on request.

A hit is a verbatim span plus pointers — session, project, timestamp, record
index, voice, offsets — so it is evidence, not a summary. The
result also says how much it searched, so that an empty ``hits`` can be judged.
What it could not look at it names or counts: folders, sessions, and progress
notes that were stored without their text (``notes_without_text``). A transcript
that is a dead link is not among them; ``broken_links``, imported from
``tallyhouse.sessions``, names it. Words typed after a slash command are mostly
``Voice.INJECTED``, so a default search does not see them.

Which text is searched is decided by voice, never by content: ``Record.text``
for every voice except ``Voice.TOOL``, whose ``text`` is empty by design — a
tool record is searched through its ``tool_results`` text, joined by newlines.
A record in Claude's or a subagent's voice is also searched through its
progress note (``Record.note``), which is that voice's own remark in the API's
wording: such a hit has ``field == "note"`` and must not be quoted as exact
words. Reasoning is never searched.
Unvoiced records (``voice is None``: hook attachments, queue bookkeeping)
are never searched.
"""
from __future__ import annotations

import base64
import io
import re
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import boundary
from .accessors import Record, _agent_files, _records_of, _resolve_session, _Resolved
from .config import Config, resolve
from .records import parse_object, require_regular, text_or_none
from .sessions import SessionRef, sessions, unlisted_folders
from .voice import Lane, Voice

DEFAULT_CONTEXT = 80

_RELATIVE = re.compile(r"(?P<n>\d+)(?P<unit>[hdw])")
_UNIT = {"h": timedelta(hours=1), "d": timedelta(days=1), "w": timedelta(weeks=1)}


def parse_since(text: str, *, now: datetime | None = None) -> datetime:
    """``Nh`` / ``Nd`` / ``Nw`` back from ``now``, or an ISO date or datetime.

    A bare date is UTC midnight; a datetime without an offset is read as UTC,
    the zone every transcript timestamp is written in. Anything else raises
    ``ValueError`` — an unreadable cutoff never falls back to "no cutoff".
    """
    t = text.strip()
    m = _RELATIVE.fullmatch(t)
    try:
        if m:
            base = now or datetime.now(timezone.utc)
            return base - int(m["n"]) * _UNIT[m["unit"]]
        dt = datetime.fromisoformat(t.replace("Z", "+00:00"))
    except (ValueError, OverflowError):
        raise ValueError(
            f"cannot read since={text!r}: want Nh, Nd, Nw (e.g. 30d) "
            f"or an ISO date (e.g. 2026-11-01)") from None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _when(ts: str | None) -> datetime | None:
    """A record timestamp as an aware datetime, or ``None`` if it has none or
    it cannot be read — such a record is kept, never dropped by ``since``."""
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class GrepHit:
    """One record the pattern matched: the first match, a window around it,
    and where it sits. ``match == searched[match_start:match_end]`` and
    ``span == searched[span_start:span_end]``, where ``searched`` is the
    record's ``field`` (``"text"``, ``"tool_results"`` or ``"note"``) — as
    stored, never flattened. Under ``"note"`` what is stored is the API's
    rewording of what Claude said, not its exact words. ``match_count`` counts
    every match in that field.

    ``record_index`` is :func:`tallyhouse.records`' index for the same call:
    1-based, file order, and on a subagent-lane hit it continues past the main
    lane's last record (as with ``records(subagent_lanes=True)``). ``path`` is
    the session's main transcript, or the session root for an orphan — never
    the agent file a ``SIDECHAIN`` hit came from."""

    session_id: str
    project: str
    slug: str
    path: Path
    timestamp: str | None
    record_index: int
    voice: Voice
    lane: Lane
    is_mid_turn: bool
    field: str
    match: str
    match_start: int
    match_end: int
    match_count: int
    span: str
    span_start: int
    span_end: int
    text_chars: int


@dataclass(frozen=True)
class GrepResult:
    """Every hit, newest session first and file order within a session, plus
    the tally an empty ``hits`` is judged by.

    ``sessions_skipped`` counts files not modified since ``since``: none can
    hold a newer record, so they are not opened. ``sessions_orphaned`` counts
    orphan trees (``subagents/`` whose main transcript is gone, and no preserve
    root holds it) left unopened because no ``Voice.SUBAGENT`` was asked for:
    they hold no main lane to search. ``unreadable`` lists ``(session_id,
    error)`` for each session that failed to load — searched by nobody, said
    out loud. No field here names a transcript that is a dead link;
    ``broken_links``, imported from ``tallyhouse.sessions``, does. A session
    counts as scanned also when its bytes alone proved it holds no match (see
    :class:`_Prefilter`). ``truncated`` is True when ``limit`` was reached: any further
    hits in the last session searched, and every session after it in scan
    order (newest first), are not returned — also when the limit happened to
    equal the total.
    """

    pattern: str
    ignore_case: bool
    voices: tuple[Voice, ...]
    since: datetime | None
    project: str | None
    hits: tuple[GrepHit, ...]
    sessions_scanned: int
    sessions_skipped: int
    sessions_orphaned: int
    unreadable: tuple[tuple[str, str], ...]
    truncated: bool
    #: Folders under ``projects_dir`` the session listing could not list
    #: (:func:`tallyhouse.sessions.unlisted_folders`): any session in them
    #: was searched by nobody. Sorted; ``()`` when every folder was listed.
    unlisted_folders: tuple[Path, ...] = ()
    #: Progress notes in the scanned sessions, in the voices asked for and not
    #: older than ``since``, that were stored without their text. Something was
    #: said there and nothing can search it, so a "no" does not cover them.
    notes_without_text: int = 0


def _searched(rec: Record) -> Iterator[tuple[str, str]]:
    """The texts a record is searched through, each with the field it came
    from. The first that matches makes the hit, so exact words come before a
    reworded progress note."""
    if rec.voice is Voice.TOOL:
        yield "\n".join(r.text for r in rec.tool_results), "tool_results"
        return
    yield rec.text, "text"
    if rec.voice in (Voice.ASSISTANT, Voice.SUBAGENT):
        yield rec.note, "note"


def _freshest(ref: SessionRef, res: _Resolved) -> float:
    """The newest mtime across a session's main file and its agent files —
    what the ``since`` skip must watch once the subagent lane is searched.
    ``res`` is the one resolution grep reads the session through."""
    newest = ref.mtime
    # An unlistable folder raises out of _agent_files, so the session is
    # named in `unreadable` rather than skipped as untouched.
    for f in _agent_files(res.roots):
        try:
            newest = max(newest, f.stat().st_mtime)
        except OSError:
            continue
    return newest


# ── the byte prefilter ───────────────────────────────────────────────────────
#
# Most of the time of a search goes into parsing. When the pattern is a
# plain literal, a file whose bytes cannot hold a match is not parsed at all.

# Characters no mainstream JSON encoder escapes — Node's ``JSON.stringify``
# (what Claude Code writes), Python's ``json`` with or without
# ``ensure_ascii``, Go's ``encoding/json``: ASCII letters, digits, space and
# this punctuation. ``"`` and ``\`` are always escaped, ``/`` sometimes,
# ``<`` ``>`` ``&`` by Go, non-ASCII under ``ensure_ascii``; every regex
# metacharacter is out too, so a pattern made of these means itself.
_PLAIN = re.compile(r"[A-Za-z0-9 _,:;!@#%=~`'-]+")

# The non-ASCII characters Python's ``re`` matches to an ASCII letter under
# IGNORECASE. A test re-derives this from the running interpreter.
_CASE_MATES: dict[str, tuple[str, ...]] = {
    "i": ("\u0130", "\u0131"),       # İ ı
    "s": ("\u017f",),                 # ſ
    "k": ("\u212a",),                 # Kelvin sign
}

# A line holding two text blocks, in compact or spaced JSON: its record's
# text may be joined across them, holding a match no single string does.
_TWO_TEXT_BLOCKS = re.compile(rb'"type"\s*:\s*"text"[^\n]*"type"\s*:\s*"text"')


@dataclass(frozen=True)
class _Prefilter:
    """Whether a file's bytes could hold a match of one plain-literal pattern.

    "Could" is exact, never a guess, so a skipped file is a true "no":

    * the literal's characters are ones no encoder escapes, so a match inside
      one JSON string sits in the bytes verbatim;
    * under ``ignore_case`` the bytes are ASCII-lowered, and a case mate of a
      letter in the literal (raw UTF-8 or ``\\u``-escaped) makes the file a
      candidate;
    * a record whose text joins two or more text blocks is parsed and its
      joined text searched with the pattern itself, since a match can
      straddle two blocks.

    One assumption remains: no encoder ``\\u``-escapes a plain ASCII
    character or the ``"type"`` key, which none does.
    """

    rx: re.Pattern[str]
    needle: bytes
    ignore_case: bool
    mates: tuple[bytes, ...]

    def could_match(self, raw: bytes) -> bool:
        hay = raw.lower() if self.ignore_case else raw
        if self.needle in hay or any(m in hay for m in self.mates):
            return True
        seen: set[int] = set()
        for m in _TWO_TEXT_BLOCKS.finditer(raw):
            start = raw.rfind(b"\n", 0, m.start()) + 1
            if start in seen:
                continue
            seen.add(start)
            end = raw.find(b"\n", m.end())
            chunk = (raw[start:] if end == -1 else raw[start:end]).decode("utf-8", errors="replace")
            # Split and trim exactly as the reader does (records.iter_json_lines:
            # text mode, so any of \r, \n, \r\n ends a line; then str.strip),
            # or a record the reader parses could fail to parse here.
            for line in io.StringIO(chunk, newline=None):
                rec = parse_object(line.strip())
                if rec is not None and self._joined_match(rec):
                    return True
        return False

    def _joined_match(self, rec: dict) -> bool:
        """Any list of two or more text blocks anywhere in ``rec`` whose joined
        text matches — the join ``text_of``, ``user_text``, ``mid_turn_text``
        and a tool result's text all make. Walked with an explicit stack: a
        value nested deeper than the interpreter's stack must not abort grep."""
        stack: list[object] = [rec]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                stack.extend(node.values())
            elif isinstance(node, list):
                texts = [b["text"] for b in node if isinstance(b, dict)
                         and b.get("type") == "text" and isinstance(b.get("text"), str)]
                if len(texts) >= 2 and self.rx.search("".join(texts)):
                    return True
                stack.extend(node)
        return False


def _prefilter(rx: re.Pattern[str], pattern: str, *, ignore_case: bool) -> _Prefilter | None:
    """A :class:`_Prefilter` for a plain-literal ``pattern``, else ``None``
    (every file is parsed)."""
    if not _PLAIN.fullmatch(pattern):
        return None
    needle = pattern.encode("ascii")
    mates: list[bytes] = []
    if ignore_case:
        needle = needle.lower()
        for letter in sorted(set(pattern.lower()) & _CASE_MATES.keys()):
            for ch in _CASE_MATES[letter]:
                mates += [ch.encode("utf-8"), f"\\u{ord(ch):04x}".encode("ascii")]
    return _Prefilter(rx=rx, needle=needle, ignore_case=ignore_case, mates=tuple(mates))


# ── notes nobody can search ──────────────────────────────────────────────────


def _base64_spellings(word: bytes) -> tuple[bytes, ...]:
    """The three ways base64 spells ``word`` inside a longer run of bytes, one
    per start position modulo 3, cut to the characters ``word`` alone decides."""
    return tuple(
        base64.b64encode(bytes(shift) + word)[-(-shift * 8 // 6):(shift + len(word)) * 8 // 6]
        for shift in range(3))


# A signature whose head holds none of these signs no note. The reach covers
# the key, the colon and all of the head that ``boundary`` itself reads.
_NOTE_MARKS = _base64_spellings(b"\x09narration")
_SIGNATURE_KEY = b'"signature"'
_SIGNATURE_REACH = len(_SIGNATURE_KEY) + 16 + boundary._SIGNATURE_HEAD


def _note_lines(raw: bytes) -> Iterator[bytes]:
    """Every line of a file that holds a block signed as a note, found in one
    pass over the bytes, because few files hold one."""
    at = raw.find(_SIGNATURE_KEY)
    while at != -1:
        head = raw[at:at + _SIGNATURE_REACH]
        if any(m in head for m in _NOTE_MARKS):
            start = raw.rfind(b"\n", 0, at) + 1
            end = raw.find(b"\n", at)
            end = len(raw) if end == -1 else end
            yield from raw[start:end].splitlines()      # the reader ends a line at \r too
            at = raw.find(_SIGNATURE_KEY, end)
        else:
            at = raw.find(_SIGNATURE_KEY, at + len(_SIGNATURE_KEY))


def _too_old(timestamp: str | None, since: datetime | None) -> bool:
    if since is None:
        return False
    when = _when(timestamp)
    return when is not None and when < since


def _unsearchable_notes(raw: bytes, *, sidefile: bool, want: tuple[Voice, ...],
                        since: datetime | None) -> int:
    """Notes stored without their text in one file's bytes, in the voices and
    the time asked for."""
    count = 0
    for line in _note_lines(raw):
        rec = parse_object(line.decode("utf-8", errors="replace").strip())
        lost = boundary.unstored_notes(rec) if rec is not None else 0
        if not lost or rec is None or _too_old(text_or_none(rec.get("timestamp")), since):
            continue
        side = sidefile or bool(rec.get("isSidechain"))
        if (Voice.SUBAGENT if side else Voice.ASSISTANT) in want:
            count += lost
    return count


def _scan_bytes(pre: _Prefilter | None, res: _Resolved, *, want: tuple[Voice, ...],
                since: datetime | None) -> tuple[bool, int]:
    """Whether any file grep would parse for the session ``res`` resolves to
    could hold a match (``True`` without a prefilter), and how many of its notes
    nothing can search. The same files the record read takes."""
    side_lanes = Voice.SUBAGENT in want
    count_notes = side_lanes or Voice.ASSISTANT in want
    maybe, lost = pre is None, 0
    files = [] if res.orphan else [(res.path, False)]
    if side_lanes:
        files += [(f, True) for f in _agent_files(res.roots)]
    for path, sidefile in files:
        if maybe and not count_notes:
            break
        require_regular(path)
        raw = path.read_bytes()
        maybe = maybe or (pre is not None and pre.could_match(raw))
        if count_notes:
            lost += _unsearchable_notes(raw, sidefile=sidefile, want=want, since=since)
    return maybe, lost


def grep(
    pattern: str,
    *,
    voices: Voice | str | Collection[Voice | str] = (Voice.HUMAN,),
    since: datetime | str | None = None,
    project: str | None = None,
    ignore_case: bool = False,
    context: int = DEFAULT_CONTEXT,
    limit: int | None = None,
    config: Config | None = None,
) -> GrepResult:
    """Search every session for ``pattern`` (a Python regex, applied as given).

    ``voices`` scopes the records searched (default: the human's prompts, not the
    words typed after most slash commands, which are ``Voice.INJECTED``);
    one voice may be passed bare, and names (``"human"``) are accepted.
    Asking for ``Voice.SUBAGENT`` also opens the subagent side-files and the
    orphan trees, whose only text lives there. ``since`` (an aware datetime,
    or text for :func:`parse_since`) drops older records and skips files
    untouched since; a naive datetime is refused, since it could mean either
    local time or UTC. ``project`` is folded like
    :func:`tallyhouse.sessions` — an unknown name raises ``SlugMiss``, a
    missing ``projects_dir`` ``NoCorpus``.
    ``context`` is the span's reach either side of the match, in chars.

    Sessions enumerate with orphans included, so ``config.preserve_roots``
    recovers a parent the live tree lost, exactly as :func:`tallyhouse.sessions`
    does with ``include_orphans=True``.

    Raises ``ValueError`` for an empty pattern, an empty or unknown voice, a
    negative ``context``, a ``limit`` below 1, a naive or unreadable
    ``since``; ``re.error`` for a pattern that does not compile.
    """
    if not pattern:
        raise ValueError("grep needs a pattern")
    if isinstance(voices, str):            # a bare Voice is a str enum too
        voices = (voices,)
    want = tuple(dict.fromkeys(Voice(v) for v in voices))
    if not want:
        raise ValueError("grep needs at least one voice to search")
    if context < 0:
        raise ValueError(f"context must be >= 0, got {context}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    if isinstance(since, str):
        since = parse_since(since)
    elif since is not None and since.tzinfo is None:
        raise ValueError(
            "since must be timezone-aware (a naive datetime could be local time "
            "or UTC); pass e.g. datetime(..., tzinfo=timezone.utc)")

    rx = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    pre = _prefilter(rx, pattern, ignore_case=ignore_case)
    cfg = resolve(config)
    side_lanes = Voice.SUBAGENT in want
    cutoff = since.timestamp() if since is not None else None

    hits: list[GrepHit] = []
    scanned = skipped = orphaned = unsearchable = 0
    unreadable: list[tuple[str, str]] = []
    truncated = False

    for ref in sessions(project, config=cfg, include_orphans=True):
        if ref.orphan and not side_lanes:
            orphaned += 1
            continue
        try:
            # One resolution per session, shared by the since-skip, the
            # prefilter and the read: an orphan's lookup in the preserve
            # roots is a glob over each backup tree.
            res = _resolve_session(ref, cfg)
            if cutoff is not None and ref.mtime < cutoff and (
                    not side_lanes or _freshest(ref, res) < cutoff):
                skipped += 1
                continue
            maybe, lost = _scan_bytes(pre, res, want=want, since=since)
            if not maybe:
                scanned += 1               # searched, by its bytes: a true "no"
                unsearchable += lost
                continue
            found = [
                hit for rec in _records_of(res, subagent_lanes=side_lanes)
                if (hit := _match(rx, rec, ref, want=want, since=since, context=context))
            ]
        except (OSError, ValueError, AttributeError, TypeError, KeyError,
                RecursionError) as exc:
            # Malformed transcripts and unreadable folders surface as these from
            # the loader, the voice ladder and the payload readers (a value
            # nested past the stack, as RecursionError); each is named in
            # `unreadable`, never swallowed, and the scan goes on.
            unreadable.append((ref.session_id, f"{type(exc).__name__}: {exc}"))
            continue
        scanned += 1
        unsearchable += lost
        if limit is not None and len(hits) + len(found) >= limit:
            hits.extend(found[: limit - len(hits)])
            truncated = True
            break
        hits.extend(found)

    return GrepResult(
        pattern=pattern, ignore_case=ignore_case, voices=want, since=since,
        project=project, hits=tuple(hits), sessions_scanned=scanned,
        sessions_skipped=skipped, sessions_orphaned=orphaned,
        unreadable=tuple(unreadable), truncated=truncated,
        unlisted_folders=unlisted_folders(config=cfg),
        notes_without_text=unsearchable,
    )


def _match(
    rx: re.Pattern[str], rec: Record, ref: SessionRef, *,
    want: tuple[Voice, ...], since: datetime | None, context: int,
) -> GrepHit | None:
    if rec.voice is None or rec.voice not in want:
        return None
    if _too_old(rec.timestamp, since):
        return None
    for text, field in _searched(rec):
        first = rx.search(text) if text else None
        if first is not None:
            break
    else:
        return None
    start = max(0, first.start() - context)
    end = min(len(text), first.end() + context)
    return GrepHit(
        session_id=ref.session_id, project=ref.project, slug=ref.slug, path=ref.path,
        timestamp=rec.timestamp, record_index=rec.index, voice=rec.voice, lane=rec.lane,
        is_mid_turn=rec.is_mid_turn, field=field,
        match=first.group(0), match_start=first.start(), match_end=first.end(),
        match_count=sum(1 for _ in rx.finditer(text)),
        span=text[start:end], span_start=start, span_end=end, text_chars=len(text),
    )
