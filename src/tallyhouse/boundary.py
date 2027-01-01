"""Where one pause ends and the next begins.

The unit is a **pause**: one real prompt, everything Claude did in response,
and — the part that matters — the prose Claude left on screen before handing
control back: the text that scrolls out of the terminal.

Two rules are easy to get wrong:

1. **The CLI-envelope exclusion.** A slash command shows up as up to three
   consecutive ``user`` records — the ``<command-name>`` envelope, its
   ``<local-command-stdout>``, and the caveat banner. None is the human typing.
   Without this exclusion one slash command would count as three prompts.

2. **Teammate traffic arrives UNTAGGED.** Cross-session messages are plain
   ``user`` records beginning ``Another Claude session sent a message:`` with
   no envelope tag at all. Taken as prompts, they would inflate the count of
   pauses many times over.

``isSidechain`` marks old-style Task sidechains only. Newer agents write
transcripts of their own with ``isSidechain: false``, so its absence does not
prove that a person sat at the session; ``records.classify_origin`` decides that.
"""
from __future__ import annotations

import base64
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field

from . import extract
from .records import text_or_none, version_parts

# ── trigger kinds: tagged, never filtered out ────────────────────────────────
#
# Every pause carries WHY it started. Tagging rather than filtering means a
# caller can always ask "show me everything" and see the machinery, while the
# default surfaces stay clean. Filtering at parse time destroys evidence.
HUMAN_PROMPT = "human_prompt"
SDK_PROMPT = "sdk_prompt"          # a headless `claude -p` brief: nobody typed it
SKILL_PREAMBLE = "skill_preamble"
TASK_NOTIFICATION = "task_notification"
TEAMMATE_MESSAGE = "teammate_message"
SYSTEM_REMINDER = "system_reminder"
INTERRUPTED = "interrupted"
COMPACT_BOUNDARY = "compact_boundary"
END_AWAITING = "end_of_transcript_awaiting_prompt"

TRIGGER_KINDS = (
    HUMAN_PROMPT, SDK_PROMPT, SKILL_PREAMBLE, TASK_NOTIFICATION, TEAMMATE_MESSAGE,
    SYSTEM_REMINDER, INTERRUPTED, COMPACT_BOUNDARY, END_AWAITING,
    "unknown_envelope",
)

UNKNOWN_ENVELOPE = "unknown_envelope"

# Any *other* tag-shaped opener. The list of envelopes changes between CLI
# versions, so an unknown `<some-tag>` counts as an envelope and is reported,
# not taken for a prompt.
_ENVELOPE_SHAPED = re.compile(r"^<(?P<tag>[a-z][a-z0-9_-]{2,40})>")


# How much of a text the opener tests see: longer than any marker below.
_OPENER_CHARS = 200


def _opener(text: str) -> str:
    """The first characters of *text* as a reader sees them: leading whitespace
    and every Unicode format character (category Cf: U+200B, U+FEFF, the bidi
    marks, …) left out, so an invisible character cannot hide an envelope.

    For the opener TESTS only, never for returned text: U+200D inside an emoji
    is a format character too, and it is part of what the user wrote.
    """
    head = text.lstrip()[:_OPENER_CHARS]
    if head.isascii():
        return head                      # no format character is ASCII
    out: list[str] = []
    for ch in text:
        if unicodedata.category(ch) == "Cf" or (not out and ch.isspace()):
            continue
        out.append(ch)
        if len(out) == _OPENER_CHARS:
            break
    return "".join(out)


def is_envelope_text(text: str) -> bool:
    """True when *text* opens with a tag of the CLI: one of the known list, or
    any opener of that shape.
    """
    return bool(_ENVELOPE_SHAPED.match(_opener(text)))


def is_known_envelope(text: str) -> bool:
    """True when *text* opens with an envelope tag from the known list: a block
    the CLI, the IDE or a tool added. An unknown tag may be what the user typed."""
    return _ENVELOPE.match(_opener(text)) is not None


_TEAMMATE_PLAIN = "Another Claude session sent a message:"
# The tagged form of the same messages. Its tags carry ATTRIBUTES (`<agent-message
# from=…>`), which neither envelope pattern matches. The names are listed because
# "any tag with attributes" would also take `<pasted_content id=…>`, which the CLI
# puts round text the user pastes.
_TEAMMATE_TAGGED = re.compile(r"^<(?:agent-message|cross-session-message|teammate-message)\s")
_INTERRUPT_PLAIN = "[Request interrupted"
_COMPACT_MARKERS = (
    "This session is being continued from a previous conversation",
    "<analysis>",  # the compact summary preamble
)

_ENVELOPE_TO_KIND = {
    "ide_opened_file": SYSTEM_REMINDER,
    "ide_selection": SYSTEM_REMINDER,
    "injected_memory": SYSTEM_REMINDER,
    "system-reminder": SYSTEM_REMINDER,
    "task-notification": TASK_NOTIFICATION,
    "teammate-message": TEAMMATE_MESSAGE,
    "command-name": SKILL_PREAMBLE,
    "command-message": SKILL_PREAMBLE,
    "command-args": SKILL_PREAMBLE,
    "local-command-stdout": SKILL_PREAMBLE,
    "local-command-caveat": SKILL_PREAMBLE,
    "bash-input": SKILL_PREAMBLE,
    "bash-stdout": SKILL_PREAMBLE,
    "bash-stderr": SKILL_PREAMBLE,
}

# The CLI echoing itself. Anchored at the start of the stripped text. Built from
# the keys of `_ENVELOPE_TO_KIND`, so that the tags are listed in one place.
def _build_envelope(kinds: dict) -> re.Pattern:
    """The envelope-opener regex for the tags in *kinds*: escaped, longest
    first then alphabetical, so the pattern is the same for any dict order."""
    tags = sorted(kinds, key=lambda t: (-len(t), t))
    return re.compile(r"^<(?P<tag>" + "|".join(map(re.escape, tags)) + r")>")


_ENVELOPE = _build_envelope(_ENVELOPE_TO_KIND)


def is_teammate_text(text: str, *, tagged: bool = True) -> bool:
    """True when *text* opens as another Claude session's message: the untagged
    marker, or (unless ``tagged=False``) a teammate tag carrying attributes. The
    one check both layers use (:func:`classify_user_record`, ``voice.classify``,
    ``voice.mid_turn_text``)."""
    head = _opener(text)
    return head.startswith(_TEAMMATE_PLAIN) or (
        tagged and _TEAMMATE_TAGGED.match(head) is not None)


def _known_machine_kind(text: str) -> str | None:
    """The kind of the KNOWN machine-written opener *text* starts with, else ``None``.
    An unknown tag is not enough here: see :func:`machine_kind`."""
    if is_teammate_text(text):
        return TEAMMATE_MESSAGE
    m = _ENVELOPE.match(_opener(text))
    return _ENVELOPE_TO_KIND.get(m.group("tag"), SKILL_PREAMBLE) if m else None


def machine_kind(rec: dict) -> str | None:
    """The kind of machine-written text a user record holds whatever its
    ``promptSource`` says, else ``None``.

    Checked before ``typed`` / ``queued`` is believed. It must never take words
    the user typed, so it is narrower than the shape rules for a file without
    ``promptSource``:

    * ``isCompactSummary`` is a field, and settles it;
    * only a KNOWN envelope or teammate opener counts. A typed prompt may start
      with ``<html>`` or ``<pasted_content id=…>``;
    * every text block must open that way. The IDE puts an ``<ide_opened_file>``
      block in front of the typed words, in the same record;
    * a block of any other type (image, document) is something the user
      attached, so the record is not all machine-written.
    """
    if rec.get("isCompactSummary"):
        return COMPACT_BOUNDARY
    content = content_of(rec)
    if isinstance(content, list) and any(
            not isinstance(b, dict) or b.get("type") != "text" for b in content):
        return None
    blocks = [content] if isinstance(content, str) else [
        b["text"] for b in (content if isinstance(content, list) else [])
        if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
    ]
    kinds = [_known_machine_kind(b) for b in blocks if b.strip()]
    return kinds[0] if kinds and None not in kinds else None


# ── injected kinds ───────────────────────────────────────────────────────────
#
# Which voice-ladder rule made a user record INJECTED. The kind names the RULE,
# never the body: a `<local-command-caveat>` record that is also `isMeta` is
# `meta`, and its tag is still visible in the rendered pointer's quote. A label
# chosen from the text would be a judgement.
META = "meta"
SYSTEM_SOURCE = "system"
INJECTED_KINDS = (
    META, SKILL_PREAMBLE, TASK_NOTIFICATION, SYSTEM_REMINDER, TEAMMATE_MESSAGE,
    UNKNOWN_ENVELOPE, SYSTEM_SOURCE,
)


def injected_kind(rec: dict) -> str:
    """The rule that makes ``rec`` INJECTED, in voice-ladder order.

    ``isMeta`` → ``meta``; a tag-shaped opener → its envelope kind, or
    ``unknown_envelope`` for a tag not in the list; ``promptSource == "system"``
    → ``system``. For a record no rule matches (one that is not INJECTED) the
    answer is ``""`` — a caller asking the kind of a non-injected record gets a
    value that is visibly not in :data:`INJECTED_KINDS`, never a guess.
    """
    if rec.get("isMeta"):
        return META
    stripped = _opener(user_text(rec) or "")
    m = _ENVELOPE.match(stripped)
    if m:
        return _ENVELOPE_TO_KIND.get(m.group("tag"), SKILL_PREAMBLE)
    if _ENVELOPE_SHAPED.match(stripped):
        return UNKNOWN_ENVELOPE
    if rec.get("promptSource") == SYSTEM_SOURCE:
        return SYSTEM_SOURCE
    return ""


def is_copy(rec: dict) -> bool:
    """Whether ``rec`` only repeats a message. From CLI 2.1.302 an
    ``api-request-blob`` record holds one as it was sent to the API: its calls
    and results are the transcript's own, written a second time."""
    return rec.get("type") == "api-request-blob"


def tool_error_count(rec: dict) -> int:
    """``tool_result`` blocks carrying ``is_error: true`` in one record.

    A field read. A call that a hook denied is an ``is_error`` result too; to
    tell the two apart, read the text in ``Record.tool_results``.
    """
    content = content_of(rec)
    if not isinstance(content, list) or is_copy(rec):
        return 0
    return sum(
        1 for b in content
        if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("is_error")
    )


# promptSource values that begin a pause. `sdk` is a headless `claude -p`
# prompt. Nobody typed it, but it starts work whose output someone may want, so
# it starts a pause and is tagged.
_HUMAN_SOURCES = frozenset({"typed", "queued"})
_PAUSE_SOURCES = _HUMAN_SOURCES | {"sdk"}


# ── record shape helpers ─────────────────────────────────────────────────────
#
# A record is the CLI's JSON verbatim, so any field can arrive with the wrong
# type. Each helper reads a field of the wrong type as absent — ``message``
# that is not an object has no content, a block ``text`` that is not a string
# adds nothing — rather than raising for every caller of the record.


def content_of(rec: dict) -> object:
    """``message.content`` of a record, or ``None`` when ``message`` is not an
    object (absent, ``null``, a bare string)."""
    msg = rec.get("message")
    return msg.get("content") if isinstance(msg, dict) else None


def _joined(content: list, kind: str, key: str) -> str:
    """The string ``key`` of every ``kind`` block in ``content``, joined; a
    non-string value contributes nothing."""
    return "".join(
        b[key] for b in content
        if isinstance(b, dict) and b.get("type") == kind and isinstance(b.get(key), str)
    )


def text_of(rec: dict) -> str:
    """Concatenated ``text`` blocks of a record's message. Never ``thinking``."""
    content = content_of(rec)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return _joined(content, "text", "text")
    return ""


# ── thinking blocks: reasoning, or a progress note ───────────────────────────
#
# A ``thinking`` block holds one of two things. Most hold the model's private
# reasoning, stored empty by every recent model. On Claude Fable 5, 5.1 and 5.2
# and on Opus and Sonnet 5.5 and 5.6 some hold a PROGRESS NOTE: what Claude said
# to the user between two tool calls, when that ran past a sentence or two. The
# API returns a shorter rewrite of the remark and never the original, so a note
# is Claude's words to the user, but not word for word.
#
# Two signs tell them apart; where both are present they have agreed so far.
#
# * ``thinkingDisplay`` on the record, from CLI 2.1.302: the display setting of
#   the request. Under ``updates`` the API documents that any thinking text is
#   a progress update.
# * the kind of block, a length-prefixed word near the start of its
#   ``signature``: ``narration`` or ``thinking``. Undocumented, but the only
#   sign before 2.1.302, and the only one that separates the two under
#   ``summarized``, where both hold text.
#
# Holding text is not a sign: older models stored reasoning as text. The newest
# such block known is from CLI 2.1.144; text without either sign from a later
# version means that the format changed. Such a block is :data:`UNPLACED`, and so
# is text whose two signs disagree: shown nowhere, readable as thinking, and
# counted as drift by ``coverage()`` and ``census()``.
#
# Only an ``assistant`` record speaks. From CLI 2.1.302 an ``api-request-blob``
# record can hold a copy of the same message; it is not a second note.

NOTE = "note"
REASONING = "reasoning"
UNPLACED = "unplaced"

LAST_CLI_WITHOUT_KIND = "2.1.144"

_BLOCK_KIND = re.compile(rb"\x09(narration)|\x08(thinking)")
# Base64 chars, a multiple of 4: 192 bytes. The word starts at byte 15 or 16 in
# most blocks and at 96 to 114 in the rest; a whole signature runs to kilobytes.
_SIGNATURE_HEAD = 256


def _signed_kind(block: dict) -> str | None:
    """``narration`` or ``thinking`` as the block's signature names it, else
    ``None``: no signature, not base64, or no such word near its start."""
    signature = block.get("signature")
    if not isinstance(signature, str):
        return None
    head = signature[:_SIGNATURE_HEAD]
    try:
        raw = base64.b64decode(head + "=" * (-len(head) % 4))
    except ValueError:              # not base64, or not even ASCII
        return None
    found = _BLOCK_KIND.search(raw)
    return (found.group(1) or found.group(2)).decode("ascii") if found else None


def _thinking_kind(rec: dict, block: dict, text: str) -> str:
    """:data:`NOTE`, :data:`REASONING` or :data:`UNPLACED` for one block."""
    signed = _signed_kind(block)
    if signed == "narration":
        return NOTE
    if not text.strip():
        return REASONING
    if rec.get("thinkingDisplay") == "updates":
        return UNPLACED if signed else NOTE     # signed as reasoning: they disagree
    if signed is None:
        written_by = version_parts(text_or_none(rec.get("version")))
        if not written_by or written_by > version_parts(LAST_CLI_WITHOUT_KIND):
            return UNPLACED
    return REASONING


def thinking_parts(rec: dict) -> list[tuple[str, str]]:
    """``(kind, text)`` for each ``thinking`` block of an assistant record, in
    block order; any other record holds a copy at most. A note whose text was
    never stored is ``(NOTE, "")``."""
    content = content_of(rec)
    if rec.get("type") != "assistant" or not isinstance(content, list):
        return []
    parts: list[tuple[str, str]] = []
    for b in content:
        if isinstance(b, dict) and b.get("type") == "thinking":
            text = text_or_none(b.get("thinking")) or ""
            parts.append((_thinking_kind(rec, b, text), text))
    return parts


def thinking_of(rec: dict) -> str:
    """The reasoning in a record's ``thinking`` blocks, concatenated — the
    'why' before a step. A progress note is not reasoning: :func:`note_of`.

    The deliberate opposite of :func:`text_of`, which excludes thinking. It
    feeds only :attr:`tallyhouse.Record.thinking`: reasoning is never rendered in
    ``condense()`` spans, never searched by ``grep()``, and has no
    :class:`~tallyhouse.Voice` of its own; the record that holds it has one, and
    ``voice_census`` counts it. Empty when the record holds none."""
    return "".join(text for kind, text in thinking_parts(rec) if kind != NOTE)


def note_of(rec: dict) -> str:
    """The progress note(s) in a record: what Claude told the user before a
    tool call, as the API reworded it. Never exact words, so every surface that
    shows one says so, and no command or deferral is lifted out of one.

    Without the blank line the API ends each note with. Two notes in one record
    are joined by a line break, which also keeps ``grep``'s byte prefilter
    exact: its plain patterns hold no line break, so no match can sit across
    two notes where the file's bytes do not show it."""
    return "\n".join(text.rstrip() for kind, text in thinking_parts(rec)
                     if kind == NOTE and text.strip())


def unstored_notes(rec: dict) -> int:
    """How many progress notes of a record were stored without their text."""
    return sum(kind == NOTE and not text.strip() for kind, text in thinking_parts(rec))


def user_text(rec: dict) -> str | None:
    """The human-visible text of a user record, or ``None`` if it is plumbing.

    A ``content`` list made only of ``tool_result`` blocks is the CLI
    handing a tool's output back to the model — not the human speaking.
    """
    content = content_of(rec)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        if not any(isinstance(b, dict) and b.get("type") == "text" for b in content):
            return None
        return _joined(content, "text", "text")
    return None


def tool_names(rec: dict) -> list[str]:
    content = content_of(rec)
    if not isinstance(content, list) or is_copy(rec):
        return []
    return [
        b["name"] if isinstance(b.get("name"), str) else "?"
        for b in content
        if isinstance(b, dict) and b.get("type") == "tool_use"
    ]


def _has_tool_result(rec: dict) -> bool:
    content = content_of(rec)
    return isinstance(content, list) and any(
        isinstance(b, dict) and b.get("type") == "tool_result" for b in content
    )


# ── classification ───────────────────────────────────────────────────────────


def classify_user_record(rec: dict, *, trust_prompt_source: bool) -> str | None:
    """The ``trigger_kind`` this user record would start, or ``None``.

    ``None`` means "this record does not begin a pause" — tool plumbing, an
    empty record, or a non-user type.
    """
    if rec.get("type") != "user" or rec.get("isMeta"):
        return None
    if rec.get("isSidechain"):
        # Legacy Task sidechain: genuinely a nested agent inside this file.
        return None
    text = user_text(rec)
    if text is None or not text.strip():
        return None

    stripped = _opener(text)

    if rec.get("isCompactSummary"):
        return COMPACT_BOUNDARY

    # PRECEDENCE: known machine-written text, then `promptSource`, then shape.
    #
    # `typed` alone is no proof, so known machine-written text is tested first
    # (see `machine_kind`). After that `typed` and `queued` win over the shape,
    # because a person may paste `<html>`, an XML snippet or a diff first. `sdk`
    # does not: the CLI stamps it on `<task-notification>` records too, so an sdk
    # record still gets its shape checked, and reaches SDK_PROMPT below only if
    # it looks like a genuine brief.
    src = text_or_none(rec.get("promptSource"))
    if trust_prompt_source:
        if src in _HUMAN_SOURCES:
            return machine_kind(rec) or HUMAN_PROMPT
        if src is not None and src not in _PAUSE_SOURCES:
            return None   # 'system' and any future value: not a prompt

    # No trustworthy field for this record — fall back to shape.
    if stripped.startswith(_INTERRUPT_PLAIN):
        return INTERRUPTED
    if is_teammate_text(text):
        return TEAMMATE_MESSAGE
    m = _ENVELOPE.match(stripped)
    if m:
        return _ENVELOPE_TO_KIND.get(m.group("tag"), SKILL_PREAMBLE)
    if any(stripped.startswith(mark) for mark in _COMPACT_MARKERS):
        return COMPACT_BOUNDARY
    if _ENVELOPE_SHAPED.match(stripped):
        # Unrecognised envelope: report it, never promote it to a prompt.
        return UNKNOWN_ENVELOPE
    if trust_prompt_source and src == "sdk":
        return SDK_PROMPT
    return HUMAN_PROMPT


def starts_pause(kind: str | None) -> bool:
    """Only a real prompt opens a new pause: the user's, or the brief of a
    headless run (``sdk_prompt``), whose output nobody watched either.

    The other kinds are tagged so they can be *shown*, but they do not segment
    the transcript: each would count as a turn nobody took.
    """
    return kind in (HUMAN_PROMPT, SDK_PROMPT)


# ── the pause ────────────────────────────────────────────────────────────────


@dataclass
class Pause:
    """One prompt, the work it caused, and the prose Claude ended with."""

    index: int

    # The pause's record range in the transcript, HALF-OPEN: the pause is
    # ``records[first_record_index:end_record_index]``. A caller cannot work the
    # range out from a ``Pause`` alone.
    #
    # Both default to ``None`` so that "this Pause did not come from
    # ``segment()``" stays expressible.
    first_record_index: int | None = None
    end_record_index: int | None = None

    trigger_kind: str = HUMAN_PROMPT
    origin: str = "human"           # human | sdk
    started_at: str | None = None
    ended_at: str | None = None
    prompt: str = ""
    final_text: str = ""
    body_text: str = ""
    tool_calls: list[str] = field(default_factory=list)
    sidechain_records: int = 0
    is_last: bool = False
    interrupted: bool = False

    # ``tool_result`` blocks with ``is_error: true`` among the pause's records.
    # Calls that a hook denied are counted too: :func:`tool_error_count`.
    tool_errors: int = 0

    # Progress notes among the pause's records that hold a runnable command. A
    # note is the API's rewording, so ``commands`` never lifts one out of it;
    # but some notes ask the user to run it, and a list that is short must say so.
    notes_with_commands: int = 0

    @property
    def state(self) -> str:
        """``closed`` | ``awaiting`` | ``in_progress`` — three values, not two.

        ``closed`` is every pause but the last. ``awaiting`` is the last one
        with closing text, written after Claude's last tool call and the last result
        it got: as a rule Claude finished and handed control back. ``in_progress``
        is the last one without. Neither says whether the session is still running.
        """
        if not self.is_last:
            return "closed"
        return "awaiting" if self.final_text.strip() else "in_progress"

    @property
    def commands(self) -> list[str]:
        """Lines that start with a known command word, from ALL assistant prose
        in the pause, not only the turn-final block. ``sudo``, ``mv``, ``cp`` and
        others are not on the list (:func:`tallyhouse.extract.commands`).

        Not only the closing prose: Claude often states a manual step and then
        keeps working, and a list read from ``final_text`` alone would lose it.
        Claude's own shell calls are in ``tool_use`` blocks, not text, so they
        are not in the list. ``final_text`` holds the closing text alone.
        """
        return extract.commands(self.body_text or self.final_text)

    @property
    def paths(self) -> list[str]:
        return extract.paths(self.final_text or self.body_text)

    @property
    def refs(self) -> list[str]:
        return extract.refs(self.final_text or self.body_text)

    @property
    def next_steps(self) -> list[str]:
        """Sentences stating something deferred, outstanding, or next, each up to
        its full stop or a line break; one of more than 400 characters is left
        out. Same text preference as ``paths`` / ``refs``: the closing prose, else
        the body.
        """
        return extract.next_steps(self.final_text or self.body_text)

    @property
    def headline(self) -> str:
        """The first 160 characters of the closing prose, line breaks flattened."""
        flat = " ".join(self.final_text.split())
        return flat[:160]


def segment(records: Sequence[dict], *, trust_prompt_source: bool) -> list[Pause]:
    """Split a transcript's records into pauses, in FILE ORDER.

    Never sorts by timestamp: timestamps are non-monotonic across a
    ``/compact`` boundary.
    """
    kinds = [classify_user_record(r, trust_prompt_source=trust_prompt_source) for r in records]
    starts, synthetic = _starts(records, kinds)

    pauses: list[Pause] = []
    for n, si in enumerate(starts):
        # si/ei are carried, not recomputed: whichever of the three `starts`
        # paths ran, the range a caller gets is the one this function
        # actually segmented on.
        ei = starts[n + 1] if n + 1 < len(starts) else len(records)
        kind = END_AWAITING if synthetic else (kinds[si] or HUMAN_PROMPT)
        pauses.append(_stretch(records, si, ei, head=si, index=n + 1, trigger_kind=kind))
    return pauses


def _starts(records: Sequence[dict], kinds: Sequence[str | None]) -> tuple[list[int], bool]:
    """Where each pause starts, and whether the one start is made up because no
    user record could be classified."""
    starts = [i for i, k in enumerate(kinds) if starts_pause(k)]

    # A session with no prompt at all is not a parse failure: a scheduled or
    # SDK-driven run has none. Segment on whatever trigger the file has, so that
    # its work can be read; `[]` would say there is nothing here.
    if not starts:
        starts = [i for i, k in enumerate(kinds) if k is not None]

    # Last resort: Claude worked and no user record can be classified. One pause
    # spans the file, tagged `end_of_transcript_awaiting_prompt`.
    synthetic = False
    if not starts and any(r.get("type") == "assistant" for r in records):
        starts = [0]
        synthetic = True
    return starts, synthetic


def preamble(records: Sequence[dict], *, trust_prompt_source: bool) -> Pause | None:
    """What Claude did before the first pause, or ``None`` when it did nothing.

    A pause starts at a prompt, so the work a slash command set off when it
    opened the session belongs to none. It is shaped as a :class:`Pause` with
    ``index`` 0, and :func:`segment` neither returns nor counts it. The prompt,
    trigger and start are those of the first record that would name a trigger;
    without one the prompt is empty and the start is Claude's first record.
    ``condense()`` renders the same range as PREAMBLE.
    """
    kinds = [classify_user_record(r, trust_prompt_source=trust_prompt_source) for r in records]
    end = next(iter(_starts(records, kinds)[0]), 0)
    first = next((i for i, r in enumerate(records[:end])
                  if r.get("type") == "assistant" and not r.get("isSidechain")), None)
    if first is None:
        return None
    head = next((i for i, k in enumerate(kinds[:end]) if k is not None), first)
    p = _stretch(records, 0, end, head=head, index=0, trigger_kind=kinds[head] or END_AWAITING)
    if kinds[head] is None:
        p.prompt = ""                   # nobody asked: the opener is Claude's own record
    return p


def _stretch(
    records: Sequence[dict], si: int, ei: int, *, head: int, index: int, trigger_kind: str,
) -> Pause:
    """The :class:`Pause` over ``records[si:ei]``, set off by ``records[head]``."""
    seg = records[si:ei]
    opener = records[head]
    p = Pause(index=index, first_record_index=si, end_record_index=ei)
    p.trigger_kind = trigger_kind
    p.origin = "sdk" if opener.get("promptSource") == "sdk" else "human"
    p.started_at = text_or_none(opener.get("timestamp"))
    p.prompt = (user_text(opener) or "").strip()
    p.is_last = ei == len(records)
    p.tool_errors = sum(tool_error_count(r) for r in seg)

    # The turn-final prose is every non-sidechain assistant text block
    # occurring AFTER the last tool-bearing record in the segment. Anything
    # earlier is narration between tool calls, not the closing statement.
    last_tool = -1
    for j, r in enumerate(seg):
        if r.get("isSidechain"):
            continue
        if r.get("type") == "assistant" and tool_names(r):
            last_tool = j
        elif r.get("type") == "user" and _has_tool_result(r):
            last_tool = j

    chunks: list[str] = []
    body: list[str] = []
    for j, r in enumerate(seg):
        if r.get("isSidechain"):
            p.sidechain_records += 1
            continue
        if r.get("type") != "assistant":
            if r.get("type") == "user":
                txt = user_text(r) or ""
                if _opener(txt).startswith(_INTERRUPT_PLAIN):
                    p.interrupted = True
            continue
        p.tool_calls.extend(tool_names(r))
        p.ended_at = text_or_none(r.get("timestamp")) or p.ended_at
        txt = text_of(r)
        if txt.strip():
            body.append(txt)
            if j > last_tool:
                chunks.append(txt)
        if (note := note_of(r)) and extract.commands(note):
            p.notes_with_commands += 1

    p.final_text = "\n".join(chunks).strip()
    p.body_text = "\n".join(body).strip()
    if _INTERRUPT_PLAIN in p.final_text:
        p.interrupted = True
    return p


def trigger_census(records: Sequence[dict], *, trust_prompt_source: bool) -> dict[str, int]:
    """How many user records of each ``trigger_kind``. An ``unknown_envelope``
    is a tag that this version does not know.
    """
    out: dict[str, int] = {}
    for r in records:
        k = classify_user_record(r, trust_prompt_source=trust_prompt_source)
        if k:
            out[k] = out.get(k, 0) + 1
    return out


def has_textual_user_records(records: Sequence[dict]) -> bool:
    """Is there any user record that is genuinely someone speaking?

    "Genuinely speaking" = not ``isMeta``, not ``isSidechain``, and carrying
    real text rather than a ``tool_result`` payload.

    A session can hold work and no words from anyone, and must not raise. A
    transcript full of user text that classifies to nothing means that the
    format changed.
    """
    for r in records:
        if r.get("type") != "user" or r.get("isMeta") or r.get("isSidechain"):
            continue
        if (user_text(r) or "").strip():
            return True
    return False


def tag_shaped_human_prompts(records: Sequence[dict], *, trust_prompt_source: bool) -> int:
    """Count prompts (``human_prompt`` or ``sdk_prompt``, the kinds that open a
    pause) whose text starts with ``<tag>``.

    A value above 0 means that an envelope is missing from the list and pauses
    are counted too often. ``<pasted_content id=…>`` in a prompt the user typed
    or queued does not count: the CLI puts it round what they paste.
    """
    bad = 0
    for r in records:
        if not starts_pause(classify_user_record(r, trust_prompt_source=trust_prompt_source)):
            continue
        text = _opener(user_text(r) or "")
        if text.startswith("<") and ">" in text[:60] and not (
                text.startswith("<pasted_content ") and _sent_by_owner(r)):
            bad += 1
    return bad


def _sent_by_owner(rec: dict) -> bool:
    origin = rec.get("origin")
    return rec.get("promptSource") in _HUMAN_SOURCES and (
        origin is None or (isinstance(origin, dict) and origin.get("kind") == "human"))
