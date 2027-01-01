"""Voice classification — STRUCTURAL, never inferred. Reads record fields only.

Voice answers WHO AUTHORED a record; :class:`tallyhouse.records.Transcript`'s
``lane`` concept (main vs. sidechain / subagent side-file) answers WHERE IT
CAME FROM. Both are carried, deliberately never conflated: a record read from
a subagent side-file whose content is a ``tool_result`` block is TOOL output,
not "the subagent speaking". Tool output is never credited to an agent.

The ladder (first match wins). ``lane`` is SIDECHAIN iff the record was read
from a subagent side-file, or carries ``isSidechain: true``:

  0.  type == "assistant"      -> SUBAGENT if lane is SIDECHAIN else ASSISTANT
  0a. a ``queued_command`` attachment carrying a prompt the user typed
      mid-turn, on the MAIN lane                                -> HUMAN
      (see :func:`mid_turn_text`; an interrupt re-delivery of the same words
      is demoted to None by :func:`voices`, never by this per-record ladder)
  0b. type not in {user, assistant} -> None (the CLI's bookkeeping, not an utterance)
  --- user lane from here ---
  1.  a ``tool_result`` content block                          -> TOOL
  2.  isMeta is true                                           -> INJECTED
  3.  promptSource in {"typed","queued"} AND lane is MAIN
      AND this file trusts promptSource AND the record is not known machine
      text (:func:`tallyhouse.boundary.machine_kind`: a compact summary, or
      every text block opens with a known envelope)            -> HUMAN
  4.  text opens as a teammate message (on the SIDECHAIN lane, the
      untagged marker only: a tagged one is the dispatch)      -> TEAMMATE
  5.  envelope-shaped text OR promptSource == "system"          -> INJECTED
  6.  lane is SIDECHAIN                                         -> SUBAGENT
  7.  otherwise                                                 -> PASTED

Rule 3 requires a caller-supplied ``trust_prompt_source`` flag because transcripts
from before CLI 2.1.168 have no ``promptSource``. For those rule 3 goes by the
shape of the text (:func:`tallyhouse.boundary.classify_user_record` with
``trust_prompt_source=False``), or they would show no prompts at all.

Every opener test (rules 3 to 5, and the mid-turn path) reads the text without
its Unicode format characters, so an invisible character cannot hide an
envelope. The text itself is always returned verbatim.
"""
from __future__ import annotations

import collections
from collections.abc import Sequence
from enum import Enum

from . import boundary
from .records import text_or_none


class Voice(str, Enum):
    """Who wrote a record, read from its fields and shape, never from its meaning."""

    HUMAN = "human"
    INJECTED = "injected"
    TOOL = "tool"
    PASTED = "pasted"
    ASSISTANT = "assistant"
    SUBAGENT = "subagent"
    TEAMMATE = "teammate"


class Lane(str, Enum):
    MAIN = "main"
    SIDECHAIN = "sidechain"


def lane_of(rec: dict, *, from_sidefile: bool = False) -> Lane:
    """The lane a record belongs to: SIDECHAIN when it was read from an agent's file, or
    when the main transcript marks it as an agent's."""
    if from_sidefile or rec.get("isSidechain"):
        return Lane.SIDECHAIN
    return Lane.MAIN


# ── messages typed while Claude works ─────────────────────────────────────────
#
# A message the user types while Claude is working never becomes a ``user``
# record. The CLI writes it four ways: a ``queue-operation`` enqueue, a
# ``queue-operation`` remove, ONE ``attachment`` of type ``queued_command``
# (raw text in ``attachment.prompt``), and from 2.1.302 an
# ``api-request-blob`` holding the wrapped API payload ("The user sent
# a new message while you were working: …"). The attachment is the one
# carrier present at every CLI generation, so it is the only one voiced; the
# other three stay None, or one message counts four times.
#
# ``origin.kind`` is ``human``, or absent in older CLIs, for the user's own
# words; ``peer`` is another session's message; ``task-notification`` is the
# CLI's.

_QUEUED_COMMAND = "queued_command"

# ── the kinds of origin known so far ──────────────────────────────────────────
#
# ``mid_turn_text`` voices only ``human`` / absent. An unknown kind may be user
# text that gets no voice, so ``coverage()`` and ``census`` count it
# (:func:`unknown_origin_kinds`). The value has no meaning, only the key is read.
#
# Sentinels for the non-string shapes, so every queued_command has a key.
ORIGIN_ABSENT = "(absent)"
ORIGIN_NO_KIND = "(origin without kind)"
ORIGIN_NOT_A_DICT = "(origin not an object)"

KNOWN_QUEUED_ORIGIN_KINDS: dict[str, int] = {
    ORIGIN_ABSENT: 1,
    "human": 1,
    "task-notification": 1,
    "peer": 1,
}

# The same for agent files, which have a set of their own, as with
# ``coverage.SIDE_RECORD_TYPES``.
SIDE_QUEUED_ORIGIN_KINDS: dict[str, int] = {
    "task-notification": 1,
    ORIGIN_ABSENT: 1,
    "coordinator": 1,
    "human": 1,
}


def queued_origin_kind(rec: dict) -> str | None:
    """``attachment.origin.kind`` of a ``queued_command`` attachment, else ``None``.

    ``None`` means "not a queued_command attachment" only. Every queued_command
    yields a key: the kind string, or :data:`ORIGIN_ABSENT`,
    :data:`ORIGIN_NO_KIND`, :data:`ORIGIN_NOT_A_DICT` for the other shapes.
    """
    if rec.get("type") != "attachment":
        return None
    att = rec.get("attachment")
    if not isinstance(att, dict) or att.get("type") != _QUEUED_COMMAND:
        return None
    if "origin" not in att or att.get("origin") is None:
        return ORIGIN_ABSENT
    origin = att["origin"]
    if not isinstance(origin, dict):
        return ORIGIN_NOT_A_DICT
    kind = origin.get("kind")
    return kind if isinstance(kind, str) else ORIGIN_NO_KIND


def unknown_origin_kinds(
    records: Sequence[dict], *, known: dict[str, int] | frozenset[str] | None = None,
) -> dict[str, int]:
    """Count queued_command attachments whose origin kind is outside ``known``.

    ``known`` defaults to the main-lane set :data:`KNOWN_QUEUED_ORIGIN_KINDS`;
    pass :data:`SIDE_QUEUED_ORIGIN_KINDS` for subagent side-files.
    """
    pinned = KNOWN_QUEUED_ORIGIN_KINDS if known is None else known
    out: dict[str, int] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        kind = queued_origin_kind(rec)
        if kind is not None and kind not in pinned:
            out[kind] = out.get(kind, 0) + 1
    return out


def mid_turn_text(rec: dict) -> str | None:
    """The user's raw words if ``rec`` is a mid-turn message, else ``None``.

    Structural only: a ``queued_command`` attachment in ``prompt`` mode whose
    origin is the human (or absent, as on CLIs before ``origin`` existed), not
    flagged ``isMeta``, not envelope-shaped, not a teammate message (older CLIs
    wrote no ``origin``, so the opener is what tells). The text is ``attachment.prompt``
    verbatim — never the wrapper in ``rendered``. A block-list prompt
    (text + image) yields its text blocks joined, minus those the IDE or the CLI added.
    Lane is the caller's concern: :func:`classify` voices this HUMAN only on
    the MAIN lane.
    """
    if rec.get("type") != "attachment":
        return None
    att = rec.get("attachment")
    if not isinstance(att, dict) or att.get("type") != _QUEUED_COMMAND:
        return None
    if att.get("commandMode") != "prompt" or att.get("isMeta") or rec.get("isMeta"):
        return None
    origin = att.get("origin")
    if origin is not None and (not isinstance(origin, dict) or origin.get("kind") != "human"):
        return None
    prompt = att.get("prompt")
    if isinstance(prompt, str):
        text = prompt
    elif isinstance(prompt, list):
        # The IDE and the CLI put blocks of their own beside the typed words.
        text = "".join(
            b["text"] for b in prompt
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
            and not boundary.is_known_envelope(b["text"])
            and not boundary.is_teammate_text(b["text"]))
    else:
        return None
    if not text.strip() or boundary.is_envelope_text(text) or boundary.is_teammate_text(text):
        return None
    return text


def classify(rec: dict, *, lane: Lane, trust_prompt_source: bool) -> Voice | None:
    """The ladder above, applied to one record."""
    rtype = rec.get("type")

    if rtype == "assistant":
        return Voice.SUBAGENT if lane is Lane.SIDECHAIN else Voice.ASSISTANT
    if rtype == "attachment":
        if lane is Lane.MAIN and mid_turn_text(rec) is not None:
            return Voice.HUMAN
        return None
    if rtype != "user":
        return None

    if boundary._has_tool_result(rec):
        return Voice.TOOL
    if rec.get("isMeta"):
        return Voice.INJECTED

    text = boundary.user_text(rec) or ""

    src = text_or_none(rec.get("promptSource"))
    if (
        trust_prompt_source
        and lane is Lane.MAIN
        and src in boundary._HUMAN_SOURCES
        and boundary.machine_kind(rec) is None
    ):
        return Voice.HUMAN
    if (
        not trust_prompt_source
        and lane is Lane.MAIN
        and boundary.classify_user_record(rec, trust_prompt_source=False)
        == boundary.HUMAN_PROMPT
    ):
        return Voice.HUMAN

    # In an agent file a TAGGED teammate message is the agent's own dispatch:
    # it stays SUBAGENT.
    if boundary.is_teammate_text(text, tagged=lane is Lane.MAIN):
        return Voice.TEAMMATE
    if boundary.is_envelope_text(text) or src == "system":
        return Voice.INJECTED
    if lane is Lane.SIDECHAIN:
        return Voice.SUBAGENT
    return Voice.PASTED


def _is_interrupt(rec: dict) -> bool:
    return rec.get("type") == "user" and boundary._opener(
        boundary.user_text(rec) or "").startswith(boundary._INTERRUPT_PLAIN)


def voices(
    records_seq: Sequence[dict],
    *,
    trust_prompt_source: bool,
    from_sidefile: bool = False,
) -> list[Voice | None]:
    """:func:`classify` over a whole file, plus the one rule that needs context.

    **Interrupt re-delivery.** Interrupting a turn hands a queued message back
    to the prompt box; the user submits it again and the same words arrive
    twice — once as a mid-turn attachment, once as a typed prompt.
    A mid-turn HUMAN record is demoted to
    ``None`` when the nearest HUMAN ``user`` record before or after it has the
    same stripped text AND an ``[Request interrupted`` record lies between the
    two. The typed copy stays: it is the one that starts a pause. Without an
    interrupt between them, equal words are two acts and both stay.

    The one sequence every accessor voices through, so ``records()``,
    ``voice_census()`` and ``condense()`` cannot disagree.
    """
    out = [
        classify(rec, lane=lane_of(rec, from_sidefile=from_sidefile),
                 trust_prompt_source=trust_prompt_source)
        for rec in records_seq
    ]
    for i, rec in enumerate(records_seq):
        if out[i] is not Voice.HUMAN or rec.get("type") != "attachment":
            continue
        mine = (mid_turn_text(rec) or "").strip()
        for step in (-1, 1):
            j, interrupted = i + step, False
            while 0 <= j < len(records_seq):
                other = records_seq[j]
                if _is_interrupt(other):
                    interrupted = True
                elif out[j] is Voice.HUMAN and other.get("type") == "user":
                    if interrupted and (boundary.user_text(other) or "").strip() == mine:
                        out[i] = None
                    break
                j += step
            if out[i] is None:
                break
    return out


def voice_census(
    records_seq: Sequence[dict],
    *,
    trust_prompt_source: bool,
    from_sidefile: bool = False,
) -> dict[str, int]:
    """How many records classify to each :class:`Voice` (plus ``None``)."""
    out: collections.Counter[str] = collections.Counter(
        v.value if v is not None else "none"
        for v in voices(records_seq, trust_prompt_source=trust_prompt_source,
                        from_sidefile=from_sidefile)
    )
    return dict(sorted(out.items()))
