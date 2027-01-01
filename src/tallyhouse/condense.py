"""``condense()`` — a voice-faithful, budgeted rendering of one session.

The prompt-ready view: every line of ``Condensed.text`` is either a
**verbatim span** from a record (possibly clipped, always with a visible
``shown/total`` marker) or a **structural pointer** (a voice, a kind, a
count, a tool name, a status token, a size, a timestamp). No template slot
holds authored prose; a line is chosen by voice, position or size, never by
meaning.

Use it when a session must fit into a prompt: it says who wrote each line, stays
under a budget and reports its own size. It renders what ``records()`` /
``pauses()`` / ``subagents()`` return.

Three rendering rules hold everywhere so the census arithmetic can be
asserted: (a) a span is ``Record.text`` as stored — no ``strip()``, no
re-indentation; multi-record spans are joined by one ``\\n`` that counts
nowhere; (b) a record's chars are ``len(Record.text)``; (c) a clip keeps the
head. Only two non-verbatim renderings exist and both are named where they
occur: whitespace-flattening (pointer quotes, SUBAGENTS headlines) and JSON
re-serialisation (journal-lane results).

What the census covers: the
census is **total over the censused lane** — every voiced main-file record
(agent-file record on an orphan) is either emitted or elided, so
``emitted + elided`` equals the lane's count for every voice whatever the
``window`` or ``drop_stage``. Records a window excludes, or stage 6 drops,
are elided. ``human_chars`` is therefore the HUMAN chars *emitted*, and
equals the lane's HUMAN total whenever no window is set and
``drop_stage <= 4``.

Progress notes (``Record.note``) are what Claude
said between tool calls in the API's rewording. They are never mixed with
exact words: ``assistant="closing"`` counts them in a ``notes×N`` pointer of
their own, beside ``narration×N``; ``assistant="all"`` renders each as a
``CLAUDE (note, reworded, …)`` span; and they are tallied in ``notes``, total
over the lane like the census but never part of it, since the census counts
``Record.text``. Reasoning is rendered nowhere.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import ClassVar, Literal

from . import boundary
from .accessors import (
    AgentRun,
    Record,
    _record_from,
    _resolve_session,
    _subagent_pairs,
    _voiced_records,
)
from .config import Config, resolve
from .errors import BudgetTooSmall, TallyhouseError
from .records import load as _load_transcript
from .sessions import SessionRef
from .subagents import AgentReport, OnDamage, _enrichment_brief, agent_file_records
from .voice import Lane, Voice

# ── public result types ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class Tally:
    """Records and chars emitted (rendered as a span in full) vs elided
    (clipped, pointed-at, or not rendered) — per voice, or over the runs."""

    emitted_records: int = 0
    emitted_chars: int = 0
    elided_records: int = 0
    elided_chars: int = 0


@dataclass(frozen=True)
class Condensed:
    """The text and every number about it.

    ``chars`` is ``len(text)``; ``natural_chars`` is what the stage-0
    rendering would have measured, the same for every budget. ``census`` holds
    all seven ``Voice.value`` keys in declaration order, zeros included, so the
    same session gives the same JSON. ``runs`` tallies
    subagent runs: its record counts are runs, its chars are report chars.
    """

    text: str
    chars: int
    natural_chars: int
    human_chars: int
    pauses: int
    census: dict[str, Tally]
    runs: Tally
    truncated: bool
    drop_stage: int
    orphan: bool
    session_id: str
    title: str
    started_at: str | None
    ended_at: str | None
    agents: int
    tool_errors: int
    #: The lane's progress notes, emitted or elided. Not in ``census``: a
    #: record that holds only a note has no text, and counts there as an
    #: elided record of 0 chars whether or not its note is rendered.
    notes: Tally = field(default_factory=Tally)
    #: Notes the transcript stored without their text: nobody can read them.
    notes_without_text: int = 0

    # 3.5 characters per token is a rough guess: tokenizers differ between models,
    # so ``est_tokens`` is an estimate and no bound.
    CHARS_PER_TOKEN: ClassVar[float] = 3.5

    @property
    def est_tokens(self) -> int:
        """``ceil(chars / 3.5)``: a rough estimate, not a bound."""
        return math.ceil(self.chars / self.CHARS_PER_TOKEN)


InjectedMode = Literal["pointer", "omit", "verbatim"]
AssistantMode = Literal["closing", "all"]
SubagentsMode = Literal["headline", "omit"]

# Fixed token order of the stage-4 status counts — never dict or set order.
_STATUS_ORDER = (
    "DONE", "DONE_WITH_CONCERNS", "BLOCKED", "FAILED", "NEEDS_CONTEXT", "?", "INCOMPLETE",
)
_QUOTE_CHARS = 80
_HEADLINE_CHARS = 200
_INDENT = "    "


# ── formatting helpers (the declared transforms live here) ───────────────────


def _size(n: int) -> str:
    """``<n>`` below 1,000, else ``<n.n>k`` — one decimal, round half up."""
    if n < 1000:
        return str(n)
    tenths = (n + 50) // 100
    return f"{tenths // 10}.{tenths % 10}k"


def _flat(text: str) -> str:
    """Whitespace-flattening: the first declared transform."""
    return " ".join(text.split())


def _clip(texts: tuple[str, ...], shown: int) -> str:
    """The first ``shown`` RECORD chars of a multi-record span, joined by one
    newline. Joiners count nowhere (rule a); clips keep the head (rule c)."""
    out: list[str] = []
    remaining = shown
    for t in texts:
        if remaining <= 0:
            break
        take = t[:remaining]
        out.append(take)
        remaining -= len(take)
    return "\n".join(out)


# ── the intermediate document ────────────────────────────────────────────────
#
# Rendering is split in two: BUILD walks the records once into blocks of
# items (spans and pointers) that carry their record ids; RENDER turns the
# blocks into text under a set of caps. The budget ladder re-renders with
# tighter caps — never re-reads the files — so the census and the text are
# always computed from the same structure.


@dataclass
class _Span:
    base: str                   # HUMAN · PROMPT · PASTED · TEAMMATE · INTERRUPTED · CLAUDE · REPORT · DISPATCH · INJECTED
    tag: str                    # typed · sdk · compact_boundary · closing · note, reworded · <injected_kind> · ""
    cls: str                    # human · soft · nonhuman · fixed  (which cap applies)
    always_marker: bool         # CLAUDE / REPORT / INJECTED always show shown/total
    texts: tuple[str, ...]
    rec_ids: tuple[int, ...]
    prefix: str = _INDENT
    note: bool = False          # a reworded note: tallied in ``notes``, not the census

    @property
    def total(self) -> int:
        return sum(len(t) for t in self.texts)


@dataclass
class _Pointer:
    base: str                   # e.g. ``[injected meta 245 chars elided``
    quote: str | None = None    # the flattened first 80 chars; dropped at stage 3
    bracket: bool = False       # close with ``]`` (and carry the quote)
    prefix: str = _INDENT


_Item = _Span | _Pointer


@dataclass
class _Block:
    ordinal: int                # 0 = PREAMBLE; Pause.index; orphan entry ordinal (1-based)
    items: list[_Item] = field(default_factory=list)
    size_chars: int = 0         # censused record chars (+ journal report chars) — the stage-6 marker
    report: _Span | None = None  # orphan entry: its REPORT span, for the runs tally
    report_total: int = 0


@dataclass
class _Rec:
    id: int
    voice: Voice
    chars: int


@dataclass
class _RunView:
    label: str                  # agent_type or name
    status: str
    incomplete: bool
    flat_total: int
    headline: str


@dataclass
class _Doc:
    header: list[str]
    blocks: list[_Block]
    lane: list[_Rec]            # every censused record of the lane
    orphan: bool
    unit: str                   # "pause" | "entry" — the stage-6 marker noun
    runs: list[_RunView]        # with-parent: attached runs, subagents() order
    subagents_mode: SubagentsMode
    droppable: list[int]        # block ordinals stage 6 may drop, in order
    notes: dict[int, int]       # record id → chars, every note of the lane


@dataclass(frozen=True)
class _Caps:
    trunc: int
    soft: int | None = None     # stage 1: PASTED/TEAMMATE per-span cap
    nonhuman: int = 600         # CLAUDE/REPORT (+ soft spans once ``shared``)
    shared: bool = False        # stage 2 reached: soft spans clip at ``nonhuman`` too
    quotes: bool = True         # stage 3 drops pointer quotes
    headlines: bool = True      # stage 4 collapses SUBAGENTS to a status census
    human: int | None = None    # stage 5/7: HUMAN/DISPATCH per-span cap
    drop: tuple[int, int] | None = None   # stage 6: ordinals a..b dropped

    def cap_for(self, span: _Span) -> int | None:
        if span.cls == "human":
            return self.human
        if span.cls == "nonhuman":
            return self.nonhuman
        if span.cls == "soft":
            if self.shared:
                return self.nonhuman if self.soft is None else min(self.soft, self.nonhuman)
            return self.soft
        return None                 # fixed: INTERRUPTED markers are never clipped


@dataclass
class _Rendered:
    text: str
    census: dict[str, Tally]
    runs: Tally
    notes: Tally
    human_chars: int
    pauses: int


def _span_shown(span: _Span, caps: _Caps) -> int:
    cap = caps.cap_for(span)
    return span.total if cap is None else min(span.total, cap)


def _render_span(span: _Span, caps: _Caps, shown_by_rec: dict[int, int]) -> str:
    total = span.total
    shown = _span_shown(span, caps)
    parts: list[str] = []
    if span.tag:
        parts.append(span.tag)
    if span.always_marker or shown < total:
        parts.append(f"{shown:,}/{total:,} chars")
    label = span.base + (f" ({', '.join(parts)})" if parts else "") + ":"
    # Per-record emitted chars, for the census.
    remaining = shown
    for rid, t in zip(span.rec_ids, span.texts, strict=False):
        take = min(len(t), max(remaining, 0))
        shown_by_rec[rid] = shown_by_rec.get(rid, 0) + take
        remaining -= take
    body = _clip(span.texts, shown)
    return span.prefix + label + (" " + body if body else "")


def _render_pointer(p: _Pointer, caps: _Caps) -> str:
    if not p.bracket:
        return p.prefix + p.base
    if caps.quotes and p.quote is not None:
        return f'{p.prefix}{p.base}: "{p.quote}"]'
    return f"{p.prefix}{p.base}]"


def _status_census(runs: list[_RunView]) -> str:
    counts = {s: 0 for s in _STATUS_ORDER}
    for r in runs:
        counts[r.status if r.status in counts else "?"] += 1
    return " ".join(f"{s}×{n}" for s, n in counts.items() if n)


def _subagents_line(doc: _Doc, caps: _Caps) -> str:
    k = len(doc.runs)
    if doc.subagents_mode == "omit":
        return f"SUBAGENTS ({k}): elided"
    if not caps.headlines:
        census = _status_census(doc.runs)
        return f"SUBAGENTS ({k}):" + (" " + census if census else "")
    entries: list[str] = []
    for r in doc.runs:
        if r.incomplete:
            entries.append(f"[{r.label}] INCOMPLETE")
        else:
            entries.append(
                f'[{r.label}] {r.status} ({len(r.headline):,}/{r.flat_total:,} chars) "{r.headline}"'
            )
    return f"SUBAGENTS ({k}):" + (" " + " · ".join(entries) if entries else "")


def _render(doc: _Doc, caps: _Caps) -> _Rendered:
    lines: list[str] = list(doc.header)
    shown_by_rec: dict[int, int] = {}
    notes_by_rec: dict[int, int] = {}
    referenced: set[int] = set()
    pauses_rendered = 0
    dropped_blocks: list[_Block] = []

    i = 0
    blocks = doc.blocks
    while i < len(blocks):
        b = blocks[i]
        if caps.drop is not None and b.ordinal >= 1 and caps.drop[0] <= b.ordinal <= caps.drop[1]:
            j = i
            size = 0
            while j < len(blocks) and caps.drop[0] <= blocks[j].ordinal <= caps.drop[1]:
                size += blocks[j].size_chars
                dropped_blocks.append(blocks[j])
                j += 1
            lines.append(
                f"[… {doc.unit}s {caps.drop[0]}–{caps.drop[1]} elided, {_size(size)} chars]"
            )
            i = j
            continue
        if b.ordinal >= 1 and not doc.orphan:
            pauses_rendered += 1
        for item in b.items:
            if isinstance(item, _Span) and item.note:
                lines.append(_render_span(item, caps, notes_by_rec))
            elif isinstance(item, _Span):
                referenced.update(item.rec_ids)
                lines.append(_render_span(item, caps, shown_by_rec))
            else:
                lines.append(_render_pointer(item, caps))
        i += 1

    if not doc.orphan:
        lines.append("---")
        lines.append(_subagents_line(doc, caps))

    # Census: total over the lane. A record is emitted only when a span
    # rendered every one of its chars; everything else is elided.
    counters = {v.value: [0, 0, 0, 0] for v in Voice}
    for rec in doc.lane:
        c = counters[rec.voice.value]
        shown = shown_by_rec.get(rec.id, 0) if rec.id in referenced else 0
        if rec.id in referenced and shown == rec.chars:
            c[0] += 1
            c[1] += rec.chars
        else:
            c[2] += 1
            c[1] += shown
            c[3] += rec.chars - shown
    census = {k: Tally(*v) for k, v in counters.items()}

    # Notes: total over the lane by the same rule, in a tally of their own.
    n = [0, 0, 0, 0]
    for rid, chars in doc.notes.items():
        shown = notes_by_rec.get(rid, 0)
        whole = shown == chars
        n[0 if whole else 2] += 1
        n[1] += shown
        n[3] += chars - shown

    # Runs tally.
    er = ec = xr = xc = 0
    if doc.orphan:
        dropped = {id(b) for b in dropped_blocks}
        for b in blocks:
            if b.ordinal < 1:
                continue
            total = b.report_total
            shown = 0 if (id(b) in dropped or b.report is None) else _span_shown(b.report, caps)
            if id(b) not in dropped and b.report is not None and shown == total:
                er, ec = er + 1, ec + total
            else:
                xr, ec, xc = xr + 1, ec + shown, xc + (total - shown)
    else:
        for r in doc.runs:
            whole = (
                doc.subagents_mode == "headline" and caps.headlines and not r.incomplete
                and len(r.headline) == r.flat_total
            )
            if whole:
                er, ec = er + 1, ec + r.flat_total
            elif doc.subagents_mode == "headline" and caps.headlines and not r.incomplete:
                xr, ec, xc = xr + 1, ec + len(r.headline), xc + (r.flat_total - len(r.headline))
            else:
                xr, xc = xr + 1, xc + r.flat_total

    return _Rendered(
        text="\n".join(lines), census=census,
        runs=Tally(er, ec, xr, xc),
        notes=Tally(*n),
        human_chars=census[Voice.HUMAN.value].emitted_chars,
        pauses=0 if doc.orphan else pauses_rendered,
    )


# ── building blocks from records ─────────────────────────────────────────────


@dataclass
class _Build:
    """The arguments every block builder needs."""

    trust: bool
    heuristic: bool
    assistant: AssistantMode
    injected: InjectedMode


def _injected_pointer(rec: Record, *, prefix: str = _INDENT) -> _Pointer:
    kind = boundary.injected_kind(rec.raw) or "system"
    return _Pointer(
        base=f"[injected {kind} {_size(len(rec.text))} chars elided",
        quote=_flat(rec.text)[:_QUOTE_CHARS], bracket=True, prefix=prefix,
    )


def _user_item(rec: Record, b: _Build, *, prefix: str = _INDENT) -> _Item | None:
    """The detail line for one user-lane record, or None (TOOL: never rendered).

    Chosen by VOICE and by the interrupt marker: a record
    opening ``[Request interrupted`` renders as INTERRUPTED regardless of voice.
    """
    v = rec.voice
    if v is None or v is Voice.TOOL:
        return None
    if rec.text.lstrip().startswith(boundary._INTERRUPT_PLAIN):
        return _Span("INTERRUPTED", "", "fixed", False, (rec.text,), (rec.index,), prefix)
    if v is Voice.INJECTED:
        if b.injected == "verbatim":
            kind = boundary.injected_kind(rec.raw) or "system"
            return _Span("INJECTED", kind, "nonhuman", True, (rec.text,), (rec.index,), prefix)
        return _injected_pointer(rec, prefix=prefix)
    if v is Voice.TEAMMATE:
        return _Span("TEAMMATE", "", "soft", False, (rec.text,), (rec.index,), prefix)
    if v is Voice.PASTED:
        kind = boundary.classify_user_record(rec.raw, trust_prompt_source=b.trust) or ""
        return _Span("PASTED", kind, "soft", False, (rec.text,), (rec.index,), prefix)
    if v is Voice.HUMAN:
        tag = "mid-turn" if rec.is_mid_turn else (
            "shape" if b.heuristic else (rec.prompt_source or "shape"))
        return _Span("HUMAN", tag, "human", False, (rec.text,), (rec.index,), prefix)
    # SUBAGENT / ASSISTANT voices never reach here for a user-lane record.
    return None


def _tools_line(counts: dict[str, int], errors: int) -> _Pointer | None:
    if not counts:
        return None
    names = " ".join(f"{n}×{c}" for n, c in counts.items())
    return _Pointer(base=f"tools: {names}   tool_errors: {errors}")


def _note_pointers(recs: list[Record], *, shown: bool = False) -> list[_Item]:
    """The pointers for a stretch's progress notes: how many were left out
    (unless they are ``shown`` as spans), and how many were stored without
    their text, which no mode can show."""
    sizes = [len(note) for r in recs if (note := r.note)]
    lost = sum(boundary.unstored_notes(r.raw) for r in recs)
    items: list[_Item] = []
    if sizes and not shown:
        items.append(_Pointer(
            base=f"notes×{len(sizes)} {_size(sum(sizes))} chars elided (reworded)"))
    if lost:
        items.append(_Pointer(base=f"notes×{lost} stored without text"))
    return items


def _closing_split(recs: list[Record]) -> tuple[list[Record], list[Record]]:
    """(closing, narration): assistant text-bearing records after / before the
    stretch's last tool-bearing record — the same rule ``segment()`` uses for
    ``Pause.final_text``, on the unstripped texts."""
    last_tool = -1
    for j, r in enumerate(recs):
        if r.is_sidechain:
            continue
        if (r.type == "assistant" and r.tool_names) or r.voice is Voice.TOOL:
            last_tool = j
    closing: list[Record] = []
    narration: list[Record] = []
    for j, r in enumerate(recs):
        if r.is_sidechain or r.type != "assistant" or not r.text.strip():
            continue
        (closing if j > last_tool else narration).append(r)
    return closing, narration


def _body_items(recs: list[Record], b: _Build, *, tool_counts: dict[str, int],
                tool_errors: int) -> list[_Item]:
    """Detail lines, the sidechain/narration pointers, the tools line and the
    CLAUDE line for one stretch of records (a pause's tail or the PREAMBLE)."""
    closing, narration = _closing_split(recs)
    narration_ids = {r.index for r in narration}
    items: list[_Item] = []
    injected: list[Record] = []
    omit_slot: int | None = None
    side_n = side_chars = 0
    for r in recs:
        if r.is_sidechain:
            side_n += 1
            side_chars += len(r.text)
            continue
        if r.type == "user" or r.is_mid_turn:
            if r.voice is Voice.INJECTED and b.injected == "omit" \
                    and not r.text.lstrip().startswith(boundary._INTERRUPT_PLAIN):
                if omit_slot is None:
                    omit_slot = len(items)
                injected.append(r)
                continue
            item = _user_item(r, b)
            if item is not None:
                items.append(item)
        elif r.type == "assistant" and b.assistant == "all":
            if note := r.note:
                items.append(_Span("CLAUDE", "note, reworded", "nonhuman", True,
                                   (note,), (r.index,), note=True))
            if r.index in narration_ids:
                items.append(_Span("CLAUDE", "", "nonhuman", True, (r.text,), (r.index,)))
    if omit_slot is not None:
        size = sum(len(r.text) for r in injected)
        items.insert(omit_slot, _Pointer(base=f"injected×{len(injected)} {_size(size)} chars elided"))
    if side_n:
        items.append(_Pointer(base=f"sidechain×{side_n} {_size(side_chars)} chars elided"))
    if narration and b.assistant == "closing":
        size = sum(len(r.text) for r in narration)
        items.append(_Pointer(base=f"narration×{len(narration)} {_size(size)} chars elided"))
    items.extend(_note_pointers(
        [r for r in recs if not r.is_sidechain], shown=b.assistant == "all"))
    tl = _tools_line(tool_counts, tool_errors)
    if tl is not None:
        items.append(tl)
    if closing:
        items.append(_Span(
            "CLAUDE", "closing", "nonhuman", True,
            tuple(r.text for r in closing), tuple(r.index for r in closing),
        ))
    return items


def _first_use_counts(names: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for n in names:
        out[n] = out.get(n, 0) + 1
    return out


def _pause_block(p: boundary.Pause, recs: list[Record], b: _Build) -> _Block:
    si, ei = p.first_record_index or 0, p.end_record_index or len(recs)
    seg = recs[si:ei]
    block = _Block(ordinal=p.index, size_chars=sum(len(r.text) for r in seg if r.voice))
    prefix = f"[{p.index}] "
    if p.trigger_kind == boundary.END_AWAITING:
        block.items.append(_Pointer(base=f"{prefix}({boundary.END_AWAITING})", prefix=""))
        body = seg
    else:
        head = seg[0]
        item: _Item | None
        if p.trigger_kind == boundary.SDK_PROMPT:
            item = _Span("PROMPT", "sdk", "soft", False, (head.text,), (head.index,), prefix)
        else:
            item = _user_item(head, b, prefix=prefix)
        if item is None:   # a voiceless or TOOL head cannot start a pause; show it anyway
            item = _Pointer(base=f"{prefix}({p.trigger_kind})", prefix="")
        block.items.append(item)
        body = seg[1:]
    block.items.extend(_body_items(
        body, b, tool_counts=_first_use_counts(p.tool_calls), tool_errors=p.tool_errors))
    return block


def _preamble_block(recs: list[Record], b: _Build) -> _Block | None:
    voiced = [r for r in recs if r.voice is not None]
    if not voiced:
        return None
    block = _Block(ordinal=0, size_chars=sum(len(r.text) for r in voiced))
    block.items.append(_Pointer(base=f"[0] PREAMBLE ({len(voiced)} records)", prefix=""))
    names = [n for r in recs if r.type == "assistant" and not r.is_sidechain for n in r.tool_names]
    errors = sum(boundary.tool_error_count(r.raw) for r in recs)
    block.items.extend(_body_items(
        recs, b, tool_counts=_first_use_counts(names), tool_errors=errors))
    return block


def _entry_block(ordinal: int, report: AgentReport, run: AgentRun, recs: list[Record],
                 b: _Build) -> _Block:
    """One orphan entry: head, injected pointers + DISPATCH in file order, the
    narration pointer, the tools line, and the REPORT span."""
    label = run.agent_type or run.name
    block = _Block(ordinal=ordinal)
    block.items.append(_Pointer(
        base=f"[{label}] {run.status} {run.agent_id} lane={run.lane}", prefix=""))
    if report.lane != "agent_file":
        text = run.report_text
        block.report_total = len(text)
        block.size_chars = len(text)
        if text or not run.incomplete:
            span = _Span("REPORT", "closing", "nonhuman", True, (text,), ())
            block.report = span
            block.items.append(span)
        return block

    block.size_chars = sum(len(r.text) for r in recs if r.voice)
    dispatch_done = False
    report_rec: Record | None = None
    narration: list[Record] = []
    for r in recs:
        if r.type == "assistant" and r.text.strip():
            report_rec = r
    for r in recs:
        if r.type == "user" or r.is_mid_turn:
            if r.voice is Voice.INJECTED:
                brief = _enrichment_brief(r.text)
                if brief and not dispatch_done and b.injected != "verbatim":
                    # Some hooks put an `<enrichment>` block in front of a prompt: the
                    # envelope and the dispatch then share ONE record, voiced INJECTED
                    # because it opens with the tag. Split it — the machinery to
                    # a pointer, the brief to a DISPATCH span — so the brief is
                    # not buried in an 80-char quote. The record is emitted once
                    # (its brief chars) and elided once (its envelope chars), so
                    # the census stays total; the two lines share the one rec id.
                    envelope = r.text[: r.text.rfind(brief)]
                    kind = boundary.injected_kind(r.raw) or "system"
                    block.items.append(_Pointer(
                        base=f"[injected {kind} {_size(len(envelope))} chars elided",
                        quote=_flat(envelope)[:_QUOTE_CHARS], bracket=True))
                    block.items.append(
                        _Span("DISPATCH", "", "human", False, (brief,), (r.index,)))
                    dispatch_done = True
                elif b.injected == "verbatim":
                    kind = boundary.injected_kind(r.raw) or "system"
                    block.items.append(
                        _Span("INJECTED", kind, "nonhuman", True, (r.text,), (r.index,)))
                else:
                    block.items.append(_injected_pointer(r))
            elif r.voice is Voice.SUBAGENT and not dispatch_done:
                dispatch_done = True
                block.items.append(
                    _Span("DISPATCH", "", "human", False, (r.text,), (r.index,)))
        elif r.type == "assistant" and r.text.strip() and r is not report_rec:
            narration.append(r)
    if narration:
        size = sum(len(r.text) for r in narration)
        block.items.append(_Pointer(base=f"narration×{len(narration)} {_size(size)} chars elided"))
    block.items.extend(_note_pointers(recs))
    tl = _tools_line(run.tool_counts, run.tool_errors)
    if tl is not None:
        block.items.append(tl)
    if report_rec is not None:
        span = _Span("REPORT", "closing", "nonhuman", True, (report_rec.text,), (report_rec.index,))
        block.report = span
        block.report_total = len(report_rec.text)
        block.items.append(span)
    return block


# ── run attachment (window) ──────────────────────────────────────────────────


def _attach(runs: list[AgentRun], pauses: list[boundary.Pause]) -> list[int]:
    """Pause index each run attaches to: the pause with the largest
    ``started_at <= run.started_at`` (ISO strings compare as strings); a run
    with no timestamp, or one earlier than pause 1's, attaches to pause 1."""
    out: list[int] = []
    for run in runs:
        best = pauses[0].index if pauses else 1
        if run.started_at is not None:
            best_ts: str | None = None
            for p in pauses:
                if p.started_at is not None and p.started_at <= run.started_at \
                        and (best_ts is None or p.started_at >= best_ts):
                    best, best_ts = p.index, p.started_at
        out.append(best)
    return out


# ── the budget ladder ────────────────────────────────────────────────────────


def _ladder(doc: _Doc, budget: int | None, trunc: int) -> tuple[_Rendered, int, int]:
    """Returns (rendered, natural_chars, drop_stage). Raises BudgetTooSmall."""
    base = _Caps(trunc=trunc, nonhuman=trunc)
    r = _render(doc, base)
    natural = len(r.text)
    if budget is None or natural <= budget:
        return r, natural, 0

    def fits(rr: _Rendered) -> bool:
        return len(rr.text) <= budget

    spans = [it for b in doc.blocks for it in b.items if isinstance(it, _Span)]

    # Stage 1 — PASTED / TEAMMATE per-span cap halves from the longest, floor trunc.
    caps = base
    longest_soft = max((s.total for s in spans if s.cls == "soft"), default=0)
    if longest_soft > trunc:
        cap = longest_soft
        while True:
            cap = max(cap // 2, trunc)
            caps = _Caps(trunc=trunc, soft=cap, nonhuman=trunc)
            r = _render(doc, caps)
            if fits(r):
                return r, natural, 1
            if cap == trunc:
                break

    # Stage 2 — the shared non-human cap halves from trunc to 0.
    cap = trunc
    while cap > 0:
        cap //= 2
        caps = _Caps(trunc=trunc, soft=caps.soft, nonhuman=cap, shared=True)
        r = _render(doc, caps)
        if fits(r):
            return r, natural, 2
    caps = _Caps(trunc=trunc, soft=caps.soft, nonhuman=0, shared=True)

    # Stage 3 — pointer quotes dropped.
    caps = replace(caps, quotes=False)
    r = _render(doc, caps)
    if fits(r):
        return r, natural, 3

    # Stage 4 — SUBAGENTS collapses to a status census.
    caps = replace(caps, headlines=False)
    r = _render(doc, caps)
    if fits(r):
        return r, natural, 4

    # Stage 5 — HUMAN / DISPATCH per-span cap halves from the longest, floor trunc.
    longest_human = max((s.total for s in spans if s.cls == "human"), default=0)
    if longest_human > trunc:
        cap = longest_human
        while True:
            cap = max(cap // 2, trunc)
            caps = replace(caps, human=cap)
            r = _render(doc, caps)
            if fits(r):
                return r, natural, 5
            if cap == trunc:
                break

    # Stage 6 — whole middle pauses / entries dropped, from the second forward.
    for k in range(1, len(doc.droppable) + 1):
        caps = replace(caps, drop=(doc.droppable[0], doc.droppable[k - 1]))
        r = _render(doc, caps)
        if fits(r):
            return r, natural, 6

    # Stage 7 — the HUMAN / DISPATCH cap halves to 0 (the non-human cap is 0 already).
    cap = trunc if caps.human is None else min(caps.human, trunc)
    while cap > 0:
        cap //= 2
        caps = replace(caps, human=cap)
        r = _render(doc, caps)
        if fits(r):
            return r, natural, 7

    raise BudgetTooSmall(
        f"budget_chars={budget} cannot hold the header plus the first and last "
        f"{doc.unit} at zero caps ({len(r.text)} chars)",
        hint="raise budget_chars, or pass a narrower window",
    )


# ── the public call ──────────────────────────────────────────────────────────


def _check_literal(name: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise TallyhouseError(f"{name}={value!r}; expected one of {', '.join(allowed)}")


def _note_sizes(recs: list[Record]) -> dict[int, int]:
    return {r.index: len(note) for r in recs if (note := r.note)}


def _timestamps(recs: list[Record]) -> tuple[str | None, str | None]:
    stamped = [r.timestamp for r in recs if r.timestamp]
    return (stamped[0], stamped[-1]) if stamped else (None, None)


def condense(
    session: SessionRef | Path | str,
    *,
    config: Config | None = None,
    budget_chars: int | None = None,
    window: tuple[int, int] | None = None,
    assistant_trunc: int = 600,
    assistant: AssistantMode = "closing",
    injected: InjectedMode = "pointer",
    subagents: SubagentsMode = "headline",
    ondamage: OnDamage | None = None,
) -> Condensed:
    """Render one session as verbatim spans and structural pointers, under an
    optional hard char budget. See the module docstring.

    ``session`` resolves as for :func:`tallyhouse.records`, and also accepts a
    directory: an archived session's outer ``<uuid>/`` folder, the live ``<sid>/`` dir,
    or an ORPHAN root holding ``subagents/`` (``Condensed.orphan`` is True,
    ``human_chars == 0``, ``pauses == 0``). ``budget_chars`` bounds ``.text``
    only; a wrapper's own chars are the caller's to subtract. ``ondamage`` hears
    of each damaged sidecar, as for :func:`tallyhouse.subagents`; without it an
    unreadable one raises its ``OSError``.
    """
    _check_literal("assistant", assistant, ("closing", "all"))
    _check_literal("injected", injected, ("pointer", "omit", "verbatim"))
    _check_literal("subagents", subagents, ("headline", "omit"))
    if assistant_trunc < 0:
        raise TallyhouseError(f"assistant_trunc={assistant_trunc}; must be >= 0")
    if budget_chars is not None and budget_chars < 0:
        raise TallyhouseError(f"budget_chars={budget_chars}; must be >= 0 or None")

    cfg = resolve(config)
    res = _resolve_session(session, cfg)
    pairs = list(_subagent_pairs(res.path, res.roots, ondamage=ondamage))
    runs = [run for _, run in pairs]

    if res.orphan:
        if window is not None:
            raise TallyhouseError("window is not defined on an orphan: it has no pauses")
        return _condense_orphan(res.root, pairs, assistant_trunc=assistant_trunc,
                                budget_chars=budget_chars, assistant=assistant,
                                injected=injected, subagents=subagents)

    t = _load_transcript(res.path)
    trust = t.boundary_rule == "promptSource"
    recs = _voiced_records(t.records, trust=trust)
    pauses = boundary.segment(t.records, trust_prompt_source=trust)
    n = len(pauses)

    if window is not None:
        a, b_ = window
        if not (1 <= a <= b_ <= n):
            raise TallyhouseError(
                f"window={window!r} out of range: this session has {n} pause(s)")
        selected = [p for p in pauses if a <= p.index <= b_]
        pauses_token = f"{a}..{b_} of {n}"
    else:
        a, b_ = (1, n) if n else (0, 0)
        selected = pauses
        pauses_token = str(n)

    attach = _attach(runs, pauses)
    attached = [run for run, at in zip(runs, attach, strict=True) if a <= at <= b_] \
        if n else runs

    build = _Build(trust=trust, heuristic=not trust, assistant=assistant,
                   injected=injected)
    blocks: list[_Block] = []
    first_si = (pauses[0].first_record_index or 0) if pauses else len(recs)
    if (window is None or a == 1) and first_si:
        pre = _preamble_block(recs[:first_si], build)
        if pre is not None:
            blocks.append(pre)
    blocks.extend(_pause_block(p, recs, build) for p in selected)

    rendered_recs = (recs[:first_si] if (window is None or a == 1) else []) + [
        r for p in selected for r in recs[p.first_record_index or 0:p.end_record_index or len(recs)]
    ]
    tool_errors = sum(boundary.tool_error_count(r.raw) for r in rendered_recs) \
        + sum(run.tool_errors for run in attached)

    header = [
        (f"SESSION {t.session_id} boundary={t.boundary_rule} pauses={pauses_token} "
         f"agents={len(runs)} tool_errors={tool_errors}"),
    ]
    if t.title:
        header.append(f"TITLE: {t.title}")
    started_at, ended_at = _timestamps(recs)
    if started_at is not None:
        header.append(f"SPAN: {started_at}..{ended_at}")

    doc = _Doc(
        header=header, blocks=blocks,
        lane=[_Rec(r.index, r.voice, len(r.text)) for r in recs if r.voice is not None],
        orphan=False, unit="pause",
        runs=[_RunView(
            label=run.agent_type or run.name, status=run.status, incomplete=run.incomplete,
            flat_total=len(_flat(run.report_text)),
            headline=_flat(run.report_text)[:_HEADLINE_CHARS],
        ) for run in attached],
        subagents_mode=subagents,
        droppable=[p.index for p in selected][1:-1],
        notes=_note_sizes(recs),
    )
    r, natural, stage = _ladder(doc, budget_chars, assistant_trunc)
    return Condensed(
        text=r.text, chars=len(r.text), natural_chars=natural, human_chars=r.human_chars,
        pauses=r.pauses, census=r.census, runs=r.runs,
        truncated=stage >= 1, drop_stage=stage, orphan=False,
        session_id=t.session_id, title=t.title, started_at=started_at, ended_at=ended_at,
        agents=len(runs), tool_errors=tool_errors,
        notes=r.notes, notes_without_text=sum(boundary.unstored_notes(x.raw) for x in recs),
    )


def _condense_orphan(
    root: Path, pairs: list[tuple[AgentReport, AgentRun]], *, assistant_trunc: int,
    budget_chars: int | None, assistant: AssistantMode, injected: InjectedMode,
    subagents: SubagentsMode,
) -> Condensed:
    build = _Build(trust=False, heuristic=True, assistant=assistant, injected=injected)
    lane: list[_Rec] = []
    blocks: list[_Block] = []
    all_recs: list[Record] = []
    for ordinal, (report, run) in enumerate(pairs, start=1):
        recs: list[Record] = []
        if report.source is not None:
            # Indices run on across agent files so every lane record has one id.
            for raw in agent_file_records(report.source):
                recs.append(_record_from(
                    len(all_recs) + len(recs) + 1, raw, lane=Lane.SIDECHAIN, trust=False))
        all_recs.extend(recs)
        lane.extend(_Rec(r.index, r.voice, len(r.text)) for r in recs if r.voice is not None)
        blocks.append(_entry_block(ordinal, report, run, recs, build))

    tool_errors = sum(run.tool_errors for _, run in pairs)
    stamps = sorted(r.timestamp for r in all_recs if r.timestamp)
    started_at, ended_at = (stamps[0], stamps[-1]) if stamps else (None, None)
    header = [f"ORPHAN {root.name} agents={len(pairs)} tool_errors={tool_errors}"]
    if started_at is not None:
        header.append(f"SPAN: {started_at}..{ended_at}")

    doc = _Doc(
        header=header, blocks=blocks, lane=lane, orphan=True, unit="entry",
        runs=[], subagents_mode=subagents,
        droppable=list(range(2, len(pairs))),
        notes=_note_sizes(all_recs),
    )
    r, natural, stage = _ladder(doc, budget_chars, assistant_trunc)
    return Condensed(
        text=r.text, chars=len(r.text), natural_chars=natural, human_chars=r.human_chars,
        pauses=0, census=r.census, runs=r.runs,
        truncated=stage >= 1, drop_stage=stage, orphan=True,
        session_id=root.name, title="", started_at=started_at, ended_at=ended_at,
        agents=len(pairs), tool_errors=tool_errors,
        notes=r.notes, notes_without_text=sum(boundary.unstored_notes(x.raw) for x in all_recs),
    )
