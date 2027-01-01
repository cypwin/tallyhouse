"""The record/pause/subagent-run accessors that compose the lower modules.

Kept separate from ``__init__.py`` (which only re-exports the public
surface) so :mod:`tallyhouse.cli` can import this module without going through
package ``__init__`` import ordering.
"""
from __future__ import annotations

import collections
import errno
import os
import re
import stat
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import boundary, extract
from . import fold as _fold
from . import voice as voice_mod
from .config import Config, resolve
from .errors import SlugMiss
from .preserve import recover_parent as _recover_parent
from .records import Transcript
from .records import Unlisted as _Unlisted
from .records import broken_links_hint as _broken_links_hint
from .records import iter_json_lines as _iter_json_lines
from .records import load as _load_transcript
from .records import observed_version as _observed_version
from .records import orphan_roots as _orphan_roots
from .records import record_type as _record_type
from .records import session_files as _session_files
from .records import text_or_none as _text
from .records import unlisted_hint as _unlisted_hint
from .sessions import SessionRef
from .sessions import count_header_failures as _count_header_failures
from .sessions import pick_survivor as _pick_survivor
from .sessions import record_unlisted as _record_unlisted
from .subagents import AgentReport, OnDamage, WorkflowRun
from .subagents import collect as _collect_agents
from .subagents import merged_files as _merged_files
from .subagents import read_runs as _read_runs
from .subagents import session_root as _session_root
from .voice import Lane, Voice

# ── AskUserQuestion and subagent prompts ──────────────────────────────────────
#
# Three facts live in a record's raw content blocks, never in its ``text``: the
# QUESTIONS an ``AskUserQuestion`` call posed, the user's verbatim ANSWER to
# each, and the PROMPT handed to an ``Agent`` / ``Task`` subagent dispatch.
# These accessors return them, so no caller has to parse ``Record.raw``.

# The CLI stores what the user answered in the result record's own
# ``toolUseResult``: ``answers`` maps each question to the answer, ``annotations``
# holds a note typed beside it. That is the source. The result's display text
# renders the same as ``"question"="answer"`` pairs with no escaping, so a double
# quote in either makes it ambiguous; it is the fallback, for a record without
# the field (a copy in an ``api-request-blob`` record).
#
# Only a QUOTED right-hand side is a selection. ``"question"=(no option
# selected) notes: …`` is a page answered with a note alone, stored as this
# placeholder, which is the CLI's wording and never the user's.
_NOTES_ONLY = "(notes only)"
_ANSWERED_PAIR = re.compile(r'"(?P<q>[^"]+)"\s*=\s*"(?P<a>[^"]+)"')
_AFTER_ANSWER = re.compile(r'" (?:selected preview:|(?:user )?notes: )')


def _blocks(rec: dict) -> list[dict]:
    """A record's message content blocks, or ``[]`` when it carries none."""
    content = boundary.content_of(rec)
    return content if isinstance(content, list) else []


def _object(value: object) -> dict:
    """``value`` if it is a JSON object, else ``{}`` — a tool call's ``input``
    of the wrong type carries no fields rather than raising at ``.get``."""
    return value if isinstance(value, dict) else {}


def _list(value: object) -> list:
    """``value`` if it is a JSON array, else ``[]``."""
    return value if isinstance(value, list) else []


def _tool_use_blocks(rec: dict, names: tuple[str, ...]) -> list[dict]:
    """The calls to ``names`` an assistant record makes. An ``api-request-blob``
    record can hold a copy of the same message; it is not a second call."""
    if rec.get("type") != "assistant":
        return []
    return [
        b for b in _blocks(rec)
        if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") in names
    ]


def _tool_result_text(block: dict) -> str:
    content = block.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(        # a null or non-string text block carries no text
            c["text"]
            for c in content
            if isinstance(c, dict) and c.get("type") == "text" and isinstance(c.get("text"), str)
        )
    return ""


def _tool_results(rec: dict) -> tuple[ToolResult, ...]:
    return tuple(
        ToolResult(
            tool_use_id=_text(b.get("tool_use_id")),
            is_error=bool(b.get("is_error")),
            text=_tool_result_text(b),
        )
        for b in _blocks(rec)
        if isinstance(b, dict) and b.get("type") == "tool_result"
    )


def _page_result(
    records: Sequence[dict], tool_use_id: str, from_index: int,
) -> tuple[dict, dict] | None:
    """The record and block holding a question page's result, searched forward
    from ``from_index``. A copy in an ``api-request-blob`` record lacks the
    stored answers, so it is taken only when the file holds no other result."""
    copy = None
    for rec in records[from_index:]:
        for b in _blocks(rec):
            if (
                isinstance(b, dict)
                and b.get("type") == "tool_result"
                and b.get("tool_use_id") == tool_use_id
            ):
                if not boundary.is_copy(rec):
                    return rec, b
                copy = copy or (rec, b)
    return copy


def _page_answers(rec: dict, block: dict, asked: Sequence[str]) -> list[tuple[str, str, str]]:
    """``(question, answer, note)`` for each question of one page the user
    answered. ``answer`` is empty where the user typed a note and chose nothing."""
    text = _tool_result_text(block)
    field = _object(rec.get("toolUseResult"))
    stored = _object(field.get("answers"))
    results = sum(isinstance(b, dict) and b.get("type") == "tool_result" for b in _blocks(rec))
    annotations = _object(field.get("annotations"))

    def note(question: str) -> str:
        return _text(_object(annotations.get(question)).get("notes")) or ""

    if (
        not stored
        or not all(isinstance(a, str) for a in stored.values())
        or (results > 1 and not set(stored) <= set(asked))      # another result's field
    ):
        return [(q, a, note(q)) for q, a in _rendered_answers(text, asked)]
    order = {q: n for n, q in enumerate(asked)}      # as the page showed them
    out = []
    for q, a in sorted(stored.items(), key=lambda pair: order.get(pair[0], len(order))):
        if not a.strip() or (a == _NOTES_ONLY and f'"{q}"="{a}"' not in text):
            a = ""
        out.append((q, a, note(q)))
    return out


def _rendered_answers(text: str, asked: Sequence[str]) -> list[tuple[str, str]]:
    """The answers read back from the display text. Each runs from its question,
    known from the call, to the last quote before the next one, so quotes inside
    either survive; one with no option selected is empty. Text that names no
    asked question is matched pair by pair."""
    names = "|".join(re.escape(q) for q in sorted(asked, key=len, reverse=True))
    found = list(re.finditer(rf'"({names})"\s*=\s*', text)) if names else []
    if not found:
        return [(m["q"], m["a"]) for m in _ANSWERED_PAIR.finditer(text)]
    out = []
    for m, following in zip(found, [*found[1:], None]):
        part = text[m.end():following.start() if following else len(text)]
        if not part.startswith('"'):
            out.append((m[1], ""))                              # (no option selected)
            continue
        cut = _AFTER_ANSWER.search(part, 1)
        end = cut.start() if cut else part.rfind('"')
        out.append((m[1], part[1:end]))
    return out


@dataclass(frozen=True)
class Question:
    """One question an ``AskUserQuestion`` call posed to the user.

    ``options`` are the option LABELS, in order. ``text`` is the question
    verbatim; it is never empty (empty entries are dropped at the accessor).
    """

    text: str
    header: str
    options: tuple[str, ...]
    multi_select: bool
    tool_use_id: str | None


@dataclass(frozen=True)
class SpawnPrompt:
    """The brief given to a subagent by an ``Agent`` / ``Task`` call.

    It lives in the call's ``input``, not in any ``text`` block. ``prompt`` is
    never empty.
    """

    prompt: str
    tool_name: str
    subagent_type: str
    description: str
    tool_use_id: str | None


@dataclass(frozen=True)
class ToolResult:
    """One ``tool_result`` block of a user record — what the CLI handed back to
    the model as a tool's output.

    ``text`` is the joined text of the block (a string ``content`` as-is, a
    list's ``text`` blocks concatenated). ``is_error`` is the field read
    ``condense()`` counts as ``tool_errors``. A call that a hook denied is an
    error result too; to tell the two apart, match your own pattern on ``text``.
    """

    tool_use_id: str | None
    is_error: bool
    text: str


@dataclass(frozen=True)
class ToolCall:
    """One ``tool_use`` block an assistant record issued: the tool, its input,
    and the id that joins it to its result.

    ``input`` is the call's ``input`` object VERBATIM, never shortened.
    ``tool_use_id`` matches the :attr:`ToolResult.tool_use_id` of the record
    carrying the result — the join :func:`tool_trace` performs. Whether an error
    was a denial or a fault is a judgement, left to the caller.
    """

    name: str
    input: dict
    tool_use_id: str | None


@dataclass(frozen=True)
class ToolEvent:
    """One tool call joined to its result, in file order: what
    :func:`tool_trace` yields across a session's lanes.

    ``result`` is the ``tool_result`` matched by ``tool_use_id`` (searched in
    the SAME file), or ``None`` when the call has no result on disk (an agent
    still running, or a torn tail). ``agent_id`` is the ``agent-<id>`` file's id
    on a SIDECHAIN event, ``None`` on the main lane. ``record_index`` is the
    1-based index of the assistant record within its own lane/file.
    """

    call: ToolCall
    result: ToolResult | None
    record_index: int
    timestamp: str | None
    lane: Lane
    agent_id: str | None


@dataclass(frozen=True)
class AnsweredQuestion:
    """A question paired with the user's VERBATIM selected answer.

    ``record_index`` is the 1-based index of the ASKING record — the assistant
    record carrying the ``AskUserQuestion`` call — not the ``tool_result``
    record that physically holds the answer text. Pairing them onto the asking
    record keeps a decision attributed to where it was asked, and lets a
    caller put the question beside its answer in one turn.

    ``prefilled`` is true when the call's own ``input`` already carried
    ``answers``: the model filled them in before the page was shown, so the
    answer may not be the user's choice. It is read per call, not per question.

    ``notes`` is what the user typed beside the options, verbatim, or ``""``. A
    record without ``toolUseResult`` gives none, though its text may hold one.
    """

    question: str
    answer: str
    record_index: int
    tool_use_id: str | None
    prefilled: bool = False
    notes: str = ""


@dataclass
class Record:
    """One line of a transcript, tagged with who wrote it: ``voice`` is ``None``
    for the CLI's own bookkeeping, ``text`` the exact words, ``raw`` the JSON object
    as stored. ``index`` is 1-based, in file order."""

    index: int
    type: str
    voice: Voice | None
    lane: Lane
    text: str
    timestamp: str | None
    is_meta: bool
    is_sidechain: bool
    prompt_source: str | None
    tool_names: tuple[str, ...]
    raw: dict

    @property
    def is_mid_turn(self) -> bool:
        """True for a message the user typed while Claude was working: a
        ``Voice.HUMAN`` record read from a ``queued_command`` attachment, not a
        ``user`` record. It sits inside the running pause and never starts one;
        ``text`` is the user's raw words, not the wrapper the CLI adds."""
        return self.voice is Voice.HUMAN and self.type == "attachment"

    @property
    def ask_user_questions(self) -> list[Question]:
        """The questions this record's ``AskUserQuestion`` call(s) posed.

        Empty for any record that is not an assistant record carrying such a
        call. An entry with no question text is dropped — a malformed block is
        not a question that was asked. The paired verbatim answers are a
        whole-transcript resolution, so they are :func:`answered_questions`, not
        a field here.
        """
        out: list[Question] = []
        for blk in _tool_use_blocks(self.raw, ("AskUserQuestion",)):
            data = _object(blk.get("input"))
            for q in _list(data.get("questions")):
                if not isinstance(q, dict):
                    continue
                text = _text(q.get("question")) or ""
                if not text.strip():
                    continue
                options = tuple(
                    _text(o.get("label")) or ""
                    for o in _list(q.get("options"))
                    if isinstance(o, dict)
                )
                out.append(
                    Question(
                        text=text,
                        header=_text(q.get("header")) or "",
                        options=options,
                        multi_select=q.get("multiSelect") is True,
                        tool_use_id=_text(blk.get("id")),
                    )
                )
        return out

    @property
    def spawn_prompts(self) -> list[SpawnPrompt]:
        """The prompts handed to ``Agent`` / ``Task`` dispatches in this record.

        Empty for records with none, and for any that is not an assistant record.
        A dispatch with an empty prompt is dropped.
        """
        out: list[SpawnPrompt] = []
        for blk in _tool_use_blocks(self.raw, ("Agent", "Task")):
            data = _object(blk.get("input"))
            prompt = _text(data.get("prompt")) or ""
            if not prompt.strip():
                continue
            out.append(
                SpawnPrompt(
                    prompt=prompt,
                    tool_name=blk["name"],
                    subagent_type=_text(data.get("subagent_type")) or "",
                    description=_text(data.get("description")) or "",
                    tool_use_id=_text(blk.get("id")),
                )
            )
        return out

    @property
    def tool_results(self) -> tuple[ToolResult, ...]:
        """The ``tool_result`` blocks this record carries, in block order.

        Empty for records with none (an assistant record, a typed prompt).
        Match your own patterns on ``.text``; there is no need to read
        ``Record.raw``.
        Empty for a copy (:func:`tallyhouse.boundary.is_copy`).
        """
        return () if boundary.is_copy(self.raw) else _tool_results(self.raw)

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        """The ``tool_use`` blocks this record issued, in block order.

        Empty for records with none. Join each to its result by ``tool_use_id``
        against a later record's :attr:`tool_results`, or let :func:`tool_trace`
        do it across a whole session. ``input`` is verbatim.
        Empty for a copy (:func:`tallyhouse.boundary.is_copy`).
        """
        return () if boundary.is_copy(self.raw) else tuple(
            ToolCall(
                name=_text(b.get("name")) or "?",
                input=_object(b.get("input")),
                tool_use_id=_text(b.get("id")),
            )
            for b in _blocks(self.raw)
            if isinstance(b, dict) and b.get("type") == "tool_use"
        )

    @property
    def thinking(self) -> str:
        """The reasoning in this record's ``thinking`` blocks, concatenated
        verbatim — the "why" before a step.

        Kept apart: never rendered in ``condense()`` spans, never
        searched by ``grep()``. It has no :class:`~tallyhouse.Voice` of its own:
        the record that holds it keeps Claude's or the subagent's, and
        ``voice_census`` counts that record. ``""`` for every record that holds
        none, which is nearly all since mid-2026: recent models store it empty.
        A progress note sits in a ``thinking`` block too but is not reasoning;
        it is :attr:`note`.
        """
        return boundary.thinking_of(self.raw)

    @property
    def note(self) -> str:
        """What Claude told the user before a tool call, when it ran past a
        sentence or two: a progress note.

        REWORDED. The API returns a shorter rewrite and never the original, so
        this may be shown as what Claude said, never quoted as its exact words.
        ``text`` stays the exact words and never holds a note. ``""`` for a
        record without one, for a copy in an ``api-request-blob`` record, and
        for a note stored without its text, as some older transcripts have it,
        which ``coverage()`` counts.
        """
        return boundary.note_of(self.raw)


@dataclass
class AgentRun:
    """One subagent's run: what it was asked, what it reported, and the tools it
    used. ``commands``, ``paths``, ``refs``, ``next_steps`` and ``headline`` read only
    ``final_text``, its last text. ``status`` is a guess from the letters in its first 400
    characters ("abandoned" reads as ``DONE``): :func:`tallyhouse.extract.status_token`."""

    agent_id: str
    name: str = ""
    description: str = ""
    agent_type: str = ""
    model: str = ""
    branch: str = ""
    workflow: str = ""
    final_text: str = ""
    records: int = 0
    lane: str = "agent_file"
    incomplete: bool = False
    run: WorkflowRun | None = None

    # Read from the agent file. A run known only from a workflow journal has
    # the defaults, except ``report_text``, which is the journal's result.
    dispatch_prompt: str = ""              # SUBAGENT record, or a leading <enrichment> brief
    report_text: str = ""                  # the verbatim report, unstripped
    tool_counts: dict[str, int] = field(default_factory=dict)   # first-use order
    tool_errors: int = 0
    started_at: str | None = None

    #: Rows of the agent file that did not parse, so are in no field here; a
    #: torn last row is normal while the agent is writing, and counted.
    unparsable_lines: int = 0
    #: A ``.meta.json`` is there but is not a JSON object, so ``name``,
    #: ``agent_type`` and ``model`` are unknown, not blank. False when it is
    #: absent, which is normal in old sessions.
    meta_corrupt: bool = False

    @property
    def status(self) -> str:
        if self.incomplete:
            return "INCOMPLETE"
        return extract.status_token(self.final_text)

    # The same five derived fields as :class:`~tallyhouse.boundary.Pause`, so a
    # caller can walk pauses and subagents with one code path. A subagent
    # report has only its ``final_text`` — there is no body/final split.

    @property
    def commands(self) -> list[str]:
        return extract.commands(self.final_text)

    @property
    def paths(self) -> list[str]:
        return extract.paths(self.final_text)

    @property
    def refs(self) -> list[str]:
        return extract.refs(self.final_text)

    @property
    def next_steps(self) -> list[str]:
        return extract.next_steps(self.final_text)

    @property
    def headline(self) -> str:
        flat = " ".join(self.final_text.split())
        return flat[:200]


# ── session resolution ───────────────────────────────────────────────────────
#
# A session is a FILE, unless the parent ``.jsonl`` is gone and ``subagents/``
# survived (an ORPHAN). This is common: Claude Code deletes old transcripts, by
# default after 30 days, and leaves ``subagents/``. Every session-taking call
# therefore resolves through one ladder that yields either a transcript file or
# an orphan ROOT holding ``subagents/``, and raises ``SlugMiss`` for anything
# else. A wrong path must raise, never look like an empty session.
#
# An orphan is carried as the PHANTOM transcript path ``<root>.parent /
# <root>.name + ".jsonl"`` — the file that would have existed — because
# :func:`tallyhouse.subagents.session_root` maps it back to ``<root>`` and
# every sidecar reader keeps working unchanged. Callers that load the main
# file check ``orphan`` first.


@dataclass(frozen=True)
class _Resolved:
    path: Path
    orphan: bool
    #: A session recovered from a preserve root also keeps sidecars beside its
    #: live orphan root under ``projects_dir``; ``None`` otherwise.
    live_root: Path | None = None
    #: Other folders under ``projects_dir`` holding this session's agent
    #: output (:attr:`SessionRef.sidecar_roots`); read after ``root``.
    other_roots: tuple[Path, ...] = ()

    @property
    def root(self) -> Path:
        return _session_root(self.path)

    @property
    def roots(self) -> tuple[Path, ...]:
        """Every folder holding this session's agent output, in read order: a
        recovered session's backup folder first, then every live folder
        under ``projects_dir`` sorted by path. A path held by more than one
        folder is read from the last (:func:`tallyhouse.subagents.merged_files`),
        so any live copy beats the backup, and the order does not depend on
        which copy of the main file the caller named."""
        if self.live_root is not None and self.live_root != self.root:     # recovered
            return (self.root, *sorted({self.live_root, *self.other_roots} - {self.root}))
        return tuple(sorted({self.root, *self.other_roots}))


def _orphan(root: Path) -> _Resolved:
    return _Resolved(path=root.parent / f"{root.name}.jsonl", orphan=True)


def _orphan_or_recover(root: Path, cfg: Config) -> _Resolved:
    """A root whose main-lane file is gone from ``projects_dir``. Look in the
    preserve roots for the transcript before calling the session an ORPHAN. A
    hit resolves to that real, non-orphan transcript: because
    :func:`tallyhouse.subagents.session_root` maps a transcript to its sibling
    ``<uuid>/`` dir, the recovered parent's OWN ``subagents/`` come along, so
    the session renders complete. The live ``root`` stays attached as
    ``live_root``: agent output that is only in the live folder is read beside
    the backup's. With no preserve roots (the default) this is exactly
    ``_orphan``.
    """
    recovered = _recover_parent(root.name, cfg.preserve_roots)
    if recovered is not None:
        return _Resolved(path=recovered, orphan=False, live_root=root)
    return _orphan(root)


def _resolve_dir(d: Path, cfg: Config) -> _Resolved:
    """Which file a folder means; the first hit wins."""
    inner = d / f"{d.name}.jsonl"
    if inner.is_file():                       # an archived session's outer <uuid>/ folder
        return _Resolved(path=inner, orphan=False)
    sibling = d.parent / f"{d.name}.jsonl"
    if sibling.is_file():                     # the live <sid>/ dir, or the inner one
        return _Resolved(path=sibling, orphan=False)
    nested = d / d.name
    root = nested if (nested / "subagents").is_dir() else d
    if (root / "subagents").is_dir():
        return _orphan_or_recover(root, cfg)
    found = sorted(p.name + ("/" if p.is_dir() else "") for p in root.iterdir()) \
        if root.is_dir() else []
    raise SlugMiss(
        f"{d} is neither a session file's directory nor an orphan root holding subagents/",
        hint=(
            "found: " + (", ".join(found[:12]) if found else "nothing")
            + "\n  an orphan needs subagents/ (agent output); workflows/ alone holds run "
            "records and no reports, so it would render as an empty session"
        ),
    )


def _may_exist(path: Path) -> bool:
    """False only when ``path`` is known to be absent. ``os.path.lexists``
    answers False for a refused ``lstat()`` too, which hides a copy."""
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True
    return True


def _main_copy(first: Path, dirs: Sequence[Path], cfg: Config, unlisted: _Unlisted) -> Path:
    """The copy of ``first``'s session to read, by the rule ``sessions()``
    uses (:func:`tallyhouse.sessions.pick_survivor`). Only a folder that holds
    the id, at either depth, is listed:
    two path checks per project folder, and no header read for a session
    with one copy. A folder that cannot be listed is already in the sidecar
    index's report; one that lists but cannot be entered goes to ``unlisted``.
    A copy that does not open is passed over for the next one, and named by
    :func:`tallyhouse.sessions.unreadable_headers`.
    No copy can be reached: ``first``, whose load then says so.
    """
    sid = first.stem
    copies = [
        f for d in dirs
        if _may_exist(d / f"{sid}.jsonl") or _may_exist(d / sid / f"{sid}.jsonl")
        for f in _session_files(d, onerror=unlisted) if f.stem == sid
    ]
    pick = _pick_survivor(copies, onerror=unlisted)
    if pick is None:
        return first
    if pick.failed:
        _count_header_failures(cfg, len(pick.failed))
    return pick.path


def _resolve_session(session: SessionRef | Path | str, cfg: Config) -> _Resolved:
    if isinstance(session, SessionRef):
        # ``sessions(include_orphans=True)`` carries an orphan's ROOT dir as
        # ``path``; everything else is the transcript file. An orphan ref may
        # still be recoverable from a preserve root.
        if session.orphan:
            return replace(_orphan_or_recover(session.path, cfg),
                           other_roots=session.sidecar_roots)
        return _Resolved(path=session.path, orphan=False, live_root=session.live_root,
                         other_roots=session.sidecar_roots)
    if isinstance(session, Path):
        return _resolve_dir(session, cfg) if session.is_dir() else _Resolved(session, False)
    s = str(session)
    p = Path(s)
    if p.is_absolute() or os.sep in s:
        if p.is_dir():
            return _resolve_dir(p, cfg)
        if p.is_file():
            return _Resolved(path=p, orphan=False)
        raise SlugMiss(f"no session file or directory at {p}",
                       hint="it is a link that leads to no readable file" if p.is_symlink() else "")
    # A session-id prefix: every project's transcripts first (both layouts),
    # then orphan roots (both layouts) — the same two enumerators
    # ``sessions()`` uses, so "what resolves by id" and "what is listed"
    # cannot disagree. The first match, in folder order, says which SESSION a
    # prefix means; :func:`_main_copy` says which of its files is read. An
    # orphan root is looked for in the preserve roots before it is reported as
    # an orphan. Either way the session also reads its other folders, from one
    # index of the same lists.
    unlisted = _Unlisted()
    if cfg.projects_dir.is_dir():
        dirs = [d for d in sorted(cfg.projects_dir.iterdir()) if d.is_dir()]
        index, index_unlisted = _fold.sidecar_index(cfg)
        found: _Resolved | None = None
        for d in dirs:
            for f in _session_files(d, onerror=unlisted):
                if f.stem.startswith(s):
                    found = _Resolved(path=_main_copy(f, dirs, cfg, unlisted), orphan=False,
                                      other_roots=tuple(index.get(f.stem, ())))
                    break
            if found is not None:
                break
        if found is None:
            for d in dirs:
                for root in _orphan_roots(d, onerror=unlisted):
                    if root.name.startswith(s):
                        found = replace(_orphan_or_recover(root, cfg),
                                        other_roots=tuple(index.get(root.name, ())))
                        break
                if found is not None:
                    break
        # A folder nobody could list may hold this session's agent output:
        # recorded where ``sessions.unlisted_folders`` reads it.
        # Of the dead links met, only a copy of THIS session is its business.
        _record_unlisted(cfg, (*unlisted.paths, *index_unlisted), (
            p for p in unlisted.broken_links
            if found is not None and p.stem == found.path.stem))
        if found is not None:
            return found
    # Not present in ``projects_dir`` at all — but a preserve root may hold a
    # copy whose live tree is gone entirely (no surviving ``subagents/`` here).
    recovered = _recover_parent(s, cfg.preserve_roots)
    if recovered is not None:
        return _Resolved(path=recovered, orphan=False)
    # A folder that could not be listed may hold it: say so.
    links = tuple(p for p in unlisted.broken_links if p.stem.startswith(s))
    raise SlugMiss(f"no session matching {s!r} under {cfg.projects_dir}",
                   hint=(_unlisted_hint(unlisted.paths)
                         + _broken_links_hint(links)).removeprefix("; "))


def _agent_files(roots: Sequence[Path]) -> list[Path]:
    """The agent files of one session, sorted — the lane ``records()``,
    ``voice_census()`` and ``tool_errors()`` all read, so they cannot disagree
    about which files exist. ``roots`` is :attr:`_Resolved.roots`: a
    recovered session's backup root and its live orphan root, merged by
    :func:`tallyhouse.subagents.merged_files`. A folder that cannot be listed
    raises (:func:`tallyhouse.subagents.list_files`), never a shorter list."""
    return [f for _rel, f in _merged_files([r / "subagents" for r in roots], "agent-*.jsonl")]


def _agent_file_rows(jl: Path) -> list[dict]:
    return [raw for raw, ok in _iter_json_lines(jl) if ok and raw is not None]


def _trusts(t: Transcript) -> bool:
    """Whether THIS file's ``promptSource`` is trusted — decided per file by
    :func:`tallyhouse.records.load`, never globally."""
    return t.boundary_rule == "promptSource"


_UNSET: object = object()


def _record_from(idx: int, rec: dict, *, lane: Lane, trust: bool,
                 voice: Voice | None | object = _UNSET) -> Record:
    """One :class:`Record`. ``voice`` is the file-level verdict from
    :func:`tallyhouse.voice.voices` when the caller has one (every whole-file
    reader should: it carries the interrupt re-delivery rule); a lone record
    falls back to the per-record ladder."""
    v = voice_mod.classify(rec, lane=lane, trust_prompt_source=trust) \
        if not isinstance(voice, (Voice, type(None))) else voice
    rtype = _record_type(rec)
    if rtype == "user":
        text = boundary.user_text(rec)
    elif rtype == "attachment":
        text = voice_mod.mid_turn_text(rec)    # the user's words, never the wrapper
    else:
        text = boundary.text_of(rec)
    # Every typed field reads a wrong-typed value as absent; ``raw`` keeps the
    # record verbatim for a caller who wants to see what was there.
    return Record(
        index=idx, type=rtype, voice=v, lane=lane,
        text=text or "", timestamp=_text(rec.get("timestamp")),
        is_meta=bool(rec.get("isMeta")), is_sidechain=bool(rec.get("isSidechain")),
        prompt_source=_text(rec.get("promptSource")),
        tool_names=tuple(boundary.tool_names(rec)), raw=rec,
    )


def _voiced_records(raws: Sequence[dict], *, trust: bool, sidefile: bool = False,
                    start: int = 0) -> list[Record]:
    """Every record of one file, voiced as a FILE (:func:`voice.voices`), with
    1-based indexes continuing from ``start``."""
    vs = voice_mod.voices(raws, trust_prompt_source=trust, from_sidefile=sidefile)
    return [
        _record_from(start + i + 1, raw,
                     lane=Lane.SIDECHAIN if sidefile else voice_mod.lane_of(raw),
                     trust=trust, voice=v)
        for i, (raw, v) in enumerate(zip(raws, vs))
    ]


def is_orphan(session: SessionRef | Path | str, *, config: Config | None = None) -> bool:
    """Whether this session's main transcript is gone and only its agent
    output is left, after looking in ``config.preserve_roots``.

    ``pauses()``, ``answered_questions()`` and ``records()`` answer empty for
    an orphan, as they do for a session with nothing to return; this tells the
    two apart. An unknown session raises ``SlugMiss``.

    A path to a transcript that is not there (deleted, or a dead link) is
    answered from the session folder beside it; a ``SessionRef`` whose
    transcript has vanished since it was listed, by its id. No agent output
    either: ``SlugMiss``. A transcript nobody may look at raises the
    ``OSError``, because it may still be there.

    A ``SessionRef`` listed as an orphan keeps that answer, as it does for
    ``pauses()``; pass the id to look at the disk again. Pass the id, too, for
    a session only a preserve root holds: a path with no session folder beside
    it raises ``SlugMiss``.
    """
    cfg = resolve(config)
    if isinstance(session, str) and os.sep in session:
        session = Path(session)          # one answer for both spellings of a path
    res = _resolve_session(session, cfg)
    if res.orphan or _is_there(res.path):
        return res.orphan
    if isinstance(session, SessionRef):
        res = _resolve_session(session.session_id, cfg)
        if res.path.stem != session.session_id:      # a prefix of another session's id
            raise SlugMiss(f"no session {session.session_id!r} under {cfg.projects_dir}")
        return res.orphan
    path = res.path
    # ``<sid>/<sid>.jsonl`` is the nested layout: its session folder is the outer one.
    folder = path.parent if path.parent.name == path.stem else path.parent / path.stem
    try:
        return _resolve_dir(folder, cfg).orphan
    except SlugMiss as exc:
        raise SlugMiss(
            f"no session file at {path}, and no agent output beside it",
            hint="it is a link that leads to no readable file" if path.is_symlink() else "",
        ) from exc


def _is_there(path: Path) -> bool:
    """Whether ``path`` leads to a file. ``Path.is_file()`` answers False for
    a refused ``stat()`` on some Python versions; this raises on all of them."""
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return False
        raise


def records(
    session: SessionRef | Path | str,
    *,
    config: Config | None = None,
    subagent_lanes: bool = False,
) -> Iterator[Record]:
    """Voice-tagged records of one session, in FILE ORDER.

    On an orphan directory the main lane is empty (the parent file is gone,
    not unreadable) and ``subagent_lanes=True`` yields the agent-file lane.
    """
    cfg = resolve(config)
    yield from _records_of(_resolve_session(session, cfg), subagent_lanes=subagent_lanes)


def _records_of(res: _Resolved, *, subagent_lanes: bool) -> Iterator[Record]:
    """:func:`records` for a session already resolved, so a caller that also
    needs the resolution (``grep``) pays for it once."""
    idx = 0
    if not res.orphan:
        t = _load_transcript(res.path)
        main = _voiced_records(t.records, trust=_trusts(t))
        idx = len(main)
        yield from main

    if subagent_lanes:
        for jl in _agent_files(res.roots):
            side = _voiced_records(_agent_file_rows(jl), trust=False, sidefile=True, start=idx)
            idx += len(side)
            yield from side


def pauses(
    session: SessionRef | Path | str, *, config: Config | None = None,
) -> Iterator[boundary.Pause]:
    """Every pause: one prompt, everything Claude did, the prose it left.

    An orphan directory has no main lane, so it has no pauses: ``[]``, not
    an error (the agent reports are :func:`subagents`' to return);
    :func:`is_orphan` tells that apart from a session with no pauses. Work
    before the first prompt is in none of them: :func:`preamble` returns it.
    """
    cfg = resolve(config)
    res = _resolve_session(session, cfg)
    if res.orphan:
        return iter(())
    t = _load_transcript(res.path)
    return iter(boundary.segment(t.records, trust_prompt_source=_trusts(t)))


def preamble(
    session: SessionRef | Path | str, *, config: Config | None = None,
) -> boundary.Pause | None:
    """What Claude did before the first pause, or ``None`` when it did nothing.

    A session opened with a slash command starts with such a stretch. The user
    may have typed in it too: arguments of that command, messages while Claude
    worked, answers. It has the fields of a pause and ``index`` 0, and
    :func:`pauses` does not hold it. An orphan has none.
    """
    cfg = resolve(config)
    res = _resolve_session(session, cfg)
    if res.orphan:
        return None
    t = _load_transcript(res.path)
    return boundary.preamble(t.records, trust_prompt_source=_trusts(t))


def _stretches(session: str, cfg: Config) -> tuple[boundary.Pause | None, list[boundary.Pause]]:
    """:func:`preamble` and :func:`pauses` from one read of the transcript."""
    res = _resolve_session(session, cfg)
    if res.orphan:
        return None, []
    t = _load_transcript(res.path)
    trust = _trusts(t)
    return (boundary.preamble(t.records, trust_prompt_source=trust),
            boundary.segment(t.records, trust_prompt_source=trust))


def answered_questions(
    session: SessionRef | Path | str, *, config: Config | None = None,
    notes_only: bool = False,
) -> Iterator[AnsweredQuestion]:
    """Every AskUserQuestion decision in one session: each question paired with
    the user's own VERBATIM answer, in FILE ORDER.

    Resolving the answer is a whole-transcript operation — the answer lives in a
    later record, matched to the call by ``tool_use_id`` — which is why this is a
    session-level accessor and not a ``Record`` property like
    :attr:`Record.ask_user_questions`. It is read from the field the CLI stores
    it in, and from the result's display text only where that field is missing.

    A call whose result is an error contributes nothing. Nor does a question the
    user answered with a note alone, choosing no option: pass
    ``notes_only=True`` to get it too, with ``answer`` empty and the words in
    ``notes``.

    An answer the model wrote into the call itself is still yielded, with
    ``prefilled`` true, never dropped and never passed off as a choice.
    """
    cfg = resolve(config)
    res = _resolve_session(session, cfg)
    if res.orphan:
        return
    recs = _load_transcript(res.path).records
    for i, rec in enumerate(recs):
        for blk in _tool_use_blocks(rec, ("AskUserQuestion",)):
            tool_use_id = _text(blk.get("id"))
            if tool_use_id is None:
                continue
            result = _page_result(recs, tool_use_id, i + 1)
            if result is None or result[1].get("is_error"):
                continue
            data = _object(blk.get("input"))
            asked = [
                q["question"] for q in _list(data.get("questions"))
                if isinstance(q, dict) and _text(q.get("question"))
            ]
            for question, answer, notes in _page_answers(*result, asked):
                if answer.strip() or (notes_only and notes.strip()):
                    yield AnsweredQuestion(
                        question=question,
                        answer=answer,
                        record_index=i + 1,
                        tool_use_id=tool_use_id,
                        prefilled=bool(data.get("answers")),
                        notes=notes,
                    )


def subagents(
    session: SessionRef | Path | str, *, config: Config | None = None,
    ondamage: OnDamage | None = None,
) -> Iterator[AgentRun]:
    """Both subagent lanes, agent files and workflow journals (``AgentRun.lane`` is
    ``agent_file`` or ``journal``), deduped, joined to their workflow run records.

    An agent recorded inside the main transcript is not listed. Nor is a workflow agent
    without a file of its own whose result is empty, or starts like the report of an agent
    that has one.

    ``ondamage`` is called with a :class:`tallyhouse.SidecarDamage` for each
    sidecar file that did not parse whole. A torn journal row or a corrupt run
    record is heard only there: what it held is in no row of the answer.
    """
    cfg = resolve(config)
    res = _resolve_session(session, cfg)
    for _, run in _subagent_pairs(res.path, res.roots, ondamage=ondamage):
        yield run


def session_version(
    session: SessionRef | Path | str, *, config: Config | None = None,
) -> str | None:
    """The newest CLI version this session's records claim (max-over-records,
    :func:`tallyhouse.records.observed_version`), or ``None`` for an orphan
    (no main lane) or a pre-versioning file.

    The CLI reads this to decide whether to print the WARN about a newer version
    above a single-session view (``records`` / ``pauses`` / ``condense``),
    comparing it against :func:`tallyhouse.records.blessed_ceiling`. It is the
    per-session analogue of :attr:`tallyhouse.Coverage.observed_version`.
    """
    cfg = resolve(config)
    res = _resolve_session(session, cfg)
    if res.orphan:
        return None
    return _observed_version(_load_transcript(res.path).records)


# ── counts per session ───────────────────────────────────────────────────────
#
# Three counts of fields: ``tool_errors`` counts an ``is_error`` flag; the two
# census calls count what ``voice.classify`` and
# ``boundary.classify_user_record`` already decided. None reads text for
# meaning: that is left to the caller.


def tool_errors(
    session: SessionRef | Path | str,
    *,
    config: Config | None = None,
    subagent_lanes: bool = True,
) -> int:
    """``tool_result`` blocks carrying ``is_error: true`` in one session.

    The main lane plus — with ``subagent_lanes=True``, the default, because an
    error inside a fan-out is still an error of the session — every agent file
    under ``subagents/``. A call that a hook denied is counted too;
    :attr:`Record.tool_results` has the text that tells them apart. On an orphan
    the main lane is empty, so the count is the agent files' alone. Equals
    ``condense(session).tool_errors`` when no ``window`` is given.
    """
    return sum(
        boundary.tool_error_count(r.raw)
        for r in records(session, config=config, subagent_lanes=subagent_lanes)
    )


def trigger_census(
    session: SessionRef | Path | str, *, config: Config | None = None,
) -> dict[str, int]:
    """How many main-lane user records of each ``trigger_kind`` this session
    holds — ``human_prompt``, ``sdk_prompt`` (a headless run's brief, which
    nobody typed), ``skill_preamble``, ``task_notification``,
    ``interrupted``, … (``boundary.TRIGGER_KINDS``); kinds with a zero count
    are absent, keys sorted.

    ``interrupted`` counts the ``[Request interrupted`` records that the CLI
    writes. Trust of
    ``promptSource`` follows the FILE's ``boundary_rule``, as ``records()`` and
    ``pauses()`` do. Agent files have no pauses, so they are never counted;
    an orphan yields ``{}``.
    """
    cfg = resolve(config)
    res = _resolve_session(session, cfg)
    if res.orphan:
        return {}
    t = _load_transcript(res.path)
    return dict(sorted(boundary.trigger_census(t.records, trust_prompt_source=_trusts(t)).items()))


def voice_census(
    session: SessionRef | Path | str,
    *,
    config: Config | None = None,
    subagent_lanes: bool = False,
) -> dict[str, int]:
    """How many records of each :class:`Voice` (``Voice.value`` keys, plus
    ``"none"`` for the unvoiced record types) this session holds; keys sorted,
    zero counts absent.

    Covers the main lane; ``subagent_lanes=True`` adds every agent file under
    ``subagents/``, read exactly as ``records(subagent_lanes=True)`` reads
    them (lane SIDECHAIN, ``promptSource`` untrusted), so the two can never
    disagree. On an orphan the main lane contributes nothing.
    """
    cfg = resolve(config)
    res = _resolve_session(session, cfg)
    out: collections.Counter[str] = collections.Counter()
    if not res.orphan:
        t = _load_transcript(res.path)
        out.update(voice_mod.voice_census(t.records, trust_prompt_source=_trusts(t)))
    if subagent_lanes:
        for jl in _agent_files(res.roots):
            out.update(voice_mod.voice_census(
                _agent_file_rows(jl), trust_prompt_source=False, from_sidefile=True))
    return dict(sorted(out.items()))


def tool_trace(
    session: SessionRef | Path | str,
    *,
    config: Config | None = None,
    subagent_lanes: bool = True,
) -> Iterator[ToolEvent]:
    """Every tool call of a session with its result, in FILE ORDER.

    The main lane first, then — with ``subagent_lanes=True`` (the default,
    because a fan-out's tool calls are part of the session's execution) — every
    agent file under ``subagents/``, workflow-nested ones included (``rglob``),
    each event tagged with its ``agent_id`` and ``lane``. A call joins to the
    ``tool_result`` bearing its ``tool_use_id``, matched within the SAME file (a
    subagent's result never lands in the parent). Only what is stored is
    returned — ``call.input``, ``result.is_error``, ``result.text``; what an
    error means is left to the caller. On an orphan the main lane is empty and only the agent files
    contribute; a session with no ``subagents/`` yields its main lane alone.
    """
    cfg = resolve(config)
    res = _resolve_session(session, cfg)

    def _events(raws: list[dict], lane: Lane, agent_id: str | None, trust: bool) -> Iterator[ToolEvent]:
        recs = _voiced_records(raws, trust=trust, sidefile=lane is Lane.SIDECHAIN)
        results: dict[str, ToolResult] = {}
        for rec in recs:
            for tr in _tool_results(rec.raw):
                if tr.tool_use_id is None:
                    continue
                if boundary.is_copy(rec.raw):      # used where no other is left
                    results.setdefault(tr.tool_use_id, tr)
                else:
                    results[tr.tool_use_id] = tr
        for rec in recs:
            for call in rec.tool_calls:
                yield ToolEvent(
                    call=call,
                    result=results.get(call.tool_use_id) if call.tool_use_id is not None else None,
                    record_index=rec.index,
                    timestamp=rec.timestamp,
                    lane=lane,
                    agent_id=agent_id,
                )

    if not res.orphan:
        t = _load_transcript(res.path)
        yield from _events(list(t.records), Lane.MAIN, None, _trusts(t))
    if subagent_lanes:
        for jl in _agent_files(res.roots):
            agent_id = jl.stem.removeprefix("agent-")
            yield from _events(_agent_file_rows(jl), Lane.SIDECHAIN, agent_id, False)


def _subagent_pairs(
    path: Path, roots: Sequence[Path] | None = None, *, ondamage: OnDamage | None = None,
) -> Iterator[tuple[AgentReport, AgentRun]]:
    """Each recovered report with its public ``AgentRun``. ``condense()`` needs
    the report too — it carries the agent file's path, which the public
    dataclass deliberately does not. ``roots`` is :attr:`_Resolved.roots`,
    the session's folders in read order."""
    reports = _collect_agents(path, roots=roots, ondamage=ondamage)
    runs = {r.run_id: r for r in _read_runs(path, roots=roots, ondamage=ondamage)}
    for ar in reports:
        run = runs.get(ar.workflow)
        yield ar, AgentRun(
            agent_id=ar.agent_id, name=ar.name, description=ar.description,
            agent_type=ar.agent_type, model=ar.model, branch=ar.branch,
            workflow=ar.workflow, final_text=ar.final_text, records=ar.records,
            lane=ar.lane, incomplete=ar.incomplete, run=run,
            dispatch_prompt=ar.dispatch_prompt, report_text=ar.report_text,
            tool_counts=dict(ar.tool_counts), tool_errors=ar.tool_errors,
            started_at=ar.started_at,
            unparsable_lines=ar.unparsable_lines, meta_corrupt=ar.meta_corrupt,
        )
