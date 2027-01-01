"""Recover the output that fan-out runs bury.

Reads what agents reported, which the main transcript shows only in part.

**Two different directories are both called ``workflows``:**

    PROJECTS/<slug>/<sid>/workflows/wf_<runId>.json
        ^ RUN RECORD. Sibling of subagents/, NOT inside it.
          Keys: runId, workflowName, status, agentCount, durationMs,
          totalTokens, totalToolCalls, phases[], result, summary, script,
          scriptPath, defaultModel, workflowProgress[], startTime, taskId.

    PROJECTS/<slug>/<sid>/subagents/workflows/wf_<runId>/journal.jsonl
        ^ FAN-OUT LOG. Inside subagents/.
          Rows: {"type": "started"|"result", "agentId", "key"[, "result"]}

    PROJECTS/<slug>/<sid>/subagents/agent-<name>-<hash>.jsonl  + .meta.json
        ^ PER-AGENT transcript.

In a journal the ``result`` is the agent's answer word for word. Only workflow runs
have one; agents started with the Agent tool have a file each and no journal, so
both are read. Where an agent is in both, its own file is taken (:func:`collect`).

A ``started`` row without a ``result`` is reported as ``incomplete``: an agent that
never answered.
"""
from __future__ import annotations

import json
import os
import stat
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

from . import boundary, extract
from . import voice as voice_mod
from .records import iter_json_lines, parse_object, require_regular, text_or_none


@dataclass(frozen=True)
class SidecarDamage:
    """One sidecar file that could not be read, or did not parse whole.

    ``reason`` is ``corrupt_meta`` (a ``.meta.json`` that is not a JSON
    object), ``unparsable_lines`` (``lines`` rows of an agent file or a
    ``journal.jsonl`` that are not) or ``corrupt_run_record`` (a
    ``workflows/wf_*.json`` that is not), or ``unreadable`` (it could not be
    opened, or is not a regular file; ``detail`` says why). A sidecar that is
    absent is normal in old sessions and is never damage.
    """

    path: Path
    reason: str
    lines: int = 0
    detail: str = ""


OnDamage = Callable[[SidecarDamage], None]


def unreadable(path: Path, exc: OSError) -> SidecarDamage:
    return SidecarDamage(path, "unreadable", detail=exc.strerror or str(exc))


def _tell(path: Path, exc: OSError, ondamage: OnDamage | None) -> None:
    """Pass a file nobody can read to ``ondamage``, and go on without it. With
    nobody listening the error is raised: the caller is told, never handed a
    shorter list."""
    if ondamage is None:
        raise exc
    ondamage(unreadable(path, exc))


@dataclass
class AgentReport:
    """One spawned agent's final report."""

    agent_id: str
    name: str = ""
    description: str = ""
    agent_type: str = ""
    model: str = ""
    branch: str = ""
    workflow: str = ""
    final_text: str = ""
    records: int = 0
    lane: str = "agent_file"   # agent_file | journal
    incomplete: bool = False   # started, never reported

    # Read from the agent file. Each is a
    # field read; none inspects body text. A journal-lane run has no agent
    # file and reports the defaults (``report_text`` is the journal result).
    dispatch_prompt: str = ""            # SUBAGENT record, or a leading <enrichment> brief
    report_text: str = ""                # last assistant text record, UNSTRIPPED
    tool_counts: dict[str, int] = field(default_factory=dict)   # first-use order
    tool_errors: int = 0                 # is_error tool_result blocks
    started_at: str | None = None        # first record timestamp
    source: Path | None = None           # the agent file; None for a journal row
    sent_messages: list[dict] = field(default_factory=list)  # SendMessage payloads
    unparsable_lines: int = 0            # rows of the agent file that did not parse
    meta_corrupt: bool = False           # a .meta.json is there, unreadable or not a JSON object

    @property
    def status(self) -> str:
        if self.incomplete:
            return "INCOMPLETE"
        return extract.status_token(self.final_text)

    @property
    def commands(self) -> list[str]:
        return extract.commands(self.final_text)

    @property
    def headline(self) -> str:
        flat = " ".join(self.final_text.split())
        return flat[:200]


@dataclass
class WorkflowRun:
    """A Workflow-tool run record — structured, quantified, already on disk.

    The run record's own fields, ``agentCount``, ``durationMs``, ``totalTokens``,
    ``totalToolCalls``, ``status`` and ``phases`` among them, as data rather than
    prose.
    """

    run_id: str = ""
    workflow_name: str = ""
    status: str = ""
    agent_count: int = 0
    duration_ms: int = 0
    total_tokens: int = 0
    total_tool_calls: int = 0
    summary: str = ""
    phases: list = field(default_factory=list)
    default_model: str = ""
    result: object = None


def _raise(err: OSError) -> None:
    raise err


def list_files(
    top: Path, pattern: str, *, recursive: bool = True,
    onerror: Callable[[OSError], None] = _raise,
) -> list[Path]:
    """Every file under ``top`` whose name matches ``pattern``, sorted.

    ``[]`` when ``top`` does not exist (no agent ever ran). A folder that
    exists but cannot be listed — ``top`` itself or one inside it — goes to
    ``onerror``, which raises by default: the caller is told, never handed a
    shorter list. ``Path.rglob`` swallows that ``PermissionError`` (verified
    on 3.12), and some versions' ``Path.is_dir()`` answer False for a folder
    they may not stat, so neither is used here. ``onerror`` may collect
    instead (coverage does), and the walk goes on past the folder.
    """
    try:
        st = os.stat(top)
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError as err:
        onerror(err)
        return []
    if not stat.S_ISDIR(st.st_mode):
        return []
    out: list[Path] = []
    for dirpath, _dirs, names in os.walk(top, onerror=onerror):
        out.extend(Path(dirpath, n) for n in names if fnmatchcase(n, pattern))
        if not recursive:
            break
    return sorted(out)


def merged_files(
    tops: Sequence[Path], pattern: str, *, recursive: bool = True,
) -> list[tuple[Path, Path]]:
    """``(path within its folder, file)`` for every file :func:`list_files`
    finds under any of ``tops``, sorted by the path within the folder.

    ``tops`` are folders holding copies of ONE session's sidecars: a session
    recovered from a preserve root keeps them both beside the recovered parent
    and beside its live orphan root. A path
    held by more than one folder appears once, from the LAST folder: callers
    list the recovered copy's root first and the live orphan root last, and a
    preserve root is an older copy by definition. The
    live copy is therefore the newest: an agent file or journal only grows,
    and a run record is rewritten until its run ends, so a backup taken
    mid-run can hold the larger but older copy. Every sidecar reader lists
    through here, so the merge happens in one place.
    """
    best: dict[Path, Path] = {}
    for top in tops:
        for f in list_files(top, pattern, recursive=recursive):
            best[f.relative_to(top)] = f      # a later folder replaces an earlier one
    return sorted(best.items())


def _count(value: object) -> int:
    """A run record's count field as an int; 0 when it is not a number
    (``true`` is not a count, though Python reads it as 1)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return 0
    try:
        return int(value)
    except (ValueError, OverflowError):
        return 0


def session_root(transcript: Path) -> Path:
    """The sibling directory holding a session's agent output.

    ``<...>/<sid>.jsonl``  ->  ``<...>/<sid>/``
    """
    return transcript.parent / transcript.stem


def agent_file_records(path: Path) -> list[dict]:
    """The parsed records of one per-agent transcript, in FILE ORDER.

    A line that is not a JSON object is left out; :func:`read_rows` counts
    them. Shared by :func:`read_agent_files` and ``condense()`` so
    the two never disagree about what an agent file holds.
    """
    return read_rows(path)[0]


def read_rows(path: Path) -> tuple[list[dict], SidecarDamage | None]:
    """The parsed rows of an agent file or journal, in FILE ORDER, and what
    did not parse. A torn final line is normal for an agent still writing:
    it is counted like any other, and ``detail`` says it was the last."""
    out: list[dict] = []
    bad = 0
    ok = True
    for rec, ok in iter_json_lines(path):
        if rec is None:
            bad += 1
        else:
            out.append(rec)
    if not bad:
        return out, None
    detail = "the last line only: normal while it is being written" if bad == 1 and not ok else ""
    return out, SidecarDamage(path, "unparsable_lines", bad, detail)


def read_meta(path: Path) -> dict | None:
    """One ``.meta.json``, or ``None`` when it is not a JSON object."""
    require_regular(path)
    return parse_object(path.read_text(encoding="utf-8", errors="replace"))


@dataclass
class _AgentFacts:
    final_text: str = ""
    records: int = 0
    dispatch_prompt: str = ""
    report_text: str = ""
    tool_counts: dict[str, int] = field(default_factory=dict)
    tool_errors: int = 0
    started_at: str | None = None
    sent_messages: list[dict] = field(default_factory=list)


def _sent_messages(rec: dict) -> list[dict]:
    """The ``SendMessage`` tool-call payloads in one assistant record, in order.

    An agent that answers through ``SendMessage`` leaves only a short last text;
    the answer is in the call's ``message``. Read here as a known tool
    shape — the exact ``message.content`` walk :func:`boundary.tool_names` does —
    never a summary of the body. Each payload is ``{"to": ..., "message": ...}``;
    a non-dict ``input`` (a torn or malformed block) is skipped, not guessed at.
    """
    content = boundary.content_of(rec)
    if not isinstance(content, list):
        return []
    out: list[dict] = []
    for b in content:
        if (
            isinstance(b, dict)
            and b.get("type") == "tool_use"
            and b.get("name") == "SendMessage"
        ):
            inp = b.get("input")
            if isinstance(inp, dict):
                out.append({"to": inp.get("to", ""), "message": inp.get("message", "")})
    return out


def _enrichment_brief(text: str) -> str:
    """The dispatch embedded after a leading ``<enrichment>…</enrichment>``
    envelope, or ``""``.

    Some hooks put an ``<enrichment>`` block in front of an agent's prompt. The
    prompt is the text after it. When the two share ONE user record, that record
    opens with ``<enrichment>`` and is therefore voiced INJECTED, which would hide
    the prompt from a "first SUBAGENT record" scan.
    """
    s = text.lstrip()
    if not s.startswith("<enrichment>"):
        return ""
    _head, sep, tail = s.partition("</enrichment>")
    # Strip only the leading envelope/separator whitespace; keep the brief
    # itself byte-verbatim (its trailing newline is content), as the two-record
    # path keeps ``user_text`` unstripped.
    return tail.lstrip() if sep else ""


def _agent_facts(records: list[dict]) -> _AgentFacts:
    """Every field :class:`AgentReport` reads off an agent file, in one pass.

    ``dispatch_prompt`` is the first user record whose VOICE is SUBAGENT (lane
    SIDECHAIN, ``trust_prompt_source=False``); failing that, the brief embedded
    in a leading ``<enrichment>`` record (see :func:`_enrichment_brief`): the
    block and the prompt can share one record or have one each. With two, the
    envelope stays visible as its own INJECTED record; with one, its brief is read
    here and the envelope still renders as an injected pointer. ``report_text`` is the
    last assistant text-bearing record UNSTRIPPED (a verbatim span);
    ``final_text`` keeps the stripped form ``status`` / ``headline`` were built
    on.
    """
    f = _AgentFacts()
    dispatch_found = False
    texts: list[str] = []
    for rec in records:
        f.records += 1
        if f.started_at is None:
            f.started_at = text_or_none(rec.get("timestamp"))
        f.tool_errors += boundary.tool_error_count(rec)
        rtype = rec.get("type")
        if rtype == "assistant":
            for name in boundary.tool_names(rec):
                f.tool_counts[name] = f.tool_counts.get(name, 0) + 1
            f.sent_messages.extend(_sent_messages(rec))
            txt = boundary.text_of(rec)
            if txt.strip():
                texts.append(txt)
        elif rtype == "user" and not dispatch_found:
            v = voice_mod.classify(
                rec, lane=voice_mod.Lane.SIDECHAIN, trust_prompt_source=False)
            if v is voice_mod.Voice.SUBAGENT:
                f.dispatch_prompt = boundary.user_text(rec) or ""
                dispatch_found = True
            elif v is voice_mod.Voice.INJECTED:
                brief = _enrichment_brief(boundary.user_text(rec) or "")
                if brief:
                    f.dispatch_prompt = brief
                    dispatch_found = True
    if texts:
        f.report_text = texts[-1]
        f.final_text = texts[-1].strip()
    return f


def _last_assistant_text(path: Path) -> tuple[str, int]:
    """Final assistant prose in a per-agent transcript, plus record count."""
    f = _agent_facts(agent_file_records(path))
    return f.final_text, f.records


def journal_report_text(res: object) -> str:
    """A journal ``result`` as a verbatim span: the stored string as-is, else
    its JSON re-serialisation (a declared transform). No summary prefix —
    that composite is :func:`_stringify_result`'s, for ``status``/``headline``.
    """
    if res is None:
        return ""
    if isinstance(res, str):
        return res
    return _json_text(res)


# The most spaces that ``indent=2`` may put in front of the lines of one value: what
# 10,000 levels of one item each need. Up to Python 3.13 the decoder reads no deeper.
_MAX_INDENTATION = 200_000_000


def _indentation_over(value: object, limit: int) -> bool:
    """Whether ``indent=2`` would put more than ``limit`` spaces in front of the lines
    of ``value``. The spaces grow with the square of the depth, so a value of 200 KB
    can need 20 GB. Goes down level by level, without recursion, and stops at the limit.
    """
    spaces = pad = 0
    layer = [value] if isinstance(value, (list, tuple, dict)) else []
    while layer:
        inner: list[list | tuple | dict] = []
        for box in layer:
            if box:
                spaces += len(box) * (pad + 2) + pad   # a line for each item, one for the closer
            if spaces > limit:
                return True
            inner.extend(x for x in (box.values() if isinstance(box, dict) else box)
                         if isinstance(x, (list, tuple, dict)))
        layer, pad = inner, pad + 2
    return False


def _json_text(value: object) -> str:
    """``json.dumps(value, indent=2, default=str)``, at any depth.

    ``json.dumps`` fails on very deep values with a ``RecursionError``; those are
    printed by :func:`_dumps_without_recursion`, with the same text. A value whose
    indentation would pass ``_MAX_INDENTATION`` is printed whole on one line."""
    if _indentation_over(value, _MAX_INDENTATION):
        return _dumps_without_recursion(value, indent=False)
    try:
        return json.dumps(value, indent=2, default=str)
    except RecursionError:
        return _dumps_without_recursion(value)


def _scalar_text(value: object) -> str | None:
    """JSON text of a string, number, bool or ``None``; ``None`` otherwise."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return json.dumps(value)
    return None


def _key_text(key: object) -> str:
    """A dict key as ``json.dumps`` converts it, before quoting."""
    if isinstance(key, str):
        return key
    if isinstance(key, float):
        return json.dumps(key)
    if key is True:
        return "true"
    if key is False:
        return "false"
    if key is None:
        return "null"
    if isinstance(key, int):
        return int.__repr__(key)
    raise TypeError(f"keys must be str, int, float, bool or None, not {type(key).__name__}")


@dataclass
class _Open:
    """One container being printed by :func:`_dumps_without_recursion`."""

    items: Iterator[tuple[object, object]]
    depth: int
    closer: str
    is_dict: bool
    ident: int
    first: bool = True


def _dumps_without_recursion(value: object, *, indent: bool = True) -> str:
    """The text ``json.dumps(value, indent=2, default=str)`` prints, built
    with an explicit stack so no depth can overflow it. With ``indent=False`` it is
    the text without ``indent=2``: everything on one line.

    Same layout (two-space indent, ``","`` and ``": "``), same escaping
    (``ensure_ascii``), same numbers, ``NaN``/``Infinity``, tuples as lists,
    ``str()`` for any other object, and the same ``ValueError`` on a
    circular reference. Only called where ``json.dumps`` overflowed or its text
    would be too large; a test pins the two to identical output.
    """
    out: list[str] = []
    stack: list[_Open] = []
    open_ids: set[int] = set()

    def emit(item: object, depth: int) -> None:
        if not isinstance(item, (list, tuple, dict)):
            text = _scalar_text(item)
            out.append(text if text is not None else json.dumps(str(item)))
            return
        if not item:
            out.append("{}" if isinstance(item, dict) else "[]")
            return
        if id(item) in open_ids:
            raise ValueError("Circular reference detected")
        open_ids.add(id(item))
        if isinstance(item, dict):
            out.append("{")
            stack.append(_Open(iter(item.items()), depth, "}", True, id(item)))
        else:
            out.append("[")
            stack.append(_Open(((None, x) for x in item), depth, "]", False, id(item)))

    emit(value, 0)
    while stack:
        top = stack[-1]
        nxt = next(top.items, None)
        if nxt is None:
            stack.pop()
            open_ids.discard(top.ident)
            out.append(("\n" + "  " * top.depth if indent else "") + top.closer)
            continue
        key, child = nxt
        if indent:
            out.append(("\n" if top.first else ",\n") + "  " * (top.depth + 1))
        elif not top.first:
            out.append(", ")
        top.first = False
        if top.is_dict:
            out.append(json.dumps(_key_text(key)) + ": ")
        emit(child, top.depth + 1)
    return "".join(out)


def _stringify_result(res: object) -> str:
    """A journal ``result`` as readable text.

    Structured-output agents return a JSON object encoded as a string. When it
    carries a ``summary``, lead with that — it is what the agent chose as its
    headline — but keep the full object underneath so nothing is lost.
    """
    if isinstance(res, str):
        stripped = res.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                obj = json.loads(stripped)
            except (json.JSONDecodeError, RecursionError):
                # Not JSON, or JSON nested past the decoder's limit: either
                # way the string as written is the verbatim result.
                return stripped
            if _indentation_over(obj, _MAX_INDENTATION):
                return _led_by_summary(obj, stripped)   # as written, not on one line
            return _stringify_result(obj)
        return stripped
    return _led_by_summary(res, _json_text(res)) if res is not None else ""


def _led_by_summary(value: object, body: str) -> str:
    """``body``, after the ``summary`` of ``value`` when it is an object with one."""
    summary = value.get("summary") if isinstance(value, dict) else None
    if isinstance(summary, str) and summary.strip():
        return f"{summary.strip()}\n\n{body}"
    return body


def _roots(
    transcript: Path, extra_roots: Sequence[Path], roots: Sequence[Path] | None = None,
) -> list[Path]:
    """The folders to read, in read order (see :func:`merged_files`): ``roots``
    when given, the whole order; else the session root of ``transcript``,
    then ``extra_roots``."""
    if roots is not None:
        return list(roots)
    return [session_root(transcript), *extra_roots]


def read_journals(
    transcript: Path, *, extra_roots: Sequence[Path] = (),
    roots: Sequence[Path] | None = None, ondamage: OnDamage | None = None,
) -> list[AgentReport]:
    """Workflow journals.

    No join required: a ``result`` row's ``result`` field IS the return value.
    ``started`` rows with no matching ``result`` are emitted as ``incomplete``.
    A row that does not parse may be a lost report: its journal goes to
    ``ondamage``.
    """
    tops = [r / "subagents" / "workflows" for r in _roots(transcript, extra_roots, roots)]
    out: list[AgentReport] = []
    for _rel, journal in merged_files(tops, "journal.jsonl"):
        wf = journal.parent.name
        started: dict[str, str] = {}
        finished: set[str] = set()
        rows: list[AgentReport] = []
        try:
            parsed, damage = read_rows(journal)
        except OSError as exc:
            _tell(journal, exc, ondamage)
            continue
        if damage is not None and ondamage is not None:
            ondamage(damage)
        for row in parsed:
            agent_id = str(row.get("agentId", "?"))
            kind = row.get("type")
            if kind == "started":
                started[agent_id] = str(row.get("key") or agent_id)
            elif kind == "result":
                finished.add(agent_id)
                rows.append(
                    AgentReport(
                        agent_id=agent_id,
                        name=str(row.get("key") or agent_id),
                        description="(workflow agent)",
                        workflow=wf,
                        final_text=_stringify_result(row.get("result")),
                        records=1,
                        lane="journal",
                        report_text=journal_report_text(row.get("result")),
                    )
                )
        for agent_id, key in started.items():
            if agent_id in finished:
                continue
            rows.append(
                AgentReport(
                    agent_id=agent_id,
                    name=key,
                    description="(workflow agent — dispatched, never reported)",
                    workflow=wf,
                    final_text="",
                    records=0,
                    lane="journal",
                    incomplete=True,
                )
            )
        out.extend(rows)
    return out


def read_agent_files(
    transcript: Path, *, extra_roots: Sequence[Path] = (),
    roots: Sequence[Path] | None = None, ondamage: OnDamage | None = None,
) -> list[AgentReport]:
    """Per-agent transcripts + their ``.meta.json`` sidecars.

    Required for Agent-tool sessions, which have no journal at all. The sidecar
    supplies the human-meaningful name/description/model that a journal row
    lacks, so these win during dedup. A corrupt sidecar or a torn row is
    flagged on its report and passed to ``ondamage``; an absent sidecar is not
    a fault. An agent file nobody can read has no report: ``ondamage`` hears of
    it, and without one the ``OSError`` is raised.
    """
    tops = [r / "subagents" for r in _roots(transcript, extra_roots, roots)]
    # A sidecar is matched by name across every folder, not only beside the
    # agent file that won the merge: either home may be the one that kept it.
    metas = dict(merged_files(tops, "agent-*.meta.json"))
    out: list[AgentReport] = []
    for rel, jl in merged_files(tops, "agent-*.jsonl"):
        mp = metas.get(rel.with_suffix(".meta.json"))
        read: dict | None = {}
        if mp is not None:
            try:
                read = read_meta(mp)
                if read is None and ondamage is not None:
                    ondamage(SidecarDamage(mp, "corrupt_meta"))
            except OSError as exc:
                _tell(mp, exc, ondamage)
                read = None
        meta = read or {}
        try:
            rows, damage = read_rows(jl)
        except OSError as exc:
            _tell(jl, exc, ondamage)
            continue
        if ondamage is not None and damage is not None:
            ondamage(damage)
        facts = _agent_facts(rows)
        wf = ""
        for part in rel.parts:
            if part.startswith("wf_"):
                wf = part
        out.append(
            AgentReport(
                agent_id=jl.stem,
                name=text_or_none(meta.get("name")) or jl.stem,
                description=text_or_none(meta.get("description")) or "",
                agent_type=(text_or_none(meta.get("customAgentType"))
                            or text_or_none(meta.get("agentType")) or ""),
                model=text_or_none(meta.get("model")) or "",
                branch=text_or_none(meta.get("worktreeBranch")) or "",
                workflow=wf,
                final_text=facts.final_text,
                records=facts.records,
                lane="agent_file",
                dispatch_prompt=facts.dispatch_prompt,
                report_text=facts.report_text,
                tool_counts=facts.tool_counts,
                tool_errors=facts.tool_errors,
                started_at=facts.started_at,
                source=jl,
                sent_messages=facts.sent_messages,
                unparsable_lines=damage.lines if damage is not None else 0,
                meta_corrupt=read is None,
            )
        )
    return out


def read_runs(
    transcript: Path, *, extra_roots: Sequence[Path] = (),
    roots: Sequence[Path] | None = None, ondamage: OnDamage | None = None,
) -> list[WorkflowRun]:
    """Workflow RUN RECORDS from ``<sid>/workflows/wf_*.json``.

    Note the path: sibling of ``subagents/``, not inside it. Reading the wrong
    ``workflows`` directory yields nothing and looks like "no runs".
    A record that is not a JSON object is left out and goes to ``ondamage``.
    """
    tops = [r / "workflows" for r in _roots(transcript, extra_roots, roots)]
    out: list[WorkflowRun] = []
    for _rel, wf in merged_files(tops, "wf_*.json", recursive=False):
        try:
            require_regular(wf)
            d = parse_object(wf.read_text(encoding="utf-8", errors="replace"))
        except OSError as exc:
            _tell(wf, exc, ondamage)
            continue
        if d is None:
            if ondamage is not None:
                ondamage(SidecarDamage(wf, "corrupt_run_record"))
            continue
        out.append(
            WorkflowRun(
                run_id=text_or_none(d.get("runId")) or wf.stem,
                workflow_name=text_or_none(d.get("workflowName")) or "",
                status=text_or_none(d.get("status")) or "",
                agent_count=_count(d.get("agentCount")),
                duration_ms=_count(d.get("durationMs")),
                total_tokens=_count(d.get("totalTokens")),
                total_tool_calls=_count(d.get("totalToolCalls")),
                summary=text_or_none(d.get("summary")) or "",
                phases=d["phases"] if isinstance(d.get("phases"), list) else [],
                default_model=text_or_none(d.get("defaultModel")) or "",
                result=d.get("result"),
            )
        )
    return out


def _bare_agent_id(agent_id: str) -> str:
    """The journal-``agentId`` form of an id. An agent file is stored as
    ``agent-<id>.jsonl`` and carries ``agent_id`` = its stem (``agent-<id>``); a
    journal row carries the bare ``<id>``. Stripping the prefix lets the two
    lanes JOIN on identity — the only reliable key, because the two render the
    same agent's output differently (last assistant text vs the structured
    ``result``)."""
    return agent_id.removeprefix("agent-")


def collect(
    transcript: Path, *, extra_roots: Sequence[Path] = (),
    roots: Sequence[Path] | None = None, ondamage: OnDamage | None = None,
) -> list[AgentReport]:
    """Both lanes, deduplicated by agent id, agent-file-first.

    A Workflow run writes each agent BOTH as ``subagents/**/agent-<id>.jsonl``
    and as a ``result`` row in the journal (whose ``agentId`` is that same
    ``<id>``), so a naive union would count each agent twice.
    Dedup keys on the **agent id**, not on report text:
    the per-agent file renders its last assistant record while the journal
    renders the structured ``result``, so the two texts differ for the same
    agent and a text-prefix key misses the twin. The per-agent file carries a
    ``.meta.json`` (human name/description/model) and the full transcript, so it
    wins; a journal row survives only when NO agent file recovered its id — then
    on its own merits (a fresh report, or an ``incomplete`` dispatch the
    per-agent lane cannot express). The text check stays as a secondary guard
    for the rare id-less twin.
    """
    named = read_agent_files(transcript, extra_roots=extra_roots, roots=roots, ondamage=ondamage)
    seen_ids = {_bare_agent_id(a.agent_id) for a in named}
    seen_text = {(a.final_text or "")[:160] for a in named if a.final_text.strip()}
    extra = [
        j
        for j in read_journals(transcript, extra_roots=extra_roots, roots=roots, ondamage=ondamage)
        if _bare_agent_id(j.agent_id) not in seen_ids
        and (j.incomplete or ((j.final_text or "")[:160] not in seen_text and j.final_text.strip()))
    ]
    return named + extra
