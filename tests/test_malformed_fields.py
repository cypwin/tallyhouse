"""tests/test_malformed_fields.py — a record field of the wrong type is read
as absent, never as a crash.

The readers assumed each field's type: ``message`` an object, a block's
``text`` a string, ``type`` a string, a tool call's ``input`` an object, and
so on. One record breaking any of those raised ``AttributeError`` or
``TypeError`` — in ``load()`` (every caller), in the fold (every project), in
a ``Record`` property, or in the CLI's render — so one malformed line could
take down a whole listing or search.

Each case below is one plausible record with ONE field of the wrong type. It
is planted in a session between a typed prompt and a reply, and in one agent
file, and then every public reader and every CLI subcommand runs over the
corpus. The contract: nothing raises, the field reads as absent, and the
well-formed records around it are still read in full.

Every record is synthetic; shapes mirror CLI 2.1.302, text is invented.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import errors, fold
from tallyhouse.accessors import session_version
from tallyhouse.cli import main
from tallyhouse.config import config as make_config
from tallyhouse.records import load

SID = "dddddddd-0000-4000-8000-000000000004"
CWD = "/fake-home/delta"
SLUG = "-fake-home-delta"
PROMPT = "ship the delta report"
REPLY = "The delta report is shipped."


def _rec(**kw: object) -> dict:
    base = {"uuid": "x-1", "sessionId": SID, "cwd": CWD, "version": "2.1.302",
            "timestamp": "2026-12-14T10:01:00.000Z"}
    base.update(kw)
    return base


def _assistant_blocks(*blocks: object) -> dict:
    return _rec(type="assistant", message={"role": "assistant", "content": list(blocks)})


def _tool_use(name: str, inp: object) -> dict:
    return {"type": "tool_use", "id": "toolu_1", "name": name, "input": inp}


MALFORMED: dict[str, dict] = {
    # the message envelope itself
    "message-null": _rec(type="assistant", message=None),
    "message-string": _rec(type="user", message="a bare string"),
    "message-list": _rec(type="user", message=["a", "list"]),
    # block fields
    "text-null": _assistant_blocks({"type": "text", "text": None}),
    "text-number": _rec(type="user", promptSource="typed",
                        message={"role": "user", "content": [{"type": "text", "text": 5}]}),
    "thinking-number": _assistant_blocks({"type": "thinking", "thinking": 5}),
    "tool-name-list": _assistant_blocks({"type": "tool_use", "id": "t", "name": ["Bash"],
                                         "input": {}}),
    # AskUserQuestion payloads
    "ask-input-list": _assistant_blocks(_tool_use("AskUserQuestion", ["q"])),
    "ask-input-string": _assistant_blocks(_tool_use("AskUserQuestion", "q")),
    "ask-questions-string": _assistant_blocks(_tool_use("AskUserQuestion", {"questions": "q"})),
    "ask-question-number": _assistant_blocks(
        _tool_use("AskUserQuestion", {"questions": [{"question": 5}]})),
    "ask-fields-wrong": _assistant_blocks(_tool_use("AskUserQuestion", {"questions": [
        {"question": "Ship it?", "header": 7, "multiSelect": "yes",
         "options": [{"label": 3}, {"label": "Yes"}, "No"]}]})),
    # Agent / Task dispatch payloads
    "agent-input-list": _assistant_blocks(_tool_use("Agent", ["p"])),
    "agent-input-string": _assistant_blocks(_tool_use("Task", "p")),
    "agent-prompt-number": _assistant_blocks(_tool_use("Agent", {"prompt": 5})),
    "agent-fields-wrong": _assistant_blocks(_tool_use("Agent", {
        "prompt": "do it", "subagent_type": 3, "description": ["d"]})),
    # tool ids and results: an id is used as a dict key by tool_trace
    "tool-use-id-list": _assistant_blocks({"type": "tool_use", "id": ["t"], "name": "Bash",
                                           "input": {"command": "ls"}}),
    "ask-id-list": _assistant_blocks({"type": "tool_use", "id": ["t"],
                                      "name": "AskUserQuestion",
                                      "input": {"questions": [{"question": "Ship?"}]}}),
    "tool-result-id-object": _rec(type="user", message={"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": {"t": 1}, "content": "ok"}]}),
    "tool-result-content-number": _rec(type="user", message={"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": 5, "is_error": True}]}),
    # record-level fields
    "type-list": _rec(type=["user"]),
    "type-number": _rec(type=7),
    "cwd-list": _rec(type="user", cwd=["x"], promptSource="typed",
                     message={"role": "user", "content": "hi"}),
    "version-number": _rec(type="user", version=5, message={"role": "user", "content": "hi"}),
    "branch-object": _rec(type="user", gitBranch={"b": 1},
                          message={"role": "user", "content": "hi"}),
    "timestamp-number": _rec(type="user", timestamp=7, promptSource="typed",
                             message={"role": "user", "content": "hi"}),
    "origin-string": _rec(type="user", origin="human", message={"role": "user", "content": "hi"}),
    "custom-title-list": _rec(type="custom-title", customTitle=["DONE"]),
    "ai-title-number": _rec(type="ai-title", aiTitle=5),
    "agent-name-object": _rec(type="agent-name", agentName={"n": 1}),
    "attachment-prompt-blocks-wrong": _rec(type="attachment", attachment={
        "type": "queued_command", "commandMode": "prompt", "origin": {"kind": "human"},
        "prompt": [{"type": "text", "text": 5}]}),
}


def _session(bad: dict) -> list[dict]:
    typed = _rec(type="user", uuid="u-1", promptSource="typed", origin={"kind": "human"},
                 timestamp="2026-12-14T10:00:00.000Z",
                 message={"role": "user", "content": PROMPT})
    reply = _rec(type="assistant", uuid="a-3", timestamp="2026-12-14T10:02:00.000Z",
                 message={"role": "assistant", "content": [{"type": "text", "text": REPLY}]})
    return [typed, bad, reply]


@pytest.fixture(params=sorted(MALFORMED), ids=sorted(MALFORMED))
def corpus(request, tmp_path: Path):
    bad = MALFORMED[request.param]
    projects = tmp_path / "projects"
    main_file = projects / SLUG / f"{SID}.jsonl"
    main_file.parent.mkdir(parents=True)
    main_file.write_text("".join(json.dumps(r) + "\n" for r in _session(bad)), encoding="utf-8")
    agent = projects / SLUG / SID / "subagents" / "agent-a1.jsonl"
    agent.parent.mkdir(parents=True)
    side = [{**r, "isSidechain": True} for r in _session(bad)]
    agent.write_text("".join(json.dumps(r) + "\n" for r in side), encoding="utf-8")
    cfg = make_config(projects_dir=projects, state_dir=tmp_path / "state",
                      projects_yaml=tmp_path / "state" / "projects.yaml")
    fold.clear_cache()
    yield cfg, main_file
    fold.clear_cache()


def test_every_library_reader_reads_past_a_malformed_field(corpus):
    """Mutation caught: any reader calling ``.get`` / ``.strip`` / ``join`` /
    a dict key on a field without checking its type first."""
    cfg, main_file = corpus
    t = load(main_file)
    assert len(t.records) == 3 and t.unparsable_lines == 0
    assert t.title is not None and isinstance(t.title, str)
    assert isinstance(t.closed_out, bool)
    assert t.cwd == CWD

    recs = list(tallyhouse.records(SID, config=cfg, subagent_lanes=True))
    assert len(recs) == 6
    for r in recs:
        assert isinstance(r.type, str) and isinstance(r.text, str)
        assert r.timestamp is None or isinstance(r.timestamp, str)
        for q in r.ask_user_questions:
            assert isinstance(q.text, str) and isinstance(q.header, str)
            assert all(isinstance(o, str) for o in q.options)
        for sp in r.spawn_prompts:
            assert isinstance(sp.prompt, str) and isinstance(sp.subagent_type, str)
            assert isinstance(sp.description, str)
        _ = (r.tool_results, r.tool_calls, r.thinking, r.is_mid_turn)
    assert recs[0].text == PROMPT and recs[2].text == REPLY

    pauses = list(tallyhouse.pauses(SID, config=cfg))
    assert pauses
    for p in pauses:
        _ = (p.commands, p.paths, p.refs, p.next_steps, p.headline)
    list(tallyhouse.answered_questions(SID, config=cfg))
    list(tallyhouse.tool_trace(SID, config=cfg))
    tallyhouse.voice_census(SID, config=cfg, subagent_lanes=True)
    tallyhouse.trigger_census(SID, config=cfg)
    tallyhouse.tool_errors(SID, config=cfg)
    session_version(SID, config=cfg)
    [run] = list(tallyhouse.subagents(SID, config=cfg))
    assert run.final_text == REPLY
    tallyhouse.condense(SID, config=cfg)

    [ref] = list(tallyhouse.sessions(config=cfg, eager=True))
    assert ref.cwd == CWD
    assert all(isinstance(v, str) or v is None
               for v in (ref.version, ref.title, ref.started_at))
    assert [c.cwds for c in tallyhouse.projects(config=cfg)] == [(CWD,)]
    tallyhouse.canonical("delta", config=cfg)

    cov = tallyhouse.coverage(config=cfg, lanes=("main", "subagent"))
    assert cov.main.seen == cov.main.parsed + cov.main.failures_total == 1
    assert cov.main.failures_total == 0 or cov.main.unknown_schema == 1
    assert cov.subagent.seen == 1
    tallyhouse.census(config=cfg)

    res = tallyhouse.grep("delta report", config=cfg, voices=list(tallyhouse.Voice),
                          since="2026-12-01")
    assert res.unreadable == ()
    assert {h.record_index for h in res.hits} >= {1, 3}


SUBCOMMANDS = [
    ("records", SID), ("pauses", SID), ("subagents", SID), ("answers", SID),
    ("condense", SID), ("sessions",), ("projects",), ("canonical", "delta"),
    ("coverage",), ("census",), ("grep", "delta", "--voice", "all"),
]


@pytest.mark.parametrize("json_out", [False, True], ids=["text", "json"])
def test_every_cli_subcommand_renders_past_a_malformed_field(corpus, json_out: bool):
    """Mutation caught: a render path (a hit line, a pause row, a records row)
    formatting a field it never type-checked."""
    cfg, _main = corpus
    for argv in SUBCOMMANDS:
        out, err = io.StringIO(), io.StringIO()
        rc = main([*argv, *(["--json"] if json_out else []),
                   "--projects-dir", str(cfg.projects_dir),
                   "--state-dir", str(cfg.state_dir),
                   "--projects-yaml", str(cfg.projects_yaml)],
                  stdout=out, stderr=err)
        # The corpus is one transcript: a ``type`` nobody knows is drift to
        # census, and to coverage a main lane where nothing parsed.
        allowed = {"census": errors.EXIT_DRIFT, "coverage": errors.EXIT_NOTHING_READ}
        assert rc in (errors.EXIT_OK, allowed.get(argv[0])), (argv, rc, err.getvalue())
        assert "Traceback" not in err.getvalue()


@pytest.fixture(params=["list", "object"])
def prompt_source_corpus(request, tmp_path: Path):
    """``promptSource`` of the wrong type, in a file that trusts the field."""
    value = ["typed"] if request.param == "list" else {"k": 1}
    projects = tmp_path / "projects"
    f = projects / SLUG / f"{SID}.jsonl"
    f.parent.mkdir(parents=True)
    recs = _session(_rec(type="user", promptSource=value,
                         message={"role": "user", "content": "a second prompt"}))
    f.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    fold.clear_cache()
    yield make_config(projects_dir=projects, state_dir=tmp_path / "state",
                      projects_yaml=tmp_path / "state" / "projects.yaml")
    fold.clear_cache()


def test_a_prompt_source_of_the_wrong_type_reads_as_absent(prompt_source_corpus):
    """Mutation caught: ``src in frozenset(...)`` on an unhashable
    ``promptSource`` (voice ladder and pause classifier both did it)."""
    cfg = prompt_source_corpus
    assert len(list(tallyhouse.records(SID, config=cfg))) == 3
    assert list(tallyhouse.pauses(SID, config=cfg))
    tallyhouse.condense(SID, config=cfg)
    tallyhouse.voice_census(SID, config=cfg)
    tallyhouse.coverage(config=cfg, lanes=("main",))
    assert tallyhouse.grep("delta report", config=cfg).unreadable == ()


def test_coverage_dates_a_failure_whose_timestamp_is_not_a_string(tmp_path: Path):
    """Mutation caught: ``_first_failure_date`` returning a numeric
    timestamp, which the failure heap then compares with a string."""
    projects = tmp_path / "projects"
    for n, ts in enumerate(["2026-11-01T00:00:00.000Z", 1733000000, ["x"]]):
        f = projects / SLUG / f"{n:08d}-0000-4000-8000-000000000000.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"type": "never-seen-type", "timestamp": ts}) + "\n",
                     encoding="utf-8")
    cfg = make_config(projects_dir=projects, state_dir=tmp_path / "state",
                      projects_yaml=tmp_path / "state" / "projects.yaml")
    fold.clear_cache()
    cov = tallyhouse.coverage(config=cfg, lanes=("main",))
    assert cov.main.failures_total == 3
    assert all(f.when is None or isinstance(f.when, str) for f in cov.main.failures)


def test_sidecar_fields_of_the_wrong_type_read_as_absent(corpus):
    """Mutation caught: ``int()`` on a run record's ``[1]`` or ``"n/a"``, and a
    ``.meta.json`` ``name`` of 5 reaching the CLI's ``:<28s`` format."""
    cfg, main_file = corpus
    root = main_file.parent / SID
    (root / "workflows").mkdir(parents=True, exist_ok=True)
    (root / "workflows" / "wf_1.json").write_text(json.dumps({
        "runId": "wf_1", "workflowName": 3, "status": ["done"], "agentCount": [1],
        "durationMs": True, "totalTokens": "n/a", "totalToolCalls": 2,
        "summary": 4, "phases": "x", "defaultModel": 5}), encoding="utf-8")
    (root / "subagents" / "agent-a1.meta.json").write_text(json.dumps({
        "name": 5, "description": ["d"], "agentType": 7, "model": {}, "worktreeBranch": 3}),
        encoding="utf-8")
    (root / "subagents" / "workflows" / "wf_1").mkdir(parents=True)
    (root / "subagents" / "workflows" / "wf_1" / "journal.jsonl").write_text(
        json.dumps({"type": "result", "agentId": "j1", "key": "lane", "result": "DONE"}) + "\n",
        encoding="utf-8")
    from tallyhouse.subagents import read_runs
    [run] = read_runs(main_file)
    assert (run.workflow_name, run.status, run.agent_count, run.duration_ms,
            run.total_tokens, run.total_tool_calls, run.summary, run.phases,
            run.default_model) == ("", "", 0, 0, 0, 2, "", [], "")
    runs = {r.agent_id: r for r in tallyhouse.subagents(SID, config=cfg)}
    a1 = runs["agent-a1"]
    assert (a1.name, a1.description, a1.agent_type, a1.model, a1.branch) == (
        "agent-a1", "", "", "", "")
    for json_out in (False, True):
        out, err = io.StringIO(), io.StringIO()
        rc = main(["subagents", SID, *(["--json"] if json_out else []),
                   "--projects-dir", str(cfg.projects_dir), "--state-dir", str(cfg.state_dir),
                   "--projects-yaml", str(cfg.projects_yaml)], stdout=out, stderr=err)
        assert rc == errors.EXIT_OK, err.getvalue()
