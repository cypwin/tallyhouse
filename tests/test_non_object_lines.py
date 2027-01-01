"""``json.loads`` accepts any value; a line that is not an object counts as one that
can't be read.

``[]``, ``"text"``, ``7``, ``null`` or ``true`` on a line of its own must not come back
as a "record", in ``load()`` or in any reader with its own parse loop (the fold and
sessions header reads, agent files, journals, coverage's subagent lane). The same
goes for a line nested past the interpreter's recursion limit.

Every record is synthetic; shapes mirror CLI 2.1.302, text is invented.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import fold
from tallyhouse.config import config as make_config
from tallyhouse.records import iter_json_lines, load
from tallyhouse.subagents import read_journals, read_runs

SID = "cccccccc-0000-4000-8000-000000000003"
CWD = "/fake-home/gamma"
SLUG = "-fake-home-gamma"

NON_OBJECTS = ["[]", '"just text"', "7", "null", "true", "[{\"type\": \"user\"}]"]
TOO_DEEP = "[" * 200_000


def _user(text: str, n: int) -> dict:
    return {"type": "user", "uuid": f"u-{n}", "sessionId": SID, "cwd": CWD,
            "version": "2.1.302", "timestamp": f"2026-12-14T10:0{n}:00.000Z",
            "promptSource": "typed", "origin": {"kind": "human"},
            "message": {"role": "user", "content": text}}


def _assistant(text: str, n: int) -> dict:
    return {"type": "assistant", "uuid": f"a-{n}", "sessionId": SID, "cwd": CWD,
            "version": "2.1.302", "timestamp": f"2026-12-14T10:0{n}:30.000Z",
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}


def _write_lines(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def corpus(tmp_path: Path):
    """One session whose main file, agent file and journal each open with a
    non-object line, so every header read meets it first."""
    projects = tmp_path / "projects"
    main = _write_lines(projects / SLUG / f"{SID}.jsonl", [
        "[]",
        json.dumps(_user("plan the gamma release", 1)),
        "null",
        json.dumps(_assistant("Here is the plan.", 2)),
    ])
    sub = projects / SLUG / SID / "subagents"
    _write_lines(sub / "agent-a1.jsonl", [
        "[]",
        json.dumps({**_user("brief for the helper", 3), "isSidechain": True}),
        json.dumps({**_assistant("DONE: helper report", 4), "isSidechain": True}),
    ])
    _write_lines(sub / "workflows" / "wf_1" / "journal.jsonl", [
        "7",
        json.dumps({"type": "started", "agentId": "j1", "key": "lane-j1"}),
        json.dumps({"type": "result", "agentId": "j1", "key": "lane-j1", "result": "DONE: j1"}),
    ])
    cfg = make_config(projects_dir=projects, state_dir=tmp_path / "state",
                      projects_yaml=tmp_path / "state" / "projects.yaml")
    fold.clear_cache()
    yield cfg, main
    fold.clear_cache()


@pytest.mark.parametrize("line", NON_OBJECTS)
def test_iter_json_lines_reports_a_non_object_line_as_unparsable(tmp_path: Path, line: str):
    """Mutation caught: yielding ``json.loads(line)`` whatever its type."""
    p = _write_lines(tmp_path / "t.jsonl", [line, json.dumps({"type": "user"})])
    assert list(iter_json_lines(p)) == [(None, False), ({"type": "user"}, True)]


def test_a_line_nested_past_the_recursion_limit_is_unparsable_not_a_crash(tmp_path: Path):
    """Mutation caught: catching only ``JSONDecodeError`` (deep nesting raises
    ``RecursionError`` from the decoder)."""
    p = _write_lines(tmp_path / "t.jsonl", [TOO_DEEP, json.dumps({"type": "user"})])
    assert list(iter_json_lines(p)) == [(None, False), ({"type": "user"}, True)]


def test_load_counts_non_object_lines_and_keeps_every_record(corpus):
    """Mutation caught: ``load()`` raising ``AttributeError`` on ``[]``."""
    _cfg, main = corpus
    t = load(main)
    assert t.unparsable_lines == 2
    assert [r["type"] for r in t.records] == ["user", "assistant"]
    assert t.cwd == CWD


def test_records_and_pauses_read_a_session_holding_non_object_lines(corpus):
    cfg, _main = corpus
    recs = list(tallyhouse.records(SID, config=cfg))
    assert [r.type for r in recs] == ["user", "assistant"]
    assert len(list(tallyhouse.pauses(SID, config=cfg))) == 1


def test_fold_and_sessions_header_reads_skip_a_leading_non_object_line(corpus):
    """Mutation caught: ``_first_cwd`` / ``_header_facts`` calling ``.get`` on
    the ``[]`` that opens the file — the fold would raise, and the listing
    would lose the session's cwd."""
    cfg, _main = corpus
    assert [c.cwds for c in tallyhouse.projects(config=cfg)] == [(CWD,)]
    [ref] = list(tallyhouse.sessions(config=cfg, eager=True))
    assert ref.cwd == CWD and ref.version == "2.1.302"


def test_subagents_read_agent_files_and_journals_past_non_object_lines(corpus):
    """Mutation caught: ``agent_file_records`` keeping ``[]`` as a record, or
    ``read_journals`` calling ``.get`` on ``7``."""
    cfg, main = corpus
    runs = {r.agent_id: r for r in tallyhouse.subagents(SID, config=cfg)}
    assert runs["agent-a1"].records == 2
    assert runs["agent-a1"].final_text == "DONE: helper report"
    assert [j.final_text for j in read_journals(main)] == ["DONE: j1"]


def test_coverage_counts_non_object_lines_in_both_lanes(corpus):
    """Mutation caught: the main lane listing the file as ``load_raised``, the
    subagent lane raising out of ``coverage()``, or the subagent lane dropping
    its unparsable-line count on the floor (it was never reported)."""
    cfg, _main = corpus
    cov = tallyhouse.coverage(config=cfg, lanes=("main", "subagent"))
    assert (cov.main.seen, cov.main.parsed, cov.main.unparsable_lines) == (1, 1, 2)
    assert cov.main.failures_total == 0
    assert (cov.subagent.seen, cov.subagent.parsed, cov.subagent.unparsable_lines) == (1, 1, 1)


def test_grep_searches_a_session_holding_non_object_lines(corpus):
    """Mutation caught: the session landing in ``unreadable`` instead of being
    searched."""
    cfg, _main = corpus
    res = tallyhouse.grep("gamma release", config=cfg)
    assert res.unreadable == ()
    assert res.sessions_scanned == 1 and len(res.hits) == 1


@pytest.mark.parametrize("payload", ["[]", '"x"', "7"])
def test_a_run_record_or_meta_sidecar_that_is_not_an_object_is_skipped(corpus, payload: str):
    """Mutation caught: ``read_runs`` / ``read_agent_files`` calling ``.get``
    on a whole-file JSON value that is not an object."""
    cfg, main = corpus
    root = main.parent / SID
    _write_lines(root / "workflows" / "wf_bad.json", [payload])
    _write_lines(root / "subagents" / "agent-a1.meta.json", [payload])
    assert read_runs(main) == []
    runs = {r.agent_id: r for r in tallyhouse.subagents(SID, config=cfg)}
    assert runs["agent-a1"].name == "agent-a1"
