"""A session recovered from a backup reads its agent output from the backup and from
the live folder. The live copy wins.

A recovered session has two folders that hold its sidecars: the backup copy
beside the recovered parent, and the live orphan root under ``projects_dir``
whose ``subagents/`` survived. They are merged in one place, by path within the
folder; a preserve root is an older copy by definition.

Every record is synthetic; shapes mirror CLI 2.1.302, text is invented.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import Voice, fold
from tallyhouse.config import config as make_config

SLUG = "-fake-home-eta"
CWD = "/fake-home/eta"
SID = "eeeeeeee-0000-4000-8000-000000000007"
LIVE_ONLY = "live-only beacon"
OLD = datetime(2026, 1, 2, tzinfo=timezone.utc).timestamp()
NEW = datetime(2026, 12, 14, tzinfo=timezone.utc).timestamp()


def _line(**kw: object) -> str:
    rec = {"sessionId": SID, "cwd": CWD, "version": "2.1.302",
           "timestamp": "2026-12-14T10:00:00.000Z", "isSidechain": True}
    rec.update(kw)
    return json.dumps(rec) + "\n"


def _brief(text: str) -> str:
    return _line(type="user", uuid="s-u", message={"role": "user", "content": text})


def _report(text: str, *, tool: bool = False) -> str:
    blocks: list[dict] = [{"type": "text", "text": text}]
    if tool:
        blocks.append({"type": "tool_use", "id": "toolu_live", "name": "Bash",
                       "input": {"command": "ls"}})
    return _line(type="assistant", uuid="s-a", message={"role": "assistant", "content": blocks})


def _write(path: Path, body: str, mtime: float = OLD) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    os.utime(path, (mtime, mtime))


@pytest.fixture
def corpus(tmp_path: Path):
    projects = tmp_path / "projects"
    live = projects / SLUG / SID                          # the live orphan root
    backup_slug = tmp_path / "backup" / SLUG
    backup = backup_slug / SID                            # the backup's own root

    _write(backup_slug / f"{SID}.jsonl",
           _line(type="user", uuid="u-1", isSidechain=False, promptSource="typed",
                 origin={"kind": "human"}, message={"role": "user", "content": "fan out"})
           + _line(type="assistant", uuid="a-2", isSidechain=False,
                   message={"role": "assistant", "content": [{"type": "text", "text": "ok"}]}))

    # only beside the live orphan: an agent file, a journal-only agent, a run record
    _write(live / "subagents" / "agent-live.jsonl",
           _brief(f"find the {LIVE_ONLY}") + _report("DONE: live", tool=True), NEW)
    _write(live / "subagents" / "workflows" / "wf_9" / "journal.jsonl",
           json.dumps({"type": "started", "agentId": "j9", "key": "lane-j9"}) + "\n"
           + json.dumps({"type": "result", "agentId": "j9", "key": "lane-j9",
                         "result": "DONE: j9"}) + "\n")
    _write(live / "workflows" / "wf_9.json",
           json.dumps({"runId": "wf_9", "workflowName": "eta-fanout", "agentCount": 1}))
    # only in the backup copy
    _write(backup / "subagents" / "agent-backup.jsonl", _brief("backup brief") + _report("DONE: b"))
    # in both: the live copy is longer (it kept writing after the backup)
    _write(backup / "subagents" / "agent-both.jsonl", _brief("both brief") + _report("partial"))
    _write(live / "subagents" / "agent-both.jsonl",
           _brief("both brief") + _report("partial") + _report("DONE: both, final"))

    def cfg(*, recover: bool = True):
        return make_config(projects_dir=projects, state_dir=tmp_path / "state",
                           projects_yaml=tmp_path / "state" / "projects.yaml",
                           preserve_roots=[backup_slug] if recover else None)

    fold.clear_cache()
    yield cfg, live
    fold.clear_cache()


def _entries(cfg, live: Path) -> dict[str, object]:
    """Every way a caller can name the recovered session."""
    [ref] = list(tallyhouse.sessions(config=cfg, include_orphans=True))
    assert ref.orphan is False                     # recovered, not an orphan
    return {"id": SID, "id-prefix": SID[:8], "ref": ref, "orphan-dir": live}


@pytest.mark.parametrize("how", ["id", "id-prefix", "ref", "orphan-dir"])
def test_subagents_merge_both_homes(corpus, how: str):
    """Mutation caught: resolving a recovered session to the backup root
    alone (the live-only agent, journal agent and run record vanish), or
    keeping the shorter copy of an agent file held in both homes."""
    make, live = corpus
    cfg = make()
    runs = {r.agent_id: r for r in tallyhouse.subagents(_entries(cfg, live)[how], config=cfg)}
    assert set(runs) == {"agent-backup", "agent-both", "agent-live", "j9"}
    assert runs["agent-both"].final_text == "DONE: both, final"
    assert runs["agent-both"].records == 3
    assert runs["j9"].run is not None and runs["j9"].run.workflow_name == "eta-fanout"


@pytest.mark.parametrize("how", ["id", "ref", "orphan-dir"])
def test_record_readers_merge_both_homes(corpus, how: str):
    make, live = corpus
    cfg = make()
    session = _entries(cfg, live)[how]
    recs = list(tallyhouse.records(session, config=cfg, subagent_lanes=True))
    assert len(recs) == 2 + 2 + 3 + 2             # main, backup, both (live copy), live
    assert [r.index for r in recs] == list(range(1, len(recs) + 1))
    census = tallyhouse.voice_census(session, config=cfg, subagent_lanes=True)
    assert sum(census.values()) == len(recs)
    trace = list(tallyhouse.tool_trace(session, config=cfg))
    assert [e.agent_id for e in trace] == ["live"]
    assert tallyhouse.condense(session, config=cfg).agents == 4


def test_grep_finds_text_that_survives_only_beside_the_live_orphan(corpus):
    """Mutation caught: the subagent search reading the backup's agent files
    only, and reporting a confident 0 for the live-only text."""
    make, _live = corpus
    res = tallyhouse.grep(LIVE_ONLY, voices=Voice.SUBAGENT, config=make())
    assert res.sessions_scanned == 1
    assert [h.session_id for h in res.hits] == [SID]


def test_grep_since_watches_the_live_orphans_agent_files_too(corpus):
    """Mutation caught: the freshness skip looking only at the backup copy,
    whose files are all old, and skipping the session unopened."""
    make, _live = corpus
    res = tallyhouse.grep(LIVE_ONLY, voices=Voice.SUBAGENT, since="2026-12-01", config=make())
    assert res.sessions_skipped == 0 and len(res.hits) == 1


def test_without_preserve_roots_the_orphan_reads_its_own_root_only(corpus):
    """The default is unchanged: no preserve root, no backup files."""
    make, _live = corpus
    cfg = make(recover=False)
    [ref] = list(tallyhouse.sessions(config=cfg, include_orphans=True))
    assert ref.orphan is True
    runs = {r.agent_id for r in tallyhouse.subagents(ref, config=cfg)}
    assert runs == {"agent-both", "agent-live", "j9"}


def test_the_live_copy_of_a_rewritten_run_record_wins(corpus):
    """Mutation caught: "larger copy wins". A run record is rewritten as the
    run goes, so a backup taken mid-run can be the LARGER copy; the live
    folder holds the final one, and a preserve root is an older copy by
    definition."""
    make, live = corpus
    backup_root = make().preserve_roots[0] / SID
    _write(backup_root / "workflows" / "wf_9.json", json.dumps({
        "runId": "wf_9", "workflowName": "eta-fanout", "status": "running",
        "summary": "partial " * 40}))
    _write(live / "workflows" / "wf_9.json", json.dumps({
        "runId": "wf_9", "workflowName": "eta-fanout", "status": "completed"}))
    runs = {r.agent_id: r for r in tallyhouse.subagents(SID, config=make())}
    assert runs["j9"].run is not None and runs["j9"].run.status == "completed"


def test_a_meta_sidecar_held_only_beside_the_other_copy_is_kept(corpus):
    """Mutation caught: reading ``.meta.json`` only beside the winning agent
    file, so a name held by the other home is lost."""
    make, _live = corpus
    backup_root = make().preserve_roots[0] / SID
    _write(backup_root / "subagents" / "agent-both.meta.json",
           json.dumps({"name": "both-helper", "model": "claude-x"}))
    runs = {r.agent_id: r for r in tallyhouse.subagents(SID, config=make())}
    assert (runs["agent-both"].name, runs["agent-both"].model) == ("both-helper", "claude-x")
    assert runs["agent-both"].final_text == "DONE: both, final"
