"""An agent folder that cannot be listed raises, instead of giving fewer files.

``Path.rglob`` swallows the ``PermissionError`` of a folder it cannot list
(verified on Python 3.12), and some versions' ``Path.is_dir()`` answer False
for a folder they may not stat, so neither may be used here.

Library readers raise the ``OSError``; grep names the session in
``unreadable``; coverage scans what it can and counts each folder it could not
list. Skipped as root, who can list a mode-0 folder.

Every record is synthetic; shapes mirror CLI 2.1.302, text is invented.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import Voice, errors, fold
from tallyhouse.cli import main
from tallyhouse.config import config as make_config

pytestmark = pytest.mark.skipif(os.geteuid() == 0, reason="root lists a mode-0 folder")

SID = "ffffffff-0000-4000-8000-000000000006"
CWD = "/fake-home/zeta"
SLUG = "-fake-home-zeta"
NEEDLE = "zeta beacon"


def _line(**kw: object) -> str:
    rec = {"sessionId": SID, "cwd": CWD, "version": "2.1.302",
           "timestamp": "2026-12-14T10:00:00.000Z"}
    rec.update(kw)
    return json.dumps(rec) + "\n"


def _agent_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _line(type="user", uuid="s-1", isSidechain=True,
              message={"role": "user", "content": f"brief: find the {NEEDLE}"})
        + _line(type="assistant", uuid="s-2", isSidechain=True,
                message={"role": "assistant", "content": [{"type": "text", "text": text}]}),
        encoding="utf-8")


@pytest.fixture
def corpus(tmp_path: Path):
    projects = tmp_path / "projects"
    main_file = projects / SLUG / f"{SID}.jsonl"
    main_file.parent.mkdir(parents=True)
    main_file.write_text(
        _line(type="user", uuid="u-1", promptSource="typed", origin={"kind": "human"},
              message={"role": "user", "content": "fan out the zeta search"})
        + _line(type="assistant", uuid="a-2",
                message={"role": "assistant", "content": [{"type": "text", "text": "Done."}]}),
        encoding="utf-8")
    sub = projects / SLUG / SID / "subagents"
    _agent_file(sub / "agent-readable.jsonl", f"DONE: the {NEEDLE} is in lane one")
    _agent_file(sub / "workflows" / "wf_1" / "agent-hidden.jsonl",
                f"DONE: the {NEEDLE} is in lane two")
    cfg = make_config(projects_dir=projects, state_dir=tmp_path / "state",
                      projects_yaml=tmp_path / "state" / "projects.yaml")
    fold.clear_cache()
    locked: list[Path] = []

    def lock(p: Path) -> None:
        p.chmod(0)
        locked.append(p)

    yield cfg, sub, lock
    for p in reversed(locked):
        p.chmod(0o755)
    fold.clear_cache()


@pytest.fixture(params=["inner-folder", "subagents-folder"])
def locked(request, corpus):
    """Either one mode-0 folder inside subagents/, or subagents/ itself."""
    cfg, sub, lock = corpus
    lock(sub / "workflows" / "wf_1" if request.param == "inner-folder" else sub)
    return cfg, request.param


def test_the_readable_baseline_reads_both_agent_files(corpus):
    """Known positive: with nothing locked both agent files are read, so a
    shorter list under a lock is the lock's doing."""
    cfg, _sub, _lock = corpus
    assert len(list(tallyhouse.subagents(SID, config=cfg))) == 2
    assert len(list(tallyhouse.records(SID, config=cfg, subagent_lanes=True))) == 6
    res = tallyhouse.grep(NEEDLE, voices=Voice.SUBAGENT, config=cfg)
    assert res.sessions_scanned == 1 and len(res.hits) == 4  # brief + report, per file


@pytest.mark.parametrize("call", [
    lambda cfg: list(tallyhouse.records(SID, config=cfg, subagent_lanes=True)),
    lambda cfg: list(tallyhouse.subagents(SID, config=cfg)),
    lambda cfg: tallyhouse.condense(SID, config=cfg),
    lambda cfg: tallyhouse.voice_census(SID, config=cfg, subagent_lanes=True),
    lambda cfg: list(tallyhouse.tool_trace(SID, config=cfg)),
    lambda cfg: tallyhouse.tool_errors(SID, config=cfg),
], ids=["records", "subagents", "condense", "voice_census", "tool_trace", "tool_errors"])
def test_a_reader_of_the_subagent_lane_raises_instead_of_going_short(locked, call):
    """Mutation caught: listing agent files with ``rglob`` (or probing with
    ``Path.is_dir``), which turns an unlistable folder into fewer files."""
    cfg, _where = locked
    with pytest.raises(PermissionError):
        call(cfg)


def test_the_main_lane_alone_still_reads(locked):
    """The lock is the subagent lane's problem only: a main-lane read never
    lists subagents/."""
    cfg, _where = locked
    assert [r.text for r in tallyhouse.records(SID, config=cfg)] == ["fan out the zeta search", "Done."]


def test_grep_names_the_session_it_could_not_search(locked):
    """Mutation caught: grep's subagent search reporting a confident 0 (or
    one hit) for a session whose agent files it could not all list."""
    cfg, _where = locked
    res = tallyhouse.grep(NEEDLE, voices=Voice.SUBAGENT, config=cfg)
    assert [sid for sid, _ in res.unreadable] == [SID]
    assert res.unreadable[0][1].startswith("PermissionError")
    assert res.hits == () and res.sessions_scanned == 0


def test_coverage_counts_the_folder_it_could_not_list_and_scans_the_rest(locked):
    """Mutation caught: coverage's subagent lane raising out of the whole
    scan, or skipping the folder with no trace."""
    cfg, where = locked
    cov = tallyhouse.coverage(config=cfg, lanes=("main", "subagent"))
    assert cov.subagent.unlisted_dirs == 1
    assert [f.reason for f in cov.subagent.failures] == ["unlisted_dir"]
    expected_seen = 1 if where == "inner-folder" else 0
    assert (cov.subagent.seen, cov.subagent.parsed) == (expected_seen, expected_seen)


def test_cli_coverage_warns_about_a_folder_it_could_not_list(locked):
    cfg, _where = locked
    out = io.StringIO()
    argv = ["coverage", "--projects-dir", str(cfg.projects_dir), "--state-dir", str(cfg.state_dir),
            "--projects-yaml", str(cfg.projects_yaml)]
    assert main(argv, stdout=out, stderr=io.StringIO()) == errors.EXIT_OK
    assert "WARN subagent: 1 folder could not be listed" in out.getvalue()
    out = io.StringIO()
    assert main([*argv, "--json"], stdout=out, stderr=io.StringIO()) == errors.EXIT_OK
    assert json.loads(out.getvalue())["subagent"]["unlisted_dirs"] == 1
