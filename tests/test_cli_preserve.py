"""The ``--preserved-root`` / ``--corpus-map`` options find the transcript of an
orphan in a backup."""
from __future__ import annotations

import io
import json
from pathlib import Path

from tallyhouse import errors
from tallyhouse.cli import main

SLUG = "-fake-home-alice-somewhere"
SID = "aaaaaaaa-0000-4000-8000-000000000001"


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    rc = main(argv, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def _rows(sid: str) -> str:
    user = {"type": "user", "message": {"role": "user", "content": "recover me"},
            "cwd": "/fake-home/alice/somewhere", "version": "2.1.200", "promptSource": "typed",
            "timestamp": "2026-01-01T00:00:00Z", "sessionId": sid}
    asst = {"type": "assistant", "message": {"role": "assistant",
                                             "content": [{"type": "text", "text": "recovered"}]},
            "timestamp": "2026-01-01T00:00:01Z", "sessionId": sid}
    return json.dumps(user) + "\n" + json.dumps(asst) + "\n"


def _build(tmp_path: Path):
    projects = tmp_path / "projects"
    (projects / SLUG / SID / "subagents").mkdir(parents=True)   # live orphan
    (projects / SLUG / SID / "subagents" / "agent-x.jsonl").write_text(
        json.dumps({"type": "user", "message": {"role": "user", "content": "b"},
                    "timestamp": "2026-01-01T00:00:00Z"}) + "\n", encoding="utf-8")
    backup = tmp_path / "backup" / SLUG
    backup.mkdir(parents=True)
    (backup / f"{SID}.jsonl").write_text(_rows(SID), encoding="utf-8")
    common = ["--projects-dir", str(projects),
              "--state-dir", str(tmp_path / "state"),
              "--projects-yaml", str(tmp_path / "state" / "projects.yaml")]
    return projects, backup, common


def test_records_without_preserved_root_shows_the_orphan_empty_main_lane(tmp_path: Path):
    _, _, common = _build(tmp_path)
    rc, out, _ = _run(["records", SID, "--json"] + common)
    assert rc == errors.EXIT_OK
    assert "recover me" not in out


def test_preserved_root_flag_recovers_the_parent(tmp_path: Path):
    _, backup, common = _build(tmp_path)
    rc, out, _ = _run(["records", SID, "--json", "--preserved-root", str(backup)] + common)
    assert rc == errors.EXIT_OK
    assert "recover me" in out


def test_corpus_map_flag_recovers_the_parent(tmp_path: Path):
    _projects, backup, common = _build(tmp_path)
    cmap = tmp_path / "session_corpus_map.json"
    cmap.write_text(json.dumps({
        "schema": "session_corpus_map/v1",
        "projects": {"somewhere": {"canonical": "somewhere", "aliases": [],
                                   "backup_locations": [str(backup)]}},
    }), encoding="utf-8")
    rc, out, _ = _run(["records", SID, "--json", "--corpus-map", str(cmap)] + common)
    assert rc == errors.EXIT_OK
    assert "recover me" in out


def test_sessions_orphans_flag_lists_a_recovered_session_as_non_orphan(tmp_path: Path):
    _, backup, common = _build(tmp_path)
    rc, out, _ = _run(
        ["sessions", "--orphans", "--json", "--preserved-root", str(backup)] + common
    )
    assert rc == errors.EXIT_OK
    rows = json.loads(out)["rows"]
    row = next(r for r in rows if r["session_id"] == SID)
    assert row["orphan"] is False
