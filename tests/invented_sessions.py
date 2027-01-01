"""Invented sessions in shapes that the shipped transcripts do not hold.

``conftest.py`` writes them once per run (the fixture ``invented``). Every text, id
and path is made up.
"""
from __future__ import annotations

import json
from pathlib import Path

PAD = "The sample index lists every note by date and by title. "


def _write(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _row(kind: str, second: int, version: str, content: object, **extra: object) -> dict:
    return {"type": kind, "version": version, "cwd": "/work/sample-project", "timestamp":
            f"2026-04-20T09:00:{second:02d}.000Z", "message": {"role": kind, "content": content}, **extra}


def _call(second: int, version: str, tid: str, name: str) -> dict:
    return _row("assistant", second, version, [{"type": "tool_use", "id": tid, "name": name, "input": {}}])


def _result(second: int, version: str, tid: str, *, error: bool = False) -> dict:
    return _row("user", second, version, [
        {"type": "tool_result", "tool_use_id": tid, "content": "sample output", "is_error": error}])


def long_session(root: Path) -> Path:
    """Three long prompts and three long replies in the older format (no ``promptSource``)."""
    v, rows = "2.1.119", []
    for n in range(3):
        s = n * 10
        rows += [_row("user", s, v, f"Part {n + 1}. " + PAD * 80 + "\n\n"),
                 _call(s + 1, v, f"b{n}", "Bash"), _result(s + 2, v, f"b{n}", error=n == 0),
                 _call(s + 3, v, f"r{n}", "Read"), _result(s + 4, v, f"r{n}"),
                 _row("assistant", s + 5, v, [{"type": "text", "text": f"Reply {n + 1}. " + PAD * 25}])]
    return _write(root / "long-session.jsonl", rows)


def headless_session(root: Path) -> Path:
    """A ``claude -p`` run with a long brief, a workflow of two agents, its journal and its run record."""
    v, stem = "2.1.201", root / "headless-session"
    path = _write(root / "headless-session.jsonl", [
        _row("user", 0, v, "# SAMPLE BRIEF\n" + PAD * 120, promptSource="sdk"),
        _call(1, v, "w1", "Workflow"), _result(2, v, "w1"),
        _row("user", 6, v, "<task-notification>\n<task-id>sample</task-id>\n</task-notification>", promptSource="sdk"),
        _row("assistant", 7, v, [{"type": "text", "text": "Both parts are read. " + PAD * 20}])])
    wf, journal = stem / "subagents" / "workflows" / "wf_sample", []
    for n, words in ((1, 28), (2, 13)):
        text = f"Part {n} is read. " + PAD * words
        agent = wf / f"agent-a{n}.jsonl"
        _write(agent, [_row("user", 2 + n, v, f"Read part {n}.", isSidechain=True),
                       _call(3 + n, v, "s1", "Read"), _result(4 + n, v, "s1"),
                       _row("assistant", 5 + n, v, [{"type": "text", "text": text}], isSidechain=True)])
        agent.with_suffix(".meta.json").write_text(json.dumps({"agentType": "workflow-subagent"}), encoding="utf-8")
        journal += [{"type": "started", "agentId": f"a{n}", "key": f"part-{n}"},
                    {"type": "result", "agentId": f"a{n}", "key": f"part-{n}", "result": text}]
    _write(wf / "journal.jsonl", journal)
    (stem / "workflows").mkdir()
    (stem / "workflows" / "wf_sample.json").write_text(json.dumps(
        {"runId": "wf_sample", "workflowName": "read-parts", "status": "completed", "agentCount": 2}), encoding="utf-8")
    return path


def abandoned_session(root: Path) -> Path:
    """Two prompts nobody answered, among records the CLI wrote (no assistant record at all)."""
    v = "2.1.227"
    caveat = "<local-command-caveat>Caveat: the messages below were made by the user. " + "x" * 100 + "</local-command-caveat>"
    effort = ("<command-name>/effort</command-name>\n<command-message>effort</command-message>\n"
              "<command-args>high</command-args>")
    return _write(root / "abandoned-session.jsonl", [
        _row("user", 0, v, caveat, isMeta=True), _row("user", 1, v, "please sort the sample notes"),
        _row("user", 2, v, effort), _row("user", 3, v, "are you there?"),
        _row("user", 4, v, caveat, isMeta=True), _row("user", 5, v, effort)])
