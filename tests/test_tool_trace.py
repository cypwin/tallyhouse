"""``tool_trace()`` joins every tool call to its result, over the main transcript and
all agent files, and ``condense()`` never shows reasoning.

Each docstring names the mutation its test catches.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import ToolCall, ToolEvent, VoiceLane, condense, tool_trace


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _asst(*, thinking: str | None = None, text: str | None = None,
          calls: tuple[tuple[str, str, dict], ...] = (), ts: str | None = None) -> dict:
    """An assistant record: optional thinking, optional text, then tool_use
    blocks given as ``(id, name, input)``."""
    content: list[dict] = []
    if thinking is not None:
        content.append({"type": "thinking", "thinking": thinking})
    if text is not None:
        content.append({"type": "text", "text": text})
    for cid, name, inp in calls:
        content.append({"type": "tool_use", "id": cid, "name": name, "input": inp})
    rec: dict = {"type": "assistant", "message": {"role": "assistant", "content": content}}
    if ts:
        rec["timestamp"] = ts
    return rec


def _result(tool_use_id: str, text: str, *, is_error: bool = False) -> dict:
    block: dict = {"type": "tool_result", "tool_use_id": tool_use_id, "content": text}
    if is_error:
        block["is_error"] = True
    return {"type": "user", "message": {"role": "user", "content": [block]}}


def _user(text: str) -> dict:
    return {"type": "user", "message": {"role": "user", "content": text}}


# ── the join ─────────────────────────────────────────────────────────────────


def test_tool_trace_joins_each_call_to_its_outcome_by_tool_use_id(tmp_path: Path) -> None:
    """Mutation: join by position/adjacency instead of ``tool_use_id`` — which
    the interleaving here (two open calls, results out of order) would break."""
    p = _jsonl(tmp_path / "p" / "sid.jsonl", [
        _user("go"),
        _asst(calls=(("c1", "Read", {"file_path": "/a.py"}), ("c2", "Bash", {"command": "ls"}))),
        _result("c2", "a.py  b.py"),                 # c2's result arrives first
        _result("c1", "contents", is_error=True),    # c1's arrives second, and errored
    ])
    events = list(tool_trace(p))

    assert [e.call.name for e in events] == ["Read", "Bash"]
    by_id = {e.call.tool_use_id: e for e in events}
    assert by_id["c1"].result is not None and by_id["c1"].result.is_error is True
    assert by_id["c1"].result.text == "contents"
    assert by_id["c2"].result.is_error is False and by_id["c2"].result.text == "a.py  b.py"
    assert by_id["c2"].call.input == {"command": "ls"}
    assert all(e.lane is VoiceLane.MAIN and e.agent_id is None for e in events)


def test_tool_trace_result_is_none_when_the_call_has_no_outcome(tmp_path: Path) -> None:
    """Mutation: fabricate a result (e.g. reuse the previous one) instead of
    reporting ``None`` for a call whose ``tool_result`` is not on disk."""
    p = _jsonl(tmp_path / "p" / "sid.jsonl", [
        _user("go"),
        _asst(calls=(("c1", "Bash", {"command": "sleep 999"}),)),   # never returned
    ])
    (event,) = list(tool_trace(p))

    assert event.call.name == "Bash" and event.result is None


# ── the lanes ─────────────────────────────────────────────────────────────────


def test_tool_trace_tags_subagent_events_with_agent_id_and_lane(tmp_path: Path) -> None:
    """Mutation: the subagent lane is dropped, or its events are tagged as MAIN
    / with no agent id (so a call cannot be attributed to the agent that made
    it)."""
    root = tmp_path / "p" / "sid.jsonl"
    _jsonl(root, [_user("go"), _asst(calls=(("m1", "Read", {"file_path": "/x"}),)), _result("m1", "ok")])
    _jsonl(root.parent / "sid" / "subagents" / "agent-scout.jsonl", [
        _user("brief"),
        _asst(calls=(("s1", "Grep", {"pattern": "foo"}),)),
        _result("s1", "3 hits"),
    ])
    events = list(tool_trace(root))

    main = [e for e in events if e.lane is VoiceLane.MAIN]
    side = [e for e in events if e.lane is VoiceLane.SIDECHAIN]
    assert [e.call.name for e in main] == ["Read"] and main[0].agent_id is None
    assert [e.call.name for e in side] == ["Grep"]
    assert side[0].agent_id == "scout" and side[0].result.text == "3 hits"
    # Default is both lanes; opting out drops the sidechain.
    assert [e.call.name for e in tool_trace(root, subagent_lanes=False)] == ["Read"]


def test_tool_trace_covers_workflow_nested_agent_files(tmp_path: Path) -> None:
    """Mutation: the agent-file walk is not recursive, so
    ``subagents/workflows/wf_*/agent-*.jsonl`` fan-out agents contribute no
    calls."""
    root = tmp_path / "p" / "sid.jsonl"
    _jsonl(root, [_user("go"), _asst(text="dispatching")])
    _jsonl(root.parent / "sid" / "subagents" / "workflows" / "wf_1" / "agent-nested.jsonl", [
        _asst(calls=(("n1", "Bash", {"command": "pytest"}),)),
        _result("n1", "1 passed"),
    ])
    (event,) = list(tool_trace(root))

    assert event.lane is VoiceLane.SIDECHAIN and event.agent_id == "nested"
    assert event.call.name == "Bash" and event.result.text == "1 passed"


def test_tool_trace_joins_within_a_file_never_across_them(tmp_path: Path) -> None:
    """Mutation: results are indexed globally, so a subagent's call joins to a
    same-id ``tool_result`` in the PARENT (a subagent's result never lands in
    the parent — the id space is per file)."""
    root = tmp_path / "p" / "sid.jsonl"
    _jsonl(root, [_user("go"), _result("dup", "PARENT decoy")])   # decoy result, no call here
    _jsonl(root.parent / "sid" / "subagents" / "agent-a.jsonl", [
        _asst(calls=(("dup", "Read", {"file_path": "/y"}),)),      # same id, no result in this file
    ])
    (event,) = list(tool_trace(root))

    assert event.agent_id == "a" and event.call.tool_use_id == "dup"
    assert event.result is None, "must not borrow the parent's same-id result"


def test_tool_trace_on_an_orphan_has_no_main_lane_events(tmp_path: Path) -> None:
    """Mutation: an orphan (no parent .jsonl) still tries to read a main lane,
    or yields nothing at all instead of the agent-file trace."""
    root = tmp_path / "p" / "orphan-sid"
    _jsonl(root / "subagents" / "agent-lone.jsonl", [
        _asst(calls=(("o1", "Bash", {"command": "id"}),)),
        _result("o1", "uid=1000"),
    ])
    events = list(tool_trace(root))

    assert [e.lane for e in events] == [VoiceLane.SIDECHAIN]
    assert events[0].agent_id == "lone" and events[0].result.text == "uid=1000"


def test_tool_trace_is_lazy(tmp_path: Path) -> None:
    """Mutation: eager ``list`` return. Declared ``Iterator`` — a generator."""
    p = _jsonl(tmp_path / "p" / "sid.jsonl", [_user("hi")])
    assert inspect.isgenerator(tool_trace(p))


# ── reasoning is never shown ─────────────────────────────────────────────────


def test_condense_text_never_contains_a_records_thinking(tmp_path: Path) -> None:
    """``condense()`` never shows reasoning, even though ``Record.thinking`` holds it.

    Mutation: a span built from ``thinking_of`` / a record's raw content that
    includes thinking blocks."""
    reasoning = "REASONING that must never reach the prompt"
    p = _jsonl(tmp_path / "p" / "sid.jsonl", [
        _user("do the thing"),
        _asst(thinking=reasoning, text="Done — here is the visible answer.", ts="2026-08-21T10:00:00Z"),
    ])

    c = condense(p)
    recs = list(tallyhouse.records(p))

    assert any(r.thinking == reasoning for r in recs), "the fixture must carry thinking"
    assert reasoning not in c.text
    assert "visible answer" in c.text                 # the utterance still renders
    # And thinking never entered the voice census either.
    assert "thinking" not in tallyhouse.voice_census(p)


# ── exported, frozen ──────────────────────────────────────────────────────────


def test_tool_trace_surface_is_exported_and_frozen() -> None:
    """Mutation: ``tool_trace`` / ``ToolCall`` / ``ToolEvent`` left off
    ``__all__``, or a value object left mutable."""
    import dataclasses

    for name in ("tool_trace", "ToolCall", "ToolEvent"):
        assert name in tallyhouse.__all__, name
    assert inspect.isfunction(tallyhouse.tool_trace)

    call = ToolCall(name="Read", input={"file_path": "/x"}, tool_use_id="c1")
    event = ToolEvent(call=call, result=None, record_index=1, timestamp=None,
                      lane=VoiceLane.MAIN, agent_id=None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        event.agent_id = "x"  # type: ignore[misc]
