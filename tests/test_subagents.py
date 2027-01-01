"""What agents reported: from their own files, and from a workflow's journal.

  1. BOTH are read: agents started with the Agent tool write no journal.
  2. Run records live at `<sid>/workflows/`, a SIBLING of `subagents/`.
     Reading the wrong `workflows` dir yields nothing and looks like "no runs".
  3. `started` with no `result` is reported as INCOMPLETE.
  4. An agent's own file is preferred to its row in the journal.
"""
from __future__ import annotations

import json
from pathlib import Path

from tallyhouse.subagents import collect, read_runs


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _agent_transcript(root: Path, name: str, text: str, meta: dict | None = None) -> None:
    jl = root / "subagents" / f"agent-{name}.jsonl"
    _jsonl(jl, [
        {"type": "user", "message": {"content": "brief"}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}},
    ])
    if meta is not None:
        jl.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _session(tmp_path: Path) -> Path:
    """Returns the transcript path; the sibling dir is <stem>/."""
    t = tmp_path / "proj" / "sid1234.jsonl"
    t.parent.mkdir(parents=True, exist_ok=True)
    t.write_text("", encoding="utf-8")
    return t


# ── agents with a file of their own (the Agent tool) ─────────────────────────


def test_agent_files_are_recovered_with_their_meta(tmp_path):
    """An agent file with its .meta.json, and no journal at all."""
    t = _session(tmp_path)
    _agent_transcript(
        t.parent / t.stem, "writer-1",
        "STATUS: DONE_WITH_CONCERNS — report written",
        {"name": "writer-1", "description": "write the report",
         "agentType": "general-purpose", "model": "opus"},
    )
    got = collect(t)
    assert len(got) == 1
    assert got[0].name == "writer-1"
    assert got[0].status == "DONE_WITH_CONCERNS"
    assert got[0].model == "opus"
    assert got[0].lane == "agent_file"


def test_missing_meta_json_is_not_an_error(tmp_path):
    t = _session(tmp_path)
    _agent_transcript(t.parent / t.stem, "nameless", "STATUS: DONE")
    got = collect(t)
    assert len(got) == 1
    assert got[0].name == "agent-nameless"


def test_no_subagents_directory_returns_empty_not_error(tmp_path):
    assert collect(_session(tmp_path)) == []


# ── reports sent with SendMessage ────────────────────────────────────────────
#
# An agent that answers through SendMessage leaves only a short last text;
# the answer is in the call's `message`. `sent_messages` reads each payload as a
# known tool shape — never a summary of the body.


def test_sendmessage_payload_is_recovered_while_final_text_stays_the_signoff(tmp_path):
    t = _session(tmp_path)
    root = t.parent / t.stem
    report = "FINDINGS: the sample has three parts; " + "x" * 4000
    _jsonl(root / "subagents" / "agent-scout.jsonl", [
        {"type": "user", "message": {"content": "read the sample"}},
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "SendMessage",
             "input": {"to": "lead", "message": report}}]}},
        {"type": "assistant", "message": {"content": [
            {"type": "text", "text": "sent to the team lead"}]}},
    ])
    got = collect(t)
    assert len(got) == 1
    a = got[0]
    # the visible sign-off is unchanged — final_text is still the last prose
    assert a.final_text == "sent to the team lead"
    # ...and the real report is read from the tool-call payload
    assert a.sent_messages == [{"to": "lead", "message": report}]


def test_multiple_sendmessages_are_recovered_in_order(tmp_path):
    t = _session(tmp_path)
    _jsonl(t.parent / t.stem / "subagents" / "agent-multi.jsonl", [
        {"type": "user", "message": {"content": "brief"}},
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "SendMessage",
             "input": {"to": "lead", "message": "part one"}},
            {"type": "tool_use", "name": "Grep", "input": {"pattern": "x"}}]}},
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "SendMessage",
             "input": {"to": "peer", "message": "part two"}}]}},
        {"type": "assistant", "message": {"content": [
            {"type": "text", "text": "done"}]}},
    ])
    a = collect(t)[0]
    assert a.sent_messages == [
        {"to": "lead", "message": "part one"},
        {"to": "peer", "message": "part two"},
    ]


def test_agents_without_sendmessage_have_no_sent_messages(tmp_path):
    """The default: an agent that reported normally carries no sent_messages."""
    t = _session(tmp_path)
    _agent_transcript(t.parent / t.stem, "normal", "STATUS: DONE")
    assert collect(t)[0].sent_messages == []


# ── journals (the Workflow tool) ─────────────────────────────────────────────


def test_journal_result_is_the_return_value_with_no_join(tmp_path):
    t = _session(tmp_path)
    _jsonl(
        t.parent / t.stem / "subagents" / "workflows" / "wf_abc" / "journal.jsonl",
        [
            {"type": "started", "agentId": "a1", "key": "review:bugs"},
            {"type": "result", "agentId": "a1", "key": "review:bugs",
             "result": "STATUS: DONE — no bugs found"},
        ],
    )
    got = collect(t)
    assert len(got) == 1
    assert got[0].lane == "journal"
    assert "no bugs found" in got[0].final_text
    assert got[0].workflow == "wf_abc"


def test_started_without_result_is_a_first_class_incomplete(tmp_path):
    """Leaving them out hides an agent that failed."""
    t = _session(tmp_path)
    _jsonl(
        t.parent / t.stem / "subagents" / "workflows" / "wf_abc" / "journal.jsonl",
        [
            {"type": "started", "agentId": "a1", "key": "ran-ok"},
            {"type": "result", "agentId": "a1", "key": "ran-ok", "result": "fine"},
            {"type": "started", "agentId": "a2", "key": "never-reported"},
        ],
    )
    got = {a.name: a for a in collect(t)}
    assert got["never-reported"].incomplete is True
    assert got["never-reported"].status == "INCOMPLETE"
    assert got["ran-ok"].incomplete is False


def test_structured_result_leads_with_its_summary(tmp_path):
    t = _session(tmp_path)
    _jsonl(
        t.parent / t.stem / "subagents" / "workflows" / "wf_x" / "journal.jsonl",
        [{"type": "result", "agentId": "a1", "key": "k",
          "result": json.dumps({"summary": "the headline", "detail": "long body"})}],
    )
    got = collect(t)
    assert got[0].final_text.startswith("the headline")
    assert "long body" in got[0].final_text, "the full object must survive"


# ── the two folders called `workflows` ───────────────────────────────────────


def test_run_records_live_in_the_sibling_workflows_dir(tmp_path):
    """`<sid>/workflows/wf_*.json` — NOT `<sid>/subagents/workflows/`."""
    t = _session(tmp_path)
    run_dir = t.parent / t.stem / "workflows"
    run_dir.mkdir(parents=True)
    (run_dir / "wf_abcd.json").write_text(json.dumps({
        "runId": "wf_abcd", "workflowName": "sample-check", "status": "completed",
        "agentCount": 4, "durationMs": 60000, "totalTokens": 12000,
        "totalToolCalls": 20,
    }), encoding="utf-8")

    runs = read_runs(t)
    assert len(runs) == 1
    assert runs[0].workflow_name == "sample-check"
    assert runs[0].agent_count == 4
    assert runs[0].total_tokens == 12000


def test_run_record_reader_does_not_look_inside_subagents(tmp_path):
    """A journal under subagents/workflows/ must not be read as a run record."""
    t = _session(tmp_path)
    _jsonl(
        t.parent / t.stem / "subagents" / "workflows" / "wf_abc" / "journal.jsonl",
        [{"type": "result", "agentId": "a1", "key": "k", "result": "x"}],
    )
    assert read_runs(t) == []


# ── dedup ────────────────────────────────────────────────────────────────────


def test_named_agent_file_wins_over_its_journal_twin(tmp_path):
    """A Workflow writes each agent to BOTH paths; a naive union double-counts."""
    t = _session(tmp_path)
    text = "STATUS: DONE — the very same report text"
    _agent_transcript(t.parent / t.stem, "dup", text, {"name": "human-name"})
    _jsonl(
        t.parent / t.stem / "subagents" / "workflows" / "wf_z" / "journal.jsonl",
        [{"type": "result", "agentId": "a9", "key": "dup", "result": text}],
    )
    got = collect(t)
    assert len(got) == 1
    assert got[0].name == "human-name", "the lane carrying a human name must win"


def test_journal_twin_is_deduped_by_agent_id_even_when_its_text_differs(tmp_path):
    """The same agent is in both places with different text, so the id joins them: the
    agent file's last assistant text, and the journal's structured ``result``
    (summary-first).

    Mutation: dedup keyed on ``final_text[:160]`` instead of the agent id."""
    t = _session(tmp_path)
    _agent_transcript(
        t.parent / t.stem, "a9",
        "I have read all files. Writing the result.",
        {"name": "auditor"},
    )
    _jsonl(
        t.parent / t.stem / "subagents" / "workflows" / "wf_z" / "journal.jsonl",
        [{"type": "result", "agentId": "a9", "key": "audit",
          "result": json.dumps({"summary": "three stale copies", "detail": "…"})}],
    )
    got = collect(t)
    assert len(got) == 1, "the same agent in both lanes must be reported once"
    assert got[0].name == "auditor" and got[0].lane == "agent_file"


def test_incomplete_journal_row_is_dropped_when_its_agent_file_exists(tmp_path):
    """A ``started``-never-``result`` row is INCOMPLETE only when nothing else
    recovered the agent. When the agent file is on disk it IS the report, so the
    id join must drop the phantom INCOMPLETE rather than emit it alongside.

    Mutation: ``incomplete`` bypasses the id dedup (a started row whose agent
    file exists is reported as a second, INCOMPLETE run)."""
    t = _session(tmp_path)
    _agent_transcript(t.parent / t.stem, "a5", "STATUS: DONE — finished", {"name": "worker"})
    _jsonl(
        t.parent / t.stem / "subagents" / "workflows" / "wf_z" / "journal.jsonl",
        [{"type": "started", "agentId": "a5", "key": "worker"}],
    )
    got = collect(t)
    assert len(got) == 1
    assert got[0].incomplete is False and got[0].lane == "agent_file"
