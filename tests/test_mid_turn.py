"""Messages the user types while Claude works.

Such a message never becomes a
``user`` record. The CLI writes it as a ``queue-operation`` enqueue, a
``queue-operation`` remove (``reason: absorbed_mid_turn`` at 2.1.302), ONE
``attachment`` of type ``queued_command`` carrying the raw text in
``attachment.prompt``, and — from 2.1.302 — an ``api-request-blob`` holding the
API payload with the CLI's wrapper ("The user sent a new message while you
were working: …").

The attachment is the canonical carrier: it exists at every CLI generation
(origin-less before ~2.1.237, ``origin: {"kind": "human"}`` after,
``humanTurn: true`` at 2.1.302). The queue-operation and blob copies are
bookkeeping and must stay unvoiced, or the message counts three times.

Every record below is synthetic; the shapes mirror 2.1.302 records key for key,
the text is invented.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tallyhouse import Voice, condense, pauses, records, voice_census
from tallyhouse.voice import Lane, classify

V = "2.1.302"
SID = "00000000-0000-4000-8000-0000000000ab"
WRAP = (
    "<system-reminder>\nThe user sent a new message while you were working:\n{}\n\n"
    "IMPORTANT: After completing your current task, you MUST address the user's message above. "
    "Do not ignore it.\n</system-reminder>"
)
MID = "btw, the sample widget should be blue rather than green"


def _base(**kw: object) -> dict:
    rec = {"parentUuid": None, "isSidechain": False, "userType": "external", "entrypoint": "cli",
           "cwd": "/work/demo", "sessionId": SID, "version": V, "gitBranch": "main"}
    rec.update(kw)
    return rec


def typed(text: str, n: int) -> dict:
    return _base(type="user", uuid=f"u-{n}", promptId=f"p-{n}",
                 message={"role": "user", "content": text},
                 origin={"kind": "human"}, promptSource="typed",
                 timestamp=f"2026-11-18T10:{n:02d}:00.000Z")


def assistant(n: int, *, text: str | None = None, tool: str | None = None) -> dict:
    content: list[dict] = []
    if text is not None:
        content.append({"type": "text", "text": text})
    if tool is not None:
        content.append({"type": "tool_use", "id": f"toolu_{n}", "name": tool,
                        "input": {"command": "ls"}})
    return _base(type="assistant", uuid=f"a-{n}", timestamp=f"2026-11-18T10:{n:02d}:10.000Z",
                 message={"role": "assistant", "type": "message", "model": "claude-x",
                          "content": content,
                          "stop_reason": "tool_use" if tool else "end_turn"})


def tool_result(n: int) -> dict:
    return _base(type="user", uuid=f"r-{n}", timestamp=f"2026-11-18T10:{n:02d}:20.000Z",
                 message={"role": "user", "content": [
                     {"type": "tool_result", "tool_use_id": f"toolu_{n}", "content": "ok"}]})


def enqueue(text: str) -> dict:
    return {"type": "queue-operation", "operation": "enqueue", "sessionId": SID,
            "timestamp": "2026-11-18T10:30:00.000Z", "content": text}


def remove(text: str) -> dict:
    return {"type": "queue-operation", "operation": "remove", "sessionId": SID,
            "timestamp": "2026-11-18T10:30:05.000Z", "content": text,
            "reason": "absorbed_mid_turn", "commandUuid": "c-1", "deliveryId": "d-1"}


def queued(prompt: object, *, origin: dict | None = {"kind": "human"},  # noqa: B006
           mode: str = "prompt", **att_extra: object) -> dict:
    att: dict = {"type": "queued_command", "prompt": prompt, "commandMode": mode,
                 "source_uuid": "c-1", "delivery_id": "d-1",
                 "timestamp": "2026-11-18T10:30:00.000Z", "humanTurn": True}
    if origin is not None:
        att["origin"] = origin
    att.update(att_extra)
    text = prompt if isinstance(prompt, str) else ""
    return _base(type="attachment", uuid="q-1", timestamp="2026-11-18T10:30:05.000Z",
                 attachment=att, rendered=[{"content": WRAP.format(text)}],
                 renderedRole="system")


def blob(text: str) -> dict:
    return {"type": "api-request-blob", "sessionId": SID, "hash": "f" * 64,
            "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_2", "content": "ok"},
                {"type": "text", "text": WRAP.format(text)}]}}


def api_request() -> dict:
    return {"type": "api-request", "sessionId": SID, "id": "req-1", "version": V,
            "timestamp": "2026-11-18T10:30:06.000Z", "querySource": "repl_main_thread",
            "shapeHash": "e" * 64, "params": {"model": "claude-x", "max_tokens": 1000},
            "keep": 3, "tail": ["f" * 64], "cacheControl": [], "requestDigest": "d" * 64}


def interrupt(n: int) -> dict:
    return _base(type="user", uuid=f"i-{n}", timestamp=f"2026-11-18T10:{n:02d}:40.000Z",
                 interruptedMessageId="msg-x",
                 message={"role": "user", "content": [
                     {"type": "text", "text": "[Request interrupted by user]"}]})


def _write(tmp_path: Path, rows: list[dict]) -> Path:
    p = tmp_path / f"{SID}.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def _mid_turn_session(tmp_path: Path) -> Path:
    """One pause; the user adds a remark while Claude's tool call runs."""
    return _write(tmp_path, [
        typed("please list the files", 1),
        assistant(2, tool="Bash"),
        enqueue(MID),
        tool_result(2),
        remove(MID),
        queued(MID),
        blob(MID),
        api_request(),
        assistant(3, text="Listed. And noted: blue it is."),
    ])


# ── the classifier, one record at a time ─────────────────────────────────────


def test_a_human_queued_command_is_human_on_the_main_lane():
    assert classify(queued(MID), lane=Lane.MAIN, trust_prompt_source=True) is Voice.HUMAN
    assert classify(queued(MID), lane=Lane.MAIN, trust_prompt_source=False) is Voice.HUMAN


def test_an_origin_less_queued_prompt_from_an_older_cli_is_human():
    """Before origin existed (~2.1.237) a queued prompt carried no origin at all."""
    rec = queued(MID, origin=None)
    rec["attachment"].pop("humanTurn")
    assert classify(rec, lane=Lane.MAIN, trust_prompt_source=False) is Voice.HUMAN


@pytest.mark.parametrize("rec", [
    queued("<task-notification>\n<task-id>x</task-id>", origin={"kind": "task-notification"},
           mode="task-notification"),
    queued("<agent-message from=\"a1\">done</agent-message>", origin={"kind": "peer", "from": "a1"},
           isMeta=True),
    queued("a peer note with no meta flag", origin={"kind": "peer", "from": "a1"}),
    queued("meta-flagged human-origin", isMeta=True),
], ids=["task-notification", "peer-meta", "peer", "meta"])
def test_machine_queued_commands_are_not_the_user(rec):
    assert classify(rec, lane=Lane.MAIN, trust_prompt_source=True) is not Voice.HUMAN


def test_a_queued_command_read_from_a_subagent_side_file_is_not_the_user():
    assert classify(queued(MID), lane=Lane.SIDECHAIN, trust_prompt_source=False) is not Voice.HUMAN


@pytest.mark.parametrize("rec", [enqueue(MID), remove(MID), blob(MID), api_request()],
                         ids=["enqueue", "remove", "blob", "api-request"])
def test_the_bookkeeping_copies_stay_unvoiced(rec):
    """Three copies of one message: only the attachment may speak."""
    assert classify(rec, lane=Lane.MAIN, trust_prompt_source=True) is None


# ── the accessors, a whole session at a time ─────────────────────────────────


def test_records_surfaces_the_mid_turn_message_once_with_its_raw_text(tmp_path: Path):
    path = _mid_turn_session(tmp_path)
    human = [r for r in records(path) if r.voice is Voice.HUMAN]
    assert [r.text for r in human] == ["please list the files", MID]
    mid = human[1]
    assert mid.type == "attachment"
    assert mid.is_mid_turn and not human[0].is_mid_turn
    assert "while you were working" not in mid.text, "the CLI's wrapper is not the user's text"


def test_voice_census_agrees_with_records_and_counts_the_message_once(tmp_path: Path):
    path = _mid_turn_session(tmp_path)
    census = voice_census(path)
    assert census["human"] == 2
    by_records: dict[str, int] = {}
    for r in records(path):
        k = r.voice.value if r.voice is not None else "none"
        by_records[k] = by_records.get(k, 0) + 1
    assert census == dict(sorted(by_records.items()))


def test_a_mid_turn_message_does_not_start_a_pause(tmp_path: Path):
    """Claude absorbed it inside the running turn; there was no pause."""
    ps = list(pauses(_mid_turn_session(tmp_path)))
    assert len(ps) == 1


def test_a_list_shaped_prompt_yields_its_text_blocks(tmp_path: Path):
    """A prompt can be a list of blocks (text + image)."""
    prompt = [{"type": "text", "text": MID},
              {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}]
    path = _write(tmp_path, [typed("go", 1), assistant(2, tool="Bash"), tool_result(2),
                             queued(prompt), assistant(3, text="done")])
    human = [r.text for r in records(path) if r.voice is Voice.HUMAN]
    assert human == ["go", MID]


def test_an_interrupt_redelivery_is_counted_once(tmp_path: Path):
    """Interrupting a turn hands the queued message back to the prompt box; the
    user submits it again and the same words arrive twice — once mid-turn,
    once typed. The typed copy is the one that starts a pause, so it stays."""
    path = _write(tmp_path, [
        typed("start the build", 1),
        assistant(2, tool="Bash"),
        tool_result(2),
        queued(MID),
        interrupt(3),
        typed(MID, 4),
        assistant(5, text="Switching to blue."),
    ])
    human = [r for r in records(path) if r.voice is Voice.HUMAN]
    assert [r.text for r in human] == ["start the build", MID]
    assert not human[1].is_mid_turn
    assert voice_census(path)["human"] == 2


def test_an_echo_without_an_interrupt_is_two_messages(tmp_path: Path):
    """The same words twice with no interrupt between are two acts, not a
    redelivery: the echo rule must not swallow a genuine repeat."""
    path = _write(tmp_path, [
        typed("yes", 1), assistant(2, tool="Bash"), tool_result(2),
        queued("yes"), assistant(3, text="ok"),
    ])
    assert voice_census(path)["human"] == 2


def test_condense_renders_the_mid_turn_line_as_human(tmp_path: Path):
    c = condense(_mid_turn_session(tmp_path))
    assert any(MID in line and "HUMAN" in line for line in c.text.splitlines()), c.text
    assert c.census["human"].emitted_records == 2
