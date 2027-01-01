"""Write ``_fixtures/transcripts/09-cli-2-1-302-mid-turn.jsonl``.

One invented transcript with the record shapes of CLI 2.1.302: every text value,
id, hash and path is made up here.

Deterministic: running this twice writes the same bytes. The file is frozen: run
this only to change it on purpose, then recompute the manifest entry with
``tallyhouse.selftest.facts()``. The test suite never runs it.

    python tests/fixtures/make_fixture_09.py
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = (Path(__file__).resolve().parents[2] / "src" / "tallyhouse" / "_fixtures"
       / "transcripts" / "09-cli-2-1-302-mid-turn.jsonl")

V = "2.1.302"
SID = "09090909-0000-4000-8000-000000000302"
CWD = "/work/sample-project"
WRAP = (
    "<system-reminder>\nThe user sent a new message while you were working:\n{}\n\n"
    "This is how Claude Code surfaces messages the user sends mid-turn.\n</system-reminder>"
)

P1 = "please tidy the notes folder in this sample project"
MID = "btw, keep the README untouched while you tidy"
P2 = "now rename the draft files to the dated convention"
ECHO = "actually, stop and only list them first"

_n = 0


def _uid(prefix: str) -> str:
    global _n
    _n += 1
    return f"{prefix}{_n:04d}-0000-4000-8000-000000000000"


def _ts(sec: int) -> str:
    return f"2026-11-18T09:{sec // 60:02d}:{sec % 60:02d}.000Z"


def _env(**kw: object) -> dict:
    rec: dict = {"parentUuid": None, "isSidechain": False}
    rec.update(kw)
    rec.update({"userType": "external", "entrypoint": "cli", "cwd": CWD,
                "sessionId": SID, "version": V, "gitBranch": "main"})
    return rec


def typed(text: str, sec: int, idx: int) -> dict:
    return _env(promptId=_uid("p"), type="user", message={"role": "user", "content": text},
                uuid=_uid("u"), timestamp=_ts(sec), permissionMode="auto",
                origin={"kind": "human"}, promptSource="typed", turnOrigin="human",
                turnPosition={"promptIndex": idx, "turnIndex": idx})


def assistant(sec: int, block: dict, stop: str) -> dict:
    return _env(message={"model": "claude-sample", "id": _uid("msg_"), "type": "message",
                         "role": "assistant", "content": [block], "stop_reason": stop,
                         "stop_sequence": None,
                         "usage": {"input_tokens": 2, "output_tokens": 40}},
                type="assistant", uuid=_uid("a"), timestamp=_ts(sec))


def tool_use(sec: int, tid: str, command: str) -> dict:
    return assistant(sec, {"type": "tool_use", "id": tid, "name": "Bash",
                           "input": {"command": command, "description": "sample step"}},
                     "tool_use")


def text(sec: int, body: str) -> dict:
    return assistant(sec, {"type": "text", "text": body}, "end_turn")


def tool_result(sec: int, tid: str, out: str) -> dict:
    return _env(promptId=_uid("p"), type="user",
                message={"role": "user", "content": [
                    {"type": "tool_result", "content": out, "is_error": False, "tool_use_id": tid}]},
                uuid=_uid("r"), timestamp=_ts(sec),
                toolUseResult={"stdout": out, "stderr": "", "interrupted": False})


def interrupt(sec: int) -> dict:
    return _env(promptId=_uid("p"), type="user",
                message={"role": "user", "content": [
                    {"type": "text", "text": "[Request interrupted by user]"}]},
                uuid=_uid("i"), timestamp=_ts(sec), interruptedMessageId=_uid("msg_"))


def enqueue(sec: int, content: str) -> dict:
    return {"type": "queue-operation", "operation": "enqueue", "timestamp": _ts(sec),
            "sessionId": SID, "content": content}


def remove(sec: int, content: str, cmd: str, delivery: str) -> dict:
    return {"type": "queue-operation", "operation": "remove", "timestamp": _ts(sec),
            "sessionId": SID, "content": content, "reason": "absorbed_mid_turn",
            "commandUuid": cmd, "deliveryId": delivery}


def queued(sec: int, prompt: str, cmd: str, delivery: str, *, origin: dict,
           mode: str = "prompt", rendered: str, **extra: object) -> dict:
    att: dict = {"type": "queued_command", "prompt": prompt, "source_uuid": cmd,
                 "delivery_id": delivery, "commandMode": mode, "origin": origin,
                 "timestamp": _ts(sec)}
    att.update(extra)
    return _env(attachment=att, type="attachment", uuid=_uid("q"), timestamp=_ts(sec),
                rendered=[{"content": rendered}], renderedRole="system", session_id=SID)


def reminder(sec: int) -> dict:
    return _env(attachment={"type": "total_tokens_reminder", "text": "sample token reminder"},
                type="attachment", uuid=_uid("t"), timestamp=_ts(sec),
                rendered=[{"content": "<system-reminder>sample token reminder</system-reminder>"}],
                renderedRole="system")


def blob(n: int, role: str, content: list[dict]) -> dict:
    return {"type": "api-request-blob", "sessionId": SID, "hash": f"{n:064x}",
            "message": {"role": role, "content": content}}


def api_request(sec: int, tail: list[int], keep: int) -> dict:
    return {"type": "api-request", "sessionId": SID, "id": _uid("req"), "timestamp": _ts(sec),
            "version": V, "querySource": "repl_main_thread", "shapeHash": "a" * 64,
            "params": {"model": "claude-sample", "max_tokens": 1000,
                       "thinking": {"type": "adaptive"}},
            "keep": keep, "tail": [f"{n:064x}" for n in tail],
            "cacheControl": [{"path": ["system", 1], "value": {"type": "ephemeral", "ttl": "1h"}}],
            "requestDigest": "b" * 64}


def bookkeeping(title: str, last: str) -> list[dict]:
    return [
        {"type": "last-prompt", "lastPrompt": last, "leafUuid": _uid("l"), "sessionId": SID},
        {"type": "ai-title", "aiTitle": title, "sessionId": SID},
        {"type": "mode", "mode": "normal", "sessionId": SID},
        {"type": "permission-mode", "permissionMode": "auto", "sessionId": SID},
        {"type": "atis-latch", "atis": "", "sessionId": SID},
    ]


def build() -> list[dict]:
    rows: list[dict] = [
        {"type": "agent-color", "agentColor": "blue", "sessionId": SID},
        {"type": "api-request-shape", "sessionId": SID, "shapeHash": "a" * 64,
         "timestamp": _ts(0), "version": V,
         "shape": {"system": [{"type": "text", "text": "You are a sample assistant."}],
                   "tools": [{"name": "Bash", "description": "Run a sample command.",
                              "input_schema": {"type": "object"}}]}},
        *bookkeeping("Tidy sample notes", P1),
        # ── pause 1: typed prompt, a mid-turn remark absorbed, closed ────────
        typed(P1, 1, 1),
        reminder(1),
        blob(1, "system", [{"type": "text", "text": "sample system reminder"}]),
        blob(2, "user", [{"type": "text", "text": P1}]),
        api_request(2, [1, 2], 0),
        tool_use(3, "toolu_s1", "ls notes"),
        enqueue(4, MID),
        tool_result(5, "toolu_s1", "a.md\nb.md"),
        remove(6, MID, "c0000001", "d0000001"),
        queued(6, MID, "c0000001", "d0000001", origin={"kind": "human"},
               rendered=WRAP.format(MID), humanTurn=True),
        blob(3, "user", [{"type": "tool_result", "tool_use_id": "toolu_s1", "content": "a.md\nb.md"},
                         {"type": "text", "text": WRAP.format(MID)}]),
        api_request(6, [3], 2),
        text(8, "Tidied the notes folder; the README was left as it was."),
        {"type": "cost-state", "sessionId": SID, "totalCostUSD": 0.01,
         "modelUsage": {"claude-sample": {"inputTokens": 10, "outputTokens": 40}}},
        *bookkeeping("Tidy sample notes", P1),
        # ── pause 2: machine traffic queued mid-turn, then an interrupt ──────
        typed(P2, 20, 2),
        reminder(20),
        api_request(21, [4], 3),
        tool_use(22, "toolu_s2", "ls drafts"),
        enqueue(23, "<task-notification>\n<task-id>sample</task-id>\n</task-notification>"),
        enqueue(23, ECHO),
        tool_result(24, "toolu_s2", "draft-1.md"),
        remove(25, "<task-notification>\n<task-id>sample</task-id>\n</task-notification>",
               "c0000002", "d0000002"),
        queued(25, "<task-notification>\n<task-id>sample</task-id>\n</task-notification>",
               "c0000002", "d0000002", origin={"kind": "task-notification",
                                                "producer": "session-task"},
               mode="task-notification",
               rendered="<system-reminder>[SYSTEM NOTIFICATION - NOT USER INPUT] sample"
                        "</system-reminder>"),
        queued(25, '<agent-message from="sample-peer">sample peer note</agent-message>',
               "c0000003", "d0000003", origin={"kind": "peer", "from": "sample-peer"},
               rendered="<system-reminder>Another Claude session sent a message while you "
                        "were working: sample peer note</system-reminder>", isMeta=True),
        remove(26, ECHO, "c0000004", "d0000004"),
        queued(26, ECHO, "c0000004", "d0000004", origin={"kind": "human"},
               rendered=WRAP.format(ECHO), humanTurn=True),
        blob(5, "user", [{"type": "tool_result", "tool_use_id": "toolu_s2", "content": "draft-1.md"},
                         {"type": "text", "text": WRAP.format(ECHO)}]),
        api_request(26, [5], 4),
        *bookkeeping("Rename sample drafts", P2),
        interrupt(28),
        # ── pause 3: the interrupted message re-submitted as a typed prompt ──
        typed(ECHO, 30, 3),
        reminder(30),
        api_request(31, [6], 5),
        text(33, "Here are the draft files, listed and not renamed: draft-1.md."),
        *bookkeeping("Rename sample drafts", ECHO),
        {"type": "continued-in", "timestamp": _ts(40), "sessionId": SID,
         "continuedInSessionId": "09090909-0000-4000-8000-000000000303"},
    ]
    return rows


def main() -> None:
    OUT.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in build()),
                   encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
