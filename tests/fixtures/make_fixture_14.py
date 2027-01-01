"""Write ``_fixtures/transcripts/14-cli-2-1-119-older-shapes.jsonl`` and the
folder with its one agent file.

09 to 13 hold the current format. This one holds the older shapes, so that an
installed copy still notices a broken rule for them. Every text is invented:

* no record carries ``promptSource``, so the shape heuristic carries the whole
  file;
* a slash command and its output as plain user records in command envelopes,
  and Claude's work on that command before the first typed prompt;
* a teammate's message as an untagged user record, which is nobody's prompt;
* a ``file-history-snapshot`` and a ``file-history-delta``, two record types that
  no other shipped fixture holds;
* one agent file with its ``.meta.json``, and the ``Agent`` call beside it;
* reasoning stored as text in a ``thinking`` block with neither sign of a
  progress note.

The shapes come from several CLI versions; one file holds them all. One rule
under test reads the version: unsigned ``thinking`` text counts as reasoning up
to CLI 2.1.144 (``boundary.LAST_CLI_WITHOUT_KIND``), and as unplaced after it.

Deterministic, and NOT run by the test suite. Re-run it only to change the
fixture on purpose, then recompute its manifest entry with
``tallyhouse.selftest.facts()``.

    python tests/fixtures/make_fixture_14.py
"""
from __future__ import annotations

import json

from make_fixtures_10_11 import HOME, MODEL, NOTIFY, OUT_DIR

STEM = "14-cli-2-1-119-older-shapes"
VERSION = "2.1.119"
SID = "14141414-0000-4000-8000-000000000119"
AGENT = "a14000000000000ab"

COMMAND = ("<command-message>sample-notes</command-message>\n"
           "<command-name>/sample-notes</command-name>")
EFFORT = ("<command-name>/effort</command-name>\n<command-message>effort</command-message>\n"
          "<command-args>high</command-args>")
STDOUT = "<local-command-stdout>Set effort level to high</local-command-stdout>"
SKILL = "Base directory for this skill: /work/skills/sample-notes\n\n# Sample notes\n\nRead them."
TEAMMATE = ('Another Claude session sent a message:\n<teammate-message teammate_id="sample-peer">\n'
            "The sample index is ready.\n</teammate-message>")
P1 = "please sort the sample notes by date"
P2 = "good, now count the sample drafts"
BRIEF = "Count the notes in the sample folder and report the number."
REPORT = "There are three notes in the sample folder."


class Older:
    """One made-up session in the older format: rows, a clock, one parent chain."""

    def __init__(self, *, agent: str = "") -> None:
        self.agent = agent
        self.rows: list[dict] = []
        self.n = 0
        self.last: str | None = None
        self.prompt = ""

    def uid(self) -> str:
        self.n += 1
        return f"{'a' if self.agent else '0'}{self.n:07x}-0000-4000-8000-000000000119"

    def ts(self) -> str:
        return f"2026-04-20T09:{10 if self.agent else 0:02d}:{self.n % 60:02d}.000Z"

    def env(self, **kw: object) -> str:
        uuid = self.uid()
        side = {"agentId": self.agent} if self.agent else {}
        self.rows.append({
            "parentUuid": self.last, "isSidechain": bool(self.agent), **side, **kw, "uuid": uuid,
            "timestamp": self.ts(), "userType": "external", "entrypoint": "cli",
            "cwd": HOME, "sessionId": SID, "version": VERSION, "gitBranch": "main"})
        self.last = uuid
        return uuid

    def bare(self, kind: str, **kw: object) -> None:
        self.rows.append({"type": kind, **kw, "sessionId": SID})

    def user(self, content: object, **kw: object) -> None:
        self.env(promptId=self.prompt or self.uid(), type="user",
                 message={"role": "user", "content": content}, **kw)

    def typed(self, text: str) -> None:
        self.prompt = self.uid()
        self.user(text, permissionMode="default")
        if not self.agent:
            self.bare("last-prompt", lastPrompt=text)

    def assistant(self, block: dict, stop: str | None) -> str:
        return self.env(message={
            "model": MODEL, "id": "msg_" + self.uid(), "type": "message", "role": "assistant",
            "content": [block], "stop_reason": stop, "stop_sequence": None, "stop_details": None,
            "usage": {"input_tokens": 3, "cache_creation_input_tokens": 0,
                      "cache_read_input_tokens": 0, "output_tokens": 30}},
            requestId=f"req_{self.n:024d}", type="assistant")

    def call(self, tid: str, name: str, data: dict, out: str) -> None:
        asked = self.assistant({"type": "tool_use", "id": tid, "name": name, "input": data,
                                "caller": {"type": "direct"}}, "tool_use")
        self.user([{"tool_use_id": tid, "type": "tool_result", "content": out,
                    "is_error": False}],
                  toolUseResult={"stdout": out, "stderr": "", "interrupted": False,
                                 "isImage": False, "noOutputExpected": False},
                  sourceToolAssistantUUID=asked)


def session() -> list[dict]:
    s = Older()
    s.bare("permission-mode", permissionMode="default")
    # A slash command opens the session, and Claude works on it before any typed
    # prompt: this stretch belongs to no pause (``boundary.preamble``).
    s.user(COMMAND)
    s.user(SKILL, isMeta=True)
    s.call("toolu_sample01", "Bash", {"command": "ls notes", "description": "List the notes"},
           "one.md\ntwo.md\nthree.md")
    s.assistant({"type": "text", "text": "I read the three sample notes."}, "end_turn")

    s.typed(P1)
    s.rows.append({"type": "file-history-snapshot", "messageId": s.last, "snapshot": {
        "messageId": s.last, "trackedFileBackups": {}, "timestamp": s.ts()},
        "isSnapshotUpdate": False})
    s.assistant({"type": "thinking", "thinking": "Three notes; an agent can count them.",
                 "signature": "c2FtcGxl"}, None)
    s.call("toolu_sample02", "Agent", {"description": "Count the notes", "prompt": BRIEF},
           REPORT)
    s.user(TEAMMATE)
    s.assistant({"type": "text", "text": "The notes are sorted. To look at them, run:\n\n"
                                         "```bash\nls -t notes\n```"}, "end_turn")
    s.env(type="system", subtype="turn_duration", durationMs=41000, messageCount=9, isMeta=False)

    s.rows.append({"type": "file-history-delta", "messageId": s.last, "snapshotMessageId": s.last,
                   "trackingPath": "notes/one.md", "backup": {
                       "backupFileName": None, "version": 1, "backupTime": s.ts(),
                       "realParentDir": f"{HOME}/notes"}, "timestamp": s.ts()})

    # Setting an option between prompts is no prompt either.
    s.user(EFFORT)
    s.user(STDOUT)

    s.typed(P2)
    s.user(NOTIFY.format("completed"))
    s.assistant({"type": "text", "text": "There are two sample drafts."}, "end_turn")
    s.bare("custom-title", customTitle="DONE: sample notes sorted")
    s.bare("agent-name", agentName="DONE: sample notes sorted")
    return s.rows


def agent() -> list[dict]:
    a = Older(agent=AGENT)
    a.typed(BRIEF)
    a.call("toolu_sample11", "Bash", {"command": "ls notes | wc -l", "description": "Count"}, "3")
    a.assistant({"type": "text", "text": REPORT}, "end_turn")
    return a.rows


def _dump(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


if __name__ == "__main__":
    folder = OUT_DIR / STEM / "subagents"
    folder.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{STEM}.jsonl").write_text(_dump(session()), encoding="utf-8")
    (folder / f"agent-{AGENT}.jsonl").write_text(_dump(agent()), encoding="utf-8")
    (folder / f"agent-{AGENT}.meta.json").write_text(
        json.dumps({"agentType": "general-purpose", "spawnDepth": 1}) + "\n", encoding="utf-8")
