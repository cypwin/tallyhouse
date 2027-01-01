"""Write the two fixtures past CLI 2.1.302:

* ``10-cli-2-1-350-relocated.jsonl``
* ``11-cli-2-1-354-wire-inputs.jsonl``

The record shapes are those of CLI 2.1.350 and 2.1.354. Every text value, id, hash and
path is invented here. Long payloads the parser never reads are shortened.

Two files, because the two CLIs write different records. The five types new
since fixture 09 (``api-request-route``, ``call-started``, ``session-owner``,
``relocated``, ``tools-used``) have one shape in both. Around them:

* only 2.1.350 was seen with ``toolsUsedDelta`` on a queued notification and a
  peer ``handback`` origin (a subagent's report handed back);
* only 2.1.354 was seen with ``wireToolInputs`` (on every tool call),
  ``toolInputCopies``, ``toolResultParts``, ``toolResultWriteKind``,
  ``staysIfReplyIsCut``, ``stoppedTaskId``, ``hookFeedback`` and the
  ``auto_mode_rules`` attachment.

Deterministic: running this twice writes the same bytes. It is NOT run by the
test suite. Re-run it only to change a fixture on purpose, then recompute its
manifest entry with ``tallyhouse.selftest.facts()``.

    python tests/fixtures/make_fixtures_10_11.py
"""
from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = (Path(__file__).resolve().parents[2] / "src" / "tallyhouse" / "_fixtures"
           / "transcripts")
HOME = "/work/sample-project"
TREE = "/work/sample-project/.claude/worktrees/sample-tree"
MODEL = "claude-sample"
WRAP = (
    "<system-reminder>\nThe user sent a new message while you were working:\n{}\n\n"
    "This is how Claude Code surfaces messages the user sends mid-turn.\n</system-reminder>"
)
NOTIFY = ("<task-notification>\n<task-id>sample</task-id>\n<status>{}</status>\n"
          "</task-notification>")

P1 = "please tidy the sample notes in a separate worktree"
MID = "btw, leave the sample README as it is"
P2 = "now list the sample drafts and check them"


class Session:
    """One made-up session: a row list, a clock, and the folder it is in."""

    def __init__(self, version: str) -> None:
        self.v = version
        self.wire = version == "2.1.354"
        patch = version.rsplit(".", 1)[1]
        self.sid = f"10101010-0000-4000-8000-000000000{patch}"
        self.cwd, self.branch = HOME, "main"
        self.rows: list[dict] = []
        self.n = self.sec = 0
        self.prompt = self.last = ""
        self.turn = 0

    # ── ids, clock, envelope ────────────────────────────────────────────────

    def uid(self) -> str:
        self.n += 1
        return f"{self.n:08x}-0000-4000-8000-000000000000"

    def ts(self) -> str:
        self.sec += 1
        return f"2026-12-22T09:{self.sec // 60:02d}:{self.sec % 60:02d}.000Z"

    def bare(self, kind: str, **kw: object) -> None:
        """A bookkeeping record: no uuid, no version, no parent."""
        self.rows.append({"type": kind, **kw, "sessionId": self.sid})

    def env(self, **kw: object) -> str:
        """An enveloped record, chained to the one before it."""
        uuid = self.uid()
        self.rows.append({
            "parentUuid": self.last or None, "isSidechain": False, **kw, "uuid": uuid,
            "timestamp": self.ts(), "session_id": self.sid, "userType": "external",
            "entrypoint": "cli", "cwd": self.cwd, "sessionId": self.sid,
            "version": self.v, "gitBranch": self.branch})
        self.last = uuid
        return uuid

    # ── user lane ───────────────────────────────────────────────────────────

    def user(self, content: object, **kw: object) -> str:
        return self.env(promptId=self.prompt or self.uid(), type="user",
                        message={"role": "user", "content": content}, **kw)

    def typed(self, text: str) -> None:
        self.turn += 1
        self.prompt = self.uid()
        self.user(text, permissionMode="auto", origin={"kind": "human"}, promptSource="typed",
                  turnOrigin="human", turnPromptId=self.prompt,
                  turnPosition={"promptIndex": self.turn, "turnIndex": self.turn})

    def result(self, tid: str, out: str, use: dict, **kw: object) -> None:
        self.user([{"tool_use_id": tid, "type": "tool_result", "content": out,
                    "is_error": False}],
                  toolUseResult=use, sandboxViolations=[], sandboxed=True,
                  toolResultScreened=False,
                  permissionDecision={"decision": "accept", "source": "config"}, **kw)

    # ── assistant lane ──────────────────────────────────────────────────────

    def assistant(self, block: dict, stop: str, **kw: object) -> None:
        self.env(message={"model": MODEL, "id": "msg_" + self.uid(), "type": "message",
                          "role": "assistant", "content": [block], "container": None,
                          "stop_reason": stop, "stop_sequence": None, "stop_details": None,
                          "usage": {"input_tokens": 2, "output_tokens": 40},
                          "input_transformations": [], "diagnostics": None,
                          "context_management": None},
                 **kw, apiBlockIndex=0, requestedModel=MODEL, promptCacheRequested="1h",
                 type="assistant", effort="high", madeBy="model")

    def thinking(self) -> None:
        extra = {"staysIfReplyIsCut": True} if self.wire else {}
        self.assistant({"type": "thinking", "thinking": "", "signature": "c2FtcGxl"},
                       "tool_use", thinkingDurationMs=95, thinkingDisplay="updates", **extra)

    def call(self, tid: str, name: str, data: dict, *, wire: dict | None = None,
             early: bool = False) -> None:
        """A tool call: the assistant record, and its ``call-started`` copy,
        which lands before that record (``early``) or after it."""
        def started() -> None:
            self.rows.append({"type": "call-started", "sessionId": self.sid,
                              "timestamp": self.ts(), "toolUseId": tid, "name": name,
                              "input": data, "promptUuid": self.prompt_uuid(),
                              "lastRowUuid": self.last})
        if early:
            started()
        extra: dict = {"toolInputStreamMs": 160}
        if self.wire:
            extra["wireToolInputs"] = {tid: wire or data}
            extra["wireIngestContext"] = {tid: {"cwd": self.cwd}}
        self.assistant({"type": "tool_use", "id": tid, "name": name, "input": data,
                        "caller": {"type": "direct"}}, "tool_use", **extra)
        if not early:
            started()

    def prompt_uuid(self) -> str:
        return next(r["uuid"] for r in reversed(self.rows)
                    if r["type"] == "user" and r.get("promptSource") == "typed")

    def text(self, body: str) -> None:
        self.assistant({"type": "text", "text": body}, "end_turn")

    # ── attachments and the queue ───────────────────────────────────────────

    def attach(self, body: dict, **kw: object) -> None:
        self.env(attachment=body, type="attachment", **kw)

    def absorbed(self, prompt: str, rendered: str, *, origin: dict, mode: str = "prompt",
                 stopped: str = "", **extra: object) -> None:
        """A message queued while Claude worked: enqueue, remove, attachment."""
        cmd, delivery = self.uid(), self.uid()
        more = {"stoppedTaskId": stopped} if stopped else {}
        self.bare("queue-operation", operation="enqueue", timestamp=self.ts(),
                  content=prompt, **more)
        self.bare("queue-operation", operation="remove", timestamp=self.ts(), content=prompt,
                  reason="absorbed_mid_turn", commandUuid=cmd, deliveryId=delivery)
        self.attach({"type": "queued_command", "prompt": prompt, "source_uuid": cmd,
                     "delivery_id": delivery, "commandMode": mode, "origin": origin,
                     "timestamp": self.ts(), **extra},
                    rendered=[{"content": rendered}], renderedRole="system")

    # ── the API request rows and the bookkeeping block after them ───────────

    def request(self, blob: int, content: list[dict]) -> None:
        self.rows.append({"type": "api-request-blob", "sessionId": self.sid,
                          "hash": f"{blob:064x}", "message": {"role": "user", "content": content}})
        self.rows.append({
            "type": "api-request", "sessionId": self.sid, "id": self.uid(),
            "timestamp": self.ts(), "version": self.v, "querySource": "repl_main_thread",
            "shapeHash": "a" * 64, "params": {"model": MODEL, "max_tokens": 1000},
            "thread": {"type": "none"}, "echoWireToolInputs": self.wire, "keep": blob - 1,
            "tail": [f"{blob:064x}"], "cacheControl": [], "requestDigest": "b" * 64})

    def worktree(self) -> None:
        inside = self.cwd == TREE
        self.bare("worktree-state", worktreeSession={
            "originalCwd": HOME, "preEnterOriginalCwd": HOME, "worktreePath": TREE,
            "worktreeName": "sample-tree", "worktreeBranch": "worktree-sample-tree",
            "originalBranch": "main", "originalHeadCommit": "c" * 40, "sessionId": self.sid,
            "extensionRoot": HOME} if inside else None)

    def bookkeeping(self, title: str, last: str, *, moved: bool = False) -> None:
        """The block the CLI rewrites after each request. Once the session has
        changed folder, every block names the folder it is in now."""
        self.bare("last-prompt", lastPrompt=last, leafUuid=self.last)
        self.bare("ai-title", aiTitle=title)
        if moved:
            self.bare("relocated", relocatedCwd=self.cwd)
        self.bare("mode", mode="normal")
        self.bare("permission-mode", permissionMode="auto")
        self.bare("session-owner", accountUuid="0a0a0a0a-0000-4000-8000-000000000001",
                  organizationUuid="0a0a0a0a-0000-4000-8000-000000000002")
        self.bare("atis-latch", atis="")
        if moved:
            self.worktree()
        self.bare("api-request-route", provider="anthropic", credential="login")

    def move(self, cwd: str, branch: str) -> None:
        self.cwd, self.branch = cwd, branch
        self.bare("relocated", relocatedCwd=cwd)
        self.worktree()


def build(version: str) -> list[dict]:
    s = Session(version)
    bash = {"stderr": "", "interrupted": False, "isImage": False, "noOutputExpected": False}

    # ── pause 1: a typed prompt; the session moves into a worktree; one
    #    message typed while Claude works ────────────────────────────────────
    s.typed(P1)
    if s.wire:
        s.attach({"type": "auto_mode_rules", "text": "sample auto mode rules"})
    s.rows.append({"type": "api-request-shape", "sessionId": s.sid, "shapeHash": "a" * 64,
                   "timestamp": s.ts(), "version": s.v,
                   "shape": {"system": [{"type": "text", "text": "You are a sample assistant."}],
                             "tools": [{"name": "Bash", "description": "Run a sample command.",
                                        "input_schema": {"type": "object"}}]}})
    s.request(1, [{"type": "text", "text": P1}])
    s.bookkeeping("Tidy sample notes", P1)
    s.thinking()
    s.call("toolu_s1", "Bash", {"command": "ls notes", "description": "List the sample notes"},
           wire={"command": f"cd {HOME} && ls notes", "description": "List the sample notes"},
           early=True)
    s.bare("tools-used", tools=["Bash"])
    s.result("toolu_s1", "a.md\nb.md", {"stdout": "a.md\nb.md", **bash})
    s.call("toolu_s2", "EnterWorktree", {"name": "sample-tree"})
    s.bare("tools-used", tools=["Bash", "EnterWorktree"])
    s.move(TREE, "worktree-sample-tree")
    entered = "Created a sample worktree.\nThe session now works there."
    s.result("toolu_s2", entered,
             {"worktreePath": TREE, "worktreeBranch": s.branch, "message": entered},
             **({"toolResultParts": [{"kind": "other", "length": 27},
                                     {"kind": "wording", "length": 28}]} if s.wire else {}))
    s.absorbed(MID, WRAP.format(MID), origin={"kind": "human"}, humanTurn=True)
    s.request(2, [{"type": "tool_result", "tool_use_id": "toolu_s2", "content": entered},
                  {"type": "text", "text": WRAP.format(MID)}])
    s.bookkeeping("Tidy sample notes", P1, moved=True)
    s.text("Tidied the sample notes; the README is as it was.")

    # ── pause 2: machine traffic only, none of it the user's ────────────────
    s.typed(P2)
    s.request(3, [{"type": "text", "text": P2}])
    s.bookkeeping("List sample drafts", P2, moved=True)
    s.call("toolu_s3", "Bash", {"command": "ls drafts", "description": "List the sample drafts"},
           early=True)
    if s.wire:
        s.attach({"type": "deferred_tools_record", "entries": [],
                  "toolInputCopies": [{"id": "toolu_s3", "copy": "wire"}]})
    s.result("toolu_s3", "draft-1.md", {"stdout": "draft-1.md", **bash})
    note = NOTIFY.format("stopped" if s.wire else "completed")
    s.absorbed(note, "<system-reminder>[SYSTEM NOTIFICATION - NOT USER INPUT] sample"
                     "</system-reminder>",
               origin={"kind": "task-notification", "producer": "session-task"},
               mode="task-notification", stopped="sample" if s.wire else "",
               rowSource="recorded", **({} if s.wire else {"toolsUsedDelta": ["Read"]}))
    if s.wire:
        s.call("toolu_s4", "Write", {"file_path": f"{TREE}/drafts/index.md", "content": "sample"})
        s.result("toolu_s4", "File created.",
                 {"type": "create", "filePath": f"{TREE}/drafts/index.md", "content": "sample",
                  "structuredPatch": [], "originalFile": None, "userModified": False},
                 toolResultWriteKind="create")
        s.call("toolu_s5", "ExitWorktree", {"action": "keep"})
        s.bare("tools-used", tools=["Bash", "EnterWorktree", "Write", "ExitWorktree"])
        s.move(HOME, "main")
        s.result("toolu_s5", "Left the sample worktree.",
                 {"action": "keep", "message": "Left the sample worktree."})
        s.user("Stop hook feedback:\nsample hook says the drafts lack an index", isMeta=True,
               rowSource="hook", hookText=True, hookTextLead="Stop hook feedback:\n",
               hookFeedback={"event": "Stop", "text_at": 20})
    else:
        report = "sample report: the drafts are fine"
        s.absorbed(f'<agent-message from="sample-reviewer">{report}</agent-message>',
                   f"<system-reminder>A sample agent reported: {report}</system-reminder>",
                   origin={"kind": "peer", "from": "sample-reviewer",
                           "senderTaskId": "sample-reviewer", "body": report, "handback": True,
                           "handbackReportText": report, "name": "sample-reviewer",
                           "handbackToolUseId": "toolu_s3"},
                   isMeta=True, reminderId="sample-reminder")
    s.request(4, [{"type": "tool_result", "tool_use_id": "toolu_s3", "content": "draft-1.md"}])
    s.bookkeeping("List sample drafts", P2, moved=True)
    s.text("There is one sample draft, draft-1.md. To check it, run:\n\n"
           "```bash\npython -m sample_check drafts/draft-1.md\n```\n")
    s.bare("cost-state", totalCostUSD=0.01, totalDuration=60000,
           modelUsage={MODEL: {"inputTokens": 10, "outputTokens": 40}}, hasUnknownModelCost=False)
    return s.rows


def main() -> None:
    for name, version in (("10-cli-2-1-350-relocated.jsonl", "2.1.350"),
                          ("11-cli-2-1-354-wire-inputs.jsonl", "2.1.354")):
        out = OUT_DIR / name
        out.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n"
                               for r in build(version)), encoding="utf-8")
        print(out)


if __name__ == "__main__":
    main()
