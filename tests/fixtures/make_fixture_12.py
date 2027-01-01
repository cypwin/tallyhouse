"""Write ``_fixtures/transcripts/12-cli-2-1-354-progress-notes.jsonl``.

What Claude says between tool calls, as Claude Opus 5.6 leaves it on disk. The
record shapes are those of CLI 2.1.354; every text is invented:

* one API message is split over several records, one content block each, all
  under one message id: a ``thinking`` block with empty text (the reasoning),
  then often a second one WITH text (the progress note, reworded by the API and
  ended with a blank line), then the tool call;
* a thinking record carries ``thinkingDisplay: "updates"``;
* a signature opens with a few numbered fields and then names the kind of
  block, ``narration`` or ``thinking``, as a length-prefixed word. The first bytes
  follow that format; the rest is filler.

A short remark ("Now the drafts.") still arrives as an ordinary text block, so
the file holds both. Two notes are traps: one mentions a command in backticks
and one holds a ``»next:`` marker. A note is the API's rewrite, so neither may be
lifted as a command or a rider.

The session moves into a worktree and holds one message typed while Claude works,
so the file also carries what fixtures 10 and 11 pin, so that a broken rule fails
here too. Deterministic, and NOT run by the test suite. Re-run it only to change
the fixture on purpose, then recompute its manifest entry
with ``tallyhouse.selftest.facts()``.

    python tests/fixtures/make_fixture_12.py
"""
from __future__ import annotations

import base64
import json

from make_fixtures_10_11 import HOME, OUT_DIR, TREE, WRAP, Session

OUT = OUT_DIR / "12-cli-2-1-354-progress-notes.jsonl"
MODEL = "claude-opus-5-6"
SIGNATURE_LEAD = bytes.fromhex("080412a3080a1108241802380142")

P1 = "please check the sample index in a separate worktree"
MID = "btw, keep the sample drafts as they are"
P2 = "now close the sample session"
NOTE_1 = "The sample index is two entries short, so I'm rebuilding it before checking the drafts."
NOTE_2 = "A hook refused `git add -A`. I'm adding the two files by name instead."
NOTE_3 = ("The sample list couldn't be saved, because the folder is read-only here. "
          "»next: check the sample list")


def signature(kind: str) -> str:
    word = kind.encode("ascii")
    return base64.b64encode(
        SIGNATURE_LEAD + bytes([len(word)]) + word + b"\x12\x0c" + b"\xff" * 60).decode("ascii")


class NotesSession(Session):
    """A session whose assistant records come in split API messages."""

    def __init__(self) -> None:
        super().__init__("2.1.354")
        self.sid = "12121212-0000-4000-8000-000000000354"
        self.message_id = ""
        self.block = 0

    def assistant(self, block: dict, stop: str, **kw: object) -> None:
        super().assistant(block, stop, **kw)
        row = self.rows[-1]
        row["message"]["model"] = row["requestedModel"] = MODEL
        row["message"]["id"] = self.message_id
        row["apiBlockIndex"] = self.block
        self.block += 1

    def thought(self, note: str = "") -> None:
        """Open one API message: empty reasoning, then ``note`` if there is one."""
        self.message_id, self.block = "msg_" + self.uid(), 0
        signs = {"thinkingDisplay": "updates", "staysIfReplyIsCut": True}
        self.assistant({"type": "thinking", "thinking": "", "signature": signature("thinking")},
                       "tool_use", thinkingDurationMs=95, **signs)
        if note:
            self.assistant({"type": "thinking", "thinking": note + "\n\n",
                            "signature": signature("narration")},
                           "tool_use", thinkingDurationMs=1, **signs)


def build() -> list[dict]:
    s = NotesSession()
    bash = {"stderr": "", "interrupted": False, "isImage": False, "noOutputExpected": False}

    # ── pause 1: two notes, one short remark that stayed exact, and one
    #    message typed while Claude works ─────────────────────────────────────
    s.typed(P1)
    s.request(1, [{"type": "text", "text": P1}])
    s.bookkeeping("Check sample index", P1)
    s.thought()
    s.call("toolu_n1", "EnterWorktree", {"name": "sample-tree"}, early=True)
    s.bare("tools-used", tools=["EnterWorktree"])
    s.move(TREE, "worktree-sample-tree")
    entered = "Created a sample worktree.\nThe session now works there."
    s.result("toolu_n1", entered, {"worktreePath": TREE, "worktreeBranch": s.branch,
                                   "message": entered})
    s.thought(NOTE_1)
    s.call("toolu_n2", "Bash", {"command": "ls index", "description": "List the sample index"})
    s.bare("tools-used", tools=["EnterWorktree", "Bash"])
    s.result("toolu_n2", "a.md\nb.md", {"stdout": "a.md\nb.md", **bash})
    s.absorbed(MID, WRAP.format(MID), origin={"kind": "human"}, humanTurn=True)
    s.thought()
    s.assistant({"type": "text", "text": "Now the drafts."}, "tool_use")
    s.call("toolu_n3", "Bash", {"command": "ls drafts", "description": "List the sample drafts"})
    s.result("toolu_n3", "draft-1.md", {"stdout": "draft-1.md", **bash})
    s.thought(NOTE_2)
    s.call("toolu_n4", "Bash", {"command": "git add index/a.md index/b.md",
                                "description": "Stage the two sample files"})
    s.result("toolu_n4", "", {"stdout": "", **bash})
    s.request(2, [{"type": "tool_result", "tool_use_id": "toolu_n4", "content": ""}])
    s.bookkeeping("Check sample index", P1, moved=True)
    s.thought()
    s.text("The sample index is complete again. To check it, run:\n\n"
           "```bash\npython -m sample_check index\n```\n")

    # ── pause 2: a note with a marker, then the closing message ─────────────
    s.typed(P2)
    s.request(3, [{"type": "text", "text": P2}])
    s.bookkeeping("Check sample index", P2, moved=True)
    s.thought(NOTE_3)
    s.call("toolu_n5", "ExitWorktree", {"action": "keep"})
    s.bare("tools-used", tools=["EnterWorktree", "Bash", "ExitWorktree"])
    s.move(HOME, "main")
    s.result("toolu_n5", "Left the sample worktree.",
             {"action": "keep", "message": "Left the sample worktree."})
    s.request(4, [{"type": "tool_result", "tool_use_id": "toolu_n5",
                   "content": "Left the sample worktree."}])
    s.bookkeeping("Check sample index", P2, moved=True)
    s.thought()
    s.text("The sample session is closed.")
    s.bare("cost-state", totalCostUSD=0.01, totalDuration=60000,
           modelUsage={MODEL: {"inputTokens": 10, "outputTokens": 40}}, hasUnknownModelCost=False)
    return s.rows


def main() -> None:
    OUT.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in build()),
                   encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
