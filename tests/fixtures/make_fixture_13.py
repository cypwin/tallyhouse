"""Write ``_fixtures/transcripts/13-cli-2-1-354-declined-call.jsonl``.

A tool call the user refuses, as Claude Code 2.1.354 leaves it on disk. The
record shapes are those of CLI 2.1.354; every text is invented:

* a ``declined-call`` record names the call, its input and the CLI's own refusal
  text; a second one follows once the user sends a message, with the times that
  message was written and sent (``personWroteAt``, ``personSentAt``);
* one with ``madeElsewhere: true`` is a subagent's call, which has no
  ``tool_use`` in this file;
* the refused result comes back in the ``user`` record and again in an
  ``api-request-blob`` record, so the file also pins that a copy is no second
  error (``tool_errors``).

The second prompt opens with ``<pasted_content id=…>``, which the CLI wraps
around a paste: a prompt of the user's, not an unknown envelope. The session also
moves into a worktree and holds one message typed while Claude works, so it
carries what fixtures 10 to 12 pin, so that a broken rule fails here too.
Deterministic, and NOT run by the test suite. Re-run it only to change the
fixture on purpose, then recompute its manifest entry with
``tallyhouse.selftest.facts()``.

    python tests/fixtures/make_fixture_13.py
"""
from __future__ import annotations

import json

from make_fixture_12 import NotesSession
from make_fixtures_10_11 import HOME, OUT_DIR, TREE, WRAP

OUT = OUT_DIR / "13-cli-2-1-354-declined-call.jsonl"
REFUSED = "The user doesn't want to proceed with this tool use. This is a sample refusal."
P1 = "please look up the sample page in a separate worktree"
MID = "btw, only the sample page, please"
P2 = '<pasted_content id="5a5a">\nsample page, second part\n</pasted_content> use this instead'
NOTE = "The sample page is behind a login, so I'm asking for its public copy instead."


class DeclinedSession(NotesSession):
    def __init__(self) -> None:
        super().__init__()
        self.sid = "13131313-0000-4000-8000-000000000354"

    def declined(self, tid: str, data: dict, at: str, *, elsewhere: bool = False,
                 person: str = "") -> None:
        call: dict = {"id": tid, "name": "WebFetch", "fromHost": False,
                      "madeElsewhere": elsewhere, "at": at, "input": data,
                      "message": REFUSED, "markers": []}
        if person:
            call |= {"personWroteAt": person, "personSentAt": person, "personPostedAtMs": []}
        self.bare("declined-call", call=call)


def build() -> list[dict]:
    s = DeclinedSession()
    page = {"url": "https://example.com/sample", "prompt": "Read the sample page."}

    # ── pause 1: a call the user refuses, and one a subagent had refused ─────
    s.typed(P1)
    s.request(1, [{"type": "text", "text": P1}])
    s.bookkeeping("Look up sample page", P1)
    s.thought()
    s.call("toolu_d1", "EnterWorktree", {"name": "sample-tree"}, early=True)
    s.bare("tools-used", tools=["EnterWorktree"])
    s.move(TREE, "worktree-sample-tree")
    entered = "Created a sample worktree."
    s.result("toolu_d1", entered, {"worktreePath": TREE, "worktreeBranch": s.branch,
                                   "message": entered})
    s.absorbed(MID, WRAP.format(MID), origin={"kind": "human"}, humanTurn=True)
    s.thought(NOTE)
    s.call("toolu_d2", "WebFetch", page)
    first = s.ts()
    s.declined("toolu_d2", page, first)
    refusal = {"tool_use_id": "toolu_d2", "type": "tool_result", "content": REFUSED,
               "is_error": True}
    s.user([refusal], toolUseResult="User rejected tool use", toolDenialKind="user-rejected")
    s.declined("toolu_elsewhere", page, first, elsewhere=True)
    s.request(2, [refusal])
    s.bookkeeping("Look up sample page", P1, moved=True)
    s.thought()
    s.text("I did not read the sample page, because you declined the call.")

    # ── pause 2: the user pastes the page; the refusals are written again ────
    s.typed(P2)
    said = s.ts()
    s.declined("toolu_d2", page, first, person=said)
    s.declined("toolu_elsewhere", page, first, elsewhere=True, person=said)
    s.request(3, [{"type": "text", "text": P2}])
    s.bookkeeping("Look up sample page", P2, moved=True)
    s.thought()
    s.call("toolu_d3", "ExitWorktree", {"action": "keep"})
    s.bare("tools-used", tools=["EnterWorktree", "WebFetch", "ExitWorktree"])
    s.move(HOME, "main")
    s.result("toolu_d3", "Left the sample worktree.",
             {"action": "keep", "message": "Left the sample worktree."})
    s.bookkeeping("Look up sample page", P2, moved=True)
    s.thought()
    s.text("The sample page says what you pasted.")
    s.bare("cost-state", totalCostUSD=0.01, totalDuration=60000, modelUsage={},
           hasUnknownModelCost=False)
    return s.rows


def main() -> None:
    OUT.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in build()),
                   encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
