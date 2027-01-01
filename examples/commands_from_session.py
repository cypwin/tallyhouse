#!/usr/bin/env python3
"""Print the commands Claude told you to run in one session, and what it said was still
left to do.

    python3 examples/commands_from_session.py 14-cli
    python3 examples/commands_from_session.py <session> --projects-dir ~/.claude/projects

Any session-id prefix works; `tallyhouse sessions` prints them. `14-cli` is one of the
invented transcripts that ship with the package: the README says how to point
`CLAUDE_PROJECTS_DIR` at them. The three options fall back to the usual environment
variables and defaults, see `tallyhouse.config`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import tallyhouse


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session", help="session id (or any prefix of it), or a path to a .jsonl")
    ap.add_argument("--projects-dir", type=Path, default=None)
    ap.add_argument("--state-dir", type=Path, default=None)
    ap.add_argument("--projects-yaml", type=Path, default=None)
    args = ap.parse_args(argv)

    cfg = tallyhouse.config(
        projects_dir=args.projects_dir, state_dir=args.state_dir, projects_yaml=args.projects_yaml,
    )

    try:
        if tallyhouse.is_orphan(args.session, config=cfg):
            print("the main transcript is gone; `tallyhouse subagents` reads what is left",
                  file=sys.stderr)
            return tallyhouse.EXIT_ORPHAN
        # What Claude did before the first prompt, as after a slash command that opened
        # the session, belongs to no pause.
        before = tallyhouse.preamble(args.session, config=cfg)
        pauses = list(tallyhouse.pauses(args.session, config=cfg))
    except tallyhouse.TallyhouseError as exc:
        print(exc, file=sys.stderr)
        return exc.exit_code

    if not pauses:
        print("no prompt found in this session", file=sys.stderr)

    for p in [before, *pauses] if before else pauses:
        # `awaiting` is the row you want: Claude finished and handed control back.
        # `in_progress` has no closing text yet: still running, or stopped.
        name = f"pause {p.index}  [{p.state}]" if p.index else "before the first prompt"
        print(f"{name}  {p.headline[:80]}")
        for cmd in p.commands:
            print(f"  $ {cmd}")
        for step in p.next_steps:
            print(f"  > {step}")
        if p.notes_with_commands:
            print(f"{name}: {p.notes_with_commands} reworded note(s) mention a command that is "
                  f"not listed here; `tallyhouse pauses` says how to read them", file=sys.stderr)
    return tallyhouse.EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
