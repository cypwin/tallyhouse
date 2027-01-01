#!/usr/bin/env python3
"""Render one session as text and choose a model by its size.

One call to `condense()` tells you whether the text fits a small model
(`drop_stage == 0` means nothing was cut) and how big it is without a limit
(`natural_chars`). What you measure (`chars`) is what you send (`text`). tallyhouse
chooses no model; the two limits below are examples.

    python3 examples/choose_model_by_size.py 14-cli
    python3 examples/choose_model_by_size.py 14-cli --fast-window 1000 --show
    python3 examples/choose_model_by_size.py ~/backup/sessions/<uuid>/

Any session-id prefix, a `.jsonl` path or a session's folder works. A session whose
main transcript is gone shows what its agents reported. `14-cli` is one of the
invented transcripts that ship with the package: the README says how to point
`CLAUDE_PROJECTS_DIR` at them. `--projects-dir` and `--state-dir` fall back to the
usual environment variables, see `tallyhouse.config`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import tallyhouse

# Your own limits go here, in characters.
FAST_WINDOW = 32_000
HEAVY_WINDOW = 120_000


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session", help="session id / prefix, a .jsonl path, or a directory")
    ap.add_argument("--fast-window", type=int, default=FAST_WINDOW,
                    help=f"characters the small model takes (default {FAST_WINDOW})")
    ap.add_argument("--heavy-window", type=int, default=HEAVY_WINDOW,
                    help=f"characters the big model takes (default {HEAVY_WINDOW})")
    ap.add_argument("--show", action="store_true", help="print the rendered prompt")
    ap.add_argument("--projects-dir", type=Path, default=None)
    ap.add_argument("--state-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    cfg = tallyhouse.config(projects_dir=args.projects_dir, state_dir=args.state_dir)

    # Render for the small model first. When something had to be cut, or not even the
    # first and the last pause fit, render again for the big one and send that.
    try:
        try:
            prompt, route = tallyhouse.condense(
                args.session, budget_chars=args.fast_window, config=cfg), "fast"
        except tallyhouse.BudgetTooSmall as exc:
            print(f"does not fit fast: {exc}", file=sys.stderr)
            prompt = None
        if prompt is None or prompt.drop_stage > 0:
            prompt, route = tallyhouse.condense(
                args.session, budget_chars=args.heavy_window, config=cfg), "heavy"
    except tallyhouse.TallyhouseError as exc:
        print(exc, file=sys.stderr)
        return exc.exit_code

    kind = "orphan" if prompt.orphan else f"{prompt.pauses} pause(s)"
    injected = prompt.census["injected"]
    print(f"session   {prompt.session_id}   ({kind}, {prompt.agents} agent run(s))")
    if prompt.title:
        print(f"title     {prompt.title}")
    print(f"route     {route.upper()}   drop_stage={prompt.drop_stage}"
          f"{' (truncated)' if prompt.truncated else ''}")
    print(f"size      {prompt.chars:,} chars sent   "
          f"(natural {prompt.natural_chars:,}, ~{prompt.est_tokens:,} tokens)")
    print(f"voices    HUMAN {prompt.human_chars:,} chars emitted   "
          f"INJECTED {injected.emitted_chars + injected.elided_chars:,} chars "
          f"(pointed at, not sent as 'user turns')")
    print(f"errors    tool_errors={prompt.tool_errors}   agent runs tally={prompt.runs}")

    if args.show:
        print("\n" + "─" * 72)
        print(prompt.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
