---
name: tallyhouse
description: Use for questions about earlier Claude Code conversations in any project — have we discussed X or did it come up, where I said Y, the command you told me to run, my answer on a question page, what a subagent did, or condense a session — through the `tallyhouse` command, never a hand-written transcript parser.
---

# tallyhouse — answers about past sessions

`tallyhouse` reads every Claude Code transcript on this machine
(`~/.claude/projects/**.jsonl`) and hands back verbatim spans and pointers.
It never summarises; you read what it returns and answer, citing the session
id and record number.

Do not parse a transcript yourself. A hand-written parser mistakes hook
output and skill bodies for the user, and drops long messages. Both lead to a
confident wrong "no". If `tallyhouse` cannot answer a question, say so and name
the gap.

## First: find the command, once

```bash
TH="$(command -v tallyhouse || ls ~/.local/bin/tallyhouse 2>/dev/null)"; echo "${TH:-NOT FOUND}"
```

If it prints `NOT FOUND`, tell the user `tallyhouse` is not installed, name the
command (`pip install tallyhouse`, in a virtual environment) and stop. Do not
fall back to parsing. Shell state does not carry between Bash calls, so put the
`TH=…` line in front of each command below, or paste the printed path in place of
`"$TH"`.

A session id is any unique prefix of it (eight characters is plenty).

## "Have we discussed X?" / "Did X come up?" / "Where did I say Y?"

```bash
"$TH" grep -i "rate ?limit(s|ing)?|throttl(e|ing)|too many requests|\b429\b"
```

- **What it searches.** By default, the prompts the user typed, mid-turn messages
  included. Left out: words typed after a slash command, answers on question
  pages, what was typed when refusing a tool call, prompts from `claude -p`,
  hook output, skill bodies and Claude's replies.
- **Each line.** Time (UTC), project, session id, `#record`, voice, and a
  span around the first match. The span's whitespace is flattened; quote the
  user from `--json`, where `span` is exact.
- **Write the pattern for the topic, not just the word.** Use `-i`,
  alternations, optional plurals, and the concrete names the topic goes by
  (tools, products, file names). The pattern is a Python regex, applied as
  written. Report the pattern you used next to the answer.
- **Scope.** `--since 30d|12h|2w|2026-11-01`, `--project <name>` (renames are
  folded), `--limit N`, `-C N` for a wider span. A search over everything reads
  every file again and can take a while; `--since` skips files untouched since
  the cutoff.
- **Widen the voices before you answer "no".** `--voice` repeats:
  - "Did X come up" includes things Claude raised:
    `--voice human --voice injected --voice assistant --voice pasted`. `pasted`
    also covers prompts from `claude -p` and SDK runs.
  - For "where did I say Y":
    `--voice human --voice injected --voice tool --voice pasted`. `injected` holds
    words typed after a slash command, and also hook output and skill texts, so
    check who wrote a hit before you quote it as the user's words.
  - A line marked `assistant (note, reworded)` is something Claude said between
    tool calls, stored as a shorter rewrite. It proves the topic came up. Do not
    quote it as Claude's exact words. In `--json` its `field` is `note`.
  - `--voice tool` is tool output, including question-page answers. It is
    noisy.
  - `--voice subagent` and `--voice all` also open every subagent file. They
    are slower.
- **`--json`** gives rows with exact offsets (`tallyhouse-grep/v1`).

**Read the tally line before you answer "no".** It is printed on stderr:
`# 0 hits in 0 sessions · 212 sessions scanned · voice=human`.

- Many sessions scanned and zero hits is a real "no", but only for that
  pattern and those voices. Say which.
- A "no" covers only the transcripts still on disk: Claude Code deletes old ones
  after a set number of days, and a session of which nothing is left is in no
  count. Say how far back the search reached; `"$TH" sessions --json` gives each
  session's `mtime`.
- Damaged lines in a transcript are skipped without a WARN. They are rare, but a
  "no" does not cover them.
- `N skipped (untouched since …)` means those sessions were not searched. The
  "no" then covers only the time since. Search without `--since` before you say
  "never".
- No tally line, or a non-zero exit, means it did not search: exit 2 is a
  bad pattern or `--since`, 4 an unknown `--project`, 5 no transcripts found.
  Report the error, not "no".
- Zero sessions scanned, or a `WARN` that names sessions, folders or links, means
  part or all of the transcripts were not searched. Say so. A `WARN` about a
  transcript header means that a file did not open; another copy of that session
  may have been searched in its place. Say that too. A `WARN` about
  `projects.yaml` only means that project names may be wrong; search without
  `--project` then.
- A `NOTE stopped at --limit` line means older sessions were not searched.
- A `NOTE … progress notes were stored without their text` line means Claude said
  something there that nothing can search any more. Most of them are from Claude
  Fable 5, up to 1 September 2026. A "no" for Claude's voice does not cover it.
  Say so.
- `N orphan trees not searched` means sessions whose main transcript is
  gone; only their subagents' text survives, and `--voice subagent` reads it.
- The session you are in is searched too. A hit on the user's own
  question in the newest session is that question, not an earlier one.

**To read around a hit**, render its session:
`"$TH" condense <session> --budget-chars 20000`. To narrow it to the hit's
pause, run `"$TH" pauses <session> --json`. Grep's `#N` counts records from
1, while a pause's range counts from 0 and stops before its end, so hit `#N`
is in the pause where `first_record_index < N <= end_record_index`. Then run
`"$TH" condense <session> --window P P` with that pause's `index`. A hit in none
of `rows` lies before the first pause: use `--window 1 1`.

## "What was the command you told me to run?"

```bash
"$TH" pauses --commands <session>     # commands Claude handed back in exact words, one per line
"$TH" pauses <session>                # per pause: state, headline, commands, next steps
```

If `N progress notes hold a command, reworded and not listed` appears (a `~` line
under a pause, or a NOTE on stderr), the list is short. Run the `condense` line
it prints and read the notes. Most only mention a command, but some ask the user
to run one that is written nowhere else. When you pass such a command on, say it
comes from a reworded note, and check that its paths exist first.

Row `0  before the first prompt` is what Claude did before the first prompt that
starts a pause, as in a session opened with a slash command. The user may have
typed there too: the command's arguments, a message mid-turn, an answer. Its
commands are in `--commands`, listed first. In `--json` it is `preamble`, not
one of `rows`.

To find the session, `grep` for a phrase from that conversation, or use
`--since 2d` for "yesterday". `"$TH" sessions --project <name> --json` lists
a project's sessions newest first, with `mtime` (seconds since 1970); the
text form shows no date. The newest session is usually the current one. An
`awaiting` pause is one where Claude finished and handed control back.

## "What did I answer on that question page?"

```bash
"$TH" answers <session>                      # each AskUserQuestion with the verbatim answer
"$TH" grep -i "<words>" --voice tool         # across sessions, when you do not know which
```

A `+ note:` line is what the user typed beside the options. `= (no option
selected)` means they typed only that note, so the note is the answer. In
`--json` such a row has an empty `answer` and the words in `notes`.

## "What did that subagent / Workflow agent do?"

```bash
"$TH" subagents <session>             # status, lane, name, commands, headline per agent
"$TH" subagents <session> --json      # + workflow run record, next steps
```

For an agent's full report, its dispatch prompt, or its step-by-step tool
calls, use the Python API through the same install:

```bash
PY="$(sed -n '1s/^#!//p' "$(readlink -f "$TH")")"
"$PY" -c 'import sys, tallyhouse
for a in tallyhouse.subagents(sys.argv[1]):
    print("==", a.name or a.agent_id, a.status)
    print("-- prompt:", a.dispatch_prompt)
    print("-- report:", a.report_text)' <session>
```

`tallyhouse.tool_trace(<session>)` yields each tool call with its outcome,
across the main lane and every agent file.

## "Condense this session for me, or for a model"

```bash
"$TH" condense <session> --budget-chars 32000          # verbatim spans + pointers, sized
"$TH" condense <session> --budget-chars 32000 --json   # + chars, est_tokens, per-voice census
"$TH" condense <session> --assistant all               # + everything Claude said between tool calls
```

`notes×5 … elided (reworded)` counts remarks stored as a rewrite. With
`--assistant all` each one shows as `CLAUDE (note, reworded, …)`.

Nothing is dropped silently: whatever the budget cut is reported in the text
and in the census.

## Housekeeping questions

| Question | Command |
|---|---|
| Which project is this name, slug or old name? | `"$TH" canonical <name>` |
| Every project with transcripts | `"$TH" projects` |
| Did the transcript format change since this release? | `"$TH" census` (exit 6 on drift, 7 when nothing could be parsed), `"$TH" coverage` |
| Is this install sound? | `"$TH" selftest` |
