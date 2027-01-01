# Invented transcripts: what `tallyhouse selftest` checks

Six **invented** transcripts. Their record shapes are modelled on real
Claude Code records; every text, id, hash and path is made up.
`expectations.json` pins what the classifier must say about each one, and
`tallyhouse selftest` asserts every pinned key. The directory ships as package
data, so the check runs from an installed wheel exactly as it runs from a
checkout.

**What they do not cover.** `09` to `13` hold the current format, CLI 2.1.302 to
2.1.354, and `14` the main older shapes. A headless run (`claude -p`, with its
Workflow files) and an abandoned session are not covered by these six files. The
author checks them against recordings of real sessions, which are not published.

**Only invented transcripts belong here.** Every manifest entry says
`"synthetic": true`. `tests/test_shipped_fixtures.py` fails on an entry that does
not, on a file the manifest does not name, and on a real home folder named
anywhere in the package.

## The set

| file | bytes | what it holds | pins |
|---|---|---|---|
| `09-cli-2-1-302-mid-turn.jsonl` | 19,682 | a message typed while Claude works, an interrupt | v2.1.302 · promptSource · human · 3 pauses · voice_census |
| `10-cli-2-1-350-relocated.jsonl` | 26,358 | a session that moves into a worktree | v2.1.350 · promptSource · human · 2 pauses · voice_census |
| `11-cli-2-1-354-wire-inputs.jsonl` | 31,550 | the fields 2.1.354 adds to tool calls | v2.1.354 · promptSource · human · 2 pauses · voice_census |
| `12-cli-2-1-354-progress-notes.jsonl` | 38,782 | progress notes of Opus 5.6 | v2.1.354 · promptSource · human · 2 pauses · voice_census · notes |
| `13-cli-2-1-354-declined-call.jsonl` | 29,138 | a tool call the user refuses | v2.1.354 · promptSource · human · 2 pauses · voice_census · tool_errors |
| `14-cli-2-1-119-older-shapes.jsonl` | 12,615 | records without `promptSource`, one agent file | v2.1.119 · heuristic · unknown · 2 pauses · voice_census · 1 subagent |

An invented file proves that the parser reads the shapes it was built from, not
shapes nobody has seen.

### What each one checks

The numbers start at 09; there are no 01 to 08 here. Each file is written by a
builder in `tests/fixtures/`.

- **`09`** — the record types `api-request`, `api-request-blob`,
  `api-request-shape`, `agent-color` and `continued-in`, and a message typed while
  Claude works in all four of its on-disk copies (queue-operation enqueue and
  remove, the `queued_command` attachment, the `api-request-blob`), of which
  exactly one is voiced HUMAN. Pause 2 adds a task-notification and a peer
  `queued_command` (never HUMAN) and an interrupt re-delivery (the queued
  words re-submitted as a typed prompt count once).
- **`10`** — five record types that `09` does not hold: `api-request-route`,
  `call-started`, `session-owner`, `relocated`, `tools-used`. The session moves into a worktree, so `relocated`
  and `worktree-state` repeat in every later bookkeeping block. Each
  `call-started` copies a tool call that an assistant record also holds, and
  stays unvoiced. Pause 2 is machine traffic: a notification with
  `toolsUsedDelta`, and a subagent's report handed back as a peer message.
- **`11`** — CLI 2.1.354. A second file
  because the CLI writes different records: `wireToolInputs` beside every tool
  call (in one call it differs from the shown `input`), `toolInputCopies`,
  `toolResultParts`, `toolResultWriteKind`, `stoppedTaskId`,
  `staysIfReplyIsCut`, the `auto_mode_rules` attachment, and Stop-hook text
  marked `hookFeedback`, which must read INJECTED. The session also leaves the
  worktree again (`worktreeSession: null`). The version ceiling rests on this
  file, `12` and `13`.
- **`12`** — what Claude says between tool calls:
  three progress notes stored as rewrites in `thinking` blocks, beside empty
  reasoning blocks and one short remark that stayed an exact `text` block. The
  first bytes of a signature follow the real format, since the word in them is one
  of the two signs that mark a note; the rest is filler. Two notes are traps, a
  command in backticks and a `»next:` marker, and neither may be lifted. It pins
  `notes`, `notes_without_text` and `unplaced_thinking`.
- **`13`** — a tool call the user refuses: its
  `declined-call` record, the refused result, and the copy of that result in an
  `api-request-blob` record. It pins `tool_errors` at 1, so counting the copy
  fails here. The next prompt opens with `<pasted_content id=…>`, so taking a
  paste for an unknown envelope fails here too.
- **`14`** — the older shapes. No record carries `promptSource`, so the
  shape heuristic carries the whole file. A slash command, an option set between
  two prompts and a teammate's message are plain user records here, and none of
  them may start a pause. It also holds the two `file-history-…` record types and,
  in the folder beside it, one agent file. Without this file the self-test would
  not notice a broken teammate or envelope rule.

## Adding one

Fixtures are frozen: they are not regenerated on a schedule, because
the point of a pin is that it does not move by itself. Add one when a new shape
appears (a new record type, a new envelope tag, a CLI version whose format
changed), and say what it holds in the table above.

1. Look at your own real records with every text value masked. Write a builder,
   `tests/fixtures/make_fixture_NN.py`, that copies the shapes and invents every
   text, id, hash and path. No real transcript text may be committed.
2. Append an entry to `expectations.json` with `"synthetic": true` and an `expect`
   computed by `tallyhouse.selftest.facts()`, the same function `tallyhouse
   selftest` calls.
3. Run `tallyhouse selftest`, then revert a classifier rule and confirm the
   new fixture fails. A net nobody has watched fail is not known to be a net.
4. Add the file to `SHIPPED_FILES` in `tests/test_shipped_fixtures.py`, then run all
   tests. Some in `tests/test_selftest.py` take a rule away and name the files that
   then pass or fail. A file that holds all that `13` holds needs only its number in
   the list `09` to `13` there. For any other, bring those tests up to date.

## The version ceiling

`VALIDATED_VERSION_CEILING` in `tallyhouse/records.py` is the newest CLI
version among fixtures that **pass** — 2.1.354, from `11` to `13` (`10` carries
2.1.350, `09` 2.1.302).
`tallyhouse selftest` prints it as "newest passing transcript CLI", and
`tests/test_selftest.py` pins that the constant equals what the fixtures prove.
The constant must move when a fixture at a newer version lands, and only then.

`tallyhouse selftest --bless` records the newest PASSING
fixture version to `<state-dir>/turns_ceiling.json`: it refuses on any failure.
`records.blessed_ceiling()` honours that file, but never below the pinned
constant. The lasting fix for a newer version is a fixture at that version.
