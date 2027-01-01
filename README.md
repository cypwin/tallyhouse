# tallyhouse

[![repo status: Active](https://www.repostatus.org/badges/latest/active.svg)](https://www.repostatus.org/#active)

`tallyhouse` reads the transcripts that Claude Code keeps of your sessions, the
`.jsonl` files under `~/.claude/projects/`, and returns what is in them as typed
Python data: exact passages, counts and pointers, never summaries. It comes with
a command line.

You can use it to find the command Claude told you to run, search your past prompts,
list what you chose on question pages (the `AskUserQuestion` tool), read what
subagents reported, or render a session within a character budget.

It only reads. No call and no command changes, moves or deletes a transcript, and none
opens a network connection. The one file `tallyhouse` ever writes is `turns_ceiling.json`
in its state folder, and only when you run `tallyhouse selftest --bless`. A test checks
this.

It is an independent project for Claude Code. Anthropic did not make it and does
not endorse it.

## Scope and non-goals

`tallyhouse` never calls a model and never summarises. Who wrote a record (you,
Claude, a tool, the CLI, a subagent) is read from the record's fields and shape,
never from its meaning. If you want a summary, build it on top of this package.

## The format is undocumented and unversioned

Anthropic does not publish a schema for these files. Field names, message shapes
and the layout of subagent files change between CLI releases without notice, and
a parser tuned on recent transcripts can skip older ones and report nothing at
all. `tallyhouse` treats that as the main fault to guard against: `coverage()`
reports how much of your folder parsed and names the files that did not, and `grep()`
reports how many sessions it searched.

## Installation

In a virtual environment, here the new folder `.venv`:

```
python3 -m venv .venv
source .venv/bin/activate
pip install tallyhouse
```

It needs Python 3.10 or newer. The one dependency, `pyyaml`, comes with it.
`tallyhouse --version` shows that the command is there, and `tallyhouse selftest` checks
the parser: it reads six invented transcripts that ship inside the package and compares
what it finds with a list of known facts.

To use the command in every shell without activating the environment, link it from a
folder on your `PATH`, often `~/.local/bin`. From the folder that holds `.venv`:
`mkdir -p ~/.local/bin && ln -s "$PWD/.venv/bin/tallyhouse" ~/.local/bin/tallyhouse`.

## Try it on the invented transcripts

The Python examples on this page, and the commands after a `$`, run as printed on the six
invented transcripts. Point `tallyhouse` at them, with the environment active:

```bash
export CLAUDE_PROJECTS_DIR="$(python -c 'from tallyhouse.selftest import fixtures_dir; print(fixtures_dir().parent)')"
```

Then list the pauses of one session. A pause is one prompt and everything Claude
did until the next. The start of a session id is enough. When it fits several
sessions, one of them is read without a warning, so type enough of it:

````
$ tallyhouse pauses 14-cli
  0  before the first prompt  cmds=0 next=0  'I read the three sample notes.'
  1  closed      human cmds=1 next=0  'The notes are sorted. To look at them, run: ```bash ls -t notes ```'
       $ ls -t notes
  2  awaiting    human cmds=0 next=0  'There are two sample drafts.'
````

From Python: the commands `tallyhouse` recognises in each pause, and the sentences that
sound like a next step.

```python
import tallyhouse

for p in tallyhouse.pauses("14-cli"):            # the start of a session id
    print(f"pause {p.index} [{p.state}] {p.headline}")
    for cmd in p.commands:
        print("  $", cmd)
    for step in p.next_steps:
        print("  >", step)
```

## On your own sessions

`unset CLAUDE_PROJECTS_DIR` takes you back to your own sessions. To start with:

```
tallyhouse projects                      # your projects
tallyhouse sessions --project <name>     # the sessions of one, newest first, each with the start of its id
tallyhouse pauses --commands <session>   # the commands found in what Claude wrote in one session
tallyhouse grep -i "<words>"             # where you wrote something, in any session
```

## Words used on this page

| Word | Meaning |
|---|---|
| record | one line of a transcript: a prompt, something Claude wrote, a tool's result, or bookkeeping |
| the CLI | Claude Code's own program, which writes the transcripts |
| project folder, slug | Claude Code keeps one folder per working directory under `~/.claude/projects/`. Its name, the slug, is made from the path: `/work/notes-app` becomes `-work-notes-app` |
| main lane | the session's own transcript, `<slug>/<session-id>.jsonl` |
| subagent lane | the files of the agents that session started, in `<slug>/<session-id>/subagents/` |
| orphan | a session whose main transcript is gone while its agents' files are left. Claude Code deletes old transcripts after a set number of days |
| `SessionRef`, `Canonical` | what `sessions()` returns for one session, and `projects()` for one project |

Each record has a `Voice`, which says who wrote it. It is `None` for most of the CLI's own
bookkeeping, and also for messages of other sessions, reports handed back by agents and
notifications that came in while Claude was working:

| `Voice` | Who wrote the record |
|---|---|
| `HUMAN` | you: prompts you typed, also the ones typed while Claude was working, but not most slash commands |
| `ASSISTANT` | Claude, or the CLI in Claude's place, as for an API error |
| `TOOL` | a tool, handing back its result |
| `INJECTED` | the CLI: skill texts, hook feedback, notifications (not those that came in while Claude was working), and most slash and `!` commands with the words you typed in them |
| `SUBAGENT` | a subagent, and the brief it was given |
| `TEAMMATE` | another Claude session that sent a message (not one that came in while Claude was working) |
| `PASTED` | text in the main lane that nothing marks as typed by you |

## The calls

```python
import tallyhouse

session = "14-cli"                      # a session id or a prefix of one, a path with a / in it, or a SessionRef

tallyhouse.projects()                   # -> list[Canonical]        every project that holds transcripts
tallyhouse.sessions()                   # -> Iterator[SessionRef]   newest file first; project=… or slug=… narrows it
tallyhouse.records(session)             # -> Iterator[Record]       each with its voice, in file order
tallyhouse.pauses(session)              # -> Iterator[Pause]        one prompt and Claude's reply
tallyhouse.preamble(session)            # -> Pause | None           what Claude did before the first pause
tallyhouse.subagents(session)           # -> Iterator[AgentRun]     what the session's agents did and reported
tallyhouse.answered_questions(session)  # -> Iterator[AnsweredQuestion]  your answers on question pages
tallyhouse.tool_trace(session)          # -> Iterator[ToolEvent]    each tool call with its outcome
tallyhouse.condense(session)            # -> Condensed              the session as text for a prompt, sized
tallyhouse.grep("by date")              # -> GrepResult             "have we discussed X?" across every session
tallyhouse.is_orphan(session)           # -> bool                   main transcript gone, only agent files left
tallyhouse.canonical("sample-project")  # -> Canonical | None       a name, old name or slug to its project
tallyhouse.stranded_slugs()             # -> tuple[StrandedSlug]    projects whose directory is gone and nobody claims
tallyhouse.coverage()                   # -> Coverage               how much of the main lane parsed
tallyhouse.coverage(lanes=("main", "subagent"))  # the same for both lanes
tallyhouse.census()                     # -> Census                 has the format moved since this release?

# Counts. The first covers both lanes, the other two the main lane.
tallyhouse.tool_errors(session)         # -> int                    tool results marked as errors
tallyhouse.trigger_census(session)      # -> dict[str, int]         records per kind of trigger; "interrupted" = you stopped Claude
tallyhouse.voice_census(session)        # -> dict[str, int]         records per Voice; subagent_lanes=True adds agent files
```

Every call above takes an optional `config: tallyhouse.Config | None = None`. `None`
reads the environment and the defaults (see "Where the transcripts are").

## Commands, paths and next steps

The reason this package exists is one line: the command Claude told you to run,
which scrolls away and which you then copy by hand. `Pause` and `AgentRun` carry
the same five derived fields that pull such lines out. On a `Pause`, `.commands`
looks through everything Claude wrote in that pause, and the others at its closing
text when it has one. Without closing text, `.headline` is empty and the other three read
the rest of the pause. An `AgentRun` reads only the agent's last text or result.

| Field | What it is |
|---|---|
| `.commands` | lines that start with a known command, such as `git`, `python`, `npm`, `docker` or `./…`, or with a variable in capitals, as in `DEBUG=1 make`. Many commands are not known, among them `sudo`, `mv`, `cp`, `rm` and `brew` |
| `.paths` | paths in a home folder, such as `~/notes/plan.md`. One that holds a space or a letter such as `ż` comes back cut or not at all, and one directly after a backtick is missed |
| `.refs` | what looks like a branch name, such as `feat/…` or `fix/…`, or like a short commit SHA |
| `.next_steps` | sentences with a cue such as "remaining", "still needs" or "deferred", cut at a line break. Very long ones are left out |
| `.headline` | the start of the text, on one line |

Commands come from code blocks fenced with three backticks, and after those from inline
code, so the order can differ from Claude's. They are copied, not reworded, and listed once per
pause or agent. Of a command spread over several lines, only the lines that start with a known
command come back.

Inline code is read less reliably than a block. Commands in it can be missed, such as one
without a space (`` `pytest` ``) or one after a short piece of code (`` `src` ``) on the same
line. Words between two pieces of code can come back as a command. A leading `$` stays there;
in a block it is removed.

A command inside a progress note is never listed, because the note is a rewrite
(see "Progress notes"). `Pause.notes_with_commands` counts such notes.

Two more fields say how things ended:

- `Pause.state` is `closed` for every pause but the last. The last one is
  `awaiting` when Claude wrote text after its last tool call and the last result it got, and
  `in_progress` when it did not. Neither says whether the session is still running.
- `AgentRun.status` is a guess from the start of the report. It looks for the letters
  of `DONE_WITH_CONCERNS`, `NEEDS_CONTEXT`, `BLOCKED`, `FAILED` and `DONE`, not for their
  meaning: "Not done yet." reads as `DONE`, and "Done, 0 failed." as `FAILED`. It is `?`
  when it finds none. An agent that stopped before its report is not marked: it gets `?`,
  or a guess from the last text it wrote. The one exception is `INCOMPLETE`: a workflow
  started the agent, and no result and no transcript of it could be read.

From the shell, `tallyhouse pauses --commands <session>` prints the bare commands, one
per line, with a NOTE on stderr when progress notes hold more.

### Before the first prompt: `preamble()`

What Claude did before the first pause, as in a session opened with a slash command,
is in no pause. `preamble(session)` returns it with the fields of a `Pause` and `index`
0, or `None` when Claude did nothing there. You may have typed in that stretch too: the
command's arguments, messages while Claude worked, answers. `tallyhouse pauses` prints it
first, as `0  before the first prompt`, and `pauses --commands` includes its commands.

## Rendering for a model: `condense()`

`condense(session, budget_chars=None, …)` renders one session as text, pause by pause.
Inside a pause, Claude's closing text comes last, so a message that came in after a part of
it stands before it. The text holds passages copied from the transcript, labels and
pointers. By default you get your prompts in full, Claude's closing text of each pause up to
600 characters (`assistant_trunc`), and the start of each agent's report. What Claude said
between tool calls is only counted, unless you pass `assistant="all"`; on an orphan it is
only counted either way. A passage that was cut says how much of it is shown. What counts as `INJECTED` becomes, by default, a one-line
pointer with its kind, its size and how it starts. Tool output is never rendered, and so
neither are your answers on question pages.

```python
import tallyhouse

c = tallyhouse.condense("14-cli", budget_chars=32_000)
c.text            # the rendering; len(c.text) <= budget_chars
c.chars           # what you will actually send: choose your model by this
c.natural_chars   # the size without a budget; drop_stage == 0 means it fit as it is
c.est_tokens      # ceil(chars / 3.5): a rough estimate, not a bound; count tokens before you rely on it
c.human_chars     # characters of your prompts in the text (0 on an orphan)
c.census          # per Voice: records and characters shown and left out
c.notes           # the same for progress notes, which are reworded
c.runs            # the same for the subagents' reports
c.truncated, c.drop_stage   # whether the budget cut anything, and how far it went
```

Under a budget, what Claude, its agents and the CLI wrote is cut first, and pasted text
with it. Your own prompts and whole pauses go last. A budget too small for the shortest
rendering raises `BudgetTooSmall` (exit 2), never an empty string.

A session can also be named by its folder, `<session-id>/`. `condense()` renders an orphan
with one entry per agent. `records()` and `pauses()` return nothing on an orphan by
default, and do not raise; `is_orphan(session)` tells that apart from a session with nothing
in it. A folder that belongs to no session raises `SlugMiss`.

## Searching past sessions: `grep()`

`grep(pattern)` answers "have we discussed X? where did I say Y?" across every
session. The pattern is a Python regex, applied as you wrote it. By default it searches
only your prompts (`Voice.HUMAN`), so hook output and skill texts do not crowd the answer.
That leaves out most words you typed after a slash command, your answers on question pages,
what you wrote when you refused a tool call, and prompts given with `claude -p`.
`voices=("human", "injected", "tool", "pasted")` searches those too.

```python
import tallyhouse

res = tallyhouse.grep(r"sample (note|draft)s?", ignore_case=True, since="2026-01-01")
for h in res.hits:                      # newest session file first, then file order
    h.timestamp, h.project, h.session_id, h.record_index, h.voice
    h.span                              # the stored text round the first match
    h.match_count                       # how often the pattern matches in that text
res.sessions_scanned, res.sessions_skipped, res.sessions_orphaned, res.unreadable, res.unlisted_folders, res.truncated
```

An empty `hits` is a "no" only beside the tally:

| Field | What it says |
|---|---|
| `sessions_scanned` | how many sessions were searched |
| `sessions_skipped` | sessions not touched since `since` |
| `sessions_orphaned` | orphans left unopened; asking for `Voice.SUBAGENT` opens them |
| `unreadable` | sessions that could not be read, each with the error |
| `unlisted_folders` | folders that could not be listed or entered, so nothing in them was searched |
| `notes_without_text` | progress notes stored without their text, when you search Claude's or a subagent's voice: something was said there and nothing can search it |
| `truncated` | the `limit` was reached, so there may be more hits |

None of these fields names a transcript that is a dead link. `broken_links()` does (see
"What could not be read").

Other voices are one argument away: `voices=(tallyhouse.Voice.ASSISTANT,)`. The files of
agents are searched only when `Voice.SUBAGENT` is among them. A `Voice.TOOL` record is
searched through its tool results. Claude's and a subagent's records are also searched
through their progress notes. Such a hit has `field == "note"`, and the shell marks
it `(note, reworded)`: it shows what Claude said, but do not quote it as Claude's
exact words.

Records without a voice are never searched, not even with every voice asked for, and
`condense()` does not show them. A message of another session that came in while Claude was
working is one of them.

There is no saved index, so a search reads the files again each time.

From the shell, `tallyhouse grep` prints one line per hit, and the tally on stderr:

```
$ tallyhouse grep -i "by date"
2026-04-20T09:00Z  sample-project   14-cli-2  #7     human     please sort the sample notes by date
# 1 hit in 1 session · 6 sessions scanned · voice=human
```

## Questions, agent briefs and tool calls

Five facts are in a record's raw content blocks, never in its `text`: the tool
calls it makes, the results a tool handed back, the questions a question page
asked, your answer to each, and the brief given to a subagent. Five accessors
bring them out:

```python
import tallyhouse

rec = next(tallyhouse.records("14-cli"))
rec.tool_calls                  # -> tuple[ToolCall]     name, input, tool_use_id
rec.tool_results                # -> tuple[ToolResult]   tool_use_id, is_error, text
rec.ask_user_questions          # -> list[Question]      questions asked in this record
rec.spawn_prompts               # -> list[SpawnPrompt]   briefs given to subagents in this record
tallyhouse.answered_questions("14-cli")
                                # -> Iterator[AnsweredQuestion]  question and your exact answer
```

The first four are `Record` properties. `answered_questions` works on a whole
session, because the answer is in a later record than its question. `notes` holds what
you typed beside the options; a question answered with a note alone, no option chosen,
is left out unless you pass `notes_only=True`. `prefilled` is true when the call itself
already carried `answers`, so the answer may not be your choice. (None of the invented
transcripts holds a question page.)

### Each step with its outcome: `tool_trace()`

`tool_trace(session)` joins each tool call to its result, in the main transcript
and in every agent file, and tags each event with its lane and `agent_id`:

```python
import tallyhouse

for ev in tallyhouse.tool_trace("14-cli"):  # -> ToolEvent, the main transcript first
    ev.call.name, ev.call.input             # the step and its arguments, as stored
    if ev.result is not None:               # None: the transcript holds no result for it
        ev.result.is_error, ev.result.text  # the outcome
    ev.lane, ev.agent_id                    # where it is recorded: the main transcript, or an agent's file
```

An error can be a command that failed or a call that a hook blocked. Telling them
apart means reading the result's text, which is left to you.

`Record.thinking` returns the model's reasoning where a transcript holds it; in recent
ones it is mostly empty. `condense()` and `grep()` never show it. `voice_census()` counts
the record that holds it like any other.

## Progress notes: `Record.note`

What Claude tells you between tool calls is not always stored in its own words. A
remark longer than a sentence or two can come back from the API as a shorter
rewrite, inside a `thinking` block. That is a **progress note**. Nearly all such notes seen
so far came from Claude Fable 5, 5.1 and 5.2 and from Opus and Sonnet 5.5 and 5.6; short
remarks were stored word for word.

| Where | What you see |
|---|---|
| `Record.note` | the note; `Record.text` stays Claude's exact words and never holds one |
| `grep()` | a hit with `field == "note"`, under the voice that said it |
| `condense()` | how many were left out, or each note with `assistant="all"` (an orphan's entries only count them) |
| `coverage()` | how many notes there are, and how many were stored without text |
| `pauses()` | `notes_with_commands`: how many notes hold a command |
| the five fields above | nothing: no command or next step is lifted out of a rewrite |

So `.commands` can be short. `tallyhouse pauses` says so under the pause, with a `condense`
command that shows the note, or its first 600 characters unless you add
`--assistant-trunc`. `tallyhouse pauses 12-cli` is an example.

This is not rare: with recent models a large share of what Claude says between tool calls
can be stored only as a note. Some notes were stored without any text, above all those of
Claude Fable 5 up to 1 September 2026, and no search can find them. `LaneCoverage.notes`
and `LaneCoverage.notes_without_text` count yours.

## Where the transcripts are

Three settings, first match wins from left to right:

| `config()` argument | Command-line flag | Environment variable | Default |
|---|---|---|---|
| `projects_dir` | `--projects-dir` | `CLAUDE_PROJECTS_DIR` | `~/.claude/projects` |
| `state_dir` | `--state-dir` | `TALLYHOUSE_STATE_DIR` | `~/.claude/state` |
| `projects_yaml` | `--projects-yaml` | `CLAUDE_PROJECTS_YAML` | `<state_dir>/projects.yaml` |

Write full paths in all of them, and in the file below: `tallyhouse` does not expand `~`.

In the state folder `tallyhouse` looks for two optional files: `projects.yaml`, which you
write, and `turns_ceiling.json`, which only `selftest --bless` writes. The folder need not
exist.

### Naming your projects: `projects.yaml`

This file is optional, and you write it yourself. It tells `tallyhouse` which
folders belong to one project, so that its history stays together after a rename or
a move:

```yaml
projects:
  notes-app:                                 # the name you want to see
    cwd_patterns: ["/work/sample-project*"]  # working directories that belong to it
    aliases: ["sample-project"]              # names it had before
```

Nothing warns you of a misspelt key in it. `tallyhouse projects --json` shows the names and
aliases that came out. `portfolio: true` under a project is a mark for your own use:
`portfolio_projects()` lists the projects that carry it, and nothing else depends on it.

Without this file, a project is usually named after the last part of its working directory, so
`/work/notes-app` and `/old/notes-app` count as one project. `stranded_slugs()`, and a WARN
in `tallyhouse coverage`, then list the projects whose directory is gone from the disk: a
rename nobody recorded looks like that, and so does a project you deleted. With the file
above, the invented sessions are listed under `notes-app` and the WARN about them is gone.

### Two layouts

Claude Code writes the first of these. The second is for archives that keep a folder per
session. `tallyhouse` reads both:

```
live    <slug>/<sid>.jsonl            + <slug>/<sid>/subagents/
nested  <slug>/<sid>/<sid>.jsonl      + <slug>/<sid>/<sid>/subagents/
```

`sessions()` lists a session with several copies once, and `coverage()` counts every file.

`sessions(include_orphans=True)` also yields orphans, whose `path` is a folder and not a
file. Every call that takes a session accepts one. From the shell, `tallyhouse sessions
--orphans` lists them.

### One session in several folders

A session that moves into a worktree can leave files in two project folders. In older
versions of Claude Code its main transcript stays under the repository's folder, and later
agent output goes under the worktree's folder. From about 2.1.350 on, the main transcript
moves along. A session named by an id or a `SessionRef` reads every folder; one named by a
path reads only that folder.

When the main transcript itself has copies under several project folders, one of them is
read, usually the one under the folder of its recorded working directory. A copy that does not
open gives way to another, and a command that reads the session names it in a WARN. When none
of them opens, reading the session raises.

### Older copies of your transcripts: `preserve_roots`

A backup, a copy from another machine or an archive often still holds a transcript
that Claude Code has deleted. Name the `projects` folder of each, and `tallyhouse` looks there
before it reports an orphan. It searches by session id, so the names of the folders inside need
not match. A backup is asked only for orphans and for a session you name by its id. A session
of which nothing is left in the live folder is in no listing and no search; to search a
backup, pass its folder as `--projects-dir`.

```python
import tallyhouse

cfg = tallyhouse.config(preserve_roots=["/backups/2026-05-01/projects", "/backups/old-laptop/projects"])

tallyhouse.condense("14-cli", config=cfg)               # an orphan found in a backup renders in full
tallyhouse.sessions(config=cfg, include_orphans=True)   # and is listed like any other session
```

From the shell, `--preserved-root DIR` does the same and can be repeated. A folder that is
missing or cannot be searched is named in a WARN.

If you keep the list of backups in a file, `--corpus-map FILE` reads it, and so does
`tallyhouse.preserve_roots_from_corpus_map(path)`, which leaves out folders this
machine does not have:

```json
{"schema": "session_corpus_map/v1",
 "projects": {"notes-app": {"backup_locations": ["/backups/2026-05-01/projects"]}}}
```

## What could not be read

`tallyhouse coverage` prints how much of your folder parsed, one line per lane, and
what needs your attention. On the invented transcripts it starts like this:

```
$ tallyhouse coverage
main: 6 seen / 6 parsed / 0 unknown-schema  (100.0000%)
subagent: 1 seen / 1 parsed / 0 unknown-schema  (100.0000%)
NOTE main: 4 progress notes, reworded
```

The fourth line is the WARN about a project whose directory is gone: the invented
sessions were recorded in `/work/sample-project`, which your machine does not have.

The command scans main transcripts and agent files. From Python, `coverage()` scans the
main transcripts only, unless you ask for both:
`tallyhouse.coverage(lanes=("main", "subagent"))`. These fields of the answer name what is
missing or odd:

| Field | What it holds |
|---|---|
| `LaneCoverage.failures` | the files that did not count as parsed, each with the reason (at most 1,000); `failures_total` is the full count |
| `LaneCoverage.unreadable_files` | files that would not open, a dead link included |
| `LaneCoverage.unparsable_lines` | how many lines did not parse. A file can hold some and still count as parsed |
| `LaneCoverage.damaged_files` | agent files, journals and `.meta.json` that did not parse whole |
| `LaneCoverage.unknown_origin_kinds` | messages queued while Claude was working whose `origin.kind` this version does not know. Above zero, words of yours may be missing from the `HUMAN` records. Ordinary prompts are not checked |
| `LaneCoverage.unplaced_thinking` | `thinking` blocks with text that could be a note or reasoning. Above zero, something Claude told you may be going unseen |
| `Coverage.unlisted_folders` | folders that could not be listed or entered. A closed `subagents/` folder is not here but among the `failures` of the subagent lane |
| `Coverage.files_beyond_depth` | transcripts that lie deeper than the two layouts; no listing and no search reads them |

`tallyhouse coverage --json` carries all of them except `unparsable_lines`.

A project folder that cannot be listed or entered is not read as empty: the commands name it,
and `--json` has the key `unlisted_folders`. A transcript that is a dead link, a named pipe, a
socket or a device is skipped, never opened, and the commands that go through all your sessions
name it. A command that is given the path of a session looks through no other folder, so it
names neither.

In Python, these functions say what a call skipped. Give them the `config` you gave the
call, except the two marked below; without it they answer for the default settings. Import
them by name, since `tallyhouse.sessions` is the call and hides its module:

```python
from tallyhouse import fold
from tallyhouse.preserve import unusable_roots
from tallyhouse.sessions import broken_links, unlisted_folders, unreadable_headers

broken_links()              # dead links the last sessions() or lookup by id skipped
unlisted_folders()          # folders it could not list or enter
unreadable_headers()        # no config: some of the transcripts that would not open
fold.broken_links()         # the same three for the last projects() or canonical(), all with config
fold.unlisted_folders()
fold.unreadable_headers()
fold.config_error()         # why projects.yaml could not be used, or None
unusable_roots(["/backups/2026-05-01/projects"])   # no config: which of these backups cannot be searched, and why
```

`sessions()` does its work when you start to read it, so ask afterwards. Neither
`unreadable_headers` is a full list, because a listing need not open every transcript. For
that, use `coverage()` with its `unreadable_files` and `unlisted_folders`.

The commands also end with a WARN on stderr for a broken `projects.yaml` and for a backup
folder that they could not search, and `--json` carries the same facts under `warnings`. A
missing `projects.yaml` at the default place stays silent.

A damaged or unreadable file of agent output does not stop `subagents` or `condense`:
they name it in a WARN, or in `damaged_files` with `--json`, and answer from the rest. From
Python, pass `ondamage=` to hear of it; without it an unreadable file raises its `OSError`. A
folder of agent output that cannot be listed does stop them: they name it and exit 7.

### Newer CLI versions: the WARN and `census`

The parser is checked up to Claude Code `2.1.354` as of this release, the newest version
among the transcripts that `tallyhouse selftest` reads. A transcript written by a newer CLI
is read all the same. `coverage`, `records`, `pauses`, `answers` and `condense` then print a
WARN with both versions (`coverage --json` sets `ceiling_exceeded` instead). Claude Code is
released often, so expect to see it. A newer `tallyhouse` may know the version:
`pip install --upgrade tallyhouse`. The `selftest --bless` that the WARN names as well raises
the limit only with a `--fixtures-dir` of your own.

`tallyhouse census` is made for a cron line. It exits 6 when your main sessions hold a newer
CLI release, a record or a `thinking` block of a kind the parser does not know, or a queued
message with an unknown `origin.kind`. It exits 7 when it found none of that but no transcript
parsed. It names every transcript it could not read and judges the rest. It does not read agent
files; `coverage` does. When either finds something new in the format, it says where to
report it.

Exit 0 is no proof that nothing moved: an ordinary prompt marked in a new way goes unnoticed,
and so does a version such as `2.2.0-dev.1`. A tool call with a high `version` among its
arguments can raise a false alarm.

### Exit codes

| Code | Name | Meaning |
|---|---|---|
| 0 | `EXIT_OK` | done; for `census`, no drift |
| 2 | `EXIT_ARGV` | bad arguments, a name that `canonical` cannot resolve, or a `--bless` that could not be written |
| 3 | `EXIT_NO_PAUSES` | `selftest` failed or had nothing to check |
| 4 | `EXIT_SLUG_MISS` | no such project, `--slug` folder or session |
| 5 | `EXIT_NO_CORPUS` | no transcript was found: the projects folder is missing or holds none, or the folders in it cannot be listed. A command that names a session or a project can exit 4 instead |
| 6 | `EXIT_DRIFT` | `census` found drift |
| 7 | `EXIT_NOTHING_READ` | what was found could not be read: no transcript parsed (`coverage`, and `census` when it saw no drift), or a file or folder the command needs does not open |
| 8 | `EXIT_ORPHAN` | `pauses` or `answers` on an orphan: its main transcript is gone |

Every name can be imported from `tallyhouse`. With exit 2, 4 or 5, and sometimes with 7,
`--json` prints nothing and stderr says why (`selftest --bless` still prints its result).

## The command line

`tallyhouse coverage|sessions|projects|canonical|records|pauses|subagents|answers|condense|grep|census|selftest`
is a diagnostic surface, with a subcommand for the main public calls. Its readable
output can change without notice; the stable surface is the Python one above. Every
`--json` payload carries a versioned `schema` tag (`"tallyhouse-<subcommand>/v1"`), and a
listing is under `rows`. Keys may be added within a version; a removal, a rename or a change
of type raises the number.

Worth knowing:

- `tallyhouse grep <regex> [-i] [--since 30d] [--project P] [--voice V] [--json]` finds
  where a pattern appears in past sessions, in your prompts by default.
- `tallyhouse answers <session>` lists what you chose on each question page and what you
  typed beside it; `[prefilled]` marks an answer that was already in the call.
- `tallyhouse pauses <session>` prints the state of each pause, the start of its headline,
  its commands and its next steps. `tallyhouse subagents <session>` prints the status of each
  run, the start of its headline and only the number of its commands. With `--json` both
  give the five fields in full.
- `tallyhouse coverage --worst N` lists the N project folders per lane with the lowest
  share of parsed files.
- `tallyhouse condense <session-or-dir> [--budget-chars N] [--injected pointer|omit|verbatim]`
  prints the rendering; `--assistant all` adds what Claude said between tool calls,
  progress notes included, and `--json` adds every size and count.
- `tallyhouse records <session> --json` includes `tool_names`, `note`,
  `ask_user_questions` and `spawn_prompts`. `text` and `note` are cut at 200 characters
  there, and `text_truncated` and `note_truncated` say so; `records()` gives them whole.

## Let Claude search: the skill

The repository holds a [skill](https://github.com/cypwin/tallyhouse/blob/main/skills/tallyhouse/SKILL.md)
with which Claude answers questions about your past sessions through this command, such as
"have we discussed X?". The PyPI package does not contain it. To add it for all your projects:

```
git clone https://github.com/cypwin/tallyhouse.git
mkdir -p ~/.claude/skills
cp -r tallyhouse/skills/tallyhouse ~/.claude/skills/
```

It looks for the command on your `PATH` and in `~/.local/bin` (see "Installation"). What the
command prints then goes to the model, like the output of any command Claude runs.

Two short programs to start from are in the repository too:
[commands_from_session.py](https://github.com/cypwin/tallyhouse/blob/main/examples/commands_from_session.py)
prints the commands of one session, and
[choose_model_by_size.py](https://github.com/cypwin/tallyhouse/blob/main/examples/choose_model_by_size.py)
renders a session and chooses a model by its size.

## Import rule

Seven calls (`records`, `coverage`, `sessions`, `subagents`, `config`, `condense`, `census`)
share their name with the module that holds them, and the call wins: `tallyhouse.records`
is the function. To reach such a module, import the name you want from it:

```python
from tallyhouse.records import Transcript, load     # always the real module
from tallyhouse.coverage import LaneCoverage        # always the real module
```

Names exported by `tallyhouse` itself are the public surface. Modules behind it can change
shape in any release.

## Two lane enums

"Lane" means two things here, so there are two enums and no plain `Lane`. `VoiceLane` (MAIN or
SIDECHAIN) says whether a record belongs to the session itself or to an agent. `ScanLane` (MAIN
or SUBAGENT) names the two parts of a `coverage()` scan.

Compare lanes with `is`, never `==`: `VoiceLane.MAIN == ScanLane.MAIN` is `True`, and the
two are the same key in a dict.

## Known limitations

- **One person's transcripts.** The parser was built and measured on the author's own
  sessions. Other setups may hold shapes it has never met. `tallyhouse coverage` and
  `tallyhouse census` are there to show that.
- **It follows an undocumented format.** It is checked up to CLI 2.1.354. A newer CLI can
  break a reading without an error, and then needs a new release.
- **Systems.** The test suite runs on Linux, with Python 3.10 to 3.14. macOS and Windows
  were not tested for this release.
- **Commands are found by a fixed list of first words.** An empty list does not prove that
  Claude gave no command.
- **Some code blocks are misread.** When the opening line of a block holds more than a tag,
  as in `bash title=x`, the block is missed, and prose after it can be read as code.
- **`subagents()` can miss an agent.** It does not list one that is recorded inside the main
  transcript, and it can leave out a workflow agent that has no transcript of its own. A file
  `agent-….jsonl` that lies directly in a project folder is listed as a session.
- **Damaged lines in a main transcript are skipped without a WARN.** Such a transcript can
  still count as parsed and as searched. Only `LaneCoverage.unparsable_lines` counts them.
  `grep` and `records` skip damaged lines of agents' files in the same way. A transcript of
  which no line can be read looks like an empty session, and only `coverage` names it.
- **Older transcripts are read by shape.** Files without `promptSource` give a less certain
  answer to who typed a record.
- **Some of what Claude said is reworded or lost.** See "Progress notes".
- **Nothing is redacted.** Output holds the exact words of your sessions, with any password
  or private name in them. Read it before you share it. Control characters in a transcript
  can reach your terminal as they are; add `| cat -v` to see them.

## Status

Beta, and written by one person. The licence is
[MIT](https://github.com/cypwin/tallyhouse/blob/main/LICENSE). The
[changelog](https://github.com/cypwin/tallyhouse/blob/main/CHANGELOG.md) says what each
version changed.

**Reporting a fault:** open an issue at https://github.com/cypwin/tallyhouse/issues. These
help most: `tallyhouse --version`, `tallyhouse selftest`, your Claude Code version, and the
smallest invented transcript that shows the fault. Never send a real transcript: it holds
your exact words. The output of the other commands can hold them too, with your paths and
project names, so read it before you paste it. For a security problem use the private form
named in [SECURITY.md](https://github.com/cypwin/tallyhouse/blob/main/SECURITY.md).

**Changing the code:**
[CONTRIBUTING.md](https://github.com/cypwin/tallyhouse/blob/main/CONTRIBUTING.md)
says how to set up a checkout and run the tests.

**AI disclosure:** parts of this project were developed with AI assistance
and human review.
