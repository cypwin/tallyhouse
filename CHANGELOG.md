# Changelog

## 0.2.23

The first release. On PyPI, 0.0.1 only held the name.

- Reads the transcripts that Claude Code keeps under `~/.claude/projects/` and returns
  them as typed Python data: projects, sessions, records with who wrote them, pauses,
  subagents, your answers on question pages, and each tool call with its result.
- `grep()` searches your past sessions, and says how many it searched and which it could
  not read.
- `condense()` renders one session as text within a number of characters. Its passages
  are copied from the transcript, never summarised.
- `coverage()` and `census()` say how much could be read, and whether the format of the
  transcripts has changed.
- The command `tallyhouse` gives the main calls in a shell. Every `--json` output
  carries a version tag.
- It only reads your transcripts, and it opens no network connection.
- Checked with transcripts of Claude Code up to 2.1.354. Newer ones are read too;
  `coverage`, `records`, `pauses`, `answers` and `condense` then print a WARN.
- Needs Python 3.10 or newer and `pyyaml`. Tested on Linux.

What it cannot do is in the README, under "Known limitations".

## Version numbers

While the version starts with 0, the interface can still change, but never without a word:

- A change that breaks code or scripts using tallyhouse raises the middle number, as from
  0.2 to 0.3. It is marked **BREAKING** here, with what to do.
- Everything else raises the last number, a corrected reading included. So the version
  changes whenever a call returns something different, and you can use
  `tallyhouse.__version__` as part of a cache key.
