# Contributing

Small, focused pull requests are welcome. There is no CLA and no bug bounty.
Security problems go through the
[private advisory form](https://github.com/cypwin/tallyhouse/security/advisories/new),
never a public issue. See [SECURITY.md](SECURITY.md).

tallyhouse is kept by one person in spare time. For anything larger than a small fix,
open an issue first, so that you do not write something that cannot be merged.

## Never send a real transcript

Transcripts hold private text. Do not paste one into an issue, a test or a commit. Every
transcript in this repository is invented, and a new one must be too: copy the shape of
the records, and make up every text, id and path.

The six that ship with the package are in
[src/tallyhouse/_fixtures/transcripts](src/tallyhouse/_fixtures/transcripts/README.md).
That page says what each one checks and how to add one. The scripts that wrote them are in
`tests/fixtures/`. `tests/invented_sessions.py` builds three more sessions for the tests.

## Set up

You need Python 3.10 or newer.

```bash
git clone https://github.com/cypwin/tallyhouse.git
cd tallyhouse
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Before you open a pull request

```bash
.venv/bin/python -m pytest
.venv/bin/ruff check src tests examples
.venv/bin/mypy src
.venv/bin/tallyhouse selftest
```

The tests never read your own sessions, and take well under a minute. GitHub runs the same
checks on every pull request, the tests on Python 3.10 to 3.14. It also builds the package
and runs it outside the checkout.

Add a test that fails without your change. Many tests say in their first lines which mistake
they catch, after the word "Mutation". Please do the same.

Two checks run only on the author's side. The parser is also tested against recordings of
real sessions, which are not published, so a change can pass here and still need work. And
before a release the files are searched for passwords and private names.

## Rules the code keeps

- **It never calls a model and never summarises.** What it returns is exact text, counts,
  fields and labels. Who wrote a record is read from its fields and shape, never from its
  meaning.
- **It only reads.** The one file it writes is `turns_ceiling.json`, for
  `selftest --bless`. It opens no connection and starts no program.
  `tests/test_only_reads.py` checks this, and it must know every new command and call.
- **What is missing has to show.** An unknown record type, a damaged line or a folder that
  cannot be read is counted or named. A change must not turn one into an empty or shorter
  answer without a word. Where that still happens, the README says so under "Known
  limitations".
- **The interface is stable within a version.** That covers the names in
  `tallyhouse.__all__`, the exit codes, and the keys of each `--json` output. Keys may be
  added. Removing or renaming one raises the number in its `schema` tag. A change that breaks
  users raises the middle number of the version and is marked **BREAKING** in
  [CHANGELOG.md](CHANGELOG.md).
- **The version stands in two places**, `pyproject.toml` and `src/tallyhouse/__init__.py`.
  Raise it with every change to what a call returns.
- **The README's examples are real.** They run as printed on the six invented transcripts.
  When you change what a command prints, change it there too.
- **Python 3.10 has to work.** mypy and ruff notice much of what 3.10 lacks. The tests on
  GitHub, which also run on 3.10, notice the rest.

Your contribution is published under the project's [MIT licence](LICENSE).
