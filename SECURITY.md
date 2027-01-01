# Security policy

tallyhouse reads your Claude Code transcripts, which hold private text. Its promise is that
it only reads them. Reports of a way around that are welcome.

## Report a problem

Use GitHub's private form:
[github.com/cypwin/tallyhouse/security/advisories/new](https://github.com/cypwin/tallyhouse/security/advisories/new).
It keeps the report between us until a fix is out. It is the only channel. Please do not
open a public issue for a security problem.

Say which version you use (`tallyhouse --version`), what you did, what happened, and what
somebody could gain by it. Use invented transcripts, never real ones. If an AI tool found
the problem or wrote the report, say so, and check first that it happens on a real
installation. Reports that nobody has reproduced are closed.

There is no bug bounty. If you like, you are named in the advisory and the changelog.

## Supported versions

| Version | Fixes |
|---|---|
| 0.2.x | Yes, in a new release |

## What counts

- A call or a command changes, moves or deletes a file. The one exception is
  `turns_ceiling.json` in the state folder, which `tallyhouse selftest --bless` writes.
- tallyhouse opens a network connection or starts another program.
- A crafted transcript, `projects.yaml` or list of backups makes tallyhouse run code.

## What does not

- Output holds the exact words of your sessions, with any password in them. Nothing is
  redacted, and the README says so.
- Text output can pass control characters from a transcript on to your terminal. This is
  known. `| cat -v` shows them, and `--json` escapes them.
- Somebody who can already read your home folder can read the transcripts without
  tallyhouse.
- A session that is missed, or a record under the wrong name, is a fault and not a
  security problem. Open an [issue](https://github.com/cypwin/tallyhouse/issues) with an
  invented transcript that shows it.

## What to expect

One person reads the reports, sorts them and writes the fixes. There is no promised answer
time. The code has had no outside audit.
