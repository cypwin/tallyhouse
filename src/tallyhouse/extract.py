"""Pull the actionable bits out of turn-final prose.

**Never synthesise.** Every string this module returns is a verbatim substring
of what the assistant actually wrote. A command in other words can't be run:
``git stash pop && npm test`` is useful, "restore the changes and test again" is
not.

Most code blocks carry no tag, so blocks with any tag are read and the first word
of a line decides. A ```` ```yaml ```` block simply holds no line that starts with
a command word and contributes nothing.

Finding nothing is a valid result, and must render as "none found" rather than as
an empty section that looks broken.
"""
from __future__ import annotations

import re

# Command heads worth offering as copy-paste. Deliberately conservative: a
# false positive costs the reader more than a miss, because the entire point is
# a short list they can trust without re-reading the session.
_CMD_HEAD = re.compile(
    r"^\s*(?:\$\s+)?("
    r"cd\s|git\s|gh\s|conda\s|mamba\s|source\s|\./|bash\s|sh\s|zsh\s"
    r"|python3?\s|pytest\b|pip\s|uv\s|npm\s|npx\s|pnpm\s|yarn\s|node\s|deno\s"
    r"|make\s|cargo\s|go\s|docker\s|kubectl\s|systemctl\s|systemd-run\s"
    r"|rg\s|jq\s|curl\s|ssh\s|scp\s|rsync\s|tar\s|chmod\s|ln\s|ls\s|mkdir\s|patch\s"
    r"|export\s|PYTHONPATH=|CLAUDE_[A-Z_]+=|[A-Z][A-Z0-9_]*=\S+\s+\S"
    r")"
)
_FENCE = re.compile(r"^\s*```([A-Za-z0-9_+-]*)\s*$")

# Conventional-commit branch prefixes. `docs` is left out: prose says
# "docs/guide.md" too often.
_BRANCH = re.compile(r"\b((?:feat|fix|chore|refactor|test|perf|ci|exp)/[A-Za-z0-9._\-/]+)")
_SHA = re.compile(r"\b(?:commit\s+)?([0-9a-f]{7,40})\b")
# Three home shapes: `~`, and a user's folder under `home` (Linux) or `Users` (macOS).
_PATH = re.compile(
    r"(?<![\w`])((?:~|/(?:home|Users)/[A-Za-z0-9._-]+)/[A-Za-z0-9._\-/]+)"
)

# Phrases that mark a deferred or next-step statement; matched
# case-insensitively at sentence scale, never used to rewrite the sentence
# itself.
_NEXT_CUE = re.compile(
    r"\b(next (?:step|up|session)|still (?:need|needs|to do|outstanding)|"
    r"remaining|not yet (?:done|shipped|applied)|deferred|blocked on|"
    r"say the word|when you(?:'re| are) ready|left to do|TODO)\b",
    re.IGNORECASE,
)

# What follows `»next:` (or `>>next:`) on a line is a note to the next session, a
# marker you can use in your own prompts. `_NEXT_CUE` infers from phrasing; a
# rider was stated as an instruction.
_RIDER_CUE = re.compile(r"(?:»|>>)\s*next:\s*", re.IGNORECASE)


def _dedup(seq: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def commands(text: str) -> list[str]:
    """Lines that start with a known command word, as the assistant wrote them.
    Duplicates are dropped. A leading ``$`` is removed in a fenced block and stays
    in inline code.

    First the lines of blocks fenced with three backticks, with **any** tag or
    none (see module docstring), in order; then inline backtick spans of 4 to 300
    characters that hold a space. So an inline command written before a fenced one
    comes back after it.

    Inline code of one to three characters is passed over, and its closing backtick is
    then taken for an opening one: on the rest of that line a command in inline code can be
    missed, and the prose between two pieces of code can come back as a command.

    A tag is letters, digits, ``_``, ``+`` and ``-``. An opening line that holds
    more, such as ``bash title=x``, is not seen as a fence, so its block is missed,
    and from its closing fence on prose is read as code and code as prose.

    Known words only (``_CMD_HEAD``): ``sudo``, ``mv``, ``cp``, ``rm`` and any
    other word not on the list is not found. A command spread over several lines
    is not joined: each line stands alone, and only those that start with a
    known word come back.

    A fenced block that echoes OUTPUT rather than input contributes nothing
    unless a line of it starts with a known word.
    """
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            continue
        s = line.rstrip()
        if not s or s.lstrip().startswith("#"):
            continue
        if _CMD_HEAD.match(s):
            # Strip only a leading shell prompt marker; never touch the rest.
            out.append(re.sub(r"^\s*\$\s+", "", s).strip())

    for m in re.finditer(r"`([^`\n]{4,300})`", text):
        s = m.group(1).strip()
        if _CMD_HEAD.match(s) and " " in s:
            out.append(s)

    return _dedup(out)


def paths(text: str, *, guard_existence: bool = False) -> list[str]:
    """Paths in a home folder mentioned in the prose, in the three shapes of
    ``_PATH``. One written directly after a backtick or a letter is not found, and a path
    ends at a space and at any character that is not a plain letter, a digit, ``.``, ``_``,
    ``-`` or ``/``.

    ``guard_existence`` filters to paths that exist right now. It is OFF by
    default and must stay off for the default render: a path the assistant
    promised to create is exactly the interesting case, and silently dropping
    it because it does not exist yet would hide the most actionable line in the
    message.
    """
    from pathlib import Path as _P

    out: list[str] = []
    for m in _PATH.finditer(text):
        p = m.group(1).rstrip(".,);:")
        out.append(p)
    out = _dedup(out)
    if guard_existence:
        out = [p for p in out if _P(p).expanduser().exists()]
    return out


def refs(text: str) -> list[str]:
    """Branch names with a known prefix (``feat/``, ``fix/`` …) and commit SHAs of
    7 to 12 characters. A full 40-character SHA is not found."""
    out: list[str] = []
    for m in _BRANCH.finditer(text):
        out.append(m.group(1))
    for m in _SHA.finditer(text):
        s = m.group(1)
        # A bare hex run inside a path, or an all-digit number, is noise.
        if 7 <= len(s) <= 12 and not s.isdigit():
            out.append(s)
    return _dedup(out)


def next_steps(text: str) -> list[str]:
    """Sentences that state something deferred, outstanding, or next.

    Each is returned verbatim, from its start to its full stop or line break, so a
    condition on the same line ("...once the tests pass") stays with it and one on
    the next line does not. A sentence of more than 400 characters is left out.

    A sentence carrying a ``»next:`` rider marker is excluded here: stated
    directives belong to :func:`riders`, and reporting the same line in both
    lanes would double-count it.
    """
    out: list[str] = []
    for raw in re.split(r"(?<=[.!?])\s+|\n", text):
        s = raw.strip().lstrip("-*• ").strip()
        if not s or len(s) > 400:
            continue
        if _RIDER_CUE.search(s):
            continue
        if _NEXT_CUE.search(s):
            out.append(s)
    return _dedup(out)


def riders(text: str) -> list[str]:
    """Explicit ``»next:`` directives to the next session, verbatim and whole.

    One rider per line; the payload after the marker is returned exactly as
    written. The marker itself is framing and is stripped, the same way
    :func:`commands` strips a leading ``$`` prompt — the payload is never
    touched. A line whose payload is empty or implausibly long (>400 chars,
    matching :func:`next_steps`) contributes nothing; truncating would break
    the verbatim-whole contract, so such a line is skipped, not shortened.

    What follows ``»next:`` on a line is a note to the next session. Use it in
    your own prompts if you like. A marker inside a code block or between
    backticks is quoted, not meant, and is ignored.
    """
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        # Ranges covered by inline backtick spans; a marker starting inside one
        # is being quoted, not issued. Backticks *after* an unquoted marker are
        # part of the verbatim payload and are left untouched.
        spans = [mm.span() for mm in re.finditer(r"`[^`\n]*`", line)]
        for m in _RIDER_CUE.finditer(line):
            if any(a <= m.start() < b for a, b in spans):
                continue
            s = line[m.end():].strip()
            if s and len(s) <= 400:
                out.append(s)
            break
    return _dedup(out)


def status_token(text: str) -> str:
    """The self-reported status at the head of a subagent report.

    Order matters: the compound tokens must be tested before their substrings,
    or ``DONE_WITH_CONCERNS`` reports as a clean ``DONE``.

    A token counts anywhere in the first 400 characters, in any letter case and
    also inside a longer word, so "not done yet" and "abandoned" read as ``DONE``.
    ``DONE`` is looked for last, so "Done, 0 failed" reads as ``FAILED``. ``"?"``
    when there is none.
    """
    head = text.lstrip()[:400].upper()
    for token in ("DONE_WITH_CONCERNS", "NEEDS_CONTEXT", "BLOCKED", "FAILED", "DONE"):
        if token in head:
            return token
    return "?"
