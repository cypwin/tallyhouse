"""Transcript loading, session resolution, and the known record types.

Where a rule has a trap, the trap is documented at the rule.

A wrong path must not resolve to an EMPTY result that looks like a true
negative: this module never returns empty where it means "I could not look".
Exit codes and exception classes live in :mod:`tallyhouse.errors`.
"""
from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import stat
import sys
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .config import default_projects_dir as default_projects_dir  # re-export
from .config import default_state_dir
from .errors import (
    NoCorpus,
    SlugMiss,
    TallyhouseError,
)

# ── the known record types ───────────────────────────────────────────────────
#
# The record types this version knows. The value has no meaning, only the key is
# read. A type that is missing here is counted and reported by ``coverage()`` and
# ``census()``, never dropped.
KNOWN_RECORD_TYPES: dict[str, int] = {
    "attachment": 1,
    "assistant": 1,
    "user": 1,
    "last-prompt": 1,
    "permission-mode": 1,
    "ai-title": 1,
    "mode": 1,
    "file-history-snapshot": 1,
    "system": 1,
    "queue-operation": 1,
    "custom-title": 1,
    "agent-name": 1,
    "file-history-delta": 1,
    "worktree-state": 1,
    "bridge-session": 1,
    # `{"type": "atis-latch", "atis": "...", "sessionId": "..."}` — bookkeeping
    # of the CLI, no message content.
    "atis-latch": 1,
    # `{"type": "cost-state", "sessionId": …, "totalCostUSD": …, "modelUsage":
    # {…}}` — what the session cost, no message content. Since about CLI 2.1.245.
    "cost-state": 1,
    # The api-request trio came with CLI 2.1.302. None of the next five carries
    # user text that is not also elsewhere: a message typed while Claude works is
    # in a `queued_command` attachment, which `voice.classify` reads (see
    # `voice.mid_turn_text`).
    #
    # `{"type": "api-request-blob", "hash": …, "message": {"role", "content"}}`
    # — one content-addressed API message, the request payload the CLI sent.
    # CARRIES CONTENT, but only copies: system prompt, tool results, and the
    # wrapped form of user text already present in a `user` or
    # attachment record. Deliberately unvoiced, or every message counts twice.
    "api-request-blob": 1,
    # `{"type": "api-request", "params": {…}, "tail": [<blob hash>…], "keep": n,
    # "shapeHash": …}` — request metadata pointing at blobs by hash. No content.
    "api-request": 1,
    # `{"type": "api-request-shape", "shapeHash": …, "shape": {"system", "tools"}}`
    # — the system prompt and tool schemas, once per distinct shape. No message
    # content.
    "api-request-shape": 1,
    # `{"type": "agent-color", "agentColor": "blue", "sessionId": …}` — UI
    # bookkeeping, no content.
    "agent-color": 1,
    # `{"type": "continued-in", "continuedInSessionId": …}` — a pointer to the
    # session that continued this one. No content.
    "continued-in": 1,
    # The next five were first seen with CLI 2.1.350; 2.1.354 writes the same. None
    # of them holds text that is not also elsewhere, so none is voiced.
    #
    # `{"type": "api-request-route", "provider": …, "credential":
    # "login"}` — which provider and kind of sign-in served a request.
    "api-request-route": 1,
    # `{"type": "call-started", "toolUseId", "name", "input": {…}, "promptUuid",
    # "lastRowUuid"}` — a tool call as it starts, before or after its assistant
    # record. CARRIES CONTENT, but only a copy: every one matches an assistant
    # `tool_use` by id. Deliberately unvoiced, or every call counts twice.
    "call-started": 1,
    # `{"type": "session-owner", "accountUuid", "organizationUuid"}` — the
    # signed-in account, as ids. No content.
    "session-owner": 1,
    # `{"type": "relocated", "relocatedCwd": "/abs/path"}` — the folder the
    # session moved to, on entering or leaving a worktree, then repeated after
    # each request. The last one names the folder whose slug the transcript now
    # sits under. No content.
    "relocated": 1,
    # `{"type": "tools-used", "tools": ["Bash", …]}` — tool names. No content.
    "tools-used": 1,
    # `{"type": "declined-call", "call": {"id", "name", "input", "message",
    # "at", "madeElsewhere", …}}` — a tool call that was refused, written again
    # with `personWroteAt` / `personSentAt` (times, no words) once the user sends
    # a message. CARRIES CONTENT, none of it the user's: `message` is the CLI's
    # own refusal text, which is also in the call's `tool_result`; a call
    # `madeElsewhere` was a subagent's. Unvoiced.
    "declined-call": 1,
}
CENSUS_DATE = "2026-08-07"  # when the list was first taken

# The newest CLI version among the shipped transcripts that `selftest` passes.
# Raise it only together with a transcript of that version. A transcript
# claiming a higher version still parses, but the CLI prints a WARN ABOVE the
# content rather than quietly presenting possibly misread output as fact.
VALIDATED_VERSION_CEILING = "2.1.354"

# Where `--bless` records a user-raised ceiling, under the state dir.
CEILING_STATE_FILE = "turns_ceiling.json"


# ── the cwd -> slug rule ─────────────────────────────────────────────────────


def slug_for(path: str | Path) -> str:
    """Claude Code's cwd->slug rule: every non-alphanumeric char becomes ``-``.

    Two traps, both verified against a real ``~/.claude/projects`` listing —
    each one gives an empty answer that looks like a real one if got wrong, because a bad
    slug globs an absent directory to ``[]``, not an error:

    1. ``_`` and ``.`` collapse to ``-`` as well as ``/``. A naive
       ``.replace("/", "-")`` misses this and yields a slug that does not
       exist.

    2. The rule runs on the LITERAL cwd, not the symlink-resolved one. Calling
       ``Path.resolve()`` here silently sends the caller into the wrong
       namespace when a cwd is reached via a symlink.

    Absolute, never resolved.
    """
    return re.sub(r"[^A-Za-z0-9]", "-", os.path.abspath(str(path)))


# ── session resolution ───────────────────────────────────────────────────────


def _nearest_slugs(projects_dir: Path, wanted: str, *, limit: int = 8) -> list[str]:
    """Slugs that plausibly match ``wanted`` — the did-you-mean list for exit 4.

    Includes the symlink twin explicitly: a symlinked cwd keeps its sessions
    under the OTHER path's slug, which is the single most common way a user
    lands here with an empty result and no idea why.
    """
    if not projects_dir.is_dir():
        return []
    stem = wanted.rstrip("-")
    near = {
        p.name
        for p in projects_dir.iterdir()
        if p.is_dir() and (p.name.startswith(stem[:28]) or stem.startswith(p.name[:28]))
    }
    return sorted(near)[:limit]


def resolve_project_dir(
    *,
    projects_dir: Path,
    cwd: str | Path | None = None,
    slug: str | None = None,
    project: str | None = None,
) -> Path:
    """The transcript directory for a project. Raises rather than returning [].

    ``project`` is a convenience: a bare name like ``app`` matches any slug
    ending in that name, so the user need not know the slug encoding at all.
    """
    if not projects_dir.is_dir():
        raise NoCorpus(
            f"no transcript corpus at {projects_dir}",
            hint=(
                "Claude Code writes session transcripts to ~/.claude/projects/.\n"
                "  If this machine has them elsewhere, set CLAUDE_PROJECTS_DIR or\n"
                "  pass --projects-dir. If this is a fresh machine, there is\n"
                "  nothing to read yet — that is not a bug in this tool."
            ),
        )
    entries = [p for p in projects_dir.iterdir() if p.is_dir()]
    if not entries:
        raise NoCorpus(
            f"{projects_dir} exists but holds no project directories",
            hint="No Claude Code session has ever been recorded under this path.",
        )

    if project:
        matches = [p for p in entries if p.name.rstrip("-").endswith(project.replace("_", "-"))]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise SlugMiss(
                f"no project directory matching {project!r}",
                hint="did you mean:\n    " + "\n    ".join(sorted(p.name for p in entries)[:10]),
            )
        # Ambiguity is a real answer, not something to guess past.
        raise SlugMiss(
            f"{project!r} matches {len(matches)} project directories",
            hint="be specific with --slug:\n    "
            + "\n    ".join(sorted(p.name for p in matches)[:10]),
        )

    wanted = slug if slug else slug_for(cwd if cwd is not None else Path.cwd())
    target = projects_dir / wanted
    if target.is_dir():
        return target

    # EVERY slug begins with "-", because the rule maps a leading "/" to "-".
    # argparse therefore refuses the slugs this tool itself prints:
    # `--slug -home-user-projects-app` is parsed as an unknown OPTION and
    # dies with "expected one argument". Only `--slug=-home-…` survives, which
    # nobody guesses. So a slug typed without its leading dash resolves too —
    # the same forgiveness `--project` already offers, applied to the form the
    # user is most likely to have copied off the screen.
    if slug and not slug.startswith("-"):
        dashed = projects_dir / f"-{slug}"
        if dashed.is_dir():
            return dashed

    near = _nearest_slugs(projects_dir, wanted)
    # The symlink twin: resolve the cwd and offer that slug too (trap 2 above).
    if not slug and cwd is not None:
        twin = slug_for(os.path.realpath(str(cwd)))
        if twin != wanted and (projects_dir / twin).is_dir() and twin not in near:
            near.insert(0, twin)
    hint = ("did you mean:\n    " + "\n    ".join(near)) if near else (
        "no similarly-named project directory exists either"
    )
    raise SlugMiss(f"no transcript dir {wanted!r} under {projects_dir}", hint=hint)


# ── the two on-disk layouts ──────────────────────────────────────────────────
#
# LIVE (``~/.claude/projects``, what the CLI writes):
#     <slug>/<sid>.jsonl                 main-lane transcript
#     <slug>/<sid>/subagents/            agent output (sidecar)
#
# NESTED (an archive with one folder per session):
#     <slug>/<uuid>/<uuid>.jsonl         main-lane transcript
#     <slug>/<uuid>/<uuid>/subagents/    agent output
#
# An ORPHAN is a tree whose main-lane file was retention-deleted while
# ``subagents/`` survived: ``<slug>/<sid>/subagents/`` (live) or
# ``<slug>/<uuid>/<uuid>/subagents/`` (nested) with no ``<sid>.jsonl`` at
# either depth.
#
# Layout is NOT a config knob — detection has no ambiguity. The nested file is
# name-bound to its directory (``<x>/<x>.jsonl``), and the live layout never
# produces that shape: a live ``<sid>/`` dir holds ``subagents/`` and
# ``tool-results/``, never ``<sid>.jsonl``. So every enumerator below accepts
# both layouts at once and a mixed directory simply yields both copies.
# :func:`tallyhouse.subagents.session_root` (``transcript.parent /
# transcript.stem``) already lands on the right ``subagents/`` for either.


#: Called with each ``OSError`` that stopped a folder being listed (its
#: ``filename`` is the folder). See :func:`_scan`.
OnError = Callable[[OSError], None]


class BrokenLink(OSError):
    """A main transcript that is a symlink leading to no file it can open (the
    target is gone, loops, or sits behind a refused folder), or that is itself
    a named pipe, socket or device. ``filename`` is the link itself, not a
    folder: :class:`Unlisted` keeps the two apart."""


class Unlisted:
    """Collects the folders an enumeration could not list, once each.

    Pass it as ``onerror`` to :func:`session_files` / :func:`orphan_roots`
    (both may list the same folder in one pass); :attr:`paths` is sorted, so
    two passes over one tree agree. A folder tallyhouse
    cannot list is NAMED by every answer built on the listing, never read as
    an empty folder, and never raised either, which would kill the whole
    answer over one folder. :attr:`broken_links` holds the transcripts that
    are a :class:`BrokenLink`, sorted too.
    """

    def __init__(self) -> None:
        self._seen: set[Path] = set()
        self._links: set[Path] = set()

    def __call__(self, err: OSError) -> None:
        if err.filename is not None:
            seen = self._links if isinstance(err, BrokenLink) else self._seen
            seen.add(Path(os.fsdecode(err.filename)))

    @property
    def paths(self) -> tuple[Path, ...]:
        return tuple(sorted(self._seen))

    @property
    def broken_links(self) -> tuple[Path, ...]:
        return tuple(sorted(self._links))


def blocked_at(path: Path) -> Path:
    """The folder that refused a ``stat()`` of ``path``: the nearest ancestor
    that can itself be looked up. ``path`` when it can be."""
    while path != path.parent:
        try:
            os.lstat(path)
        except (FileNotFoundError, NotADirectoryError):
            break
        except OSError:
            path = path.parent
        else:
            break
    return path


def unlisted_hint(paths: Sequence[Path]) -> str:
    """The tail a "nothing found" error's hint gets when folders could not be
    listed or entered: ``"; N folder(s) under it could not be listed or
    entered: <paths>"``, or ``""`` when every folder was read."""
    if not paths:
        return ""
    n = len(paths)
    return (f"; {n} folder{'' if n == 1 else 's'} under it could not be listed or entered: "
            + ", ".join(str(p) for p in paths))


def unlisted_note(paths: Sequence[Path], where: Path) -> str:
    """The one-line count the readers put in a hint or a WARN:
    ``"2 folders under <where> could not be listed or entered"``."""
    n = len(paths)
    return f"{n} folder{'' if n == 1 else 's'} under {where} could not be listed or entered"


def _broken(paths: Sequence[Path]) -> str:
    """``"2 transcript links"``, or ``paths`` when one of them is no link."""
    noun = "link" if all(os.path.islink(p) for p in paths) else "path"
    return f"{len(paths)} transcript {noun}{'' if len(paths) == 1 else 's'}"


def broken_links_note(paths: Sequence[Path], where: Path) -> str:
    """:func:`unlisted_note` for transcripts that are a :class:`BrokenLink`."""
    return f"{_broken(paths)} under {where} {'leads' if len(paths) == 1 else 'lead'} to no readable file"


def broken_links_hint(paths: Sequence[Path]) -> str:
    """:func:`unlisted_hint` for transcripts that are a :class:`BrokenLink`."""
    if not paths:
        return ""
    return (f"; {_broken(paths)} under it "
            f"{'leads' if len(paths) == 1 else 'lead'} to no readable file: "
            + ", ".join(str(p) for p in paths))


def session_files(project_dir: Path, *, onerror: OnError | None = None) -> list[Path]:
    """Every main-lane transcript under one project (slug) dir, both layouts.

    Depth-1 ``<sid>.jsonl`` first, then nested ``<sid>/<sid>.jsonl``, each
    group sorted by path — NOT deduped by session id (a mixed dir yields both
    copies), so :func:`tallyhouse.coverage.coverage` can count every file on
    disk exactly once while :func:`tallyhouse.sessions.sessions` and
    :func:`list_transcripts` apply their own survivor rule on top. A file
    nested under a dir of a DIFFERENT name (``<slug>/nested/other.jsonl``) is
    not a transcript in either layout and is deliberately not returned; the
    coverage depth check is what surfaces those.

    A folder it cannot list (``project_dir`` itself, or a nested ``<x>/``) is
    passed to ``onerror``, see :func:`_scan`; without one it reads as empty.
    A transcript that is a symlink leading to no file, or is itself no regular
    file (a named pipe), is left out of the list and passed to ``onerror`` as a
    :class:`BrokenLink`.
    """
    files, dirs, links = _scan(project_dir, onerror)
    out = sorted(project_dir / n for n in files if n.endswith(".jsonl"))
    broken = sorted(project_dir / n for n in links if n.endswith(".jsonl"))
    for name in sorted(dirs):
        sub = project_dir / name
        sub_files, _, sub_links = _scan(sub, onerror)
        if f"{name}.jsonl" in sub_files:
            out.append(sub / f"{name}.jsonl")
        elif f"{name}.jsonl" in sub_links:
            broken.append(sub / f"{name}.jsonl")
    if onerror is not None:
        for link in broken:
            onerror(BrokenLink(errno.ENOENT, "transcript link leads to no readable file",
                               str(link)))
    return out


def _scan(d: Path, onerror: OnError | None = None) -> tuple[set[str], set[str], set[str]]:
    """``(file_names, dir_names, broken_link_names)`` directly under ``d`` via ``os.scandir`` —
    ``d_type`` answers "file or dir" with no ``stat()`` per entry, so a file
    deleted meanwhile can't raise here.

    A missing ``d`` (or one replaced by a file) is three empty sets: it is
    gone, nothing there to list, as for a vanished file. Any other
    ``OSError`` (a permission error) also answers three empty sets, and is
    passed to ``onerror`` first, its ``filename`` set to ``d``: the caller
    decides how to report a folder it could not see into.
    """
    files: set[str] = set()
    dirs: set[str] = set()
    links: set[str] = set()
    try:
        with os.scandir(d) as it:
            for e in it:
                try:
                    if e.is_dir():
                        dirs.add(e.name)
                    elif e.is_file():
                        files.add(e.name)
                    elif e.is_symlink() or e.name.endswith(".jsonl"):
                        links.add(e.name)    # a dead link, or a pipe, socket or device
                except OSError as err:       # a loop, or a target behind a refused folder
                    if os.path.islink(e.path) and e.name.endswith(".jsonl"):
                        links.add(e.name)
                    elif isinstance(err, PermissionError) and onerror is not None:
                        # Nobody can tell whether it is a folder: name the link,
                        # or ``d`` where the entry itself was refused.
                        err.filename = e.path if os.path.islink(e.path) else str(d)
                        onerror(err)
    except (FileNotFoundError, NotADirectoryError):
        pass
    except OSError as err:
        if onerror is not None:
            if err.filename is None:
                err.filename = str(d)
            onerror(err)
    return files, dirs, links


def roots_by_id(
    files: Iterable[Path], orphans: Iterable[Path], *, onerror: OnError | None = None,
) -> dict[str, list[Path]]:
    """Session id -> every folder under ``projects_dir`` that may hold its
    agent output: the folder beside each main transcript (when it exists)
    and each orphan root, in the order given, each once.

    ``sessions()`` and the lookup by id both build a session's
    ``sidecar_roots`` from this, so "what is listed" and "what resolves by
    id" read the same folders. Whether a folder
    exists cannot be told inside one that lists but cannot be entered: that
    outer folder is passed to ``onerror`` (``os.path.lexists`` read the
    refusal as "no such folder").
    """
    out: dict[str, list[Path]] = {}
    for f in files:
        root = f.parent / f.stem            # subagents.session_root
        try:
            os.lstat(root)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as err:
            if onerror is not None:
                err.filename = str(f.parent)
                onerror(err)
            continue
        out.setdefault(f.stem, []).append(root)
    for root in orphans:
        out.setdefault(root.name, []).append(root)
    return {sid: list(dict.fromkeys(roots)) for sid, roots in out.items()}


def other_roots(index: dict[str, list[Path]], sid: str, *own: Path | None) -> tuple[Path, ...]:
    """``index[sid]`` without the session's own folders, sorted."""
    mine = {p for p in own if p is not None}
    return tuple(sorted(r for r in index.get(sid, ()) if r not in mine))


def project_dir_of(path: Path) -> Path:
    """The project (slug) dir a transcript file or session root belongs to.

    ``<slug>/<sid>.jsonl`` and ``<slug>/<sid>/`` -> ``<slug>``;
    ``<slug>/<uuid>/<uuid>.jsonl`` and ``<slug>/<uuid>/<uuid>/`` -> ``<slug>``.
    ``path.parent.name`` is the slug only in the live layout — in the nested
    one it is the uuid, which is how a per-slug tally silently fans out into
    one row per session.
    """
    name = path.stem if path.suffix == ".jsonl" else path.name
    parent = path.parent
    return parent.parent if parent.name == name else parent


def orphan_roots(project_dir: Path, *, onerror: OnError | None = None) -> list[Path]:
    """Session roots under one project dir whose main-lane file is gone.

    A root is the directory holding ``subagents/``: ``<dir>/<sid>/`` (live)
    or ``<dir>/<uuid>/<uuid>/`` (nested). A dir is an orphan only when
    ``<sid>.jsonl`` exists at NEITHER depth — a session with its file present
    is never listed here, whichever layout it is in. A dir with neither a
    file nor ``subagents/`` (it may hold only ``tool-results/``) is nothing at
    all and is skipped: an empty
    ``subagents/`` counts (it is a root that held agent output), a missing
    one does not. Sorted by path. A folder it cannot list is passed to
    ``onerror`` (see :func:`_scan`); without one it reads as empty.
    """
    files, dirs, _ = _scan(project_dir, onerror)
    out: list[Path] = []
    for name in sorted(dirs):
        if f"{name}.jsonl" in files:
            continue
        sub = project_dir / name
        sub_files, sub_dirs, _ = _scan(sub, onerror)
        if f"{name}.jsonl" in sub_files:
            continue
        if "subagents" in sub_dirs:
            out.append(sub)
        elif name in sub_dirs and "subagents" in _scan(sub / name, onerror)[1]:
            out.append(sub / name)
    return out


def list_transcripts(project_dir: Path) -> list[Path]:
    """Transcripts for a project, newest first, both layouts (see the layout
    note above). Raises if the dir holds none.

    One path per session id: when a mixed dir holds both ``<sid>.jsonl`` and
    ``<sid>/<sid>.jsonl`` the larger file survives (the same rule
    :func:`tallyhouse.sessions.sessions` applies to same-slug copies), the
    depth-1 copy on a size tie. Order is mtime descending, then path, so two
    calls over an unchanged dir agree exactly.

    A folder it cannot list makes an empty answer say so. A NON-empty answer
    cannot carry it: use :func:`tallyhouse.sessions.sessions` and
    ``sessions.unlisted_folders()`` where that matters.
    """
    unlisted = Unlisted()
    by_id: dict[str, tuple[Path, os.stat_result]] = {}
    for p in session_files(project_dir, onerror=unlisted):
        try:
            st = p.stat()
        except OSError:
            continue
        held = by_id.get(p.stem)
        if held is None or st.st_size > held[1].st_size:
            by_id[p.stem] = (p, st)
    found = [p for p, _ in sorted(
        by_id.values(), key=lambda ps: (-ps[1].st_mtime, str(ps[0]))
    )]
    if not found:
        if unlisted.paths or unlisted.broken_links:
            raise SlugMiss(f"no .jsonl transcripts could be listed under {project_dir}",
                           hint=(unlisted_hint(unlisted.paths)
                                 + broken_links_hint(unlisted.broken_links)).removeprefix("; "))
        raise SlugMiss(
            f"{project_dir} exists but holds no .jsonl transcripts",
            hint="the directory is real but empty — nothing has been recorded for it",
        )
    return found


def resolve_session(
    transcripts: Sequence[Path], session: str | None
) -> Path:
    """Pick one transcript by id prefix. An unmatched prefix is an error."""
    if not session:
        return transcripts[0]
    if os.path.sep in session:
        p = Path(session)
        if not p.is_file():
            raise SlugMiss(f"no transcript file at {p}")
        return p
    matches = [p for p in transcripts if p.stem.startswith(session)]
    if not matches:
        raise SlugMiss(
            f"no session id starting with {session!r} in this project",
            hint="available:\n    "
            + "\n    ".join(p.stem[:8] for p in transcripts[:10]),
        )
    return matches[0]


# ── the loaded transcript ────────────────────────────────────────────────────


@dataclass
class Transcript:
    """One parsed session file plus everything derivable from its records."""

    path: Path
    records: list[dict] = field(default_factory=list)
    unparsable_lines: int = 0
    kinds: dict[str, int] = field(default_factory=dict)

    ai_title: str | None = None
    custom_title: str | None = None
    agent_name: str | None = None
    cwd: str | None = None
    branch: str | None = None
    version: str | None = None

    boundary_rule: str = "heuristic"   # promptSource | heuristic
    session_origin: str = "unknown"    # human | sdk | unknown

    @property
    def session_id(self) -> str:
        return self.path.stem

    @property
    def sid8(self) -> str:
        return self.path.stem[:8]

    @property
    def closed_out(self) -> bool:
        """Whether the title the user gave the session starts with DONE."""
        t = (self.custom_title or "").strip().upper()
        return t.startswith("DONE")

    @property
    def title(self) -> str:
        """Fallback chain, richest first.

        ``customTitle`` is the user's own words and always wins. ``aiTitle`` was
        written by a model, but it is stored in the transcript.
        """
        return self.custom_title or self.ai_title or ""

    @property
    def unknown_types(self) -> dict[str, int]:
        """Record types this version does not know."""
        return {k: v for k, v in self.kinds.items() if k not in KNOWN_RECORD_TYPES}

    @property
    def has_assistant_records(self) -> bool:
        return self.kinds.get("assistant", 0) > 0


def text_or_none(value: object) -> str | None:
    """``value`` if it is a string, else ``None``: a record field of the wrong
    type (a list ``cwd``, a numeric ``timestamp``) reads as absent rather than
    flowing on to raise in whatever formats or compares it later."""
    return value if isinstance(value, str) else None


def parse_object(text: str) -> dict | None:
    """``text`` as a JSON OBJECT, or ``None`` when it is not one.

    ``json.loads`` accepts any JSON value, so a line holding ``[]``, ``"x"``,
    ``7``, ``null`` or ``true`` parses fine and then raises
    ``AttributeError`` at the first ``.get``; a value nested past the
    recursion limit raises ``RecursionError`` from the decoder itself. Every
    record and sidecar reader in the package parses through here, so each of
    those counts as "not a record" exactly like a torn line, in one place.
    """
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def record_type(rec: dict) -> str:
    """A record's ``type``, or ``"?"`` when it has none or it is not a string
    — counted as an unknown type by the census, never used as a dict key."""
    return text_or_none(rec.get("type")) or "?"


def require_regular(path: Path) -> None:
    """Raise ``OSError`` unless ``path`` leads to a regular file. Every reader
    of a transcript or sidecar asks before it opens one: opening a named pipe
    waits for a writer that may never come, so the command would hang."""
    if not stat.S_ISREG(os.stat(path).st_mode):
        raise OSError(errno.EINVAL, "not a regular file", str(path))


def iter_json_lines(path: Path) -> Iterator[tuple[dict | None, bool]]:
    """Yield ``(record, ok)`` per non-blank line, in FILE ORDER.

    **File order only, never timestamp order.** Timestamps are non-monotonic
    across a ``/compact`` boundary — sorting by them silently reorders a
    session's history.

    A line that is not a JSON object (:func:`parse_object`) yields
    ``(None, False)`` rather than raising: a torn final line is normal for a
    session being written right now. The count is surfaced, never hidden.
    """
    require_regular(path)
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = parse_object(line)
            yield rec, rec is not None


def load(path: Path) -> Transcript:
    """Parse one transcript file into a :class:`Transcript`."""
    t = Transcript(path=path)
    for rec, ok in iter_json_lines(path):
        if not ok or rec is None:
            t.unparsable_lines += 1
            continue
        t.records.append(rec)
        kind = record_type(rec)
        t.kinds[kind] = t.kinds.get(kind, 0) + 1

        if kind == "ai-title" and text_or_none(rec.get("aiTitle")):
            t.ai_title = rec["aiTitle"]        # repeats per update; last wins
        elif kind == "custom-title" and text_or_none(rec.get("customTitle")):
            t.custom_title = rec["customTitle"]  # what `/rename` wrote
        elif kind == "agent-name" and text_or_none(rec.get("agentName")):
            t.agent_name = rec["agentName"]
        if t.cwd is None:
            t.cwd = text_or_none(rec.get("cwd"))
        if t.branch is None:
            t.branch = text_or_none(rec.get("gitBranch"))
        if t.version is None:
            t.version = text_or_none(rec.get("version"))

    t.boundary_rule = "promptSource" if _trusts_prompt_source(t.records) else "heuristic"
    t.session_origin = classify_origin(t.records)
    return t


def _trusts_prompt_source(records: Sequence[dict]) -> bool:
    """Does THIS file carry ``promptSource`` at all?

    ``promptSource == "typed"`` says that a person typed it, but the
    field was introduced at CLI v2.1.168: older transcripts lack it. Keying on it
    everywhere would yield ZERO turns for those, silently, because an empty list
    is not an error.

    So the decision is per-file, and the mode is always reported.
    """
    return any("promptSource" in r for r in records if r.get("type") == "user")


def classify_origin(records: Sequence[dict]) -> str:
    """``human`` | ``sdk`` | ``unknown`` for the session as a whole.

    A no-argument "show me the latest session" that ignores this most often
    returns a subagent/SDK session rather than the user's own.

    ``unknown`` (pre-v2.1.168 files) is a first-class value and MUST stay
    visible — collapsing it into either bucket is a guess.

    Since CLI 2.1.237 the record of a slash command has ``origin.kind: human``
    and no ``promptSource``, so ``origin.kind`` is read where ``promptSource`` is
    absent. Where both are there, ``promptSource`` wins.
    """
    for r in records:
        if r.get("type") != "user" or r.get("isMeta"):
            continue
        src = r.get("promptSource")
        if src is None:
            origin = r.get("origin")
            kind = origin.get("kind") if isinstance(origin, dict) else None
            if kind == "human":
                return "human"
            if kind == "task-notification":
                continue  # machine-injected; a later real prompt decides
            return "unknown"  # neither field, or a kind we won't guess at
        if src == "sdk":
            return "sdk"
        if src in ("typed", "queued"):
            return "human"
        # 'system' and anything new: keep scanning for a real prompt.
    return "unknown"


def version_parts(version: str | None) -> list[int]:
    """``"2.1.170"`` -> ``[2, 1, 170]``, stopping at the first non-numeric chunk.

    Component-wise integers, never a string compare: ``"2.1.9" > "2.1.170"``
    is true as strings and false as versions, and getting it backwards
    silences the drift warning exactly when it matters most.
    """
    out: list[int] = []
    for chunk in re.split(r"[.\-+]", version or ""):
        if chunk.isdigit():
            out.append(int(chunk))
        else:
            break
    return out


def version_exceeds_ceiling(version: str | None, ceiling: str | None = None) -> bool:
    """True when a transcript was written by a CLI newer than we validated."""
    if not version:
        return False
    a, b = version_parts(version), version_parts(ceiling or VALIDATED_VERSION_CEILING)
    if not a or not b:
        return False
    return a > b


def observed_version(records: Iterable[dict]) -> str | None:
    """The NEWEST CLI version any record in a session claims, by
    :func:`version_parts` order — not the header record's alone.

    :func:`load` pins :attr:`Transcript.version` from the FIRST record that
    carries one, but a session that spans a CLI upgrade (a ``/compact``, an
    overnight resume) keeps appending records written by the newer binary while
    the header still names the old one. Taking the max over every record is
    what lets the ceiling WARN fire on the version that actually wrote the
    tail, not the one that opened the file. ``None`` when no record
    names a version at all, as in very old files, which
    :func:`version_exceeds_ceiling` reads as "cannot be above the ceiling".
    """
    best: str | None = None
    best_parts: list[int] = []
    for rec in records:
        v = rec.get("version")
        if not isinstance(v, str):
            continue
        parts = version_parts(v)
        if parts and (best is None or parts > best_parts):
            best, best_parts = v, parts
    return best


# The file `--bless` writes is a few hundred bytes. Anything near this size is
# not ours, and the reader may be called from a hook, so it never reads further.
_CEILING_FILE_MAX_BYTES = 64 * 1024


def _read_ceiling_file(path: Path) -> str:
    """The version recorded at ``path``. ``FileNotFoundError`` means no
    override; any other exception means something unusable sits there.

    Only the last path part must not be a link: a state folder that is itself
    reached through one is an ordinary setup.
    """
    if os.path.islink(path):
        raise ValueError("it is a symbolic link")
    # O_NONBLOCK: opening a named pipe would otherwise wait for a writer.
    # O_NOFOLLOW: a link planted since the check above. Neither exists everywhere.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                 | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NOCTTY", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("it is not a regular file")
        with open(fd, "rb", closefd=False) as fh:
            raw = fh.read(_CEILING_FILE_MAX_BYTES + 1)
    finally:
        os.close(fd)
    if len(raw) > _CEILING_FILE_MAX_BYTES:
        raise ValueError(f"it is larger than {_CEILING_FILE_MAX_BYTES} bytes")
    data = json.loads(raw.decode("utf-8"))
    blessed = data.get("ceiling") if isinstance(data, dict) else None
    if not isinstance(blessed, str) or not version_parts(blessed):
        raise ValueError("it records no usable version")
    return blessed


def _warn_ceiling_ignored(where: Path | str, exc: Exception) -> None:
    """One stderr line. Never raises, and never falls through to stdout
    (``print(file=None)`` would), where it could corrupt a ``--json`` document."""
    if sys.stderr is None:
        return
    # An OSError's own text repeats the path, so name only what went wrong.
    reason = (exc.strerror if isinstance(exc, OSError) else None) or exc
    try:
        print(f"WARN ignoring the ceiling file {str(where)!r}: {reason}; "
              f"using the pinned {VALIDATED_VERSION_CEILING}", file=sys.stderr)
    except (OSError, ValueError):  # a closed or broken stderr
        pass


def blessed_ceiling(state_dir: Path | None = None) -> str:
    """The ceiling in force: a ``--bless`` override if one exists, else the pin.

    The constant is what the shipped transcripts actually prove. The
    override exists because the CLI ships far more often than they are
    refreshed, and a WARN that fires on every single run is a WARN
    the reader learns to skip — which costs exactly the signal it
    was built to carry. ``--bless`` is therefore a deliberate, recorded act by
    the caller, only after a passing selftest, not a silent auto-raise.

    A corrupt, oversized, unreadable or non-regular override (a link counts as
    one) falls back to the pinned constant and says so on stderr: the
    conservative direction is to warn too much, never too little. A missing
    file is the normal case and stays silent, and so does an override the
    pinned constant has since overtaken.

    It may be called from a hook, so it never raises and never waits.
    """
    where: Path | str = CEILING_STATE_FILE
    try:
        where = path = (state_dir or default_state_dir()) / CEILING_STATE_FILE
        blessed = _read_ceiling_file(path)
    except FileNotFoundError:
        return VALIDATED_VERSION_CEILING
    except Exception as exc:  # noqa: BLE001 — a hook must not die here; the warning carries it
        _warn_ceiling_ignored(where, exc)
        return VALIDATED_VERSION_CEILING
    # Never let an override LOWER the ceiling below what the fixtures prove.
    if version_parts(blessed) < version_parts(VALIDATED_VERSION_CEILING):
        return VALIDATED_VERSION_CEILING
    return blessed


def write_blessed_ceiling(version: str, *, state_dir: Path | None = None,
                          evidence: dict | None = None) -> Path:
    """Record a ``--bless``. Returns the path written.

    The file is replaced whole, so a reader sees the old override or the new
    one, never a torn file. Raises :class:`TallyhouseError` when the name is
    taken by a link or anything else that is not a regular file, and leaves
    what is there untouched.
    """
    data = (json.dumps({
        "ceiling": version,
        "pinned_constant": VALIDATED_VERSION_CEILING,
        "evidence": evidence or {},
    }, indent=2) + "\n").encode("utf-8")
    target = state_dir or default_state_dir()
    path = target / CEILING_STATE_FILE
    if len(data) > _CEILING_FILE_MAX_BYTES:
        raise TallyhouseError(f"refusing to write {path}: the record is larger than "
                              f"{_CEILING_FILE_MAX_BYTES} bytes, which no reader accepts")
    target.mkdir(parents=True, exist_ok=True)
    mode: int | None = None
    try:
        existing = os.lstat(path).st_mode
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISREG(existing):
            what = "a symbolic link" if stat.S_ISLNK(existing) else "not a regular file"
            raise TallyhouseError(f"refusing to write {path}: it is {what}",
                                  hint="move it aside, then bless again")
        mode = stat.S_IMODE(existing)
    # Not tempfile.mkstemp: its 0600 would lock out readers the umask allows.
    tmp = target / f".{CEILING_STATE_FILE}.{uuid.uuid4().hex}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with open(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        # A link planted since the check is itself replaced, never followed.
        os.replace(tmp, path)
    except BaseException:  # Ctrl-C included: leave no temp file behind
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return path
