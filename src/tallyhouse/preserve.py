"""Find the transcript of an orphaned session in an older copy of the transcripts.

tallyhouse enumerates ONLY ``~/.claude/projects`` (``Config.projects_dir``), so
an "orphan" — a session whose parent ``<uuid>.jsonl`` was deleted by Claude Code
while its ``subagents/`` survived — is orphaned *there*, not necessarily lost.
An older copy may still hold the real parent: a dated backup, a copy from
another machine, an archive. Because a session **uuid is globally unique**,
recovery needs no slug inference: search each preserve root for
``<uuid>.jsonl`` and resolve to the first hit.

This module is deliberately dependency-light (stdlib + ``Path``) so
:mod:`~tallyhouse.accessors`, :mod:`~tallyhouse.sessions` and
:mod:`~tallyhouse.coverage` can all import it without a cycle. Without preserve
roots nothing here runs.

The roots can also come from a file you keep
(:func:`preserve_roots_from_corpus_map`)::

    {"schema": "session_corpus_map/v1",
     "projects": {"app": {"canonical": "app", "aliases": [],
                          "backup_locations": ["/backup/app"]}}}

Which *project* a session belongs to stays with :mod:`tallyhouse.identity` /
:mod:`tallyhouse.fold` and ``projects.yaml``; recovery here goes by the uuid only.
"""
from __future__ import annotations

import errno
import json
import os
from collections.abc import Iterable
from pathlib import Path

CORPUS_MAP_SCHEMA = "session_corpus_map/"


def recover_parent(session_id: str, preserve_roots: Iterable[Path]) -> Path | None:
    """The real parent ``<session_id>.jsonl`` in the first preserve root that
    holds it, or ``None`` — never a constructed, non-existent path.

    ``session_id`` may be a full uuid (the hot path — a backup slug dir holds
    ``<uuid>.jsonl`` directly) or an id PREFIX, matched the same way
    :func:`tallyhouse.accessors._resolve_session` matches one under
    ``projects_dir``. Roots are searched in order, first hit wins, so recovery
    is deterministic when two copies carry the same uuid.

    Three layouts are probed per root, bounded to two directory levels (no
    ``rglob`` over a large backup tree):

    * ``root/<sid>.jsonl``            — a copy of one project folder (a corpus
      map's ``backup_locations``);
    * ``root/<sid>/<sid>.jsonl``      — an archive's nested layout, a folder per session;
    * ``root/<slug>/<sid>.jsonl`` and ``root/<slug>/<sid>/<sid>.jsonl`` — when a
      root is itself a ``projects/`` parent holding slug dirs.

    An exact-stem match is preferred; a prefix match is the fallback (sorted, so
    the choice is stable). Only a real FILE counts — a directory named
    ``<sid>.jsonl`` does not.
    """
    sid = str(session_id)
    for root in preserve_roots:
        hit = _search_one_root(root, sid)
        if hit is not None:
            return hit
    return None


def _search_one_root(root: Path, sid: str) -> Path | None:
    if not root.is_dir():
        return None

    # Exact layouts first — O(1) stat calls, the full-uuid hot path.
    direct = root / f"{sid}.jsonl"
    if direct.is_file():
        return direct
    nested = root / sid / f"{sid}.jsonl"
    if nested.is_file():
        return nested

    # A prefix fallback (and the one-level ``projects/``-parent case), bounded
    # to two levels and made deterministic by sorting. ``candidates`` yields
    # (is_exact, path); an exact stem beats a mere prefix, then path order.
    def candidates() -> list[tuple[bool, Path]]:
        out: list[tuple[bool, Path]] = []
        for f in root.glob("*.jsonl"):
            if f.is_file() and f.stem.startswith(sid):
                out.append((f.stem == sid, f))
        for f in root.glob(f"*/{sid}.jsonl"):            # slug/<sid>.jsonl
            if f.is_file():
                out.append((True, f))
        for f in root.glob("*/*.jsonl"):                 # slug/<uuid or prefix>.jsonl
            if f.is_file() and f.stem.startswith(sid) and f.stem != f.parent.name:
                out.append((f.stem == sid, f))
        for f in root.glob(f"*/{sid}/{sid}.jsonl"):      # slug/<sid>/<sid>.jsonl
            if f.is_file():
                out.append((True, f))
        return out

    ranked = sorted(candidates(), key=lambda t: (not t[0], str(t[1])))
    return ranked[0][1] if ranked else None


#: A link that loops, runs through a file, or holds a name no folder can have.
_LEADS_NOWHERE = frozenset({errno.ELOOP, errno.ENOTDIR, errno.ENAMETOOLONG})


def _refusal(entry: os.DirEntry[str]) -> str | None:
    """Why ``entry`` may hold transcripts that cannot be looked at, or ``None``."""
    if entry.name == "lost+found":      # the file system's own, never a backup
        return None
    try:
        shut = entry.is_dir() and not os.access(entry.path, os.R_OK | os.X_OK)
        return "Permission denied" if shut else None
    except OSError as exc:
        return None if exc.errno in _LEADS_NOWHERE else exc.strerror or type(exc).__name__


def unusable_roots(preserve_roots: Iterable[Path]) -> tuple[tuple[Path, str], ...]:
    """``(folder, why)`` for each place :func:`recover_parent` cannot look: a
    root that is missing, is not a folder or cannot be listed, and a folder
    directly inside one that cannot be listed or entered. The search skips
    them, so a mistyped root leaves every orphan an orphan; a caller that
    prints an answer prints these beside it."""
    out: list[tuple[Path, str]] = []
    for root in preserve_roots:
        try:
            with os.scandir(root) as entries:
                out.extend(
                    (Path(e.path), why)
                    for e in sorted(entries, key=lambda e: e.name) if (why := _refusal(e)))
        except FileNotFoundError:
            out.append((root, "does not exist"))
        except NotADirectoryError:
            out.append((root, "not a folder"))
        except OSError as exc:
            out.append((root, exc.strerror or type(exc).__name__))
    return tuple(out)


def preserve_roots_from_corpus_map(
    path: str | Path,
    *,
    canonical: str | None = None,
    existing_only: bool = True,
) -> tuple[Path, ...]:
    """Preserve roots read from a ``session_corpus_map/v1`` file.

    Gathers each project entry's ``backup_locations`` — the older on-disk copies
    of that project's transcripts — into one deduplicated, order-preserving
    tuple. With ``canonical`` given, keeps only the project whose ``canonical``
    name, ``project`` key, or ``aliases`` list matches it (so an alias like
    ``OLD_APP`` selects ``APP``); otherwise every project's backups are
    returned. ``existing_only`` (default) drops roots that are not present on
    THIS machine — a map may name backups on other machines.

    Raises ``ValueError`` on an unrecognised ``schema`` rather than guessing at
    a foreign layout — the same fail-loud posture the parser takes on the
    transcript format itself.
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    schema = doc.get("schema", "")
    if not isinstance(schema, str) or not schema.startswith(CORPUS_MAP_SCHEMA):
        raise ValueError(
            f"{path}: unexpected schema {schema!r}; "
            f"expected one starting {CORPUS_MAP_SCHEMA!r} (session_corpus_map)"
        )

    projects = doc.get("projects", {})
    entries = projects.values() if isinstance(projects, dict) else projects

    ordered: list[Path] = []
    seen: set[Path] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if canonical is not None and not _entry_matches(entry, canonical):
            continue
        for loc in entry.get("backup_locations", []) or []:
            p = Path(loc)
            if p in seen:
                continue
            if existing_only and not p.is_dir():
                continue
            seen.add(p)
            ordered.append(p)
    return tuple(ordered)


def _entry_matches(entry: dict, canonical: str) -> bool:
    names = {entry.get("canonical"), entry.get("project")}
    names.update(entry.get("aliases", []) or [])
    return canonical in names
