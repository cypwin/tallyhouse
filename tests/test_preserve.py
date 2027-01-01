"""Finding the transcript of an orphaned session in a backup, and the file that lists
backups.

tallyhouse enumerates ONLY ``~/.claude/projects``, so a session whose ``.jsonl`` was
deleted there while its ``subagents/`` survived may still be whole in a backup. A
session id is unique, so :func:`recover_parent` finds the transcript by it in a list
of preserve roots. Each docstring names the mutation its test catches.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tallyhouse.preserve import preserve_roots_from_corpus_map, recover_parent

SID = "aaaaaaaa-0000-4000-8000-000000000001"
SID2 = "bbbbbbbb-0000-4000-8000-000000000002"


def _parent(root: Path, sid: str, *, nested: bool = False, one_level: str | None = None) -> Path:
    """Write a real parent ``<sid>.jsonl`` under ``root`` in one of the layouts
    a backup can carry, and return the file path."""
    if one_level is not None:                       # root is a projects/ parent
        d = root / one_level
        d.mkdir(parents=True, exist_ok=True)
        f = (d / sid / f"{sid}.jsonl") if nested else (d / f"{sid}.jsonl")
    else:
        f = (root / sid / f"{sid}.jsonl") if nested else (root / f"{sid}.jsonl")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text('{"type": "user"}\n', encoding="utf-8")
    return f


# ── recover_parent ───────────────────────────────────────────────────────────


def test_recovers_a_direct_child_parent(tmp_path: Path):
    """Mutation: the ``root/<sid>.jsonl`` check is dropped — the shape of a plain
    backup folder stops resolving."""
    root = tmp_path / "backup"
    f = _parent(root, SID)
    assert recover_parent(SID, [root]) == f


def test_recovers_a_nested_archive_parent(tmp_path: Path):
    """Mutation: an archive's nested ``root/<sid>/<sid>.jsonl`` layout is
    not tried."""
    root = tmp_path / "archive"
    f = _parent(root, SID, nested=True)
    assert recover_parent(SID, [root]) == f


def test_recovers_when_root_is_a_projects_parent_one_level_up(tmp_path: Path):
    """Mutation: the one-level ``root/*/<sid>.jsonl`` probe is dropped — a root
    that is a ``projects/`` dir (holding slug dirs) never resolves."""
    root = tmp_path / "projects"
    f = _parent(root, SID, one_level="-some-slug")
    assert recover_parent(SID, [root]) == f


def test_prefix_resolves_like_the_id_prefix_resolver(tmp_path: Path):
    """Mutation: only exact-stem matches count — an 8-char prefix (what a user
    types) never resolves, unlike the projects_dir id-prefix path."""
    root = tmp_path / "backup"
    f = _parent(root, SID)
    assert recover_parent(SID[:8], [root]) == f


def test_first_root_in_order_wins(tmp_path: Path):
    """Mutation: roots are searched in an arbitrary/reversed order — recovery is
    non-deterministic when two backups hold the same uuid."""
    a = tmp_path / "a"
    b = tmp_path / "b"
    fa = _parent(a, SID)
    _parent(b, SID)
    assert recover_parent(SID, [a, b]) == fa
    assert recover_parent(SID, [b, a]) == b / f"{SID}.jsonl"


def test_a_miss_returns_none_not_a_phantom(tmp_path: Path):
    """Mutation: returns a constructed ``root/<sid>.jsonl`` path even when the
    file does not exist — a miss must be None, never a non-existent path that a
    caller would then read as empty."""
    root = tmp_path / "backup"
    root.mkdir()
    assert recover_parent(SID, [root]) is None


def test_empty_roots_is_a_clean_none(tmp_path: Path):
    assert recover_parent(SID, []) is None


def test_only_a_real_file_counts_not_a_directory_named_like_it(tmp_path: Path):
    """Mutation: an ``is_file`` check relaxed to ``exists`` — a directory named
    ``<sid>.jsonl`` would satisfy it."""
    root = tmp_path / "backup"
    (root / f"{SID}.jsonl").mkdir(parents=True)
    assert recover_parent(SID, [root]) is None


# ── preserve_roots_from_corpus_map ───────────────────────────────────────────


def _map(tmp_path: Path, projects: dict, *, schema: str = "session_corpus_map/v1") -> Path:
    p = tmp_path / "session_corpus_map.json"
    p.write_text(json.dumps({"schema": schema, "projects": projects}), encoding="utf-8")
    return p


def test_loads_backup_locations_across_all_projects(tmp_path: Path):
    b1 = tmp_path / "b1"; b1.mkdir()
    b2 = tmp_path / "b2"; b2.mkdir()
    m = _map(tmp_path, {
        "PAPER-LANTERN": {"canonical": "PAPER_LANTERN", "aliases": [], "backup_locations": [str(b1)]},
        "APP": {"canonical": "APP", "aliases": ["OLD_APP"], "backup_locations": [str(b2)]},
    })
    assert preserve_roots_from_corpus_map(m) == (b1, b2)


def test_filters_to_one_canonical_including_its_aliases(tmp_path: Path):
    b1 = tmp_path / "b1"; b1.mkdir()
    b2 = tmp_path / "b2"; b2.mkdir()
    m = _map(tmp_path, {
        "APP": {"canonical": "APP", "aliases": ["OLD_APP"], "backup_locations": [str(b1)]},
        "PAPER-LANTERN": {"canonical": "PAPER_LANTERN", "aliases": [], "backup_locations": [str(b2)]},
    })
    # Match by alias, not just the canonical spelling.
    assert preserve_roots_from_corpus_map(m, canonical="OLD_APP") == (b1,)
    assert preserve_roots_from_corpus_map(m, canonical="APP") == (b1,)


def test_dedups_preserving_first_seen_order(tmp_path: Path):
    b1 = tmp_path / "b1"; b1.mkdir()
    m = _map(tmp_path, {
        "A": {"canonical": "A", "aliases": [], "backup_locations": [str(b1), str(b1)]},
        "B": {"canonical": "B", "aliases": [], "backup_locations": [str(b1)]},
    })
    assert preserve_roots_from_corpus_map(m) == (b1,)


def test_existing_only_drops_vanished_backups_by_default(tmp_path: Path):
    real = tmp_path / "real"; real.mkdir()
    gone = tmp_path / "gone"        # never created
    m = _map(tmp_path, {
        "A": {"canonical": "A", "aliases": [], "backup_locations": [str(gone), str(real)]},
    })
    assert preserve_roots_from_corpus_map(m) == (real,)
    # opt out to keep every declared root, existing or not
    assert preserve_roots_from_corpus_map(m, existing_only=False) == (gone, real)


def test_unknown_schema_raises_rather_than_guessing(tmp_path: Path):
    m = _map(tmp_path, {}, schema="something-else/v9")
    with pytest.raises(ValueError, match="schema"):
        preserve_roots_from_corpus_map(m)
