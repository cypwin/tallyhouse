"""Listing sessions: order, copies, and what could not be read.

``tests/test_portable.py`` covers every public call on ``tests/corpus_fake``; the
corpora here are built in ``tmp_path``.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from tallyhouse.config import config as make_config

FAKE_ROOT = Path(__file__).parent / "corpus_fake"


@pytest.fixture
def cfg():
    return make_config(
        projects_dir=FAKE_ROOT / "projects",
        state_dir=FAKE_ROOT / "state",
        projects_yaml=FAKE_ROOT / "state" / "projects.yaml",
    )


def _one_session_corpus(tmp_path: Path, cwd: str = "/nowhere/in/particular") -> Path:
    projects_dir = tmp_path / "projects"
    slug = projects_dir / "-nowhere-in-particular"
    slug.mkdir(parents=True)
    (slug / "99999999-9999-9999-9999-999999999999.jsonl").write_text(
        f'{{"type": "user", "message": {{"content": "hi"}}, "cwd": "{cwd}", '
        '"version": "2.1.200", "promptSource": "typed", '
        '"timestamp": "2026-01-01T00:00:00Z", '
        '"sessionId": "99999999-9999-9999-9999-999999999999"}\n'
    )
    return projects_dir


# ── no transcript at all is an ERROR, not a silent [] ───────────────────────


def test_sessions_raises_no_corpus_on_missing_projects_dir(tmp_path):
    from tallyhouse.errors import NoCorpus
    from tallyhouse.sessions import sessions

    cfg = make_config(
        projects_dir=tmp_path / "does-not-exist",
        projects_yaml=tmp_path / "state" / "projects.yaml",
    )
    with pytest.raises(NoCorpus):
        list(sessions(config=cfg))


def test_sessions_raises_no_corpus_on_entirely_empty_projects_dir(tmp_path):
    """The dir EXISTS but holds no project with even one transcript."""
    from tallyhouse.errors import NoCorpus
    from tallyhouse.sessions import sessions

    projects_dir = tmp_path / "projects"
    (projects_dir / "empty-slug-no-jsonl").mkdir(parents=True)
    cfg = make_config(
        projects_dir=projects_dir,
        projects_yaml=tmp_path / "state" / "projects.yaml",
    )
    with pytest.raises(NoCorpus):
        list(sessions(config=cfg))


def test_sessions_no_arg_still_works_on_a_healthy_corpus(cfg):
    """A healthy corpus must not raise."""
    from tallyhouse.sessions import sessions

    rows = list(sessions(config=cfg))
    assert len(rows) == 4


def test_sessions_unresolvable_project_still_raises_slug_miss_not_no_corpus(cfg):
    """An unknown project NAME against a healthy corpus is a different kind
    of gap (a typo) than an absent corpus — it must keep its own distinct
    exit code (4), not collapse into NoCorpus (5)."""
    from tallyhouse.errors import SlugMiss
    from tallyhouse.sessions import sessions

    with pytest.raises(SlugMiss):
        list(sessions("no-such-project-anywhere", config=cfg))


def test_sessions_project_filter_returns_real_empty_on_healthy_corpus(cfg, tmp_path):
    """``slug=`` naming a real-but-empty folder is an empty answer about THAT slug,
    and must NOT raise. A ``slug=`` that names no folder at all is a typo
    and does raise."""
    from tallyhouse.errors import SlugMiss
    from tallyhouse.sessions import sessions

    projects = tmp_path / "projects"
    shutil.copytree(cfg.projects_dir, projects)
    (projects / "-fake-home-empty").mkdir()
    healthy = replace(cfg, projects_dir=projects)
    assert list(sessions(slug="-fake-home-empty", config=healthy)) == []
    with pytest.raises(SlugMiss):
        list(sessions(slug="-fake-home-nothing-here", config=healthy))


# ── a header that could not be read is COUNTED, not taken for "no cwd" ──────


def test_header_read_failures_zero_on_a_healthy_corpus(cfg):
    from tallyhouse.sessions import header_read_failures, sessions

    list(sessions(config=cfg, eager=True))
    assert header_read_failures(config=cfg) == 0


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores POSIX permission bits")
def test_header_read_failures_counts_an_unreadable_transcript(tmp_path):
    """An unreadable transcript must still yield a SessionRef (degraded,
    cwd=None) but the OSError that produced the degradation must be
    counted, not silently indistinguishable from "no cwd field"."""
    from tallyhouse.sessions import header_read_failures, sessions

    projects_dir = _one_session_corpus(tmp_path)
    jsonl = next((projects_dir / "-nowhere-in-particular").glob("*.jsonl"))
    jsonl.chmod(0o000)
    try:
        cfg = make_config(
            projects_dir=projects_dir, projects_yaml=tmp_path / "state" / "projects.yaml"
        )
        rows = list(sessions(config=cfg, eager=True))  # must not raise
        assert len(rows) == 1
        assert rows[0].cwd is None
        assert header_read_failures(config=cfg) > 0
    finally:
        jsonl.chmod(0o644)  # restore so tmp_path cleanup can remove it


# ── a file that vanishes while the listing runs ─────────────────────────────


def test_survivor_selection_reuses_the_dedup_stat_no_second_stat_call(tmp_path, monkeypatch):
    """Each file is asked for its size once, because it can vanish between two
    questions. Here the two copies each
    answer ``stat()`` successfully the FIRST time and raise ``OSError``
    (vanished) on any call after that.

    Mutation: a second ``stat()`` to pick the copy or to read its size."""
    from tallyhouse.sessions import sessions

    projects_dir = tmp_path / "projects"
    slug_a = projects_dir / "-fake-home-dup-a"
    slug_b = projects_dir / "-fake-home-dup-b"
    slug_a.mkdir(parents=True)
    slug_b.mkdir(parents=True)
    sid = "55555555-5555-5555-5555-555555555555"
    body = (
        '{"type": "user", "message": {"content": "hi"}, '
        '"promptSource": "typed", "timestamp": "2026-01-01T00:00:00Z", '
        f'"sessionId": "{sid}"}}\n'
    )
    path_a = slug_a / f"{sid}.jsonl"
    path_b = slug_b / f"{sid}.jsonl"
    path_a.write_text(body)
    path_b.write_text(body + body)  # different size, no shared inode

    cfg = make_config(projects_dir=projects_dir, projects_yaml=tmp_path / "state" / "projects.yaml")

    tracked = {str(path_a), str(path_b)}
    seen_once: set[str] = set()
    real_stat = Path.stat

    def stat_once_then_vanish(self, *a, **kw):
        key = str(self)
        if key in tracked:
            if key in seen_once:
                raise OSError(f"simulated vanish on second stat(): {self}")
            seen_once.add(key)
        return real_stat(self, *a, **kw)

    monkeypatch.setattr(Path, "stat", stat_once_then_vanish)

    rows = list(sessions(config=cfg))
    assert len(rows) == 1


def test_one_fold_lookup_per_slug_not_per_session(tmp_path, monkeypatch):
    """Mutation: ``sessions()`` resolves each session's project name with its
    own ``fold.canonical()`` call. Each call checks every watched folder again."""
    from tallyhouse import fold
    from tallyhouse.sessions import sessions

    projects = tmp_path / "projects"
    slug_dir = projects / "-nowhere-busy"
    slug_dir.mkdir(parents=True)
    for n in range(5):
        (slug_dir / f"0000000{n}-0000-4000-8000-000000000000.jsonl").write_text(
            '{"type": "user", "message": {"role": "user", "content": "hi"}}\n',
            encoding="utf-8")
    calls: list[str] = []
    real = fold.canonical

    def counting(name, **kw):
        calls.append(name)
        return real(name, **kw)

    monkeypatch.setattr(fold, "canonical", counting)
    cfg = make_config(projects_dir=projects, state_dir=tmp_path / "state",
                      projects_yaml=tmp_path / "state" / "projects.yaml")
    refs = list(sessions(config=cfg))
    assert len(refs) == 5
    assert calls == ["-nowhere-busy"]


def test_one_fold_lookup_per_slug_for_orphan_roots_too(tmp_path, monkeypatch):
    """Mutation: the per-enumeration name memo covers live sessions only, so
    ``sessions(include_orphans=True)`` — what ``grep`` runs — pays one fold
    lookup (a full folder-mtime walk) per orphan tree."""
    from tallyhouse import fold
    from tallyhouse.sessions import sessions

    projects = tmp_path / "projects"
    slug_dir = projects / "-nowhere-orphans"
    slug_dir.mkdir(parents=True)
    (slug_dir / "00000009-0000-4000-8000-000000000000.jsonl").write_text(
        '{"type": "user", "message": {"role": "user", "content": "hi"}}\n', encoding="utf-8")
    for n in range(4):
        sub = slug_dir / f"0000000{n}-0000-4000-8000-000000000000" / "subagents"
        sub.mkdir(parents=True)
        (sub / "agent-a.jsonl").write_text('{"type": "user"}\n', encoding="utf-8")
    calls: list[str] = []
    real = fold.canonical

    def counting(name, **kw):
        calls.append(name)
        return real(name, **kw)

    monkeypatch.setattr(fold, "canonical", counting)
    cfg = make_config(projects_dir=projects, state_dir=tmp_path / "state",
                      projects_yaml=tmp_path / "state" / "projects.yaml")
    refs = list(sessions(config=cfg, include_orphans=True))
    assert sum(r.orphan for r in refs) == 4
    assert calls == ["-nowhere-orphans"]
