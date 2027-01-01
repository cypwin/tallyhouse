"""Each main call works on an invented folder and reads nothing from the home folder.

``tests/corpus_fake`` is passed as an explicit ``Config``; no path may
silently fall back to ``Path.home()``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

import tallyhouse

FAKE_ROOT = Path(__file__).parent / "corpus_fake"


@pytest.fixture
def cfg():
    return tallyhouse.config(
        projects_dir=FAKE_ROOT / "projects",
        state_dir=FAKE_ROOT / "state",
        projects_yaml=FAKE_ROOT / "state" / "projects.yaml",
    )


def test_projects_call(cfg):
    rows = tallyhouse.projects(config=cfg)
    assert {c.name for c in rows} == {"alpha", "undeclared"}


def test_sessions_call(cfg):
    rows = list(tallyhouse.sessions(config=cfg))
    assert len(rows) == 4
    assert {r.project for r in rows} == {"alpha", "undeclared"}


def test_sessions_call_filtered_by_project(cfg):
    rows = list(tallyhouse.sessions("alpha", config=cfg))
    assert len(rows) == 3
    assert all(r.project == "alpha" for r in rows)


def test_records_call(cfg):
    ref = next(tallyhouse.sessions("alpha", config=cfg))
    recs = list(tallyhouse.records(ref, config=cfg))
    assert recs
    assert all(isinstance(r.index, int) for r in recs)
    # at least one HUMAN record: the fixture's first record is promptSource=typed
    assert any(r.voice is not None and r.voice.value == "human" for r in recs)


def test_pauses_call(cfg):
    ref = next(tallyhouse.sessions("alpha", config=cfg))
    pauses = list(tallyhouse.pauses(ref, config=cfg))
    assert len(pauses) >= 1
    assert pauses[0].commands == ["git status"]


def test_subagents_call_empty_when_no_side_files(cfg):
    ref = next(tallyhouse.sessions("alpha", config=cfg))
    assert list(tallyhouse.subagents(ref, config=cfg)) == []


def test_canonical_call(cfg):
    assert tallyhouse.canonical("legacy-name", config=cfg).name == "alpha"
    assert tallyhouse.canonical("nope-nothing-here", config=cfg) is None


def test_coverage_call(cfg):
    cov = tallyhouse.coverage(config=cfg, lanes=("main",))
    assert cov.main.seen == 4
    assert cov.main.parsed == 4


def test_records_call_accepts_a_bare_path(cfg):
    ref = next(tallyhouse.sessions("alpha", config=cfg))
    recs = list(tallyhouse.records(ref.path, config=cfg))
    assert recs
