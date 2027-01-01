"""An orphan is read in full when a preserve root holds its transcript.

The session's ``subagents/`` survived under ``projects_dir`` while its ``.jsonl`` was
deleted there. With the preserve root configured, ``records``/``pauses``/
``subagents``/``condense`` give the full session; without it, an empty main lane. Each
docstring names the mutation its test catches.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import Voice

SLUG = "-fake-home-alice-somewhere"
CWD = "/fake-home/alice/somewhere"
SID = "aaaaaaaa-0000-4000-8000-000000000001"


def _parent_rows(sid: str) -> str:
    user = {"type": "user", "message": {"role": "user", "content": "recover me"},
            "cwd": CWD, "version": "2.1.200", "promptSource": "typed",
            "timestamp": "2026-01-01T00:00:00Z", "sessionId": sid}
    asst = {"type": "assistant", "message": {"role": "assistant",
                                             "content": [{"type": "text", "text": "recovered"}]},
            "timestamp": "2026-01-01T00:00:01Z", "sessionId": sid}
    return json.dumps(user) + "\n" + json.dumps(asst) + "\n"


def _agent(root: Path) -> None:
    sub = root / "subagents"
    sub.mkdir(parents=True, exist_ok=True)
    (sub / "agent-x.jsonl").write_text(
        json.dumps({"type": "user", "message": {"role": "user", "content": "brief"},
                    "timestamp": "2026-01-01T00:00:00Z"}) + "\n"
        + json.dumps({"type": "assistant",
                      "message": {"role": "assistant",
                                  "content": [{"type": "text", "text": "STATUS: DONE"}]},
                      "timestamp": "2026-01-01T00:00:05Z"}) + "\n",
        encoding="utf-8",
    )


@pytest.fixture
def corpus(tmp_path: Path):
    """A live orphan in ``projects_dir`` + a full parent copy in ``backup``."""
    projects = tmp_path / "projects"
    live_root = projects / SLUG / SID
    _agent(live_root)                                   # subagents/ survived here

    backup = tmp_path / "backup" / SLUG                 # a slug-dir backup copy
    backup.mkdir(parents=True)
    (backup / f"{SID}.jsonl").write_text(_parent_rows(SID), encoding="utf-8")
    _agent(backup / SID)                                # the backup's own sidecars

    def _cfg(*, recover: bool):
        return tallyhouse.config(
            projects_dir=projects,
            state_dir=tmp_path / "state",
            projects_yaml=tmp_path / "state" / "projects.yaml",
            preserve_roots=[backup] if recover else None,
        )

    return _cfg, projects, backup


def test_without_preserve_roots_the_orphan_main_lane_stays_empty(corpus):
    """Baseline: the additive guarantee — no preserve roots, orphan unchanged."""
    _cfg, _, _ = corpus
    recs = list(tallyhouse.records(SID, config=_cfg(recover=False)))
    assert not any(r.voice is Voice.HUMAN for r in recs), "orphan has no main-lane human turn"


def test_id_prefix_recovers_the_real_parent(corpus):
    """Mutation: the id-prefix branch reports the orphan without consulting
    preserve roots — the recovered human turn never appears."""
    _cfg, _, _ = corpus
    recs = list(tallyhouse.records(SID[:8], config=_cfg(recover=True)))
    humans = [r for r in recs if r.voice is Voice.HUMAN]
    assert humans and "recover me" in humans[0].text


def test_pauses_render_from_the_recovered_parent(corpus):
    """Mutation: recovery returns orphan=True, so ``pauses`` (main-lane only)
    yields nothing."""
    _cfg, _, _ = corpus
    ps = list(tallyhouse.pauses(SID, config=_cfg(recover=True)))
    assert len(ps) == 1
    assert "recover me" in ps[0].prompt


def test_condense_of_a_recovered_orphan_is_not_marked_orphan(corpus):
    """Mutation: ``condense`` still takes the orphan branch for a recovered
    session — ``Condensed.orphan`` stays True and the human prompt is missing."""
    _cfg, _, _ = corpus
    con = tallyhouse.condense(SID, config=_cfg(recover=True))
    assert con.orphan is False
    assert "recover me" in con.text


def test_subagents_resolve_from_the_recovered_parents_sidecars(corpus):
    """The recovered parent's sibling ``<sid>/subagents`` render (session_root
    maps the backup transcript to the backup sidecars)."""
    _cfg, _, _ = corpus
    runs = list(tallyhouse.subagents(SID, config=_cfg(recover=True)))
    assert [r.status for r in runs] == ["DONE"]


def test_a_passed_orphan_dir_path_is_also_recovered(corpus):
    """Mutation: only the id-prefix path recovers; a directory path still
    orphans. All resolution entrypoints must agree."""
    _cfg, projects, _ = corpus
    orphan_dir = projects / SLUG / SID
    recs = list(tallyhouse.records(orphan_dir, config=_cfg(recover=True)))
    assert any(r.voice is Voice.HUMAN and "recover me" in r.text for r in recs)


# ── the listing ──────────────────────────────────────────────────────────────


def _ref(corpus, *, recover: bool, eager: bool = False):
    _cfg, _, _ = corpus
    refs = list(tallyhouse.sessions(
        config=_cfg(recover=recover), include_orphans=True, eager=eager
    ))
    match = [r for r in refs if r.session_id == SID]
    assert len(match) == 1
    return match[0]


def test_listing_marks_a_recovered_orphan_as_a_normal_session(corpus):
    """Mutation: ``_orphan_refs`` ignores preserve roots — the ref stays
    ``orphan=True`` with ``size_bytes=0`` and ``path`` a directory."""
    ref = _ref(corpus, recover=True)
    assert ref.orphan is False
    assert ref.path.name == f"{SID}.jsonl" and ref.path.is_file()
    assert ref.size_bytes > 0


def test_without_preserve_roots_the_listing_still_shows_an_orphan(corpus):
    """The additive guarantee at the listing layer."""
    ref = _ref(corpus, recover=False)
    assert ref.orphan is True
    assert ref.size_bytes == 0
    assert ref.path.is_dir()


def test_eager_listing_reads_the_recovered_headers_cwd_and_version(corpus):
    """Mutation: the recovered ref never reads a header even under ``eager`` —
    cwd/version stay None, unlike every other eager ref."""
    ref = _ref(corpus, recover=True, eager=True)
    assert ref.cwd == CWD
    assert ref.version == "2.1.200"


# ── the coverage count ───────────────────────────────────────────────────────

SID_LIVE = "cccccccc-0000-4000-8000-000000000003"


@pytest.fixture
def cov_corpus(tmp_path: Path):
    """A live normal session AND a recoverable live orphan in ``projects_dir``,
    with the orphan's real parent in ``backup``."""
    projects = tmp_path / "projects"
    # a real live main-lane session (so coverage doesn't raise NoCorpus)
    live = projects / SLUG
    live.mkdir(parents=True)
    (live / f"{SID_LIVE}.jsonl").write_text(_parent_rows(SID_LIVE), encoding="utf-8")
    _agent(live / SID_LIVE)
    # a live orphan (subagents only), recoverable from backup
    _agent(projects / SLUG / SID)
    backup = tmp_path / "backup" / SLUG
    backup.mkdir(parents=True)
    (backup / f"{SID}.jsonl").write_text(_parent_rows(SID), encoding="utf-8")
    _agent(backup / SID)

    def _cfg(*, recover: bool):
        return tallyhouse.config(
            projects_dir=projects,
            state_dir=tmp_path / "state",
            projects_yaml=tmp_path / "state" / "projects.yaml",
            preserve_roots=[backup] if recover else None,
        )

    return _cfg


def test_coverage_counts_a_recovered_parent_in_the_main_lane(cov_corpus):
    """Mutation: ``coverage`` ignores preserve roots — a recovered orphan's real
    parent is never counted, so the main-lane census under-reports the corpus."""
    base = tallyhouse.coverage(config=cov_corpus(recover=False), lanes=("main",))
    recov = tallyhouse.coverage(config=cov_corpus(recover=True), lanes=("main",))
    assert recov.main.seen == base.main.seen + 1
    assert recov.main.parsed == base.main.parsed + 1


def test_recovered_parent_does_not_leak_into_files_beyond_depth(cov_corpus):
    """The recovered file lives OUTSIDE projects_dir, so the depth check —
    a census of projects_dir — must be unchanged (no double-accounting)."""
    base = tallyhouse.coverage(config=cov_corpus(recover=False), lanes=("main", "subagent"))
    recov = tallyhouse.coverage(config=cov_corpus(recover=True), lanes=("main", "subagent"))
    assert recov.files_beyond_depth == base.files_beyond_depth
    # the orphan's sidecars are counted once, from the live dir — not doubled
    assert recov.subagent.seen == base.subagent.seen
