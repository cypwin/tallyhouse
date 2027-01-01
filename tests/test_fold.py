"""How folders, working directories and aliases become one project. Every test builds
its own transcripts or reads the invented ones in ``tests/corpus_fake``.
"""
from __future__ import annotations

import os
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


def test_projects_lists_declared_and_undeclared(cfg):
    from tallyhouse.fold import projects

    names = {c.name for c in projects(config=cfg)}
    assert names == {"alpha", "undeclared"}


def test_declared_flag_is_accurate(cfg):
    from tallyhouse.fold import canonical

    assert canonical("alpha", config=cfg).declared is True
    assert canonical("undeclared", config=cfg).declared is False


def test_canonical_by_bare_name(cfg):
    from tallyhouse.fold import canonical

    c = canonical("alpha", config=cfg)
    assert c is not None
    assert c.name == "alpha"
    assert set(c.slugs) == {
        "-fake-home-alpha", "-fake-home-alpha-clone", "-fake-home-legacy-name",
    }


def test_canonical_by_slug(cfg):
    from tallyhouse.fold import canonical

    assert canonical("-fake-home-alpha", config=cfg).name == "alpha"


def test_canonical_by_alias_via_cwd_pattern_tombstone(cfg):
    """The legacy-name slug's cwd is NOT in cwd_patterns; only the alias link
    (S2) resolves it. Both S1 and S2 are required — this is the S2-only case."""
    from tallyhouse.fold import canonical

    assert canonical("legacy-name", config=cfg).name == "alpha"


def test_canonical_by_cwd_pattern_clone(cfg):
    """The clone cwd IS in cwd_patterns (S1) but is not itself an alias."""
    from tallyhouse.fold import canonical

    assert canonical("-fake-home-alpha-clone", config=cfg).name == "alpha"


def test_canonical_unknown_is_none_never_guessed(cfg):
    from tallyhouse.fold import canonical

    assert canonical("no-such-project-anywhere", config=cfg) is None


def test_session_count_is_deduped_across_folded_slugs(cfg):
    """Three distinct session ids across three slugs fold to one Canonical
    whose session_count is 3, not double-counted."""
    from tallyhouse.fold import canonical

    c = canonical("alpha", config=cfg)
    assert c.session_count == 3


def test_portfolio_flag_is_carried_as_data(cfg):
    from tallyhouse.fold import canonical

    assert canonical("alpha", config=cfg).portfolio is True
    assert canonical("undeclared", config=cfg).portfolio is False


# ── an unknown name, a missing or a broken projects.yaml never raises ───────
#
# A typing error in projects.yaml must not raise. An unknown *name* is not guessed
# into a Canonical either (test_canonical_unknown_is_none_never_guessed above).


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


def test_canonical_missing_projects_yaml_never_raises(tmp_path):
    from tallyhouse.fold import canonical, projects

    projects_dir = _one_session_corpus(tmp_path)
    cfg = make_config(projects_dir=projects_dir, projects_yaml=tmp_path / "does" / "not" / "exist.yaml")

    assert canonical("totally-unknown-project", config=cfg) is None
    c = canonical("-nowhere-in-particular", config=cfg)
    assert c is not None and c.declared is False
    assert projects(config=cfg)  # enumerates without raising


def test_canonical_malformed_projects_yaml_never_raises(tmp_path):
    """``projects:`` present but the WRONG SHAPE (a list, not a mapping) — a
    YAML syntax error is not the only way a hand-edit breaks this file."""
    from tallyhouse.fold import canonical, projects

    projects_dir = _one_session_corpus(tmp_path)
    bad_yaml = tmp_path / "state" / "projects.yaml"
    bad_yaml.parent.mkdir(parents=True)
    bad_yaml.write_text("projects: [this, is, a, list, not, a, mapping]\n")
    cfg = make_config(projects_dir=projects_dir, projects_yaml=bad_yaml)

    assert canonical("totally-unknown-project", config=cfg) is None
    c = canonical("-nowhere-in-particular", config=cfg)
    assert c is not None and c.declared is False
    assert projects(config=cfg)


def test_canonical_yaml_syntax_error_never_raises(tmp_path):
    from tallyhouse.fold import canonical

    projects_dir = _one_session_corpus(tmp_path)
    bad_yaml = tmp_path / "state" / "projects.yaml"
    bad_yaml.parent.mkdir(parents=True)
    bad_yaml.write_text("projects: {unterminated: [oops\n")
    cfg = make_config(projects_dir=projects_dir, projects_yaml=bad_yaml)

    assert canonical("totally-unknown-project", config=cfg) is None
    assert canonical("-nowhere-in-particular", config=cfg) is not None


# ── a project that moved has two folders ─────────────────────────────────────
#
# The newer folder holds hard links to the older sessions and adds its own. In
# tests/corpus_fake every slug of "alpha" holds a DISTINCT session id, so it does not
# test that.


def _build_two_generation_corpus(tmp_path: Path) -> tuple[Path, Path]:
    projects_dir = tmp_path / "projects"
    old_slug = projects_dir / "-fake-home-gen-project"
    new_slug = projects_dir / "-fake-home-new-gen-project"
    old_slug.mkdir(parents=True)
    new_slug.mkdir(parents=True)

    shared_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    new_only_id = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"

    shared_file = old_slug / f"{shared_id}.jsonl"
    shared_file.write_text(
        '{"type": "user", "message": {"content": "old-gen"}, "cwd": "/fake-home/gen-project", '
        '"version": "2.1.100", "promptSource": "typed", "timestamp": "2026-01-01T00:00:00Z", '
        f'"sessionId": "{shared_id}"}}\n'
    )
    # The new slug generation hardlinks the shared session (same inode, same
    # id) and adds one genuinely new-only session recorded under a second,
    # newly-declared cwd for the same project.
    os.link(shared_file, new_slug / f"{shared_id}.jsonl")
    (new_slug / f"{new_only_id}.jsonl").write_text(
        '{"type": "user", "message": {"content": "new-gen"}, "cwd": "/fake-home-new/gen-project", '
        '"version": "2.1.200", "promptSource": "typed", "timestamp": "2026-02-01T00:00:00Z", '
        f'"sessionId": "{new_only_id}"}}\n'
    )

    state_dir = tmp_path / "state"
    state_dir.mkdir()
    yaml_path = state_dir / "projects.yaml"
    yaml_path.write_text(
        "projects:\n"
        "  gen-project:\n"
        "    cwd_patterns:\n"
        "      - /fake-home/gen-project\n"
        "      - /fake-home-new/gen-project\n"
        "    portfolio: true\n"
    )
    return projects_dir, yaml_path


def test_two_slug_generations_fold_to_one_canonical(tmp_path):
    """Old-generation slug + new-generation slug, sharing a hardlinked
    session and each holding one exclusive session -> ONE Canonical, whose
    session_count is the deduped union (2), never the naive sum (1 + 2 = 3)."""
    from tallyhouse.fold import canonical

    projects_dir, yaml_path = _build_two_generation_corpus(tmp_path)
    cfg = make_config(projects_dir=projects_dir, projects_yaml=yaml_path)

    c = canonical("gen-project", config=cfg)
    assert c is not None
    assert set(c.slugs) == {"-fake-home-gen-project", "-fake-home-new-gen-project"}
    assert c.session_count == 2
    assert c.session_count < 1 + 2  # never the naive per-slug sum

    # Reachable by either slug too, per the fold contract.
    assert canonical("-fake-home-gen-project", config=cfg).name == "gen-project"
    assert canonical("-fake-home-new-gen-project", config=cfg).name == "gen-project"


# ── slug_basename_guess must not mis-split a dashed project name ───────────
#
# A slug with NO recorded cwd anywhere is decoded against known base
# directories (see fold._guess_name_from_slug), not by taking the last
# dash-separated segment — the naive approach mis-splits any multi-word
# dashed project name (e.g. turning "-home-alice-blue-heron" into
# "heron" instead of "blue-heron").


def test_slug_basename_guess_preserves_dashed_name(tmp_path):
    """A cwd-less slug reconstructs its FULL dashed basename against a known
    base directory ($HOME), not just its last dash segment."""
    from tallyhouse.fold import canonical

    projects_dir = tmp_path / "projects"
    slug = projects_dir / "-fake-home-multi-word-project"
    slug.mkdir(parents=True)
    (slug / "11111111-1111-1111-1111-111111111111.jsonl").write_text(
        '{"type": "assistant", "message": {"content": "hi"}, '
        '"version": "2.1.200", "timestamp": "2026-01-01T00:00:00Z", '
        '"sessionId": "11111111-1111-1111-1111-111111111111"}\n'
        # deliberately no "cwd" field anywhere in this file
    )
    cfg = make_config(
        projects_dir=projects_dir,
        projects_yaml=tmp_path / "state" / "projects.yaml",  # does not exist
    )
    # Fake $HOME so the guess has a known base to match against.
    from unittest import mock
    with mock.patch("tallyhouse.fold.Path.home", return_value=Path("/fake-home")):
        c = canonical("-fake-home-multi-word-project", config=cfg)

    assert c is not None
    assert c.name == "multi-word-project"  # not "project" (the last-segment guess)
    assert c.resolution == "slug_basename_guess"


def test_slug_basename_guess_folds_two_cwdless_slugs_sharing_a_base(tmp_path):
    """Two cwd-less slugs whose reconstructed names collide fold to one
    Canonical, same as a cwd-backed pair does."""
    from tallyhouse.fold import canonical

    projects_dir = tmp_path / "projects"
    # One slug carries a real cwd (grounds the known-base set), the other is
    # a bare rename-style duplicate directory with the SAME dashed basename
    # but no recorded cwd at all.
    grounded = projects_dir / "-fake-home-shared-project"
    grounded.mkdir(parents=True)
    (grounded / "22222222-2222-2222-2222-222222222222.jsonl").write_text(
        '{"type": "user", "message": {"content": "hi"}, "cwd": "/fake-home/shared-project", '
        '"version": "2.1.200", "promptSource": "typed", '
        '"timestamp": "2026-01-01T00:00:00Z", '
        '"sessionId": "22222222-2222-2222-2222-222222222222"}\n'
    )
    cwdless = projects_dir / "-fake-home-shared-project-old"
    cwdless.mkdir(parents=True)
    (cwdless / "33333333-3333-3333-3333-333333333333.jsonl").write_text(
        '{"type": "assistant", "message": {"content": "hi"}, '
        '"version": "2.1.100", "timestamp": "2025-01-01T00:00:00Z", '
        '"sessionId": "33333333-3333-3333-3333-333333333333"}\n'
    )
    cfg = make_config(
        projects_dir=projects_dir,
        projects_yaml=tmp_path / "state" / "projects.yaml",
    )
    c = canonical("-fake-home-shared-project-old", config=cfg)
    assert c is not None
    assert c.name == "shared-project-old"  # reconstructed whole, not "old"
    assert c.resolution == "slug_basename_guess"


# ── a missing/empty folder is an ERROR for projects(), not a silent [] ───────


def test_projects_raises_no_corpus_on_missing_projects_dir(tmp_path):
    from tallyhouse.errors import NoCorpus
    from tallyhouse.fold import projects

    cfg = make_config(
        projects_dir=tmp_path / "does-not-exist",
        projects_yaml=tmp_path / "state" / "projects.yaml",
    )
    with pytest.raises(NoCorpus):
        projects(config=cfg)


def test_projects_raises_no_corpus_on_entirely_empty_projects_dir(tmp_path):
    """The dir EXISTS but holds no project with even one transcript — the
    same "I could not look" gap as a missing directory, not a healthy zero."""
    from tallyhouse.errors import NoCorpus
    from tallyhouse.fold import projects

    projects_dir = tmp_path / "projects"
    (projects_dir / "empty-slug-no-jsonl").mkdir(parents=True)
    cfg = make_config(
        projects_dir=projects_dir,
        projects_yaml=tmp_path / "state" / "projects.yaml",
    )
    with pytest.raises(NoCorpus):
        projects(config=cfg)


def test_projects_still_works_on_a_healthy_corpus(tmp_path):
    """A healthy corpus must not raise."""
    from tallyhouse.fold import projects

    projects_dir = _one_session_corpus(tmp_path)
    cfg = make_config(projects_dir=projects_dir, projects_yaml=tmp_path / "state" / "projects.yaml")
    rows = projects(config=cfg)
    # No projects.yaml entry matches, so project_for() falls back to the
    # recorded cwd's basename ("particular", from "/nowhere/in/particular").
    assert rows and {c.name for c in rows} == {"particular"}


# ── the fold index is kept between calls, and must notice a change ───────────


def test_index_cache_invalidates_on_projects_yaml_edit(tmp_path):
    """A long-lived process editing projects.yaml between calls must see the
    edit, not a first-call snapshot."""
    from tallyhouse.fold import canonical

    projects_dir = _one_session_corpus(tmp_path)
    yaml_path = tmp_path / "state" / "projects.yaml"
    yaml_path.parent.mkdir(parents=True)
    yaml_path.write_text("projects: {}\n")
    cfg = make_config(projects_dir=projects_dir, projects_yaml=yaml_path)

    c = canonical("particular", config=cfg)
    assert c is not None and c.declared is False

    # Force a distinguishable mtime so the staleness signal cannot land in
    # the same filesystem-clock tick as the first write (flake-proofing,
    # not the mechanism under test). Declares the project AND gives it a
    # cwd_patterns match, so S1 now resolves it under a new name entirely.
    new_mtime = yaml_path.stat().st_mtime + 5
    yaml_path.write_text(
        "projects:\n  nowhere-in-particular:\n"
        "    cwd_patterns: [/nowhere/in/particular]\n"
    )
    os.utime(yaml_path, (new_mtime, new_mtime))

    c2 = canonical("nowhere-in-particular", config=cfg)
    assert c2 is not None and c2.declared is True


def test_index_cache_invalidates_on_new_project_dir(tmp_path):
    """A new project directory dropped under projects_dir must become
    visible without a process restart."""
    from tallyhouse.fold import projects

    projects_dir = _one_session_corpus(tmp_path)
    cfg = make_config(projects_dir=projects_dir, projects_yaml=tmp_path / "state" / "projects.yaml")
    assert {c.name for c in projects(config=cfg)} == {"particular"}

    new_mtime = projects_dir.stat().st_mtime + 5
    second = projects_dir / "-somewhere-else"
    second.mkdir(parents=True)
    (second / "11111111-1111-1111-1111-111111111111.jsonl").write_text(
        '{"type": "user", "message": {"content": "hi"}, "cwd": "/somewhere/else", '
        '"version": "2.1.200", "promptSource": "typed", '
        '"timestamp": "2026-01-01T00:00:00Z", '
        '"sessionId": "11111111-1111-1111-1111-111111111111"}\n'
    )
    os.utime(projects_dir, (new_mtime, new_mtime))

    assert {c.name for c in projects(config=cfg)} == {"particular", "else"}


def test_index_cache_invalidates_on_new_session_in_existing_slug_dir(tmp_path):
    """A session file dropped into an EXISTING slug directory changes
    that directory's mtime, not ``projects_dir``'s, so the cache key must
    include each slug directory's mtime or the new session's cwd stays
    invisible with no ``clear_cache()``."""
    from tallyhouse.fold import projects

    projects_dir = _one_session_corpus(tmp_path)
    cfg = make_config(projects_dir=projects_dir, projects_yaml=tmp_path / "state" / "projects.yaml")
    first = projects(config=cfg)
    assert {cwd for c in first for cwd in c.cwds} == {"/nowhere/in/particular"}

    slug = projects_dir / "-nowhere-in-particular"
    new_mtime = slug.stat().st_mtime + 5
    # Sorts before the existing file, so it is inside the header-sample window.
    (slug / "00000000-0000-0000-0000-000000000000.jsonl").write_text(
        '{"type": "user", "message": {"content": "hi"}, "cwd": "/somewhere/else", '
        '"version": "2.1.200", "promptSource": "typed", '
        '"timestamp": "2026-01-01T00:00:00Z", '
        '"sessionId": "00000000-0000-0000-0000-000000000000"}\n'
    )
    # Only the slug directory's mtime moves; projects_dir's is untouched.
    os.utime(slug, (new_mtime, new_mtime))

    seen = {cwd for c in projects(config=cfg) for cwd in c.cwds}
    assert "/somewhere/else" in seen


def test_index_cache_invalidates_on_new_session_in_nested_folder(tmp_path):
    """The fold also reads the nested ``<slug>/<sid>/<sid>.jsonl``
    layout. A transcript landing in an existing ``<sid>/`` folder moves only
    that nested folder's mtime (not the slug folder's, not ``projects_dir``'s),
    so the cache key must include nested folders too."""
    from tallyhouse.fold import projects

    projects_dir = _one_session_corpus(tmp_path)
    cfg = make_config(projects_dir=projects_dir, projects_yaml=tmp_path / "state" / "projects.yaml")
    slug = projects_dir / "-nowhere-in-particular"
    sid = "22222222-2222-2222-2222-222222222222"
    nested = slug / sid
    nested.mkdir()
    assert sum(c.session_count for c in projects(config=cfg)) == 1

    slug_mtime = slug.stat().st_mtime
    new_mtime = nested.stat().st_mtime + 5
    (nested / f"{sid}.jsonl").write_text(
        '{"type": "user", "message": {"content": "hi"}, "cwd": "/nowhere/in/particular", '
        '"version": "2.1.200", "promptSource": "typed", '
        '"timestamp": "2026-01-01T00:00:00Z", '
        f'"sessionId": "{sid}"}}\n'
    )
    os.utime(nested, (new_mtime, new_mtime))
    os.utime(slug, (slug_mtime, slug_mtime))  # only the nested folder's mtime moves

    assert sum(c.session_count for c in projects(config=cfg)) == 2


def test_index_cache_hits_when_nothing_changed(tmp_path, monkeypatch):
    """An untouched tree is answered from the cache: one build, not two."""
    from tallyhouse import fold

    projects_dir = _one_session_corpus(tmp_path)
    cfg = make_config(projects_dir=projects_dir, projects_yaml=tmp_path / "state" / "projects.yaml")
    fold.clear_cache()
    real_build = fold._build_index
    builds = []

    def counting_build(c):
        builds.append(1)
        return real_build(c)

    monkeypatch.setattr(fold, "_build_index", counting_build)
    fold.projects(config=cfg)
    fold.projects(config=cfg)
    fold.canonical("particular", config=cfg)
    assert len(builds) == 1


def test_clear_cache_is_the_explicit_escape_hatch(tmp_path):
    """``clear_cache()`` forces a rebuild regardless of mtime — the fallback
    tests (or a caller) can always reach for instead of an mtime tick."""
    from tallyhouse import fold

    projects_dir = _one_session_corpus(tmp_path)
    cfg = make_config(projects_dir=projects_dir, projects_yaml=tmp_path / "state" / "projects.yaml")
    assert {c.name for c in fold.projects(config=cfg)} == {"particular"}

    second = projects_dir / "-somewhere-else"
    second.mkdir(parents=True)
    (second / "11111111-1111-1111-1111-111111111111.jsonl").write_text(
        '{"type": "user", "message": {"content": "hi"}, "cwd": "/somewhere/else", '
        '"version": "2.1.200", "promptSource": "typed", '
        '"timestamp": "2026-01-01T00:00:00Z", '
        '"sessionId": "11111111-1111-1111-1111-111111111111"}\n'
    )
    fold.clear_cache()

    assert {c.name for c in fold.projects(config=cfg)} == {"particular", "else"}


def test_clear_cache_also_drops_config_error_and_header_failure_records(tmp_path):
    """The _CONFIG_ERRORS / _HEADER_READ_FAILURES side-tables
    have the same unbounded lifetime as the index cache and must clear with
    it, or a fixed projects.yaml still reports a stale corruption."""
    from tallyhouse import fold

    projects_dir = _one_session_corpus(tmp_path)
    bad_yaml = tmp_path / "state" / "projects.yaml"
    bad_yaml.parent.mkdir(parents=True)
    bad_yaml.write_text("projects: {unterminated: [oops\n")
    cfg = make_config(projects_dir=projects_dir, projects_yaml=bad_yaml)

    fold.canonical("particular", config=cfg)
    assert fold.config_error(config=cfg) is not None

    bad_yaml.write_text("projects: {}\n")
    fold.clear_cache()
    fold.canonical("particular", config=cfg)
    assert fold.config_error(config=cfg) is None


# ── a header that could not be read is COUNTED, not taken for "no cwd" ───────


def test_header_read_failures_zero_on_a_healthy_corpus(tmp_path):
    from tallyhouse.fold import header_read_failures, projects

    projects_dir = _one_session_corpus(tmp_path)
    cfg = make_config(projects_dir=projects_dir, projects_yaml=tmp_path / "state" / "projects.yaml")
    projects(config=cfg)
    assert header_read_failures(config=cfg) == 0


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores POSIX permission bits")
def test_header_read_failures_counts_an_unreadable_transcript(tmp_path):
    """A permission-denied transcript must still resolve (weak evidence, via
    slug_basename_guess) but the OSError that produced the weak evidence
    must be counted, not indistinguishable from a legitimately cwd-less
    file."""
    from tallyhouse.fold import header_read_failures, projects

    projects_dir = _one_session_corpus(tmp_path)
    jsonl = next((projects_dir / "-nowhere-in-particular").glob("*.jsonl"))
    jsonl.chmod(0o000)
    try:
        cfg = make_config(
            projects_dir=projects_dir, projects_yaml=tmp_path / "state" / "projects.yaml"
        )
        rows = projects(config=cfg)  # must not raise despite the unreadable file
        assert rows
        assert header_read_failures(config=cfg) > 0
    finally:
        jsonl.chmod(0o644)  # restore so tmp_path cleanup can remove it


def test_a_fold_call_on_an_unchanged_corpus_lists_no_folder(tmp_path, monkeypatch):
    """An unchanged folder is answered without listing it again.

    Mutation caught: checking freshness with a listing-based signature."""
    from tallyhouse import fold

    projects_dir = _one_session_corpus(tmp_path)
    (projects_dir / "-nowhere-in-particular" / "orphan-root" / "subagents").mkdir(parents=True)
    cfg = make_config(projects_dir=projects_dir, projects_yaml=tmp_path / "state" / "projects.yaml")
    fold.clear_cache()
    first = fold.canonical("-nowhere-in-particular", config=cfg)
    assert first is not None

    listings: list[object] = []
    real_scandir, real_listdir = os.scandir, os.listdir
    monkeypatch.setattr(os, "scandir", lambda p=".": (listings.append(p), real_scandir(p))[1])
    monkeypatch.setattr(os, "listdir", lambda p=".": (listings.append(p), real_listdir(p))[1])
    for _ in range(5):
        assert fold.canonical("-nowhere-in-particular", config=cfg) is first
    assert listings == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a mode-0 folder")
def test_a_project_folder_that_becomes_listable_is_noticed(tmp_path):
    """``chmod`` moves no mtime, so a stats-only check cannot see a folder
    turn listable. While any folder could not be listed, the check falls back
    to a full listing.

    Mutation caught: trusting the stats-only check after a failed listing."""
    from tallyhouse import fold

    projects_dir = _one_session_corpus(tmp_path)
    locked = projects_dir / "-somewhere-locked"
    locked.mkdir()
    (locked / "77777777-7777-7777-7777-777777777777.jsonl").write_text(
        '{"type": "user", "cwd": "/somewhere/locked", "sessionId": "77777777"}\n')
    locked.chmod(0)
    cfg = make_config(projects_dir=projects_dir, projects_yaml=tmp_path / "state" / "projects.yaml")
    fold.clear_cache()
    try:
        assert fold.canonical("-somewhere-locked", config=cfg) is None
        locked.chmod(0o755)
        assert fold.canonical("-somewhere-locked", config=cfg) is not None
    finally:
        locked.chmod(0o755)
        fold.clear_cache()


def test_a_transcript_beside_a_watched_nested_folder_is_noticed(tmp_path):
    """A nested folder with no main transcript beside it is watched; one
    gaining that transcript moves the project folder's own mtime.

    Mutation caught: a stats-only check that forgets the project folders."""
    from tallyhouse import fold

    projects_dir = _one_session_corpus(tmp_path)
    slug = projects_dir / "-nowhere-in-particular"
    sid = "33333333-3333-3333-3333-333333333333"
    (slug / sid / "subagents").mkdir(parents=True)
    cfg = make_config(projects_dir=projects_dir, projects_yaml=tmp_path / "state" / "projects.yaml")
    fold.clear_cache()
    assert sum(c.session_count for c in fold.projects(config=cfg)) == 1

    slug_mtime = slug.stat().st_mtime
    (slug / f"{sid}.jsonl").write_text(
        '{"type": "user", "cwd": "/nowhere/in/particular", "sessionId": "33333333"}\n')
    os.utime(slug, (slug_mtime + 5, slug_mtime + 5))
    assert sum(c.session_count for c in fold.projects(config=cfg)) == 2


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a mode-0 folder")
def test_a_nested_folder_that_becomes_listable_is_noticed(tmp_path):
    """``chmod`` moves a folder's ctime, not its mtime: a watch of mtimes
    alone kept answering from the index built while a nested folder was
    unreadable.

    Mutation caught: stamping mtime only."""
    from tallyhouse import fold

    projects_dir = _one_session_corpus(tmp_path)
    sid = "44444444-4444-4444-4444-444444444444"
    nested = projects_dir / "-nowhere-in-particular" / sid
    nested.mkdir()
    (nested / f"{sid}.jsonl").write_text(
        '{"type": "user", "cwd": "/nowhere/in/particular", "sessionId": "44444444"}\n')
    nested.chmod(0)
    cfg = make_config(projects_dir=projects_dir, projects_yaml=tmp_path / "state" / "projects.yaml")
    fold.clear_cache()
    try:
        # The unreadable folder's session is missing from the count, and
        # the build names the folder instead of reading
        # it as empty.
        assert sum(c.session_count for c in fold.projects(config=cfg)) == 1
        assert fold.unlisted_folders(config=cfg) == (nested,)
        nested.chmod(0o755)
        assert sum(c.session_count for c in fold.projects(config=cfg)) == 2
        assert fold.unlisted_folders(config=cfg) == ()
    finally:
        nested.chmod(0o755)
        fold.clear_cache()


# ── projects.yaml is read once per build ─────────────────────────────────────


def _many_project_corpus(tmp_path: Path, n: int = 6) -> tuple[Path, Path]:
    projects_dir = tmp_path / "projects"
    for i in range(n):
        cwd = f"/work/proj{i}"
        slug = projects_dir / f"-work-proj{i}"
        slug.mkdir(parents=True)
        sid = f"{i:08d}-0000-0000-0000-000000000000"
        (slug / f"{sid}.jsonl").write_text(
            f'{{"type": "user", "cwd": "{cwd}", "sessionId": "{sid}"}}\n')
    yaml_path = tmp_path / "state" / "projects.yaml"
    yaml_path.parent.mkdir(parents=True)
    yaml_path.write_text(
        "projects:\n"
        "  proj0:\n    cwd_patterns: [/work/proj0]\n    aliases: [old0]\n    portfolio: true\n"
        "  proj1:\n    cwd_patterns: [/work/proj1]\n"
    )
    return projects_dir, yaml_path


def test_one_index_build_parses_projects_yaml_once(tmp_path, monkeypatch):
    """Six projects with a recorded cwd each, two of them declared: the build
    must read projects.yaml once, whatever the number of slugs, cwds and
    names it resolves.

    Mutation caught: calling the per-call identity readers
    (``project_for``, ``canonical_name``, ``accepted_names``, ...) inside the
    build, each of which re-parses the file."""
    from tallyhouse import fold, identity

    projects_dir, yaml_path = _many_project_corpus(tmp_path)
    cfg = make_config(projects_dir=projects_dir, projects_yaml=yaml_path)
    fold.clear_cache()
    parses: list[int] = []
    real = identity.yaml.safe_load
    monkeypatch.setattr(identity.yaml, "safe_load", lambda s: (parses.append(1), real(s))[1])

    rows = {c.name: c for c in fold.projects(config=cfg)}

    assert set(rows) == {f"proj{i}" for i in range(6)}
    assert rows["proj0"].declared and rows["proj0"].portfolio
    assert rows["proj0"].aliases == ("old0",)
    assert rows["proj0"].accepted_names == frozenset({"proj0", "old0"})
    assert rows["proj1"].declared and not rows["proj1"].portfolio
    assert not rows["proj2"].declared
    assert len(parses) == 1


def test_a_corrupt_projects_yaml_is_still_reported_after_parse_once(tmp_path):
    """Reading the file once must still report a corrupt one, via
    ``config_error`` and every cwd falls back to the slug guess.

    Mutation caught: a single lenient parse that turns the corrupt file into
    an empty roster without recording the error."""
    from tallyhouse import fold

    projects_dir, yaml_path = _many_project_corpus(tmp_path, n=2)
    yaml_path.write_text("projects: {unterminated: [oops\n")
    cfg = make_config(projects_dir=projects_dir, projects_yaml=yaml_path)
    fold.clear_cache()
    rows = {c.name: c for c in fold.projects(config=cfg)}
    assert fold.config_error(config=cfg) is not None
    assert {c.resolution for c in rows.values()} == {"slug_basename_guess"}
    fold.clear_cache()


def test_an_eager_listing_parses_projects_yaml_once(tmp_path, monkeypatch):
    """``sessions(eager=True)`` names each session from its recorded cwd; one
    listing over many distinct cwds reads projects.yaml once.

    Mutation caught: resolving each ``(slug, cwd)`` through the per-call
    identity readers, two parses per distinct cwd."""
    from tallyhouse import fold, identity
    from tallyhouse.sessions import sessions

    projects_dir, yaml_path = _many_project_corpus(tmp_path)
    cfg = make_config(projects_dir=projects_dir, projects_yaml=yaml_path)
    fold.clear_cache()
    parses: list[int] = []
    real = identity.yaml.safe_load
    monkeypatch.setattr(identity.yaml, "safe_load", lambda s: (parses.append(1), real(s))[1])

    refs = list(sessions(slug="-work-proj0", config=cfg, eager=True)) + list(
        sessions(slug="-work-proj3", config=cfg, eager=True))

    assert [r.project for r in refs] == ["proj0", "proj3"]
    assert len(parses) == 2   # one per listing
