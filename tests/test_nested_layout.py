"""Both folder layouts are listed: ``<slug>/<sid>.jsonl``, which Claude Code writes,
and an archive's ``<slug>/<sid>/<sid>.jsonl``.

An ORPHAN is a root holding ``subagents/`` with no ``<sid>.jsonl`` at either depth.
Each docstring names the mutation its test catches. ``projects_yaml`` points
at a non-existent file so the fold has nothing to read.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import NoCorpus, SlugMiss, condense, coverage, sessions
from tallyhouse.cli import main as cli_main
from tallyhouse.records import list_transcripts, orphan_roots, project_dir_of, session_files

SLUG = "-nowhere-in-particular"
CWD = "/nowhere/in/particular"
SID_A = "aaaaaaaa-0000-4000-8000-000000000001"
SID_B = "bbbbbbbb-0000-4000-8000-000000000002"
SID_C = "cccccccc-0000-4000-8000-000000000003"
SID_D = "dddddddd-0000-4000-8000-000000000004"


# ── builders ─────────────────────────────────────────────────────────────────


def _rows(sid: str, *, pad: int = 0) -> str:
    user = {"type": "user", "message": {"role": "user", "content": "hi" + "!" * pad},
            "cwd": CWD, "version": "2.1.200", "promptSource": "typed",
            "timestamp": "2026-01-01T00:00:00Z", "sessionId": sid}
    asst = {"type": "assistant", "message": {"role": "assistant",
                                             "content": [{"type": "text", "text": "hello"}]},
            "timestamp": "2026-01-01T00:00:01Z", "sessionId": sid}
    return json.dumps(user) + "\n" + json.dumps(asst) + "\n"


def _agent_rows() -> str:
    return "".join(json.dumps(r) + "\n" for r in (
        {"type": "user", "message": {"role": "user", "content": "brief"},
         "timestamp": "2026-01-01T00:00:00Z"},
        {"type": "assistant", "message": {"role": "assistant",
                                          "content": [{"type": "text", "text": "STATUS: DONE"}]},
         "timestamp": "2026-01-01T00:00:05Z"},
    ))


def _live(slug_dir: Path, sid: str, *, agent: bool = True, mtime: float | None = None,
          pad: int = 0) -> Path:
    """``<slug>/<sid>.jsonl`` (+ ``<slug>/<sid>/subagents/agent-x.jsonl``)."""
    slug_dir.mkdir(parents=True, exist_ok=True)
    f = slug_dir / f"{sid}.jsonl"
    f.write_text(_rows(sid, pad=pad), encoding="utf-8")
    if agent:
        _agent(slug_dir / sid)
    if mtime is not None:
        os.utime(f, (mtime, mtime))
    return f


def _nested(slug_dir: Path, sid: str, *, agent: bool = True, mtime: float | None = None,
            pad: int = 0) -> Path:
    """``<slug>/<sid>/<sid>.jsonl`` (+ ``<slug>/<sid>/<sid>/subagents/``)."""
    outer = slug_dir / sid
    outer.mkdir(parents=True, exist_ok=True)
    f = outer / f"{sid}.jsonl"
    f.write_text(_rows(sid, pad=pad), encoding="utf-8")
    if agent:
        _agent(outer / sid)
    if mtime is not None:
        os.utime(f, (mtime, mtime))
    return f


def _agent(root: Path) -> Path:
    sub = root / "subagents"
    sub.mkdir(parents=True, exist_ok=True)
    jl = sub / "agent-x.jsonl"
    jl.write_text(_agent_rows(), encoding="utf-8")
    return jl


def _live_orphan(slug_dir: Path, sid: str) -> Path:
    """``<slug>/<sid>/subagents/`` with NO ``<slug>/<sid>.jsonl``; returns the root."""
    _agent(slug_dir / sid)
    return slug_dir / sid


def _nested_orphan(slug_dir: Path, sid: str) -> Path:
    """``<slug>/<sid>/<sid>/subagents/`` with no file at either depth; returns the root."""
    _agent(slug_dir / sid / sid)
    return slug_dir / sid / sid


def _cfg(tmp_path: Path):
    return tallyhouse.config(
        projects_dir=tmp_path / "projects",
        state_dir=tmp_path / "state",
        projects_yaml=tmp_path / "state" / "projects.yaml",
    )


@pytest.fixture
def slug_dir(tmp_path: Path) -> Path:
    return tmp_path / "projects" / SLUG


# ── the nested layout is enumerated ──────────────────────────────────────────


def test_sessions_enumerates_the_nested_archive_layout(tmp_path: Path, slug_dir: Path):
    """Mutation: ``session_files`` returns the depth-1 glob only (the nested
    loop removed) — ``sessions()`` raised ``NoCorpus`` on an archive dir."""
    f = _nested(slug_dir, SID_A)
    refs = list(sessions(config=_cfg(tmp_path)))

    assert [r.session_id for r in refs] == [SID_A]
    assert refs[0].path == f
    assert refs[0].slug == SLUG, "slug is the project dir, not the uuid dir"
    assert refs[0].orphan is False and refs[0].duplicate_paths == ()
    assert refs[0].size_bytes == f.stat().st_size


def test_list_transcripts_finds_both_layouts_newest_first(tmp_path: Path, slug_dir: Path):
    """Mutation: same as above — the nested file is missing from the list.
    Also pins the order: mtime descending, whichever depth the file is at."""
    live = _live(slug_dir, SID_A, mtime=1_000)
    nested = _nested(slug_dir, SID_B, mtime=2_000)

    assert list_transcripts(slug_dir) == [nested, live]
    assert session_files(slug_dir) == [live, nested], "depth-1 first, then nested"


def test_live_layout_is_unchanged_and_its_sidecar_dir_is_not_an_orphan(
    tmp_path: Path, slug_dir: Path,
):
    """Mutation: ``orphan_roots`` drops the "``<sid>.jsonl`` exists at depth 1"
    check — every live session's own ``<sid>/subagents/`` dir came back as
    an orphan of itself."""
    f = _live(slug_dir, SID_A)
    refs = list(sessions(config=_cfg(tmp_path), include_orphans=True))

    assert [(r.session_id, r.path, r.orphan) for r in refs] == [(SID_A, f, False)]
    assert orphan_roots(slug_dir) == []


def test_a_file_nested_under_a_differently_named_dir_is_not_a_transcript(
    tmp_path: Path, slug_dir: Path,
):
    """Mutation: the nested rule loosened to "any ``*.jsonl`` one level down"
    — that is the coverage depth check's job to surface, not a layout."""
    _live(slug_dir, SID_A)
    stray = slug_dir / "nested" / "stray.jsonl"
    stray.parent.mkdir(parents=True)
    stray.write_text(_rows(SID_B), encoding="utf-8")

    assert stray not in session_files(slug_dir)
    assert [r.session_id for r in sessions(config=_cfg(tmp_path))] == [SID_A]


# ── a mixed dir dedupes by session id ────────────────────────────────────────


def test_mixed_dir_yields_one_ref_per_id_with_the_other_copy_as_duplicate(
    tmp_path: Path, slug_dir: Path,
):
    """Mutation: ``by_id`` keyed on the path instead of the stem — two refs
    for one session. Equal sizes: the depth-1 copy is the survivor because
    it is discovered first (mutation: ``session_files`` nested-first)."""
    live = _live(slug_dir, SID_A)
    nested = _nested(slug_dir, SID_A)
    refs = list(sessions(config=_cfg(tmp_path)))

    assert len(refs) == 1
    assert refs[0].path == live and refs[0].duplicate_paths == (nested,)
    assert list_transcripts(slug_dir) == [live]


def test_mixed_dir_larger_copy_survives_in_both_enumerators(tmp_path: Path, slug_dir: Path):
    """Mutation: ``sessions()`` takes ``matched[0]`` (first seen) for same-slug
    copies while ``list_transcripts`` takes the larger, so the two disagree
    about which file a session IS."""
    live = _live(slug_dir, SID_A)
    nested = _nested(slug_dir, SID_A, pad=64)
    refs = list(sessions(config=_cfg(tmp_path)))

    assert refs[0].path == nested and refs[0].duplicate_paths == (live,)
    assert list_transcripts(slug_dir) == [nested]


# ── orphans, only when asked ─────────────────────────────────────────────────


def test_orphans_are_surfaced_only_with_include_orphans(tmp_path: Path, slug_dir: Path):
    """Mutation A: ``include_orphans`` ignored (orphans always appended) —
    default callers that ``load(ref.path)`` would hit a directory.
    Mutation B: ``orphan_roots`` never descends to ``<uuid>/<uuid>/subagents``
    — an archive's orphans stay invisible."""
    f = _live(slug_dir, SID_A)
    live_root = _live_orphan(slug_dir, SID_B)
    nested_root = _nested_orphan(slug_dir, SID_C)
    cfg = _cfg(tmp_path)

    assert [r.path for r in sessions(config=cfg)] == [f]

    refs = {r.session_id: r for r in sessions(config=cfg, include_orphans=True)}
    assert set(refs) == {SID_A, SID_B, SID_C}
    assert refs[SID_A].orphan is False
    for sid, root in ((SID_B, live_root), (SID_C, nested_root)):
        ref = refs[sid]
        assert ref.orphan is True
        assert ref.path == root and root.is_dir() and (root / "subagents").is_dir()
        assert ref.slug == SLUG and ref.size_bytes == 0
        assert ref.cwd is None and ref.title is None and ref.started_at is None
    assert orphan_roots(slug_dir) == [live_root, nested_root]


def test_a_dir_without_subagents_is_nothing_not_an_orphan(tmp_path: Path, slug_dir: Path):
    """Mutation: any fileless ``<sid>/`` dir counted as an orphan — an
    archive may hold folders with only ``tool-results/`` and empty ones."""
    _live(slug_dir, SID_A)
    (slug_dir / SID_B / "tool-results").mkdir(parents=True)
    (slug_dir / SID_C).mkdir()
    (slug_dir / SID_D / SID_D / "tool-results").mkdir(parents=True)

    assert orphan_roots(slug_dir) == []
    assert [r.session_id for r in sessions(config=_cfg(tmp_path), include_orphans=True)] == [SID_A]


def test_an_id_with_a_file_in_another_slug_is_never_an_orphan(tmp_path: Path):
    """Mutation: the ``exclude`` set not applied in ``_orphan_refs`` — two copies
    of a project folder would list every session twice, once as a file
    and once as its own orphan."""
    a = tmp_path / "projects" / "-slug-a"
    b = tmp_path / "projects" / "-slug-b"
    f = _live(a, SID_A)
    _live_orphan(b, SID_A)
    refs = list(sessions(config=_cfg(tmp_path), include_orphans=True))

    assert [(r.session_id, r.path, r.orphan) for r in refs] == [(SID_A, f, False)]


def test_orphan_roots_sharing_an_id_collapse_to_one_ref(tmp_path: Path):
    """Mutation: orphans grouped by path, not id. Of two folders that are copies
    of each other the first by slug order survives."""
    a = tmp_path / "projects" / "-slug-a"
    b = tmp_path / "projects" / "-slug-b"
    _live(a, SID_D)                      # something real, so the corpus is not empty
    ra = _live_orphan(a, SID_A)
    rb = _nested_orphan(b, SID_A)
    refs = [r for r in sessions(config=_cfg(tmp_path), include_orphans=True) if r.orphan]

    assert len(refs) == 1
    assert refs[0].path == ra and refs[0].duplicate_paths == (rb,) and refs[0].slug == "-slug-a"


def test_orphan_only_corpus_raises_unless_orphans_were_asked_for(tmp_path: Path, slug_dir: Path):
    """Mutation: the ``NoCorpus`` check ignores ``include_orphans`` — a
    project whose main transcripts are all deleted was "I could not look"
    even to the caller who asked for exactly that."""
    _nested_orphan(slug_dir, SID_A)
    cfg = _cfg(tmp_path)

    with pytest.raises(NoCorpus):
        list(sessions(config=cfg))
    refs = list(sessions(config=cfg, include_orphans=True))
    assert [(r.session_id, r.orphan) for r in refs] == [(SID_A, True)]


def test_orphan_ref_is_accepted_by_every_session_taking_call(tmp_path: Path, slug_dir: Path):
    """Mutation: ``_resolve_session`` ignores ``SessionRef.orphan`` and hands
    the root DIRECTORY to the transcript loader."""
    _live(slug_dir, SID_A)
    root = _nested_orphan(slug_dir, SID_B)
    cfg = _cfg(tmp_path)
    ref = next(r for r in sessions(config=cfg, include_orphans=True) if r.orphan)

    c = condense(ref, config=cfg)
    assert c.orphan is True and c.session_id == SID_B and c.agents == 1
    assert c.text == condense(root, config=cfg).text
    assert list(tallyhouse.records(ref, config=cfg)) == []
    assert list(tallyhouse.pauses(ref, config=cfg)) == []
    assert [run.status for run in tallyhouse.subagents(ref, config=cfg)] == ["DONE"]


# ── order is deterministic ───────────────────────────────────────────────────


def test_order_is_mtime_desc_then_path_across_files_and_orphans(tmp_path: Path, slug_dir: Path):
    """Mutation: sort key ``-mtime`` only — equal mtimes fell back to
    discovery order (depth-1 before nested), not path order. The tie here is
    a nested ``<slug>/aaaa…/aaaa….jsonl`` against a live ``<slug>/cccc….jsonl``:
    discovered second, but first by path."""
    f_old = _live(slug_dir, SID_C, mtime=1_000)
    f_new = _live(slug_dir, SID_D, mtime=3_000)
    root = _live_orphan(slug_dir, SID_B)
    os.utime(root, (2_000, 2_000))
    tie = _nested(slug_dir, SID_A, mtime=1_000)

    paths = [r.path for r in sessions(config=_cfg(tmp_path), include_orphans=True)]
    assert paths == [f_new, root, tie, f_old]
    assert paths == [r.path for r in sessions(config=_cfg(tmp_path), include_orphans=True)]


# ── coverage keeps its lanes honest ──────────────────────────────────────────


def test_coverage_counts_a_nested_tree_in_both_lanes_under_its_slug(
    tmp_path: Path, slug_dir: Path,
):
    """Mutation A: ``coverage()`` still globs depth 1 — an archive dir raised
    ``NoCorpus`` and its files sat in ``files_beyond_depth``.
    Mutation B: the per-slug tally keyed on ``parent.name`` — one row per
    uuid instead of one per slug."""
    _nested(slug_dir, SID_A)
    cov = coverage(config=_cfg(tmp_path), lanes=("main", "subagent"))

    assert cov.main.seen == 1 and cov.main.parsed == 1
    assert cov.subagent.seen == 1
    assert cov.files_beyond_depth == ()
    assert set(cov.main.by_slug) == {SLUG} and set(cov.subagent.by_slug) == {SLUG}
    assert cov.slugs_with_transcripts == 1 and cov.orphan_roots == 0


def test_coverage_counts_each_file_of_a_mixed_dir_once(tmp_path: Path, slug_dir: Path):
    """Mutation: the nested copy enumerated by both the depth-1 glob and the
    nested walk — ``seen`` read 3 for two files on disk."""
    _live(slug_dir, SID_A)
    _nested(slug_dir, SID_A)
    cov = coverage(config=_cfg(tmp_path), lanes=("main",))

    assert cov.main.seen == 2, "a census of files on disk: two copies are two files"
    assert cov.files_beyond_depth == ()
    assert len(list(sessions(config=_cfg(tmp_path)))) == 1, "dedup by id is sessions()'s job"


def test_coverage_scans_orphan_agent_files_instead_of_flagging_them_beyond_depth(
    tmp_path: Path, slug_dir: Path,
):
    """Mutation: orphan roots left out of the subagent lane, so their agent files
    are reported "beyond the enumerated depth"
    when they are exactly the shape the lane knows."""
    _live(slug_dir, SID_A, agent=False)
    _nested_orphan(slug_dir, SID_B)
    _live_orphan(slug_dir, SID_C)
    cov = coverage(config=_cfg(tmp_path), lanes=("main", "subagent"))

    assert cov.orphan_roots == 2
    assert cov.subagent.seen == 2 and cov.subagent.parsed == 2
    assert cov.files_beyond_depth == ()

    sampled = coverage(config=_cfg(tmp_path), lanes=("main", "subagent"), sample=1)
    assert sampled.orphan_roots == 0 and sampled.subagent.seen == 0, (
        "a sample is a prefix of the main lane; orphans are not silently added"
    )


def test_project_dir_of_walks_back_to_the_slug_in_either_layout(tmp_path: Path):
    """Mutation: ``project_dir_of`` returns ``parent`` unconditionally."""
    slug = tmp_path / SLUG
    assert project_dir_of(slug / f"{SID_A}.jsonl") == slug
    assert project_dir_of(slug / SID_A) == slug
    assert project_dir_of(slug / SID_A / f"{SID_A}.jsonl") == slug
    assert project_dir_of(slug / SID_A / SID_A) == slug


# ── id-prefix resolution sees what enumeration sees ──────────────────────────


def test_id_prefix_resolves_nested_files_and_nested_orphans(tmp_path: Path, slug_dir: Path):
    """Mutation: the prefix resolver keeps its own depth-1 glob and its own
    ``<prefix>*/subagents/`` probe — ``sessions()`` listed a tree that
    ``condense("<prefix>")`` then said did not exist."""
    _nested(slug_dir, SID_A)
    _nested_orphan(slug_dir, SID_B)
    cfg = _cfg(tmp_path)

    assert condense("aaaaaaaa", config=cfg).orphan is False
    assert condense("bbbbbbbb", config=cfg).orphan is True
    with pytest.raises(SlugMiss):
        condense("cccccccc", config=cfg)


# ── CLI ──────────────────────────────────────────────────────────────────────


def _cli(argv: list[str]) -> tuple[int, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = cli_main(argv, stdout=out, stderr=err)
    return rc, out.getvalue()


def _common(tmp_path: Path) -> list[str]:
    return ["--projects-dir", str(tmp_path / "projects"),
            "--projects-yaml", str(tmp_path / "state" / "projects.yaml")]


def test_cli_sessions_orphans_flag_marks_rows(tmp_path: Path, slug_dir: Path):
    """Mutation: ``include_orphans=args.orphans`` hard-coded to ``False``;
    the ``orphan`` key dropped from the JSON row."""
    _live(slug_dir, SID_A)
    _nested_orphan(slug_dir, SID_B)

    rc, out = _cli(["sessions", *_common(tmp_path)])
    assert rc == 0
    assert SID_A[:8] in out and SID_B[:8] not in out and "ORPHAN" not in out

    rc, out = _cli(["sessions", "--orphans", *_common(tmp_path)])
    assert rc == 0
    lines = out.splitlines()
    assert any(ln.startswith(SID_B[:8]) and ln.endswith("ORPHAN") for ln in lines)
    assert any(ln.startswith(SID_A[:8]) and not ln.endswith("ORPHAN") for ln in lines)

    rc, out = _cli(["sessions", "--orphans", "--json", *_common(tmp_path)])
    assert rc == 0
    rows = {r["session_id"]: r for r in json.loads(out)["rows"]}
    assert rows[SID_A]["orphan"] is False and rows[SID_B]["orphan"] is True
    assert rows[SID_B]["path"] == str(slug_dir / SID_B / SID_B)


def test_cli_coverage_reports_orphan_roots(tmp_path: Path, slug_dir: Path):
    """Mutation: ``orphan_roots`` missing from the coverage payload / text."""
    _live(slug_dir, SID_A, agent=False)
    _nested_orphan(slug_dir, SID_B)

    rc, out = _cli(["coverage", *_common(tmp_path)])
    assert rc == 0
    assert "1 orphan tree(s)" in out and "beyond the enumerated depth" not in out

    rc, out = _cli(["coverage", "--json", *_common(tmp_path)])
    assert rc == 0
    payload = json.loads(out)
    assert payload["orphan_roots"] == 1 and payload["files_beyond_depth"] == []
