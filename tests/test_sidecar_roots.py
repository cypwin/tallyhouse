"""Every folder under ``projects_dir`` that holds a session's agent output is read.

A session that moves into a worktree writes its later agent output under the worktree's
folder (``<repo-slug>--claude-worktrees-<name>/<sid>/subagents/``). Every folder that
holds output of a session is read, sorted by path; the last copy of a file wins.
``SessionRef.sidecar_roots`` names the session's other folders. A session named by an
id reads the same folders in the same order; a session named by a PATH reads that
folder only.

Every record is synthetic; text is invented.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import Voice
from tallyhouse.config import config as make_config

SID = "f0f0f0f0-0000-4000-8000-000000000001"     # moved into a worktree
OID = "0e0e0e0e-0000-4000-8000-000000000002"     # orphan, rooted under two slugs
REPO = "-work-repo"
WORKTREE = "-work-repo--claude-worktrees-wt"


def _rec(sid: str, **kw: object) -> str:
    rec = {"sessionId": sid, "cwd": "/work/repo", "version": "2.1.302",
           "timestamp": "2026-12-14T10:00:00.000Z"}
    rec.update(kw)
    return json.dumps(rec) + "\n"


def _agent(path: Path, sid: str, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _rec(sid, type="user", isSidechain=True, message={"role": "user", "content": "brief"})
        + _rec(sid, type="assistant", isSidechain=True,
               message={"role": "assistant", "content": [{"type": "text", "text": text}]}),
        encoding="utf-8")


@pytest.fixture
def corpus(tmp_path: Path):
    projects = tmp_path / "projects"
    main = projects / REPO / f"{SID}.jsonl"
    main.parent.mkdir(parents=True)
    main.write_text(
        _rec(SID, type="user", promptSource="typed", message={"role": "user", "content": "go"})
        + _rec(SID, type="assistant", message={"role": "assistant",
                                               "content": [{"type": "text", "text": "ok"}]}),
        encoding="utf-8")
    _agent(projects / REPO / SID / "subagents" / "agent-aaa1.jsonl", SID, "own-folder beacon")
    wt_root = projects / WORKTREE / SID
    _agent(wt_root / "subagents" / "agent-bbb2.jsonl", SID, "worktree beacon")
    journal = wt_root / "subagents" / "workflows" / "wf_w" / "journal.jsonl"
    journal.parent.mkdir(parents=True)
    journal.write_text(
        json.dumps({"type": "result", "agentId": "ccc3", "key": "wt-journal",
                    "result": "journal beacon"}) + "\n", encoding="utf-8")

    first = projects / "-a-name" / OID
    dup = projects / "-b-name" / OID
    _agent(first / "subagents" / "agent-ddd4.jsonl", OID, "shared copy")
    _agent(dup / "subagents" / "agent-ddd4.jsonl", OID, "shared copy")
    _agent(dup / "subagents" / "agent-eee5.jsonl", OID, "duplicate-only beacon")

    cfg = make_config(projects_dir=projects, state_dir=tmp_path / "state",
                      projects_yaml=tmp_path / "state" / "projects.yaml")
    return cfg, main, wt_root, first, dup


def _refs(cfg) -> dict[str, tallyhouse.SessionRef]:
    return {r.session_id: r for r in tallyhouse.sessions(config=cfg, include_orphans=True)}


def test_a_listed_session_names_its_other_folders(corpus):
    """Mutation caught: ``sessions()`` dropping an orphan root whose id has a
    main file elsewhere, or not recording the other folders."""
    cfg, _, wt_root, first, dup = corpus
    refs = _refs(cfg)
    assert refs[SID].sidecar_roots == (wt_root,)
    assert refs[OID].orphan and refs[OID].path == first
    assert refs[OID].sidecar_roots == (dup,)
    assert refs[OID].duplicate_paths == (dup,)


def test_a_project_scoped_listing_finds_folders_under_other_projects(corpus):
    """The worktree's folder holds no main transcript, so it is in no
    project's fold. Mutation caught: looking for other folders only in the
    listing's own project folders."""
    cfg, _, wt_root, _, _ = corpus
    (ref,) = tallyhouse.sessions(slug=REPO, config=cfg)
    assert ref.sidecar_roots == (wt_root,)


@pytest.mark.parametrize("how", ["ref", "id"])
def test_subagents_reads_every_folder_of_the_session(corpus, how):
    """Mutation caught: resolving a session to its own folder only."""
    cfg, _, _, _, _ = corpus
    session = _refs(cfg)[SID] if how == "ref" else SID[:8]
    names = {r.agent_id for r in tallyhouse.subagents(session, config=cfg)}
    assert names == {"agent-aaa1", "agent-bbb2", "ccc3"}

    orphan = _refs(cfg)[OID] if how == "ref" else OID[:8]
    names = {r.agent_id for r in tallyhouse.subagents(orphan, config=cfg)}
    assert names == {"agent-ddd4", "agent-eee5"}


def test_condense_shows_agents_from_every_folder(corpus):
    """Mutation caught: condense building its agent list from one folder."""
    cfg, _, _, _, _ = corpus
    text = tallyhouse.condense(_refs(cfg)[SID], config=cfg).text
    assert "worktree beacon" in text and "own-folder beacon" in text


@pytest.mark.parametrize(("beacon", "sid"), [
    ("worktree beacon", SID), ("duplicate-only beacon", OID),
])
def test_grep_finds_agent_text_in_any_folder_of_the_session(corpus, beacon, sid):
    """The text is on disk, in a folder that is not the main transcript's.

    Mutation caught: grep resolving sessions without their other folders."""
    cfg, _, _, _, _ = corpus
    res = tallyhouse.grep(beacon, voices=(Voice.SUBAGENT,), config=cfg)
    assert {h.session_id for h in res.hits} == {sid}


def test_records_reads_agent_files_from_every_folder(corpus):
    """Mutation caught: ``_Resolved.roots`` leaving out the other folders."""
    cfg, _, _, _, _ = corpus
    texts = {r.text for r in tallyhouse.records(_refs(cfg)[SID], config=cfg,
                                                 subagent_lanes=True)}
    assert {"worktree beacon", "own-folder beacon"} <= texts


def test_a_session_named_by_path_reads_that_folder_only(corpus):
    """A path names one file or folder; it is read as named.

    Mutation caught: widening a path to every folder of its id."""
    cfg, main, _, first, _ = corpus
    assert {r.agent_id for r in tallyhouse.subagents(main, config=cfg)} == {"agent-aaa1"}
    assert {r.agent_id for r in tallyhouse.subagents(first, config=cfg)} == {"agent-ddd4"}


def test_coverage_still_counts_each_agent_file_on_disk_once(corpus):
    """Reading more folders per session must not change the census.

    Mutation caught: a coverage scan that follows ``sidecar_roots``."""
    cfg, _, _, _, _ = corpus
    cov = tallyhouse.coverage(config=cfg, lanes=("main", "subagent"))
    assert cov.subagent.seen == 5


# ── listings of one project, and the index of folders ───────────────────────


def _three_copies(tmp_path: Path):
    """One session with a folder in three project folders: the repo's (the
    listed survivor), a worktree's, and an old project name's, beside a
    second copy of the main file. The repo's and the old name's both hold
    ``agent-same.jsonl``, with different text; only the old name's holds
    ``agent-old.jsonl``, and only the worktree's ``agent-wt.jsonl``."""
    projects = tmp_path / "projects"
    for slug in (REPO, "-a-old-name"):
        f = projects / slug / f"{SID}.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text(_rec(SID, type="user", promptSource="typed",
                          message={"role": "user", "content": "go " * (40 if slug == REPO else 1)}),
                     encoding="utf-8")
    for slug, text in ((REPO, "repo copy"), ("-a-old-name", "old copy")):
        _agent(projects / slug / SID / "subagents" / "agent-same.jsonl", SID, text)
    _agent(projects / WORKTREE / SID / "subagents" / "agent-wt.jsonl", SID, "worktree beacon")
    _agent(projects / "-a-old-name" / SID / "subagents" / "agent-old.jsonl", SID, "old-only beacon")
    return make_config(projects_dir=projects, state_dir=tmp_path / "state",
                       projects_yaml=tmp_path / "state" / "projects.yaml")


def _texts(session, cfg) -> dict[str, str]:
    return {r.agent_id: r.final_text for r in tallyhouse.subagents(session, config=cfg)}


def test_every_way_of_naming_a_session_reads_its_folders_in_one_order(tmp_path):
    """A path two folders hold with different bytes is read from the folder
    last in path order, whichever copy of the main file the caller reached
    the session through.

    Mutation caught: a read order that starts from the caller's own folder,
    so a listed session and a lookup by id answer differently."""
    cfg = _three_copies(tmp_path)
    [ref] = [r for r in tallyhouse.sessions(config=cfg) if r.session_id == SID]
    assert ref.path.parent.name == REPO
    by_ref, by_id = _texts(ref, cfg), _texts(SID[:8], cfg)
    assert by_ref == by_id
    assert by_ref["agent-same"] == "repo copy"         # "-work-repo" sorts after "-a-old-name"
    assert by_ref["agent-wt"] == "worktree beacon"


def test_the_folder_beside_a_duplicate_main_file_is_read(tmp_path):
    """Mutation caught: building the index from orphan roots only, so the
    folder beside a second copy of the main file is never read."""
    cfg = _three_copies(tmp_path)
    [ref] = [r for r in tallyhouse.sessions(config=cfg) if r.session_id == SID]
    assert tmp_path / "projects" / "-a-old-name" / SID in ref.sidecar_roots
    assert _texts(ref, cfg)["agent-old"] == "old-only beacon"


def test_a_recovered_session_reads_its_other_folders_and_its_live_copy_wins(tmp_path):
    """A session recovered from a backup: the backup's folder is read first,
    then every live folder, so any live copy beats the backup's.

    Mutation caught: dropping ``sidecar_roots`` from a recovered ref, or
    reading the backup after a live folder."""
    projects = tmp_path / "projects"
    backup_slug = tmp_path / "backup" / REPO
    (backup_slug).mkdir(parents=True)
    (backup_slug / f"{SID}.jsonl").write_text(
        _rec(SID, type="user", promptSource="typed", message={"role": "user", "content": "go"}),
        encoding="utf-8")
    _agent(backup_slug / SID / "subagents" / "agent-same.jsonl", SID, "backup copy")
    _agent(projects / REPO / SID / "subagents" / "agent-live.jsonl", SID, "live beacon")
    _agent(projects / REPO / SID / "subagents" / "agent-same.jsonl", SID, "live repo copy")
    _agent(projects / WORKTREE / SID / "subagents" / "agent-same.jsonl", SID, "worktree copy")
    cfg = make_config(projects_dir=projects, state_dir=tmp_path / "state",
                      projects_yaml=tmp_path / "state" / "projects.yaml",
                      preserve_roots=[backup_slug])
    refs = [r for r in tallyhouse.sessions(config=cfg, include_orphans=True) if r.session_id == SID]
    assert [r.orphan for r in refs] == [False]
    assert refs[0].sidecar_roots == (projects / WORKTREE / SID,)
    for session in (refs[0], SID[:8]):
        texts = _texts(session, cfg)
        assert texts["agent-same"] == "worktree copy"
        assert texts["agent-live"] == "live beacon"


def test_a_slug_named_by_absolute_path_still_lists_its_orphans(tmp_path):
    """``slug`` joins onto ``projects_dir``, so an absolute path names a folder
    anywhere. Its orphans must be listed too.

    Mutation caught: keeping an orphan only when its parent equals a target
    folder exactly as spelled in the index."""
    outside = tmp_path / "elsewhere" / "-some-slug"
    _agent(outside / OID / "subagents" / "agent-x.jsonl", OID, "x")
    (tmp_path / "projects").mkdir()
    cfg = make_config(projects_dir=tmp_path / "projects", projects_yaml=tmp_path / "p.yaml")
    refs = list(tallyhouse.sessions(slug=str(outside), config=cfg, include_orphans=True))
    assert [(r.session_id, r.orphan) for r in refs] == [(OID, True)]


def test_a_second_listing_reuses_the_folder_index(corpus, monkeypatch):
    """The index of folders is kept between two listings.

    Mutation caught: rebuilding the index on every listing."""
    import importlib

    from tallyhouse import fold

    # The package exports the ``records`` FUNCTION under the module's name.
    records = importlib.import_module("tallyhouse.records")
    cfg, _, _, _, _ = corpus
    fold.clear_cache()
    builds: list[int] = []
    real = records.roots_by_id
    monkeypatch.setattr(fold, "roots_by_id",
                        lambda *a, **k: (builds.append(1), real(*a, **k))[1])
    for _ in range(3):
        list(tallyhouse.sessions(slug=REPO, config=cfg))
        tallyhouse.subagents(SID[:8], config=cfg)
    assert len(builds) == 1
    fold.clear_cache()


def test_a_folder_added_after_a_listing_is_read_by_the_next(corpus):
    """A worktree's folder created after the first listing (a new project
    folder) must reach the next listing, not a cached index.

    Mutation caught: answering from the cached index without checking it."""
    cfg, _, _, _, _ = corpus
    projects = cfg.projects_dir
    assert _refs(cfg)[SID].sidecar_roots == (projects / WORKTREE / SID,)
    later = projects / "-work-repo--claude-worktrees-later" / SID
    _agent(later / "subagents" / "agent-fff6.jsonl", SID, "later beacon")
    os.utime(projects, (1, 1))               # a fresh mtime the watch must see
    assert _refs(cfg)[SID].sidecar_roots == (later, projects / WORKTREE / SID)   # sorted


def test_agent_output_added_inside_a_nested_copy_is_read(tmp_path):
    """An archive's layout: ``A/S.jsonl`` beside a nested copy ``A/S/S.jsonl``.
    Agent output appearing under ``A/S/S/`` after a listing changes only
    ``A/S/``'s mtime, which the fold's watch does not stamp.

    Mutation caught: an index watch that misses the nested copy's folder."""
    projects = tmp_path / "projects"
    outer = projects / REPO / SID
    for f in (projects / REPO / f"{SID}.jsonl", outer / f"{SID}.jsonl"):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(_rec(SID, type="user", promptSource="typed",
                          message={"role": "user", "content": "go"}), encoding="utf-8")
    cfg = make_config(projects_dir=projects, projects_yaml=tmp_path / "p.yaml")
    from tallyhouse import fold

    fold.clear_cache()
    assert {r.agent_id for r in tallyhouse.subagents(SID[:8], config=cfg)} == set()
    _agent(outer / SID / "subagents" / "agent-n.jsonl", SID, "nested beacon")
    os.utime(outer, (1, 1))
    assert {r.agent_id for r in tallyhouse.subagents(SID[:8], config=cfg)} == {"agent-n"}
    fold.clear_cache()


def _bump(folder: Path) -> None:
    """A fresh mtime the watch must see, whatever the filesystem clock."""
    os.utime(folder, (2, 2))


def test_a_nested_copy_landing_in_a_live_session_folder_is_read(tmp_path):
    """``R/S.jsonl`` beside ``R/S/``; later ``R/S/S.jsonl`` and its agent output
    arrive (an archive restored into the live folder). Only ``R/S/`` moves.

    Mutation caught: not stamping a ``<sid>/`` that sits beside its transcript."""
    from tallyhouse import fold

    projects = tmp_path / "projects"
    main = projects / REPO / f"{SID}.jsonl"
    main.parent.mkdir(parents=True)
    main.write_text(_rec(SID, type="user", promptSource="typed",
                         message={"role": "user", "content": "go"}), encoding="utf-8")
    _agent(projects / REPO / SID / "subagents" / "agent-a.jsonl", SID, "a")
    cfg = make_config(projects_dir=projects, projects_yaml=tmp_path / "p.yaml")
    fold.clear_cache()
    assert {r.agent_id for r in tallyhouse.subagents(SID[:8], config=cfg)} == {"agent-a"}
    nested = projects / REPO / SID / SID
    _agent(nested / "subagents" / "agent-n.jsonl", SID, "n")
    (projects / REPO / SID / f"{SID}.jsonl").write_text(main.read_text(), encoding="utf-8")
    _bump(projects / REPO / SID)
    assert {r.agent_id for r in tallyhouse.subagents(SID[:8], config=cfg)} == {"agent-a", "agent-n"}
    fold.clear_cache()


def test_a_nested_orphan_folder_gaining_agent_output_is_read(tmp_path):
    """``-n/U/U/`` holds only ``tool-results/`` when the index is built, so it is
    no orphan root yet; ``subagents/`` then appears in it, moving only
    ``-n/U/U/``. The listed orphan must read it through ``sidecar_roots``.

    Mutation caught: not stamping an existing ``<x>/<x>/`` folder."""
    from tallyhouse import fold

    projects = tmp_path / "projects"
    _agent(projects / "-a" / OID / "subagents" / "agent-1.jsonl", OID, "one")
    inner = projects / "-n" / OID / OID
    (inner / "tool-results").mkdir(parents=True)
    cfg = make_config(projects_dir=projects, projects_yaml=tmp_path / "p.yaml")
    fold.clear_cache()
    assert [r.sidecar_roots for r in tallyhouse.sessions(config=cfg, include_orphans=True)] == [()]
    _agent(inner / "subagents" / "agent-2.jsonl", OID, "two")
    _bump(inner)
    [ref] = list(tallyhouse.sessions(config=cfg, include_orphans=True))
    assert ref.sidecar_roots == (inner,)
    assert {r.agent_id for r in tallyhouse.subagents(ref, config=cfg)} == {"agent-1", "agent-2"}
    fold.clear_cache()


def test_agent_output_arriving_during_a_build_is_read_by_the_next_call(tmp_path, monkeypatch):
    """The session folders are stamped BEFORE the build scans them, so output
    landing mid-build moves a stamp the next call sees.

    Mutation caught: stamping the session folders after the build."""
    from tallyhouse import fold

    projects = tmp_path / "projects"
    _agent(projects / "-a" / OID / "subagents" / "agent-1.jsonl", OID, "one")
    inner = projects / "-n" / OID / OID
    (inner / "tool-results").mkdir(parents=True)
    cfg = make_config(projects_dir=projects, projects_yaml=tmp_path / "p.yaml")
    fold.clear_cache()
    real = fold.orphan_roots
    fired: list[int] = []

    def racing(d, **kw):
        found = real(d, **kw)
        if d.name == "-n" and not fired:      # just after the build scanned it
            fired.append(1)
            _agent(inner / "subagents" / "agent-2.jsonl", OID, "two")
            os.utime(inner, (3, 3))
        return found

    monkeypatch.setattr(fold, "orphan_roots", racing)
    first, _ = fold.sidecar_index(cfg)
    assert fired and inner not in first[OID]          # the build missed it
    monkeypatch.setattr(fold, "orphan_roots", real)
    index, _ = fold.sidecar_index(cfg)
    assert inner in index[OID]
    fold.clear_cache()


def test_a_project_folder_created_before_the_watch_is_stamped_is_scanned(tmp_path, monkeypatch):
    """The watch is taken before the project folders are listed, so a folder
    created in between is either listed or moves a stamp.

    Mutation caught: listing the project folders before taking the watch."""
    from tallyhouse import fold

    projects = tmp_path / "projects"
    _agent(projects / "-a" / OID / "subagents" / "agent-1.jsonl", OID, "one")
    cfg = make_config(projects_dir=projects, projects_yaml=tmp_path / "p.yaml")
    fold.clear_cache()
    real = fold._watch
    late = projects / "-late" / OID

    def racing(c):
        if not late.exists():
            _agent(late / "subagents" / "agent-2.jsonl", OID, "two")
        return real(c)

    monkeypatch.setattr(fold, "_watch", racing)
    fold.sidecar_index(cfg)
    monkeypatch.setattr(fold, "_watch", real)
    index, _ = fold.sidecar_index(cfg)
    assert late in index[OID]
    fold.clear_cache()
