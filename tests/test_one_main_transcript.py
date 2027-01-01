"""A session with copies of its main transcript is read from one of them,
the same one, whether it is named by an id or by a listed ``SessionRef``.
Every record is synthetic; text is invented.
"""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse.config import config as make_config

# The package exports the ``sessions`` FUNCTION under the module's name.
sessions_mod = importlib.import_module("tallyhouse.sessions")
accessors_mod = importlib.import_module("tallyhouse.accessors")

SID = "abcdef01-0000-4000-8000-000000000001"
TWIN = "abcdef01-0000-4000-8000-000000000002"    # the same first 8 characters
FIRST = "-a-old-name"                            # sorts before REPO
REPO = "-work-repo"                              # slug_for("/work/repo")


def _write(path: Path, texts: list[str], *, sid: str = SID, cwd: str | None = "/work/repo") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, text in enumerate(texts):
        rec = {"type": "user", "promptSource": "typed", "sessionId": sid, "version": "2.1.302",
               "timestamp": f"2026-12-14T10:00:{i:02d}.000Z",
               "message": {"role": "user", "content": text}}
        if cwd is not None:
            rec["cwd"] = cwd
        lines.append(json.dumps(rec) + "\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _cfg(tmp_path: Path, **kw):
    return make_config(projects_dir=tmp_path / "projects", state_dir=tmp_path / "state",
                       projects_yaml=tmp_path / "state" / "projects.yaml", **kw)


def _ref(cfg, sid: str = SID):
    [ref] = [r for r in tallyhouse.sessions(config=cfg) if r.session_id == sid]
    return ref


def _by_id(cfg, name: str = SID[:8]) -> Path:
    return accessors_mod._resolve_session(name, cfg).path


def test_an_id_and_a_listed_ref_read_the_same_transcript(tmp_path):
    """The larger copy, under the folder its cwd names, sorts second.

    Mutation caught: the lookup by id taking the first matching file in
    folder order."""
    projects = tmp_path / "projects"
    _write(projects / FIRST / f"{SID}.jsonl", ["one"])
    full = _write(projects / REPO / f"{SID}.jsonl", ["one", "two", "three"])
    cfg = _cfg(tmp_path)
    ref = _ref(cfg)
    assert ref.path == full
    for name in (ref, SID, SID[:8]):
        assert [r.text for r in tallyhouse.records(name, config=cfg)] == ["one", "two", "three"]
        assert len(list(tallyhouse.pauses(name, config=cfg))) == \
            len(list(tallyhouse.pauses(full, config=cfg)))
        assert "three" in tallyhouse.condense(name, config=cfg).text


def test_the_copy_under_the_cwds_folder_beats_a_larger_one(tmp_path):
    """Mutation caught: a lookup that picks by size alone."""
    projects = tmp_path / "projects"
    _write(projects / FIRST / f"{SID}.jsonl", ["one", "two", "three"])
    home = _write(projects / REPO / f"{SID}.jsonl", ["one"])
    cfg = _cfg(tmp_path)
    assert _ref(cfg).path == home
    assert _by_id(cfg) == home


@pytest.mark.parametrize("cwd", ["/elsewhere", None])
def test_with_no_folder_match_the_largest_copy_is_read(tmp_path, cwd):
    """Mutation caught: a lookup that falls back to the first copy when no
    folder matches the cwd, or when there is no cwd."""
    projects = tmp_path / "projects"
    _write(projects / FIRST / f"{SID}.jsonl", ["one"], cwd=cwd)
    big = _write(projects / REPO / f"{SID}.jsonl", ["one", "two"], cwd=cwd)
    cfg = _cfg(tmp_path)
    assert _ref(cfg).path == big
    assert _by_id(cfg) == big


def test_equal_copies_resolve_to_the_first_by_folder_on_both_paths(tmp_path):
    """Mutation caught: a size tie broken by the order the caller found the
    copies in, or by the last one seen (``>=``)."""
    projects = tmp_path / "projects"
    first = _write(projects / FIRST / f"{SID}.jsonl", ["one"], cwd=None)
    second = _write(projects / REPO / f"{SID}.jsonl", ["one"], cwd=None)
    nested = _write(projects / FIRST / SID / f"{SID}.jsonl", ["one"], cwd=None)
    cfg = _cfg(tmp_path)
    assert _ref(cfg).path == first
    assert _by_id(cfg) == first
    for order in ([first, nested, second], [second, nested, first], [nested, second, first]):
        pick = sessions_mod.pick_survivor(order)
        assert pick.path == first
        assert pick.others == (nested, second)


def test_a_nested_copy_under_a_later_folder_is_considered(tmp_path):
    """An archive's ``<sid>/<sid>.jsonl`` layout is a copy like any other.

    Mutation caught: looking for further copies at depth 1 only."""
    projects = tmp_path / "projects"
    _write(projects / FIRST / f"{SID}.jsonl", ["one"])
    nested = _write(projects / REPO / SID / f"{SID}.jsonl", ["one", "two"])
    cfg = _cfg(tmp_path)
    assert _ref(cfg).path == nested
    assert _by_id(cfg) == nested


def test_a_prefix_of_two_sessions_still_means_the_first_by_folder(tmp_path):
    """An 8-character prefix two sessions share resolves to the first match
    in folder order, as before; copies are then sought for that id only.

    Mutation caught: gathering every file the PREFIX matches as one
    session's copies, so the larger, unrelated session is read."""
    projects = tmp_path / "projects"
    mine = _write(projects / FIRST / f"{SID}.jsonl", ["one"])
    other = _write(projects / REPO / f"{TWIN}.jsonl", ["a", "b", "c", "d"], sid=TWIN)
    cfg = _cfg(tmp_path)
    assert _by_id(cfg) == mine
    assert _by_id(cfg, TWIN) == other


def test_a_live_copy_is_read_before_a_larger_backup(tmp_path):
    """Preserve roots are consulted only when ``projects_dir`` holds no main
    file for the id.

    Mutation caught: offering the backup's copy to the survivor rule."""
    projects, backup = tmp_path / "projects", tmp_path / "backup"
    _write(projects / FIRST / f"{SID}.jsonl", ["one"])
    live = _write(projects / REPO / f"{SID}.jsonl", ["one", "two"])
    _write(backup / REPO / f"{SID}.jsonl", ["one", "two", "three", "four"])
    cfg = _cfg(tmp_path, preserve_roots=[backup])
    assert _ref(cfg).path == live
    assert _by_id(cfg) == live


def test_a_lookup_reads_no_header_unless_there_are_copies(tmp_path, monkeypatch):
    """A lookup by id must stay a lookup, not a read of every transcript.

    Mutation caught: reading the header of every candidate, or of a session
    that has one copy."""
    projects = tmp_path / "projects"
    for i in range(5):
        sid = f"99999999-0000-4000-8000-00000000000{i}"
        _write(projects / REPO / f"{sid}.jsonl", ["x"], sid=sid)
    _write(projects / FIRST / f"{SID}.jsonl", ["one"])
    _write(projects / REPO / f"{SID}.jsonl", ["one", "two"])
    cfg = _cfg(tmp_path)
    _by_id(cfg)                               # builds the folder index
    read: list[Path] = []
    real = sessions_mod._header_facts
    monkeypatch.setattr(sessions_mod, "_header_facts",
                        lambda p, **kw: (read.append(p), real(p, **kw))[1])
    _by_id(cfg, "99999999-0000-4000-8000-000000000003")
    assert read == []
    _by_id(cfg)
    assert read == [projects / FIRST / f"{SID}.jsonl"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-0 file")
def test_a_header_the_lookup_could_not_read_is_counted(tmp_path):
    """The pick then falls back to size, as in the listing, and says so.

    Mutation caught: a lookup that swallows the unreadable header."""
    projects = tmp_path / "projects"
    shut = _write(projects / FIRST / f"{SID}.jsonl", ["one"])
    big = _write(projects / REPO / f"{SID}.jsonl", ["one", "two"])
    cfg = _cfg(tmp_path)
    shut.chmod(0)
    try:
        assert _ref(cfg).path == big
        assert sessions_mod.header_read_failures(config=cfg) == 1
        assert _by_id(cfg) == big
        assert sessions_mod.header_read_failures(config=cfg) == 2
    finally:
        shut.chmod(0o644)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-0 file")
@pytest.mark.parametrize("cwd", ["/elsewhere", "/work/repo"], ids=["largest", "cwd-folder"])
def test_a_chosen_copy_that_does_not_open_gives_way_to_the_next(tmp_path, cwd):
    """The copy the rule picks passes ``stat()`` and refuses the open (mode
    000): the next copy by the same rule is read, by id and by the listed
    ref, and the refused one is named and still listed as a copy.

    Mutations caught: only a failing ``stat()`` skipping a copy, so every
    reader by id ends in a ``PermissionError``; the FIRST copy taken as the
    fallback instead of the largest one left; the refusal not recorded."""
    projects = tmp_path / "projects"
    small = _write(projects / FIRST / f"{SID}.jsonl", ["one"], cwd=cwd)
    mid = _write(projects / "-m-other" / f"{SID}.jsonl", ["one", "two"], cwd=cwd)
    shut = _write(projects / REPO / f"{SID}.jsonl", ["one", "two", "three"], cwd=cwd)
    cfg = _cfg(tmp_path)
    shut.chmod(0)
    try:
        sessions_mod.forget_unreadable_headers()
        ref = _ref(cfg)
        assert (ref.path, ref.slug, ref.size_bytes) == (mid, "-m-other", mid.stat().st_size)
        assert set(ref.duplicate_paths) == {small, shut}
        assert sessions_mod.unreadable_headers() == (shut,)
        assert sessions_mod.header_read_failures(config=cfg) == 1
        sessions_mod.forget_unreadable_headers()
        assert _by_id(cfg) == mid
        assert sessions_mod.unreadable_headers() == (shut,)
        assert sessions_mod.header_read_failures(config=cfg) == 2
        for name in (ref, SID[:8]):
            assert [r.text for r in tallyhouse.records(name, config=cfg)] == ["one", "two"]
    finally:
        shut.chmod(0o644)
        sessions_mod.forget_unreadable_headers()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-0 file")
def test_a_session_none_of_whose_copies_opens_still_raises(tmp_path):
    """The listing keeps it and names every copy; the load says why.

    Mutations caught: the session dropped, or read as empty, when no copy
    opens; one file that failed twice (as the header, then as the pick)
    counted twice."""
    projects = tmp_path / "projects"
    first = _write(projects / FIRST / f"{SID}.jsonl", ["one", "two"], cwd="/elsewhere")
    second = _write(projects / REPO / f"{SID}.jsonl", ["one"], cwd="/elsewhere")
    cfg = _cfg(tmp_path)
    for f in (first, second):
        f.chmod(0)
    try:
        sessions_mod.forget_unreadable_headers()
        assert _ref(cfg).path == first == _by_id(cfg)
        assert sessions_mod.unreadable_headers() == (first, second)
        assert sessions_mod.pick_survivor([first, second]).failed == (first, second)
        with pytest.raises(PermissionError):
            list(tallyhouse.records(SID, config=cfg))
    finally:
        for f in (first, second):
            f.chmod(0o644)
        sessions_mod.forget_unreadable_headers()


def test_a_copy_that_vanishes_before_it_is_opened_is_gone_not_unreadable(tmp_path, monkeypatch):
    """Mutations caught: every ``OSError`` from the open recorded as a
    refusal; the vanished copy left among the others."""
    projects = tmp_path / "projects"
    kept = _write(projects / FIRST / f"{SID}.jsonl", ["one"], cwd="/elsewhere")
    going = _write(projects / REPO / f"{SID}.jsonl", ["one", "two"], cwd="/elsewhere")
    real = sessions_mod._header_facts

    def read_then_gone(path):
        facts = real(path)
        going.rename(tmp_path / "elsewhere")
        return facts

    monkeypatch.setattr(sessions_mod, "_header_facts", read_then_gone)
    sessions_mod.forget_unreadable_headers()
    pick = sessions_mod.pick_survivor([kept, going])
    assert (pick.path, pick.others, pick.failed) == (kept, (), ())
    assert sessions_mod.unreadable_headers() == ()


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a mode-0 folder")
def test_a_folder_that_may_hide_a_better_copy_is_named(tmp_path):
    """Mutation caught: a lookup that found a copy and so stops reporting
    the folders it could not list."""
    from tallyhouse import fold

    projects = tmp_path / "projects"
    seen = _write(projects / FIRST / f"{SID}.jsonl", ["one"])
    hidden = _write(projects / REPO / f"{SID}.jsonl", ["one", "two"]).parent
    cfg = _cfg(tmp_path)
    fold.clear_cache()
    hidden.chmod(0)
    try:
        assert _by_id(cfg) == seen
        assert sessions_mod.unlisted_folders(config=cfg) == (hidden,)
    finally:
        hidden.chmod(0o755)
        fold.clear_cache()


def test_a_vanished_copy_is_not_picked(tmp_path):
    """Mutation caught: an unguarded ``stat()`` in the shared rule, or a
    vanished copy listed among the others."""
    kept = _write(tmp_path / "projects" / REPO / f"{SID}.jsonl", ["one"])
    gone = tmp_path / "projects" / FIRST / f"{SID}.jsonl"
    pick = sessions_mod.pick_survivor([gone, kept])
    assert (pick.path, pick.others) == (kept, ())
    assert sessions_mod.pick_survivor([gone]) is None


@pytest.mark.skipif(os.geteuid() == 0, reason="root enters any folder")
def test_a_copy_in_a_folder_that_cannot_be_entered_is_named(tmp_path):
    """Mode ``r--``: the folder lists, but a ``stat()`` inside it is refused.
    The copy there is the one the rule would read, so the shorter answer
    names the folder, by id and in the listing.

    Mutations caught: ``pick_survivor`` skipping any ``OSError`` as a
    vanished file; the lookup's folder filter reading a refused ``lstat()``
    as "no such file"."""
    projects = tmp_path / "projects"
    shut = _write(projects / FIRST / f"{SID}.jsonl", ["one", "two", "three"],
                  cwd="/a/old/name").parent
    seen = _write(projects / REPO / f"{SID}.jsonl", ["one"], cwd="/a/old/name")
    cfg = _cfg(tmp_path)
    shut.chmod(0o444)
    try:
        assert _by_id(cfg) == seen
        assert sessions_mod.unlisted_folders(config=cfg) == (shut,)
        sessions_mod.record_unlisted(cfg, ())
        assert _ref(cfg).path == seen
        assert sessions_mod.unlisted_folders(config=cfg) == (shut,)
    finally:
        shut.chmod(0o755)


@pytest.mark.skipif(os.geteuid() == 0, reason="root enters any folder")
def test_a_session_whose_only_copy_cannot_be_reached_is_not_lost_silently(tmp_path):
    """The listing leaves it out and names its folder; the lookup answers the
    path, whose load raises.

    Mutation caught: reporting the refused ``stat()`` only when another copy
    was read."""
    projects = tmp_path / "projects"
    path = _write(projects / FIRST / f"{SID}.jsonl", ["one"])
    _write(projects / REPO / f"{TWIN}.jsonl", ["a"], sid=TWIN)
    cfg = _cfg(tmp_path)
    path.parent.chmod(0o444)
    try:
        assert [r.session_id for r in tallyhouse.sessions(config=cfg)] == [TWIN]
        assert sessions_mod.unlisted_folders(config=cfg) == (path.parent,)
        with pytest.raises(PermissionError):
            list(tallyhouse.records(SID, config=cfg))
        assert sessions_mod.unlisted_folders(config=cfg) == (path.parent,)
    finally:
        path.parent.chmod(0o755)


def test_a_hardlink_of_a_copy_is_not_another_copy(tmp_path):
    """Mutation caught: dropping the inode check, so one file is listed as
    its own duplicate."""
    projects = tmp_path / "projects"
    first = _write(projects / FIRST / f"{SID}.jsonl", ["one"])
    link = projects / REPO / f"{SID}.jsonl"
    link.parent.mkdir(parents=True)
    os.link(first, link)
    cfg = _cfg(tmp_path)
    ref = _ref(cfg)
    assert (ref.path, ref.duplicate_paths) == (first, ())
    assert _by_id(cfg) == first


def test_a_lookup_whose_copies_all_vanished_answers_the_first(tmp_path, monkeypatch):
    """So the load raises, rather than the session reading as absent.

    Mutation caught: raising, or answering "no such session", when no copy
    is left to pick."""
    path = _write(tmp_path / "projects" / REPO / f"{SID}.jsonl", ["one"])
    monkeypatch.setattr(accessors_mod, "_pick_survivor", lambda paths, **kw: None)
    assert _by_id(_cfg(tmp_path)) == path


def test_a_listed_session_with_copies_carries_its_cwd(tmp_path):
    """The rule has read the header already, so a plain listing keeps it.

    Mutation caught: dropping the header facts from the pick."""
    projects = tmp_path / "projects"
    _write(projects / FIRST / f"{SID}.jsonl", ["one"])
    _write(projects / REPO / f"{SID}.jsonl", ["one", "two"])
    assert _ref(_cfg(tmp_path)).cwd == "/work/repo"
