"""A project folder, or a ``<sid>/`` folder, that cannot be listed is named by every
answer that is built on it.

Raising would kill the whole listing over one folder, so each enumeration collects the
folders it could not list, by path:

- ``coverage()`` and ``grep()`` carry them as a result field,
  ``unlisted_folders``;
- ``sessions()`` and the fold record them per ``projects_dir``, read with
  ``sessions.unlisted_folders()`` / ``fold.unlisted_folders()``, the way
  each already records its header-read failures;
- the CLI's ``sessions``, ``projects``, ``coverage``, ``grep`` and ``census``
  print a WARN naming them, and their ``--json`` carries the list.

A folder that VANISHED between listing and reading is gone, not unlisted:
nothing is reported for it, as for a vanished file.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from tallyhouse.config import config as make_config

pytestmark = pytest.mark.skipif(os.geteuid() == 0, reason="root lists a mode-0 folder")

SID_OK = "aaaaaaaa-0000-0000-0000-000000000001"
SID_LOCKED = "bbbbbbbb-0000-0000-0000-000000000002"
SID_BESIDE = "cccccccc-0000-0000-0000-000000000003"
SID_NESTED = "dddddddd-0000-0000-0000-000000000004"


def _session(path: Path, sid: str, cwd: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'{{"type": "user", "message": {{"content": "needle {sid}"}}, "cwd": "{cwd}", '
        '"version": "2.1.200", "promptSource": "typed", '
        f'"timestamp": "2026-01-01T00:00:00Z", "sessionId": "{sid}"}}\n',
        encoding="utf-8")


def _corpus(tmp_path: Path) -> tuple[Path, Path, Path, object]:
    """One healthy project, one project folder that will be locked, and one
    project whose nested ``<sid>/<sid>.jsonl`` folder will be locked."""
    projects_dir = tmp_path / "projects"
    _session(projects_dir / "-work-ok" / f"{SID_OK}.jsonl", SID_OK, "/work/ok")
    locked_slug = projects_dir / "-work-locked"
    _session(locked_slug / f"{SID_LOCKED}.jsonl", SID_LOCKED, "/work/locked")
    beside = projects_dir / "-work-nested"
    _session(beside / f"{SID_BESIDE}.jsonl", SID_BESIDE, "/work/nested")
    locked_nested = beside / SID_NESTED
    _session(locked_nested / f"{SID_NESTED}.jsonl", SID_NESTED, "/work/nested")
    cfg = make_config(projects_dir=projects_dir, state_dir=tmp_path / "state",
                      projects_yaml=tmp_path / "state" / "projects.yaml")
    return projects_dir, locked_slug, locked_nested, cfg


@contextlib.contextmanager
def _locked(*folders: Path) -> Iterator[None]:
    from tallyhouse import fold

    fold.clear_cache()
    for f in folders:
        f.chmod(0)
    try:
        yield
    finally:
        for f in folders:
            f.chmod(0o755)
        fold.clear_cache()


# ── the enumerators ─────────────────────────────────────────────────────────


def test_session_files_reports_a_folder_it_cannot_list(tmp_path):
    """Mutation caught: ``_scan`` swallowing the ``OSError`` as an empty folder."""
    from tallyhouse.records import session_files

    _pd, locked_slug, locked_nested, _ = _corpus(tmp_path)
    seen: list[OSError] = []
    with _locked(locked_slug, locked_nested):
        assert session_files(locked_slug, onerror=seen.append) == []
        got = session_files(locked_nested.parent, onerror=seen.append)
    assert got == [locked_nested.parent / f"{SID_BESIDE}.jsonl"]
    assert [Path(e.filename) for e in seen] == [locked_slug, locked_nested]
    assert all(isinstance(e, PermissionError) for e in seen)


def test_orphan_roots_reports_a_folder_it_cannot_list(tmp_path):
    """Mutation caught: ``orphan_roots`` not passing ``onerror`` to its scans."""
    from tallyhouse.records import orphan_roots

    _pd, _, locked_nested, _ = _corpus(tmp_path)
    seen: list[OSError] = []
    with _locked(locked_nested):
        assert orphan_roots(locked_nested.parent, onerror=seen.append) == []
    assert [Path(e.filename) for e in seen] == [locked_nested]


def test_a_vanished_folder_is_gone_not_unlisted(tmp_path):
    """A folder that no longer exists is not a folder tallyhouse failed to
    read. Mutation caught: reporting ``FileNotFoundError`` as unlisted."""
    from tallyhouse.records import orphan_roots, session_files

    seen: list[OSError] = []
    assert session_files(tmp_path / "gone", onerror=seen.append) == []
    assert orphan_roots(tmp_path / "gone", onerror=seen.append) == []
    assert seen == []


# ── the readers ─────────────────────────────────────────────────────────────


def test_coverage_names_every_folder_it_could_not_list(tmp_path):
    """Mutation caught: coverage enumerating without a collector."""
    from tallyhouse.coverage import coverage

    _pd, locked_slug, locked_nested, cfg = _corpus(tmp_path)
    with _locked(locked_slug, locked_nested):
        cov = coverage(config=cfg, lanes=("main", "subagent"))
    assert cov.unlisted_folders == (locked_slug, locked_nested)
    assert cov.main.seen == 2


def test_coverage_of_a_healthy_corpus_names_no_folder(tmp_path):
    """The control. Mutation caught: a collector that reports every folder."""
    from tallyhouse.coverage import coverage

    _, _, _, cfg = _corpus(tmp_path)
    cov = coverage(config=cfg, lanes=("main", "subagent"))
    assert cov.unlisted_folders == ()
    assert cov.main.seen == 4


def test_sessions_records_the_folders_it_could_not_list(tmp_path):
    """Mutation caught: ``sessions()`` not recording its collector's paths."""
    import importlib

    # The package exports the ``sessions`` FUNCTION under the module's name.
    sessions_mod = importlib.import_module("tallyhouse.sessions")

    _pd, locked_slug, locked_nested, cfg = _corpus(tmp_path)
    with _locked(locked_slug, locked_nested):
        ids = {r.session_id for r in sessions_mod.sessions(config=cfg, include_orphans=True)}
        unlisted = sessions_mod.unlisted_folders(config=cfg)
        assert list(sessions_mod.sessions(slug="-work-locked", config=cfg)) == []
        pinned = sessions_mod.unlisted_folders(config=cfg)
    assert ids == {SID_OK, SID_BESIDE}
    assert unlisted == (locked_slug, locked_nested)
    assert pinned == (locked_slug, locked_nested)   # every folder the index could not list

    list(sessions_mod.sessions(config=cfg))
    assert sessions_mod.unlisted_folders(config=cfg) == ()


def test_a_corpus_whose_only_project_is_unlistable_says_so(tmp_path):
    """Mutation caught: a NoCorpus hint that hides why nothing was found."""
    from tallyhouse.errors import NoCorpus
    from tallyhouse.sessions import sessions

    projects_dir = tmp_path / "projects"
    only = projects_dir / "-work-only"
    _session(only / f"{SID_OK}.jsonl", SID_OK, "/work/only")
    cfg = make_config(projects_dir=projects_dir, projects_yaml=tmp_path / "projects.yaml")
    with _locked(only), pytest.raises(NoCorpus) as caught:
        list(sessions(config=cfg))
    assert "1 folder under it could not be listed" in (caught.value.hint or "")
    assert str(only) in (caught.value.hint or "")


def test_the_fold_records_the_folders_it_could_not_list(tmp_path):
    """Mutation caught: the index build enumerating without a collector."""
    from tallyhouse import fold

    _pd, locked_slug, locked_nested, cfg = _corpus(tmp_path)
    with _locked(locked_slug, locked_nested):
        names = {c.name for c in fold.projects(config=cfg)}
        unlisted = fold.unlisted_folders(config=cfg)
    assert names == {"ok", "nested"}
    assert unlisted == (locked_slug, locked_nested)
    fold.projects(config=cfg)
    assert fold.unlisted_folders(config=cfg) == ()


def test_grep_carries_the_folders_it_could_not_list(tmp_path):
    """Mutation caught: grep's result dropping the listing's unlisted paths."""
    from tallyhouse.search import grep

    _pd, locked_slug, locked_nested, cfg = _corpus(tmp_path)
    with _locked(locked_slug, locked_nested):
        res = grep("needle", config=cfg)
    assert {h.session_id for h in res.hits} == {SID_OK, SID_BESIDE}
    assert res.unlisted_folders == (locked_slug, locked_nested)


def test_a_session_id_inside_an_unlistable_folder_says_where_it_could_not_look(tmp_path):
    """Mutation caught: a "no session matching" that hides the unread folders."""
    import tallyhouse
    from tallyhouse.errors import SlugMiss

    _pd, locked_slug, locked_nested, cfg = _corpus(tmp_path)
    with _locked(locked_slug, locked_nested), pytest.raises(SlugMiss) as caught:
        list(tallyhouse.records(SID_LOCKED[:8], config=cfg))
    hint = caught.value.hint or ""
    assert "2 folders under" in hint and "could not be listed" in hint
    assert str(locked_slug) in hint


# ── the CLI ─────────────────────────────────────────────────────────────────


def _cli(argv: list[str], projects_dir: Path, tmp_path: Path) -> tuple[int, str, str]:
    from tallyhouse.cli import main

    out, err = io.StringIO(), io.StringIO()
    rc = main([*argv, "--projects-dir", str(projects_dir), "--state-dir",
               str(tmp_path / "state"), "--projects-yaml", str(tmp_path / "state" / "projects.yaml")],
              stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


@pytest.mark.parametrize("argv", [
    ["sessions"], ["projects"], ["coverage"], ["grep", "needle"], ["census"],
])
def test_every_listing_command_warns_about_unlisted_folders(tmp_path, argv):
    """Mutation caught: a command printing an answer without the WARN."""
    projects_dir, locked_slug, locked_nested, _ = _corpus(tmp_path)
    with _locked(locked_slug, locked_nested):
        _, out, err = _cli(argv, projects_dir, tmp_path)
    text = out + err
    assert f"WARN 2 folders under {projects_dir} could not be listed" in text
    assert f"  {locked_slug}\n" in text and f"  {locked_nested}\n" in text


@pytest.mark.parametrize("argv", [
    ["sessions"], ["projects"], ["coverage"], ["grep", "needle"], ["census"],
])
def test_every_listing_command_carries_unlisted_folders_in_json(tmp_path, argv):
    """Mutation caught: a ``--json`` payload without the list."""
    projects_dir, locked_slug, locked_nested, _ = _corpus(tmp_path)
    with _locked(locked_slug, locked_nested):
        _, out, _ = _cli([*argv, "--json"], projects_dir, tmp_path)
    assert json.loads(out)["unlisted_folders"] == [str(locked_slug), str(locked_nested)]


@pytest.mark.parametrize("argv", [
    ["sessions"], ["projects"], ["coverage"], ["grep", "needle"], ["census"],
])
def test_a_healthy_corpus_prints_no_unlisted_warning(tmp_path, argv):
    """The control. Mutation caught: a WARN printed with nothing behind it."""
    projects_dir, _, _, _ = _corpus(tmp_path)
    _, out, err = _cli(argv, projects_dir, tmp_path)
    assert "could not be listed" not in out + err
    _, out, _ = _cli([*argv, "--json"], projects_dir, tmp_path)
    assert json.loads(out)["unlisted_folders"] == []


# ── listings of one project ─────────────────────────────────────────────────


def test_a_project_scoped_listing_names_unlisted_folders_anywhere(tmp_path):
    """A folder that cannot be listed may hold one of the project's sessions
    or its agent output; a scoped listing cannot tell, so it names them.

    Mutation caught: a scoped listing reporting only its own folders."""
    import importlib

    sessions_mod = importlib.import_module("tallyhouse.sessions")
    _pd, locked_slug, locked_nested, cfg = _corpus(tmp_path)
    with _locked(locked_slug, locked_nested):
        ids = {r.session_id for r in sessions_mod.sessions("ok", config=cfg)}
        unlisted = sessions_mod.unlisted_folders(config=cfg)
    assert ids == {SID_OK}
    assert unlisted == (locked_slug, locked_nested)


def test_a_project_whose_folder_cannot_be_listed_says_so(tmp_path):
    """Mutation caught: "no project matching" with nothing about the folder
    that may be that project."""
    from tallyhouse.errors import SlugMiss
    from tallyhouse.sessions import sessions

    _pd, locked_slug, locked_nested, cfg = _corpus(tmp_path)
    with _locked(locked_slug, locked_nested), pytest.raises(SlugMiss) as caught:
        list(sessions("locked", config=cfg))
    assert "could not be listed" in (caught.value.hint or "")
    assert str(locked_slug) in (caught.value.hint or "")


def test_a_lookup_by_id_records_the_folders_it_could_not_list(tmp_path):
    """A session found by id may have agent output in a folder nobody could
    list. Mutation caught: the lookup dropping its collector on a match."""
    import importlib

    import tallyhouse

    sessions_mod = importlib.import_module("tallyhouse.sessions")
    _pd, locked_slug, locked_nested, cfg = _corpus(tmp_path)
    with _locked(locked_slug, locked_nested):
        list(tallyhouse.subagents(SID_OK[:8], config=cfg))
        assert sessions_mod.unlisted_folders(config=cfg) == (locked_slug, locked_nested)


_SINGLE = [["records"], ["pauses"], ["pauses", "--commands"], ["subagents"], ["condense"],
           ["answers"]]


@pytest.mark.parametrize("argv", _SINGLE)
def test_every_single_session_command_warns_about_unlisted_folders(tmp_path, argv):
    """Mutation caught: a single-session command (or one of its output
    modes) printing without the WARN."""
    projects_dir, locked_slug, locked_nested, _ = _corpus(tmp_path)
    with _locked(locked_slug, locked_nested):
        _, out, err = _cli([*argv, SID_OK[:8]], projects_dir, tmp_path)
    assert f"WARN 2 folders under {projects_dir} could not be listed" in out + err


@pytest.mark.parametrize("argv", [a for a in _SINGLE if a != ["pauses", "--commands"]])
def test_every_single_session_command_carries_unlisted_folders_in_json(tmp_path, argv):
    """Mutation caught: a single-session ``--json`` payload without the list."""
    projects_dir, locked_slug, locked_nested, _ = _corpus(tmp_path)
    with _locked(locked_slug, locked_nested):
        _, out, _ = _cli([*argv, SID_OK[:8], "--json"], projects_dir, tmp_path)
    assert json.loads(out)["unlisted_folders"] == [str(locked_slug), str(locked_nested)]


@pytest.mark.parametrize("command", ["records", "pauses", "subagents", "condense", "answers"])
def test_a_session_named_by_path_prints_no_earlier_warn(tmp_path, command):
    """A path names one file: no listing runs, so no WARN, even after an
    earlier command in the same process recorded unlisted folders.

    Mutation caught: printing whatever an earlier listing left recorded."""
    projects_dir, locked_slug, locked_nested, _ = _corpus(tmp_path)
    with _locked(locked_slug, locked_nested):
        _cli(["sessions"], projects_dir, tmp_path)
    _, out, err = _cli([command, str(projects_dir / "-work-ok" / f"{SID_OK}.jsonl")],
                       projects_dir, tmp_path)
    assert "could not be listed" not in out + err


def test_a_lookup_by_id_names_unlisted_folders_it_never_reached(tmp_path):
    """The lookup stops at its match; a folder after it is known only to the
    index of every session's folders, and may hold the session's agent output.

    Mutation caught: the lookup recording only its own scan's folders."""
    import importlib

    import tallyhouse

    sessions_mod = importlib.import_module("tallyhouse.sessions")
    _pd, _, _, cfg = _corpus(tmp_path)
    late = _pd / "-zz-late"
    _session(late / f"{SID_LOCKED}.jsonl", SID_LOCKED, "/zz/late")
    with _locked(late):
        list(tallyhouse.subagents(SID_OK[:8], config=cfg))
        assert sessions_mod.unlisted_folders(config=cfg) == (late,)


def test_a_folder_that_becomes_readable_stops_being_named(tmp_path):
    """``chmod`` moves no folder's mtime, so a cached index would keep naming
    a folder that is readable again. An index built while any folder could
    not be listed is rebuilt on the next call.

    Mutation caught: trusting the cached index after a failed listing."""
    import importlib

    sessions_mod = importlib.import_module("tallyhouse.sessions")
    _pd, _, _, cfg = _corpus(tmp_path)
    beside = _pd / "-work-ok" / SID_OK
    (beside / "subagents").mkdir(parents=True)
    with _locked(beside):
        list(sessions_mod.sessions(config=cfg))
        assert sessions_mod.unlisted_folders(config=cfg) == (beside,)
        beside.chmod(0o755)
        list(sessions_mod.sessions(config=cfg))
        assert sessions_mod.unlisted_folders(config=cfg) == ()


def test_the_fold_does_not_warn_about_a_folder_beside_its_main_file(tmp_path):
    """An unreadable ``<sid>/`` beside its ``<sid>.jsonl`` cannot change which
    projects exist or how many sessions each holds, so ``projects`` does not
    warn; a listing does, because that session's agent output is unread.

    Mutation caught: the fold reporting every unlisted folder."""
    import importlib

    from tallyhouse import fold

    sessions_mod = importlib.import_module("tallyhouse.sessions")
    _pd, _, _, cfg = _corpus(tmp_path)
    beside = _pd / "-work-ok" / SID_OK
    (beside / "subagents").mkdir(parents=True)
    with _locked(beside):
        fold.projects(config=cfg)
        assert fold.unlisted_folders(config=cfg) == ()
        list(sessions_mod.sessions(config=cfg))
        assert sessions_mod.unlisted_folders(config=cfg) == (beside,)


def test_list_transcripts_of_an_unlistable_folder_says_why_it_is_empty(tmp_path):
    """Mutation caught: "the directory is real but empty" for a folder that
    could not be read."""
    from tallyhouse.errors import SlugMiss
    from tallyhouse.records import list_transcripts

    _pd, locked_slug, _, _ = _corpus(tmp_path)
    with _locked(locked_slug), pytest.raises(SlugMiss) as caught:
        list_transcripts(locked_slug)
    assert "could not be listed" in (caught.value.hint or "")


def test_a_folder_turning_unreadable_after_a_clean_build_is_named(tmp_path):
    """``chmod`` moves a folder's ctime only; the index watch stamps ctime of
    every ``<sid>/`` folder, so a scoped listing after it names the folder.

    Mutation caught: not stamping a ``<sid>/`` beside its transcript."""
    import importlib

    sessions_mod = importlib.import_module("tallyhouse.sessions")
    _pd, _, _, cfg = _corpus(tmp_path)
    beside = _pd / "-work-ok" / SID_OK
    (beside / "subagents").mkdir(parents=True)
    from tallyhouse import fold

    fold.clear_cache()
    list(sessions_mod.sessions("nested", config=cfg))
    assert sessions_mod.unlisted_folders(config=cfg) == ()
    beside.chmod(0)
    try:
        list(sessions_mod.sessions("nested", config=cfg))
        assert sessions_mod.unlisted_folders(config=cfg) == (beside,)
    finally:
        beside.chmod(0o755)
        fold.clear_cache()


class _Log:
    """A stream that logs writes and flushes into one shared list."""

    def __init__(self, name: str, log: list[str]) -> None:
        self.name, self.log = name, log

    def write(self, text: str) -> int:
        self.log.append(f"{self.name}:{text}")
        return len(text)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        self.log.append(f"{self.name}:<flush>")


def test_a_single_session_warn_follows_flushed_output(tmp_path):
    """Mutation caught: writing the WARN to stderr before stdout is flushed,
    so ``2>&1`` can print it above the answer."""
    from tallyhouse.cli import main

    projects_dir, locked_slug, locked_nested, _ = _corpus(tmp_path)
    log: list[str] = []
    with _locked(locked_slug, locked_nested):
        main(["records", SID_OK[:8], "--projects-dir", str(projects_dir),
              "--projects-yaml", str(tmp_path / "p.yaml")],
             stdout=_Log("out", log), stderr=_Log("err", log))
    warn = next(i for i, e in enumerate(log) if e.startswith("err:WARN"))
    assert "out:<flush>" in log[:warn]
    assert not any(e.startswith("out:") and e != "out:<flush>" for e in log[warn:])
