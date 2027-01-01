"""What could not be read is named, never left out.

An orphan's ``pauses``, a corrupt ``.meta.json``, a transcript that is a dead symlink,
and folders that coverage's depth check cannot enter: none of them may give a shorter
list and nothing else.

Every record is synthetic; shapes mirror real ones, text is invented.
"""
from __future__ import annotations

import importlib
import io
import json
import os
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import errors, fold
from tallyhouse.cli import main
from tallyhouse.config import config as make_config

needs_modes = pytest.mark.skipif(os.geteuid() == 0, reason="root enters any folder")

SID = "aaaaaaaa-0000-4000-8000-000000000001"
ORPHAN = "bbbbbbbb-0000-4000-8000-000000000002"
LINK = "cccccccc-0000-4000-8000-000000000003"
SLUG = "-work-ok"

sessions_mod = importlib.import_module("tallyhouse.sessions")


def _line(**kw: object) -> str:
    rec: dict = {"cwd": "/work/ok", "version": "2.1.200", "timestamp": "2026-01-01T00:00:00Z"}
    rec.update(kw)
    return json.dumps(rec, ensure_ascii=False) + "\n"


def _main_text(text: str = "please build the widget") -> str:
    return (_line(type="user", promptSource="typed", message={"role": "user", "content": text})
            + _line(type="assistant", message={
                "role": "assistant", "content": [{"type": "text", "text": "Built."}]}))


def _agent_text(text: str = "DONE: widget report") -> str:
    return (_line(type="user", isSidechain=True, message={"role": "user", "content": "brief"})
            + _line(type="assistant", isSidechain=True, message={
                "role": "assistant", "content": [{"type": "text", "text": text}]}))


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def corpus(tmp_path: Path):
    """One healthy session with one agent, and one orphan with one agent."""
    slug = tmp_path / "projects" / SLUG
    _write(slug / f"{SID}.jsonl", _main_text())
    for sid in (SID, ORPHAN):
        _write(slug / sid / "subagents" / "agent-a1.jsonl", _agent_text())
        _write(slug / sid / "subagents" / "agent-a1.meta.json",
               json.dumps({"name": "scout", "agentType": "explorer"}))
    # ``_cli`` names this file, and a named one that is missing is a WARN of its own.
    _write(tmp_path / "state" / "projects.yaml", "projects: {}\n")
    fold.clear_cache()
    locked: list[Path] = []

    def lock(p: Path, mode: int) -> Path:
        p.chmod(mode)
        locked.append(p)
        fold.clear_cache()
        return p

    cfg = make_config(projects_dir=tmp_path / "projects", state_dir=tmp_path / "state",
                      projects_yaml=tmp_path / "state" / "projects.yaml")
    yield cfg, slug, lock
    for p in reversed(locked):
        p.chmod(0o755)
    fold.clear_cache()


def _cli(cfg, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = main([*argv, "--projects-dir", str(cfg.projects_dir), "--state-dir", str(cfg.state_dir),
               "--projects-yaml", str(cfg.projects_yaml)], stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


# ── an orphan says so ───────────────────────────────────────────────────────


@pytest.mark.parametrize("argv", [["pauses"], ["pauses", "--commands"], ["answers"]])
def test_a_main_lane_command_on_an_orphan_says_so_and_exits_8(corpus, argv):
    """Mutation caught: returning EXIT_OK, or printing nothing, for a session
    whose main transcript is gone."""
    cfg, slug, _ = corpus
    for name in (ORPHAN[:8], str(slug / ORPHAN)):
        rc, out, err = _cli(cfg, *argv, name)
        assert rc == errors.EXIT_ORPHAN == 8
        assert out == ""
        assert "orphan" in err and ORPHAN in err
        assert "0 answers" not in err


@pytest.mark.parametrize("command", ["pauses", "answers"])
def test_json_carries_the_orphan_fact_on_a_valid_document(corpus, command):
    """Mutation caught: the orphan message written to stdout, or the key
    present only when true."""
    cfg, _, _ = corpus
    rc, out, err = _cli(cfg, command, ORPHAN[:8], "--json")
    payload = json.loads(out)
    assert rc == errors.EXIT_ORPHAN
    assert payload["orphan"] is True and payload["rows"] == []
    assert "orphan" in err
    rc, out, err = _cli(cfg, command, SID[:8], "--json")
    assert (rc, json.loads(out)["orphan"], err) == (errors.EXIT_OK, False, "")


@pytest.mark.parametrize(("flags", "rows"), [([], 0), (["--subagent-lanes"], 2)])
def test_records_on_an_orphan_says_so_and_still_exits_0(corpus, flags, rows):
    """``records`` keeps exit 0 (``tests/test_cli_preserve.py`` pins it).

    Mutation caught: an empty ``records`` with no word about the lost lane."""
    cfg, _, _ = corpus
    rc, out, err = _cli(cfg, "records", ORPHAN[:8], *flags, "--json")
    payload = json.loads(out)
    assert rc == errors.EXIT_OK
    assert len(payload["rows"]) == rows and payload["orphan"] is True
    assert "orphan" in err
    assert json.loads(_cli(cfg, "records", SID[:8], "--json")[1])["orphan"] is False


@pytest.mark.parametrize("command", ["pauses", "answers"])
def test_an_orphan_recovered_from_a_preserve_root_is_not_one(corpus, tmp_path, command):
    """Mutation caught: reading "orphan" off the live tree alone."""
    cfg, _, _ = corpus
    backup = tmp_path / "backup"
    _write(backup / SLUG / f"{ORPHAN}.jsonl", _main_text())
    rc, out, err = _cli(cfg, command, ORPHAN[:8], "--json", "--preserved-root", str(backup))
    assert (rc, json.loads(out)["orphan"], err) == (errors.EXIT_OK, False, "")
    recovered = make_config(projects_dir=cfg.projects_dir, projects_yaml=cfg.projects_yaml,
                            preserve_roots=[backup])
    assert tallyhouse.is_orphan(ORPHAN, config=recovered) is False


@pytest.mark.parametrize("command", ["pauses", "answers"])
def test_an_unknown_id_is_a_miss_not_an_orphan(corpus, command):
    """Mutation caught: mapping every session without a transcript to 8."""
    cfg, _, _ = corpus
    assert _cli(cfg, command, "99999999")[0] == errors.EXIT_SLUG_MISS
    with pytest.raises(errors.SlugMiss):
        tallyhouse.is_orphan("99999999", config=cfg)


def test_the_python_api_answers_whether_a_session_is_an_orphan(corpus):
    """``pauses()`` stays empty on an orphan; ``is_orphan()`` says why.

    Mutation caught: ``is_orphan`` constant, or blind to one way of naming
    a session."""
    cfg, slug, _ = corpus
    refs = {r.session_id: r for r in tallyhouse.sessions(config=cfg, include_orphans=True)}
    for name in (ORPHAN, slug / ORPHAN, str(slug / ORPHAN), refs[ORPHAN]):
        assert tallyhouse.is_orphan(name, config=cfg) is True
        assert list(tallyhouse.pauses(name, config=cfg)) == []
    for name in (SID, slug / SID, slug / f"{SID}.jsonl", refs[SID]):
        assert tallyhouse.is_orphan(name, config=cfg) is False


@pytest.mark.parametrize("as_", [Path, str])
def test_is_orphan_never_says_false_for_a_path_to_a_missing_transcript(corpus, as_):
    """The caller holds ``<sid>.jsonl`` and retention has deleted the file.

    Mutation caught: a path that is not a folder taken for a live transcript
    without looking; or a missing file answered True with no agent output."""
    cfg, slug, _ = corpus
    outer = slug / LINK                      # an archive's <sid>/<sid>/subagents
    _write(outer / LINK / "subagents" / "agent-c1.jsonl", _agent_text())
    for gone in (slug / f"{ORPHAN}.jsonl", outer / f"{LINK}.jsonl"):
        assert tallyhouse.is_orphan(as_(gone), config=cfg) is True
    for name in (slug / "nowhere.jsonl", slug / "no" / "such" / "session.jsonl"):
        with pytest.raises(errors.SlugMiss) as caught:
            tallyhouse.is_orphan(as_(name), config=cfg)
        assert str(name) in str(caught.value)


def test_is_orphan_for_the_path_of_a_dead_link(corpus):
    """Mutation caught: a link taken for the file it no longer leads to."""
    cfg, slug, _ = corpus
    assert tallyhouse.is_orphan(_dead_link(slug, ORPHAN), config=cfg) is True
    with pytest.raises(errors.SlugMiss) as caught:
        tallyhouse.is_orphan(_dead_link(slug), config=cfg)
    assert "link" in caught.value.hint


def test_is_orphan_for_a_missing_path_whose_transcript_is_elsewhere(corpus, tmp_path):
    """A copy in a preserve root, or at the other depth, is the transcript.

    Mutation caught: every missing file answered True; or the nested layout's
    outer folder not looked beside."""
    cfg, slug, _ = corpus
    gone = slug / f"{ORPHAN}.jsonl"
    backup = tmp_path / "backup"
    _write(backup / SLUG / f"{ORPHAN}.jsonl", _main_text())
    recovered = make_config(projects_dir=cfg.projects_dir, projects_yaml=cfg.projects_yaml,
                            preserve_roots=[backup])
    assert tallyhouse.is_orphan(gone, config=recovered) is False
    _write(slug / ORPHAN / f"{ORPHAN}.jsonl", _main_text())
    assert tallyhouse.is_orphan(gone, config=cfg) is False
    _write(slug / SID / SID / "subagents" / "agent-a2.jsonl", _agent_text())
    assert tallyhouse.is_orphan(slug / SID / f"{SID}.jsonl", config=cfg) is False


def test_is_orphan_for_a_ref_whose_transcript_has_since_vanished(corpus):
    """Mutation caught: answering from the listing's day, not from the disk;
    looking for agent output only beside the vanished file; or answering for
    another session whose id starts the same."""
    cfg, slug, _ = corpus
    _write(slug / f"{LINK}.jsonl", _main_text())
    moved = slug.parent / "-work-tree" / LINK     # its output, under a worktree's folder
    _write(moved / "subagents" / "agent-b1.jsonl", _agent_text())
    alone = LINK.replace("c", "d")
    _write(slug / f"{alone}.jsonl", _main_text())
    refs = {r.session_id: r for r in tallyhouse.sessions(config=cfg)}
    for sid in (SID, LINK, alone):
        assert tallyhouse.is_orphan(refs[sid], config=cfg) is False
        (slug / f"{sid}.jsonl").rename(slug / f"{sid}.gone")
    assert tallyhouse.is_orphan(refs[SID], config=cfg) is True
    assert tallyhouse.is_orphan(refs[LINK], config=cfg) is True
    with pytest.raises(errors.SlugMiss):
        tallyhouse.is_orphan(refs[alone], config=cfg)
    _write(slug / f"{alone}-b.jsonl", _main_text())     # another session, a longer id
    with pytest.raises(errors.SlugMiss):
        tallyhouse.is_orphan(refs[alone], config=cfg)


@needs_modes
def test_is_orphan_does_not_guess_behind_a_folder_it_cannot_enter(corpus):
    """The file may be there. Mutation caught: a refusal read as "gone" or
    as "there"."""
    cfg, slug, lock = corpus
    lock(slug, 0o444)
    for sid in (SID, ORPHAN):
        with pytest.raises(PermissionError):
            tallyhouse.is_orphan(slug / f"{sid}.jsonl", config=cfg)


# ── damaged sidecars ────────────────────────────────────────────────────────


@pytest.mark.parametrize("body", ["{\"name\": \"sc", "", "[]"], ids=["torn", "empty", "array"])
def test_a_corrupt_meta_is_flagged_and_named(corpus, body):
    """Mutation caught: ``parse_object(...) or {}`` with nothing said."""
    cfg, slug, _ = corpus
    meta = _write(slug / SID / "subagents" / "agent-a1.meta.json", body)
    seen: list = []
    [run] = tallyhouse.subagents(SID, config=cfg, ondamage=seen.append)
    assert run.meta_corrupt is True and run.agent_type == ""
    assert [(d.path, d.reason) for d in seen] == [(meta, "corrupt_meta")]
    rc, out, err = _cli(cfg, "subagents", SID)
    assert rc == errors.EXIT_OK
    assert "[corrupt .meta.json]" in out and str(meta) in err
    payload = json.loads(_cli(cfg, "subagents", SID, "--json")[1])
    assert payload["rows"][0]["meta_corrupt"] is True
    assert payload["damaged_files"][0]["path"] == str(meta)


def test_a_missing_meta_is_normal(corpus):
    """Old sessions have none. Mutation caught: treating absent as corrupt."""
    cfg, slug, _ = corpus
    (slug / SID / "subagents" / "agent-a1.meta.json").rename(slug / "elsewhere.txt")
    seen: list = []
    [run] = tallyhouse.subagents(SID, config=cfg, ondamage=seen.append)
    assert run.meta_corrupt is False and seen == []
    rc, out, err = _cli(cfg, "subagents", SID)
    assert (rc, err) == (errors.EXIT_OK, "") and "corrupt" not in out
    cov = tallyhouse.coverage(config=cfg, lanes=("main", "subagent"))
    assert cov.subagent.damaged_files == ()


@pytest.mark.parametrize(("body", "records", "last"), [
    ('{"type": "assis', 0, True),
    (_agent_text() + '{"type": "assis', 2, True),
    ('{"type": "assis\n' + _agent_text(), 2, False),
], ids=["only-row", "last-row", "first-row"])
def test_a_torn_agent_row_is_counted_and_named(corpus, body, records, last):
    """A torn LAST row is normal for a live agent, and still counted.

    Mutation caught: dropping the row with no count, or excusing the last."""
    cfg, slug, _ = corpus
    agent = _write(slug / SID / "subagents" / "agent-a1.jsonl", body)
    seen: list = []
    [run] = tallyhouse.subagents(SID, config=cfg, ondamage=seen.append)
    assert (run.records, run.unparsable_lines) == (records, 1)
    [d] = seen
    assert (d.path, d.reason, d.lines) == (agent, "unparsable_lines", 1)
    assert ("last" in d.detail) is last
    _, out, err = _cli(cfg, "subagents", SID)
    assert "[1 unparsable line]" in out and str(agent) in err
    row = json.loads(_cli(cfg, "subagents", SID, "--json")[1])["rows"][0]
    assert row["unparsable_lines"] == 1


def test_a_torn_journal_row_and_a_corrupt_run_record_are_named(corpus):
    """A torn journal row is a lost agent; no row of the answer can carry it.

    Mutation caught: ``continue`` past either file with nothing said."""
    cfg, slug, _ = corpus
    journal = _write(slug / SID / "subagents" / "workflows" / "wf_1" / "journal.jsonl",
                     '{"type": "result", "agentId": "j1", "result": "DONE one"}\n{"type": "resu')
    run_record = _write(slug / SID / "workflows" / "wf_1.json", '{"runId": ')
    seen: list = []
    runs = list(tallyhouse.subagents(SID, config=cfg, ondamage=seen.append))
    assert {r.agent_id for r in runs} == {"agent-a1", "j1"}
    assert {(d.path, d.reason) for d in seen} == {
        (journal, "unparsable_lines"), (run_record, "corrupt_run_record")}
    err = _cli(cfg, "subagents", SID)[2]
    assert str(journal) in err and str(run_record) in err


def test_coverage_names_each_damaged_sidecar(corpus):
    """Mutation caught: a total with no path behind it."""
    cfg, slug, _ = corpus
    sub = slug / SID / "subagents"
    meta = _write(sub / "agent-a1.meta.json", "{")
    agent = _write(slug / ORPHAN / "subagents" / "agent-a1.jsonl", _agent_text() + "{")
    journal = _write(sub / "workflows" / "wf_1" / "journal.jsonl", "{")
    cov = tallyhouse.coverage(config=cfg, lanes=("main", "subagent"))
    assert {(d.path, d.reason) for d in cov.subagent.damaged_files} == {
        (meta, "corrupt_meta"), (agent, "unparsable_lines"), (journal, "unparsable_lines")}
    assert (cov.subagent.seen, cov.subagent.parsed, cov.subagent.unparsable_lines) == (2, 2, 1)
    rc, out, _ = _cli(cfg, "coverage", "--json")
    named = {d["path"] for d in json.loads(out)["subagent"]["damaged_files"]}
    assert rc == errors.EXIT_OK and named == {str(meta), str(agent), str(journal)}
    text = _cli(cfg, "coverage")[1]
    assert "WARN subagent: 3 damaged sidecar files" in text and str(meta) in text


def test_a_line_separator_inside_a_string_is_not_a_torn_row(corpus):
    """JSON leaves U+2028 raw inside a string; ``str.splitlines`` cuts there.

    Mutation caught: reading agent files or journals with ``splitlines``, which
    names healthy files as damaged and loses the journal's agent."""
    cfg, slug, _ = corpus
    sub = slug / SID / "subagents"
    _write(sub / "agent-a1.jsonl", _agent_text("DONE:\u2028two\x85lines"))
    _write(sub / "workflows" / "wf_1" / "journal.jsonl", json.dumps(
        {"type": "result", "agentId": "j1", "result": "DONE\u2028one"}, ensure_ascii=False) + "\n")
    seen: list = []
    runs = {r.agent_id for r in tallyhouse.subagents(SID, config=cfg, ondamage=seen.append)}
    assert runs == {"agent-a1", "j1"} and seen == []
    cov = tallyhouse.coverage(config=cfg, lanes=("main", "subagent"))
    assert cov.subagent.unparsable_lines == 0 and cov.subagent.damaged_files == ()


# ── a transcript that is a dead link ────────────────────────────────────────


def _dead_link(slug: Path, sid: str = LINK) -> Path:
    slug.mkdir(parents=True, exist_ok=True)
    link = slug / f"{sid}.jsonl"
    link.symlink_to(slug / "gone" / "nowhere.jsonl")
    fold.clear_cache()
    return link


def test_coverage_counts_a_dead_link_as_unreadable_not_beyond_depth(corpus):
    """Mutation caught: leaving the link out of the main lane; or scanning
    the agent output beside it twice, as the link's and as the orphan's."""
    cfg, slug, _ = corpus
    link = _dead_link(slug, ORPHAN)
    nested = _dead_link(slug / ORPHAN, ORPHAN)
    cov = tallyhouse.coverage(config=cfg, lanes=("main", "subagent"))
    assert (cov.main.seen, cov.main.parsed) == (3, 1)
    assert set(cov.main.unreadable_files) == {link, nested}
    assert {(f.path, f.reason) for f in cov.main.failures} == {
        (link, "broken_link"), (nested, "broken_link")}
    assert (cov.main.by_slug[SLUG].seen, cov.main.by_slug[SLUG].parsed) == (3, 1)
    assert cov.files_beyond_depth == ()
    assert cov.subagent.seen == 2          # the orphan's agent file, once
    _, out, _ = _cli(cfg, "coverage", "--json")
    assert set(json.loads(out)["main"]["unreadable_files"]) == {str(link), str(nested)}
    text = _cli(cfg, "coverage")[1]
    assert "WARN main: 2 files could not be read" in text and str(link) in text


def test_a_corpus_of_dead_links_alone_was_looked_at(tmp_path):
    """Mutation caught: "no transcripts found" (exit 5) for transcripts that
    are there and cannot be read."""
    link = _dead_link(tmp_path / "projects" / SLUG)
    cov = tallyhouse.coverage(config=make_config(projects_dir=tmp_path / "projects"))
    assert (cov.main.seen, cov.main.parsed) == (1, 0)
    assert cov.main.unreadable_files == (link,)


@pytest.mark.parametrize("argv", [["sessions"], ["projects"], ["grep", "widget"]])
def test_a_listing_says_it_skipped_a_dead_link(corpus, argv):
    """Mutation caught: ``is_file()`` False read as "not there"."""
    cfg, slug, _ = corpus
    _, out, err = _cli(cfg, *argv)
    assert "WARN" not in out + err
    link = _dead_link(slug)
    rc, _, err = _cli(cfg, *argv)
    assert rc == errors.EXIT_OK
    assert "WARN 1 transcript link" in err and f"  {link}\n" in err
    _, out, _ = _cli(cfg, *argv, "--json")
    payload = json.loads(out)
    assert payload["broken_links"] == [str(link)] and payload["unlisted_folders"] == []


@pytest.mark.parametrize("argv", [["projects"], ["canonical", "widget"]])
def test_the_fold_names_the_dead_link_when_no_transcript_is_left(tmp_path, argv):
    """Mutation caught: the dead-link hint dropped from the ``NoCorpus`` of
    ``fold.projects()``, so a corpus of dead links reads as an empty one."""
    link = _dead_link(tmp_path / "projects" / SLUG)
    cfg = make_config(projects_dir=tmp_path / "projects", projects_yaml=tmp_path / "p.yaml")
    rc, _, err = _cli(cfg, *argv)
    assert rc == errors.EXIT_NO_CORPUS
    assert "1 transcript link under it" in err and str(link) in err


def test_a_link_to_a_live_transcript_is_read_as_before(corpus, tmp_path):
    """The control. Mutation caught: naming every symlink."""
    cfg, slug, _ = corpus
    real = _write(tmp_path / "store" / "t.jsonl", _main_text())
    (slug / f"{LINK}.jsonl").symlink_to(real)
    ids = {r.session_id for r in tallyhouse.sessions(config=cfg)}
    assert ids == {SID, LINK} and sessions_mod.broken_links(config=cfg) == ()


def test_the_python_listings_record_dead_links(corpus):
    """Mutation caught: the CLI alone knowing."""
    cfg, slug, _ = corpus
    link = _dead_link(slug)
    list(tallyhouse.sessions(config=cfg))
    tallyhouse.projects(config=cfg)
    assert sessions_mod.broken_links(config=cfg) == (link,)
    assert fold.broken_links(config=cfg) == (link,)


def test_a_repaired_link_reaches_the_cached_fold(corpus):
    """The target coming back moves no folder's mtime.

    Mutation caught: a fold cache that does not watch the links it skipped."""
    cfg, slug, _ = corpus
    target = slug.parent.parent / "store" / "t.jsonl"
    (slug / f"{LINK}.jsonl").symlink_to(target)
    fold.clear_cache()
    assert tallyhouse.projects(config=cfg)[0].session_count == 1
    _write(target, _main_text())
    assert tallyhouse.projects(config=cfg)[0].session_count == 2
    assert fold.broken_links(config=cfg) == ()


def test_a_lookup_by_id_names_the_dead_link_it_met(corpus):
    """Mutation caught: "no session matching" for a transcript that is there
    as a dead link; or a healthy lookup naming someone else's link."""
    cfg, slug, _ = corpus
    link = _dead_link(slug)
    with pytest.raises(errors.SlugMiss) as caught:
        list(tallyhouse.records(LINK, config=cfg))
    assert str(link) in caught.value.hint
    with pytest.raises(errors.SlugMiss) as caught:
        list(tallyhouse.records(str(link), config=cfg))
    assert "link" in caught.value.hint
    assert _cli(cfg, "pauses", SID[:8])[2] == ""
    copy = _dead_link(slug.parent / "-work-zz", SID)
    assert str(copy) in _cli(cfg, "pauses", SID[:8])[2]


def test_an_empty_listing_says_a_dead_link_is_there(tmp_path):
    """Mutation caught: "nothing has been recorded" beside a dead link."""
    from tallyhouse.records import list_transcripts

    link = _dead_link(tmp_path / "projects" / SLUG)
    cfg = make_config(projects_dir=tmp_path / "projects", projects_yaml=tmp_path / "p.yaml")
    with pytest.raises(errors.NoCorpus) as caught:
        list(tallyhouse.sessions(config=cfg))
    assert str(link) in caught.value.hint
    with pytest.raises(errors.SlugMiss) as missed:
        list_transcripts(link.parent)
    assert str(link) in missed.value.hint


# ── folders that list but cannot be entered ─────────────────────────────────


@needs_modes
def test_the_depth_check_says_where_it_could_not_look(corpus):
    """Mutation caught: ``rglob``, which passes over the folder and leaves
    the scope reading "full"."""
    cfg, slug, lock = corpus
    deep = slug / "nested" / "deeper"
    _write(deep / "stray.jsonl", _main_text())
    assert tallyhouse.coverage(config=cfg).files_beyond_depth == (deep / "stray.jsonl",)
    assert tallyhouse.coverage(config=cfg).depth_unlisted == ()
    lock(deep, 0)
    cov = tallyhouse.coverage(config=cfg)
    assert cov.files_beyond_depth == () and cov.depth_unlisted == (deep,)
    assert cov.depth_tripwire_scope.startswith("partial")
    text = _cli(cfg, "coverage")[1]
    assert "WARN depth check could not look under 1 folder" in text and f"  {deep}\n" in text
    payload = json.loads(_cli(cfg, "coverage", "--json")[1])
    assert payload["depth_unlisted"] == [str(deep)]


@needs_modes
@pytest.mark.parametrize("sample", [None, 5])
def test_coverage_names_a_project_folder_it_cannot_enter_and_goes_on(corpus, sample):
    """Mode ``r--``: names list, nothing inside opens. The folder is named
    even when it holds a transcript and no ``<sid>/``.

    Mutation caught: ``Path.is_dir()`` raising out of the whole scan."""
    cfg, slug, lock = corpus
    other = slug.parent / "-work-shut"
    shut = [_write(other / f"{s}.jsonl", _main_text()) for s in (LINK, LINK.replace("c", "d"))]
    lock(other, 0o444)
    cov = tallyhouse.coverage(config=cfg, lanes=("main", "subagent"), sample=sample)
    assert cov.unlisted_folders == (other,)
    assert set(cov.main.unreadable_files) == set(shut)
    assert (cov.main.seen, cov.main.parsed) == (3, 1)
    assert cov.subagent.unlisted_dirs == 1      # one folder, not one per session
    rc, out, _ = _cli(cfg, "coverage")
    assert rc == errors.EXIT_OK and f"  {other}\n" in out
    assert "could not be listed or entered" in out


@needs_modes
def test_agent_output_behind_a_folder_that_cannot_be_entered_is_named(corpus):
    """``<x>/`` mode ``r--`` holding ``<x>.jsonl`` and ``<x>/subagents``.

    Mutation caught: ``roots_by_id`` using ``lexists``, False on a refusal."""
    cfg, slug, lock = corpus
    outer = slug / LINK
    _write(outer / f"{LINK}.jsonl", _main_text())
    _write(outer / LINK / "subagents" / "agent-b2.jsonl", _agent_text())
    lock(outer, 0o444)
    _, unlisted = fold.sidecar_index(cfg)
    assert unlisted == (outer,)
    list(tallyhouse.subagents(SID, config=cfg))
    assert sessions_mod.unlisted_folders(config=cfg) == (outer,)


@needs_modes
def test_a_link_nobody_can_follow_is_named(corpus, tmp_path):
    """A transcript that links to itself, one that links behind a refused
    folder, and a session folder that does.

    Mutation caught: ``except OSError: continue`` in the folder scan."""
    from tallyhouse.records import Unlisted, session_files

    _, slug, lock = corpus
    vault = tmp_path / "vault"
    _write(vault / "t.jsonl", _main_text())
    (vault / "s").mkdir()
    loop, shut, folder = slug / "loop.jsonl", slug / "shut.jsonl", slug / "folder"
    loop.symlink_to(loop)
    shut.symlink_to(vault / "t.jsonl")
    folder.symlink_to(vault / "s")
    lock(vault, 0)
    seen = Unlisted()
    assert session_files(slug, onerror=seen) == [slug / f"{SID}.jsonl"]
    assert (seen.broken_links, seen.paths) == ((loop, shut), (folder,))


def test_the_unlisted_wording_covers_both_refusals(tmp_path):
    """Mutation caught: "could not be listed" about a folder that lists."""
    from tallyhouse.records import unlisted_hint, unlisted_note

    assert "could not be listed or entered" in unlisted_note([tmp_path], tmp_path)
    assert "could not be listed or entered" in unlisted_hint([tmp_path])


# ── more of what is named ───────────────────────────────────────────────────


@needs_modes
def test_coverage_names_a_sidecar_that_will_not_open(corpus):
    """Mutation caught: an unreadable agent file left out of
    ``unreadable_files``; a refused ``.meta.json`` or journal passed over."""
    cfg, slug, lock = corpus
    sub = slug / SID / "subagents"
    agent = lock(slug / ORPHAN / "subagents" / "agent-a1.jsonl", 0)
    meta = lock(sub / "agent-a1.meta.json", 0)
    journal = lock(_write(sub / "workflows" / "wf_1" / "journal.jsonl", "{}\n"), 0)
    cov = tallyhouse.coverage(config=cfg, lanes=("main", "subagent"))
    assert cov.subagent.unreadable_files == (agent,)
    assert {(d.path, d.reason) for d in cov.subagent.damaged_files} == {
        (meta, "unreadable"), (journal, "unreadable")}


def test_a_long_warning_says_how_many_it_left_out(corpus):
    """Mutation caught: the list cut at its cap with no count."""
    from tallyhouse.cli import _WARN_PATHS

    cfg, slug, _ = corpus
    for i in range(_WARN_PATHS + 2):
        _dead_link(slug, f"dead-{i:03}")
    out = _cli(cfg, "coverage")[1]
    warned = out.split("files could not be read", 1)[1].split("… and 2 more", 1)
    assert len(warned) == 2 and warned[0].count("dead-") == _WARN_PATHS


def test_a_project_miss_names_the_dead_link(corpus):
    """The project's only transcript may be the link.

    Mutation caught: the dead-link hint dropped from the project ``SlugMiss``."""
    cfg, slug, _ = corpus
    link = _dead_link(slug.parent / "-work-lost")
    with pytest.raises(errors.SlugMiss) as caught:
        list(tallyhouse.sessions(project="lost", config=cfg))
    assert str(link) in caught.value.hint


def test_the_fold_cache_still_holds_beside_a_dead_link(corpus):
    """Mutation caught: the watched links left out of the stamp, so the cache
    never matches and every call rebuilds the index."""
    cfg, slug, _ = corpus
    _dead_link(slug)
    assert fold._index_for(cfg) is fold._index_for(cfg)


@needs_modes
def test_projects_names_a_project_folder_it_cannot_enter(corpus):
    """Mutation caught: the fold's session count passing over a refused
    ``stat()``, so ``projects`` says "0 sessions" for a folder that holds a
    transcript and names nothing. The folder has no ``<sid>/`` inside: with
    one, the listing meets a refusal of its own and names that instead."""
    cfg, slug, lock = corpus
    shut = slug.parent / "-work-shut"
    _write(shut / f"{LINK}.jsonl", _main_text())
    lock(shut, 0o444)

    rc, out, err = _cli(cfg, "projects")
    assert rc == 0 and "shut" in out
    assert "WARN 1 folder" in err and "-work-shut" in err

    rc, out, _ = _cli(cfg, "projects", "--json")
    assert rc == 0
    assert json.loads(out)["unlisted_folders"] == [str(shut)]
    assert fold.unlisted_folders(config=cfg) == (shut,)


def test_a_transcript_that_vanishes_before_it_is_counted_is_not_a_refusal(corpus, monkeypatch):
    """Mutation caught: naming the project folder as one that could not be
    entered when a transcript was only deleted between listing and count."""
    cfg, _, _ = corpus
    real = fold.session_files
    monkeypatch.setattr(fold, "session_files", lambda d, **kw: [
        *real(d, **kw), d / f"{LINK}.jsonl"])
    fold.projects(config=cfg)
    assert fold.unlisted_folders(config=cfg) == ()


@needs_modes
def test_the_is_it_there_check_raises_on_a_refusal(corpus):
    """Mutation caught: ``_is_there`` answering False behind a folder that
    cannot be entered. ``is_orphan`` alone cannot tell on Python 3.12, where
    the next lookup raises anyway; on a version whose ``Path.is_file()``
    answers False there, nothing else would."""
    _, slug, lock = corpus
    lock(slug, 0o444)
    accessors = importlib.import_module("tallyhouse.accessors")
    with pytest.raises(PermissionError):
        accessors._is_there(slug / f"{SID}.jsonl")


def test_a_folder_that_vanishes_during_the_depth_check_is_not_a_refusal(corpus, monkeypatch):
    """Mutation caught: ``_walk_jsonl`` naming a folder that is gone as one it
    could not look under."""
    _, slug, _ = corpus
    coverage_mod = importlib.import_module("tallyhouse.coverage")

    def vanished(top, pattern, *, onerror):
        onerror(FileNotFoundError(2, "gone", str(slug / LINK)))
        return []

    monkeypatch.setattr(coverage_mod, "_list_files", vanished)
    assert coverage_mod._walk_jsonl(slug) == (set(), ())
