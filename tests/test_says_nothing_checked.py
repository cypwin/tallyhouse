"""A command that could not look says so, on stderr and under ``warnings`` in the JSON.

Each test's docstring names the mutation
it catches. Every WARN goes to stderr, so a ``--json`` stdout stays one
document, and that document carries the same facts under ``warnings``.
"""
from __future__ import annotations

import argparse
import importlib
import io
import json
import os
import re
import shutil
import threading
from pathlib import Path

import pytest

from tallyhouse import cli, coverage, errors, fold, selftest
from tallyhouse.config import config as make_config
from tallyhouse.records import CEILING_STATE_FILE, VALIDATED_VERSION_CEILING

census_mod = importlib.import_module("tallyhouse.census")
sessions_mod = importlib.import_module("tallyhouse.sessions")

needs_modes = pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-0 file")
needs_fifo = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")

SID = "11111111-0000-4000-8000-000000000001"
OTHER = "22222222-0000-4000-8000-000000000002"
BROKEN_YAML = "projects: [oops\n"


def _text(cwd: str | None, turns: int = 1, **extra) -> str:
    base = {"version": "2.1.200", "timestamp": "2026-01-01T00:00:00Z",
            **({"cwd": cwd} if cwd else {}), **extra}
    pair = [
        {**base, "type": "user", "promptSource": "typed",
         "message": {"role": "user", "content": "needle"}},
        {**base, "type": "assistant",
         "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}},
    ]
    return "".join(json.dumps(r) + "\n" for r in pair * turns)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """One session with a copy under two project folders (the second larger),
    and one session of its own in the second folder."""
    projects = tmp_path / "projects"
    _write(projects / "-w-a" / f"{SID}.jsonl", _text("/w/a"))
    _write(projects / "-w-b" / f"{SID}.jsonl", _text("/w/a", turns=3))
    _write(projects / "-w-b" / f"{OTHER}.jsonl", _text("/w/b"))
    (tmp_path / "state").mkdir()
    return tmp_path


def _run(root: Path, argv: list[str], *, yaml: Path | None = None) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = cli.main([*argv, "--projects-dir", str(root / "projects"),
                   "--state-dir", str(root / "state"),
                   *(["--projects-yaml", str(yaml)] if yaml else [])],
                  stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("CLAUDE_PROJECTS_YAML", raising=False)
    fold.clear_cache()
    yield
    fold.clear_cache()


# ── every subcommand, walked from the parser ────────────────────────────────

#: Subcommand -> its arguments.
WALK: dict[str, list[str]] = {
    "coverage": [],
    "sessions": [],
    "projects": [],
    "canonical": ["a"],
    "grep": ["needle"],
    "census": [],
    "records": [SID[:8]],
    "pauses": [SID[:8]],
    "subagents": [SID[:8]],
    "answers": [SID[:8]],
    "condense": [SID[:8]],
}


def _subcommands() -> set[str]:
    (sub,) = (a for a in cli.build_parser()._actions
              if isinstance(a, argparse._SubParsersAction))
    return set(sub.choices)


def test_the_walk_covers_every_subcommand():
    """Mutation: a new subcommand added without a row in WALK, so nothing
    checks that it prints the warnings."""
    assert _subcommands() == {*WALK, "selftest"}


@pytest.mark.parametrize("command", sorted(WALK))
@pytest.mark.parametrize("body", [
    BROKEN_YAML.encode(), b"- a list\n", b"\xff\xfe\x00 not utf-8", b"a: 2026-13-45\n",
], ids=["syntax", "not-a-mapping", "not-utf-8", "bad-date"])
def test_every_subcommand_warns_about_a_broken_projects_yaml(corpus, command, body):
    """Mutations: only the fold's record read, so a subcommand that never folds
    (``records``) answers ``projects_yaml_error: null``, which reads as "the file
    is fine"; one subcommand returning before the shared WARN; ``sessions``
    or ``grep`` ending in a traceback because a session with two copies
    resolves its name through the strict reader; the message on stdout."""
    yaml = corpus / "state" / "projects.yaml"
    yaml.write_bytes(body)
    rc, out, err = _run(corpus, [command, *WALK[command]])
    assert rc == errors.EXIT_OK
    assert err.count(f"WARN {yaml} could not be used") == 1
    assert f"WARN {yaml}" not in out

    rc, out, _ = _run(corpus, [command, *WALK[command], "--json"])
    assert rc == errors.EXIT_OK
    assert json.loads(out)["warnings"]["projects_yaml_error"]


def test_a_projects_yaml_that_was_broken_when_the_fold_read_it_warns(corpus, monkeypatch):
    """Mutation: only the file as it is afterwards read, so an answer built
    on a half-written projects.yaml carries no WARN once the write is done."""
    yaml = _write(corpus / "state" / "projects.yaml", BROKEN_YAML)
    real = fold._build_index

    def built_then_repaired(cfg):
        index = real(cfg)
        yaml.write_text("projects: {}\n")
        return index

    monkeypatch.setattr(fold, "_build_index", built_then_repaired)
    assert "could not be used" in _run(corpus, ["projects"])[2]


def test_a_repaired_projects_yaml_stops_warning(corpus):
    """Mutation: the fold's record kept across a rebuild."""
    yaml = _write(corpus / "state" / "projects.yaml", BROKEN_YAML)
    assert "could not be used" in _run(corpus, ["projects"])[2]
    yaml.write_text("projects: {}\n")
    assert _run(corpus, ["projects"])[2] == ""


@needs_modes
def test_an_unreadable_projects_yaml_is_a_warning_too(corpus):
    """Mutation: the fold letting the ``PermissionError`` through."""
    yaml = _write(corpus / "state" / "projects.yaml", "projects: {}\n")
    yaml.chmod(0)
    try:
        rc, out, err = _run(corpus, ["projects"])
    finally:
        yaml.chmod(0o644)
    assert rc == errors.EXIT_OK and "PermissionError" in err
    assert "a " in out


def test_a_broken_yaml_is_recorded_when_no_transcript_carries_a_cwd(tmp_path):
    """Mutation: the error recorded only inside the loop over recorded cwds."""
    _write(tmp_path / "projects" / "-w-a" / f"{SID}.jsonl", _text(None))
    _write(tmp_path / "state" / "projects.yaml", BROKEN_YAML)
    assert "WARN" in _run(tmp_path, ["projects"])[2]


@pytest.mark.parametrize("argv", [["canonical", "nope"], ["sessions", "--project", "nope"]])
def test_a_miss_under_a_broken_yaml_still_says_the_yaml_is_broken(corpus, argv):
    """Mutation: the WARN printed only on the success path. An alias that
    no longer resolves is the most likely cause of the miss."""
    _write(corpus / "state" / "projects.yaml", BROKEN_YAML)
    rc, _, err = _run(corpus, argv)
    assert rc != errors.EXIT_OK
    assert "could not be used" in err


def test_an_eager_listing_still_raises_on_a_broken_yaml(corpus):
    """The control: a caller that reads headers files history under the name,
    so a broken file raises there.

    Mutation: the lenient reader used for ``eager=True`` as well."""
    yaml_error = importlib.import_module("yaml").YAMLError
    _write(corpus / "state" / "projects.yaml", BROKEN_YAML)
    cfg = make_config(projects_dir=corpus / "projects", state_dir=corpus / "state")
    with pytest.raises(yaml_error):
        list(sessions_mod.sessions(config=cfg, eager=True))


@needs_modes
@pytest.mark.parametrize("command", sorted(WALK))
def test_every_corpus_subcommand_names_an_unreadable_header(corpus, command):
    """A lookup by id whose first copy is unreadable reads the larger copy;
    a listing may guess the project. Neither is wrong, and both must say so.

    Mutations: the WARN reading only the fold's record, so ``records`` by id
    stays silent; one file named twice because it was tried twice."""
    shut = corpus / "projects" / "-w-a" / f"{SID}.jsonl"
    shut.chmod(0)
    try:
        rc, _, err = _run(corpus, [command, *WALK[command]])
        _, out, _ = _run(corpus, [command, *WALK[command], "--json"])
    finally:
        shut.chmod(0o644)
    if command != "canonical":              # "a" is only a guess now, and still resolves
        assert rc == errors.EXIT_OK
    assert "WARN 1 transcript header could not be read" in err
    header_block = err[err.index("WARN 1 transcript header"):]
    assert header_block.count(str(shut)) == 1
    assert json.loads(out)["warnings"]["unreadable_headers"] == [str(shut)]


@needs_modes
@pytest.mark.parametrize("command", [
    "sessions", "grep", "records", "pauses", "subagents", "answers", "condense"])
def test_a_session_whose_largest_copy_does_not_open_is_read_from_the_other(tmp_path, command):
    """The recorded cwd names neither folder, so size decides.

    Mutations: exit 1 and a traceback, the refused copy picked because its
    ``stat()`` works; the other copy read with no word about this one."""
    _write(tmp_path / "projects" / "-w-a" / f"{SID}.jsonl", _text("/w/zzz"))
    shut = _write(tmp_path / "projects" / "-w-b" / f"{SID}.jsonl", _text("/w/zzz", turns=3))
    shut.chmod(0)
    try:
        rc, out, err = _run(tmp_path, [command, *WALK[command]])
        _, doc, _ = _run(tmp_path, [command, *WALK[command], "--json"])
    finally:
        shut.chmod(0o644)
    assert rc == errors.EXIT_OK
    assert "WARN 1 transcript header could not be read" in err and str(shut) in err
    assert json.loads(doc)["warnings"]["unreadable_headers"] == [str(shut)]
    if command == "sessions":
        assert "-w-a" in out and "-w-b" not in out


@needs_modes
def test_an_earlier_commands_unreadable_header_is_not_repeated(corpus):
    """Mutation: the record never cleared, so a session named by a path
    warns about a file an earlier command in the same process tried."""
    shut = corpus / "projects" / "-w-a" / f"{SID}.jsonl"
    shut.chmod(0)
    try:
        assert "header" in _run(corpus, ["records", SID[:8]])[2]
        path = corpus / "projects" / "-w-b" / f"{OTHER}.jsonl"
        assert _run(corpus, ["records", str(path)])[2] == ""
    finally:
        shut.chmod(0o644)


@needs_modes
def test_a_header_that_reads_again_is_no_longer_named(corpus):
    """Mutation: a file kept in the record after a later read of it worked."""
    shut = corpus / "projects" / "-w-a" / f"{SID}.jsonl"
    cfg = make_config(projects_dir=corpus / "projects", state_dir=corpus / "state")
    sessions_mod.forget_unreadable_headers()
    shut.chmod(0)
    try:
        list(sessions_mod.sessions(config=cfg))
        assert sessions_mod.unreadable_headers() == (shut,)
    finally:
        shut.chmod(0o644)
    list(sessions_mod.sessions(config=cfg))
    assert sessions_mod.unreadable_headers() == ()


@pytest.mark.parametrize("command", sorted(WALK))
def test_a_healthy_run_warns_about_nothing(corpus, command):
    """The control; the DEFAULT projects.yaml is missing here, which is
    normal and stays silent.

    Mutation: any of the WARNs printed with nothing behind it."""
    rc, out, err = _run(corpus, [command, *WALK[command]])
    assert rc == errors.EXIT_OK
    assert "WARN" not in err
    _, out, _ = _run(corpus, [command, *WALK[command], "--json"])
    assert json.loads(out)["warnings"] == {
        "projects_yaml_error": None, "projects_yaml_missing": None,
        "unusable_preserve_roots": [], "unreadable_headers": []}


# ── paths the caller typed ──────────────────────────────────────────────────


@pytest.mark.parametrize("command", sorted(WALK))
def test_a_typed_projects_yaml_that_is_missing_warns(corpus, command):
    """Mutation: the missing file read as "nothing declared" in silence."""
    gone = corpus / "typo.yaml"
    rc, _, err = _run(corpus, [command, *WALK[command]], yaml=gone)
    assert rc == errors.EXIT_OK
    assert f"WARN no projects.yaml at {gone}" in err
    _, out, _ = _run(corpus, [command, *WALK[command], "--json"], yaml=gone)
    assert json.loads(out)["warnings"]["projects_yaml_missing"] == str(gone)


def test_a_missing_projects_yaml_from_the_environment_warns(corpus, monkeypatch):
    """Mutation: only the flag counted as a path somebody typed."""
    monkeypatch.setenv("CLAUDE_PROJECTS_YAML", str(corpus / "typo.yaml"))
    assert "WARN no projects.yaml at" in _run(corpus, ["projects"])[2]


def test_a_preserve_root_that_is_no_use_warns(corpus):
    """Mutations: a missing root skipped in silence; a file passed as a root
    read as an empty one; a good root named as well."""
    good = corpus / "backup"
    good.mkdir()
    gone, a_file = corpus / "typo", _write(corpus / "a-file", "x")
    argv = ["sessions", "--orphans"]
    for root in (good, gone, a_file):
        argv += ["--preserved-root", str(root)]
    rc, _, err = _run(corpus, argv)
    assert rc == errors.EXIT_OK
    assert "WARN 2 preserve roots could not be searched" in err
    assert f"  {gone}  (does not exist)" in err and f"  {a_file}  (not a folder)" in err
    assert str(good) not in err
    _, out, _ = _run(corpus, [*argv, "--json"])
    assert [r["path"] for r in json.loads(out)["warnings"]["unusable_preserve_roots"]] == [
        str(gone), str(a_file)]


@needs_modes
def test_a_preserve_root_that_cannot_be_listed_warns(corpus):
    """Mutation: an existence check alone; ``glob`` swallows the refusal."""
    shut = corpus / "backup"
    shut.mkdir()
    shut.chmod(0)
    try:
        err = _run(corpus, ["sessions", "--preserved-root", str(shut)])[2]
    finally:
        shut.chmod(0o755)
    assert f"  {shut}  (Permission denied)" in err


def test_a_corpus_maps_missing_backup_warns(corpus):
    """Mutation: the CLI asking the map for existing folders only."""
    gone = corpus / "other-disk"
    cmap = _write(corpus / "map.json", json.dumps({
        "schema": "session_corpus_map/v1",
        "projects": {"a": {"canonical": "a", "backup_locations": [str(gone)]}}}))
    err = _run(corpus, ["sessions", "--corpus-map", str(cmap)])[2]
    assert f"  {gone}  (does not exist)" in err


@pytest.mark.parametrize("body", [None, "{oops", '{"schema": "other/v1"}'])
def test_a_corpus_map_that_cannot_be_read_is_an_argv_error(corpus, body):
    """Mutation: the error leaving ``main`` as a traceback."""
    cmap = corpus / "map.json"
    if body is not None:
        cmap.write_text(body)
    rc, out, err = _run(corpus, ["sessions", "--corpus-map", str(cmap)])
    assert (rc, out) == (errors.EXIT_ARGV, "")
    assert "--corpus-map" in err


# ── a miss is not an empty answer ───────────────────────────────────────────


@pytest.mark.parametrize("slug", ["-w-typo", "", ".", "..", "-w-a/.."])
def test_a_slug_with_no_folder_is_a_miss(corpus, slug):
    """Mutations: nothing printed and exit 0; an empty ``--slug=`` reading
    the projects folder itself as a project; the folder above, which exists,
    taken for one."""
    rc, out, err = _run(corpus, ["sessions", f"--slug={slug}"])
    assert (rc, out) == (errors.EXIT_SLUG_MISS, "")
    assert "no project folder" in err


def test_a_slug_miss_offers_the_near_ones(corpus):
    """Mutation: the did-you-mean list the exit-code table promises dropped."""
    err = _run(corpus, ["sessions", "--slug=-w-bb"])[2]
    assert "did you mean" in err and "-w-b" in err


def test_a_slug_with_a_trailing_slash_still_works(corpus):
    """The control: a shell completes a folder name with one. Mutation: the
    raw string compared, not the path."""
    rc, out, _ = _run(corpus, ["sessions", "--slug=-w-b/"])
    assert rc == errors.EXIT_OK and OTHER[:8] in out


@needs_modes
def test_a_slug_folder_that_refuses_a_stat_is_not_a_miss(corpus):
    """Mutations: a refused ``stat()`` read as "no such folder"; a second,
    unguarded check of the same folder that ends in a traceback (or, where
    ``Path.is_dir()`` answers False on a refusal, in an empty listing)."""
    slug = corpus / "elsewhere" / "-w-a"       # a slug may be an absolute path
    slug.mkdir(parents=True)
    slug.parent.chmod(0o444)
    try:
        rc, _, err = _run(corpus, ["sessions", f"--slug={slug}"])
    finally:
        slug.parent.chmod(0o755)
    assert rc == errors.EXIT_OK
    assert "could not be listed" in err and str(slug) in err


@needs_modes
def test_canonicals_miss_names_a_folder_it_could_not_list(corpus):
    """Mutation: the unlisted-folder WARN printed on success only; the name
    may belong to that very folder."""
    shut = corpus / "projects" / "-w-b"
    shut.chmod(0)
    try:
        rc, _, err = _run(corpus, ["canonical", "nope"])
    finally:
        shut.chmod(0o755)
    assert rc == errors.EXIT_ARGV
    assert "could not be listed" in err and str(shut) in err


@needs_modes
@pytest.mark.parametrize("mode", [0, 0o444])
def test_canonical_names_a_folder_missing_from_the_project_it_found(corpus, mode):
    """The folder may be another of this project's, so the slugs and the
    session count can be short.

    Mutation: the WARN printed only when the name does not resolve."""
    shut = corpus / "projects" / "-w-b"
    shut.chmod(mode)
    try:
        rc, out, err = _run(corpus, ["canonical", "a"])
        payload = json.loads(_run(corpus, ["canonical", "a", "--json"])[1])
    finally:
        shut.chmod(0o755)
    assert rc == errors.EXIT_OK and "slugs: -w-a" in out and "WARN" not in out
    assert "WARN 1 folder under" in err and f"  {shut}\n" in err
    assert payload["unlisted_folders"] == [str(shut)] and payload["broken_links"] == []


@pytest.mark.parametrize(("name", "code"), [("a", errors.EXIT_OK), ("nope", errors.EXIT_ARGV)])
def test_canonical_names_a_transcript_that_is_a_dead_link(corpus, name, code):
    """Mutations: the link left out of the session count in silence; the
    WARN printed on a hit only, though the dead transcript may be the one
    that would have made the name resolve."""
    link = corpus / "projects" / "-w-a" / "dead.jsonl"
    link.symlink_to(corpus / "gone.jsonl")
    rc, out, err = _run(corpus, ["canonical", name])
    assert rc == code and "WARN" not in out
    assert "WARN 1 transcript link" in err and f"  {link}\n" in err
    if code == errors.EXIT_OK:
        payload = json.loads(_run(corpus, ["canonical", name, "--json"])[1])
        assert payload["broken_links"] == [str(link)] and payload["unlisted_folders"] == []


def test_an_empty_slug_folder_is_still_a_true_none(corpus):
    """The control. Mutation: a miss raised for every empty listing."""
    (corpus / "projects" / "-w-empty").mkdir()
    assert _run(corpus, ["sessions", "--slug=-w-empty"])[:2] == (errors.EXIT_OK, "")


@pytest.mark.parametrize("argv", [["canonical", "a"], ["sessions", "--project", "a"],
                                  ["sessions", "--slug=-w-a"], ["grep", "x", "--project", "a"]])
def test_a_missing_projects_folder_is_named_not_the_project(tmp_path, argv):
    """Mutation: ``canonical`` answering ``None`` for a folder that is not
    there, so the message blames the name."""
    rc, _, err = _run(tmp_path, argv)
    assert rc == errors.EXIT_NO_CORPUS
    assert str(tmp_path / "projects") in err


def test_canonical_on_an_empty_projects_folder_is_no_corpus_either(tmp_path):
    """Mutation: exit 2 ("no project resolves") for a corpus with nothing in
    it. The library call still answers ``None``: ``sessions()`` asks it about
    orphan folders of a corpus that holds no transcript."""
    (tmp_path / "projects").mkdir()
    assert _run(tmp_path, ["canonical", "a"])[0] == errors.EXIT_NO_CORPUS
    assert fold.canonical("a", config=make_config(projects_dir=tmp_path / "projects")) is None


def test_canonical_still_says_which_name_did_not_resolve(corpus):
    """The control. Mutation: every miss turned into NoCorpus."""
    rc, _, err = _run(corpus, ["canonical", "nope"])
    assert rc == errors.EXIT_ARGV and "no project resolves from 'nope'" in err


# ── coverage ────────────────────────────────────────────────────────────────


def test_coverage_drops_the_declare_it_hint_when_the_yaml_is_broken(corpus):
    """With the file broken every project reads as undeclared, so "declare it
    in projects.yaml" is wrong advice for a project that is declared there.

    Mutation: the hint printed anyway, or the stranded list dropped without
    the "detection failed" note that tells it from "none found"."""
    assert "declare it in projects.yaml" in _run(corpus, ["coverage"])[1]
    _write(corpus / "state" / "projects.yaml", BROKEN_YAML)
    _, out, _ = _run(corpus, ["coverage"])
    assert "declare it in projects.yaml" not in out
    assert "stranded-slug detection FAILED" in out
    payload = json.loads(_run(corpus, ["coverage", "--json"])[1])
    assert payload["stranded_slugs"] == [] and payload["stranded_slugs_error"]


@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_coverage_of_nothing_parsable_exits_nothing_read(tmp_path, extra):
    """Mutation: exit 0 beside "3 seen / 0 parsed"."""
    _write(tmp_path / "projects" / "-w-a" / f"{SID}.jsonl", "garbage\n")
    rc, out, err = _run(tmp_path, ["coverage", *extra])
    assert rc == errors.EXIT_NOTHING_READ
    assert "no main-lane transcript parsed" in err
    if extra:
        assert json.loads(out)["main"]["parsed"] == 0


# ── census ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("text", ["garbage\nmore garbage\n", "", '{"half": '],
                         ids=["garbage", "empty", "torn"])
def test_census_of_nothing_parsable_is_not_no_drift(tmp_path, text):
    """Mutation: "no drift" and exit 0 over a corpus nobody could read."""
    _write(tmp_path / "projects" / "-w-a" / f"{SID}.jsonl", text)
    rc, out, _ = _run(tmp_path, ["census"])
    assert rc == errors.EXIT_NOTHING_READ
    assert "no drift" not in out and "0 of 1 parsed" in out
    rc, out, _ = _run(tmp_path, ["census", "--json"])
    payload = json.loads(out)
    assert rc == errors.EXIT_NOTHING_READ
    assert payload["nothing_parsed"] is True and payload["drift"] is False
    assert (payload["seen"], payload["parsed"]) == (1, 0)


@needs_modes
def test_census_of_only_unreadable_transcripts_names_them(corpus):
    """Mutation: the ``OSError`` read as "claims no version"."""
    files = sorted((corpus / "projects").rglob("*.jsonl"))
    for f in files:
        f.chmod(0)
    try:
        rc, out, err = _run(corpus, ["census"])
        payload = json.loads(_run(corpus, ["census", "--json"])[1])
    finally:
        for f in files:
            f.chmod(0o644)
    assert rc == errors.EXIT_NOTHING_READ and "no drift" not in out
    assert "WARN 3 transcripts could not be read" in err
    assert all(str(f) in err for f in files)
    assert [r["path"] for r in payload["unreadable"]] == [str(f) for f in files]


@needs_modes
@pytest.mark.parametrize("sample", [[], ["--sample", "1"]])
def test_census_names_an_unreadable_transcript_and_judges_the_rest(corpus, sample):
    """Mutations: exit 7 for one bad file in a corpus that parsed; an
    unreadable file named only when the parse pass (which ``--sample``
    bounds) happens to reach it."""
    shut = corpus / "projects" / "-w-b" / f"{OTHER}.jsonl"
    shut.chmod(0)
    try:
        rc, out, err = _run(corpus, ["census", *sample])
        drifted = _write(corpus / "projects" / "-w-a" / f"{OTHER}.jsonl",
                         _text("/w/a", version="9.9.9"))
        rc_drift, out_drift, _ = _run(corpus, ["census", *sample])
    finally:
        shut.chmod(0o644)
    assert drifted.is_file()
    assert rc == errors.EXIT_OK and "no drift" in out
    assert "WARN 1 transcript could not be read" in err and str(shut) in err
    assert rc_drift == errors.EXIT_DRIFT and "9.9.9" in out_drift


@needs_modes
def test_census_names_a_transcript_whose_folder_cannot_be_entered(corpus):
    """The folder lists (``r--``) but no file in it can be opened, or even
    ``lstat``-ed. Sampled, because the full parse pass has a depth check of
    its own that meets the folder first.

    Mutation: ``os.path.lexists`` in the "deleted while the census ran"
    filter. It answers False for a refusal as well as for absence, so the
    file is dropped and its drift hides behind "no drift"."""
    shut = corpus / "projects" / "-w-b"
    hidden = _write(shut / f"{OTHER}.jsonl", _text("/w/b", version="9.9.9"))
    shut.chmod(0o444)
    try:
        rc, _, err = _run(corpus, ["census", "--sample", "10"])
        payload = json.loads(_run(corpus, ["census", "--sample", "10", "--json"])[1])
    finally:
        shut.chmod(0o755)
    assert rc == errors.EXIT_OK
    assert "so the verdict does not cover them" in err and str(hidden) in err
    named = {r["path"]: r["error"] for r in payload["unreadable"]}
    assert set(named) == {str(hidden), str(shut / f"{SID}.jsonl")}
    assert all(why.startswith("PermissionError") for why in named.values())


@needs_modes
def test_a_full_census_names_a_folder_it_cannot_enter_and_the_transcript_in_it(corpus):
    """The unsampled run, whose depth check meets the folder too.

    Mutation: that check asking ``Path.is_dir()`` below the folder, which
    raises the refusal out of ``main`` as a traceback."""
    shut = corpus / "projects" / "-w-shut"
    hidden = _write(shut / f"{OTHER}.jsonl", _text("/w/shut"))
    (shut / OTHER / "subagents").mkdir(parents=True)
    shut.chmod(0o444)
    try:
        rc, out, err = _run(corpus, ["census"])
        payload = json.loads(_run(corpus, ["census", "--json"])[1])
    finally:
        shut.chmod(0o755)
    assert rc == errors.EXIT_OK and "no drift" in out
    assert f"  {shut}\n" in out
    assert "WARN 1 transcript could not be read" in err and str(hidden) in err
    assert [r["path"] for r in payload["unreadable"]] == [str(hidden)]
    assert str(shut) in payload["unlisted_folders"]


@pytest.mark.parametrize("sample", [[], ["--sample", "1"]])
def test_census_names_a_transcript_that_is_a_dead_link(corpus, sample):
    """Mutation: dead links left to the parse pass, which ``--sample`` bounds
    and which reaches them last, so a sampled census says nothing."""
    link = corpus / "projects" / "-w-a" / "dead.jsonl"
    link.symlink_to(corpus / "gone.jsonl")
    rc, out, err = _run(corpus, ["census", *sample])
    payload = json.loads(_run(corpus, ["census", *sample, "--json"])[1])
    assert rc == errors.EXIT_OK and "no drift" in out
    assert "WARN 1 transcript could not be read" in err and str(link) in err
    assert [r["path"] for r in payload["unreadable"]] == [str(link)]
    assert payload["scanned"] == 4


def _run_beside_pipe(root: Path, pipe: Path, argv: list[str]) -> tuple[int, str, str]:
    """:func:`_run`, failing when the command waits on ``pipe``: an open would
    wait for a writer that never comes, and a cron line that hangs raises no
    alarm."""
    done: list[tuple[int, str, str]] = []
    worker = threading.Thread(target=lambda: done.append(_run(root, argv)), daemon=True)
    worker.start()
    worker.join(10.0)
    if worker.is_alive():
        while worker.is_alive():         # one release per blocked open
            os.close(os.open(pipe, os.O_RDWR | os.O_NONBLOCK))
            worker.join(0.2)
        pytest.fail("blocked on the named pipe")
    [result] = done
    return result


@needs_fifo
@pytest.mark.parametrize("command", ["census", "coverage"])
def test_a_transcript_that_is_a_link_to_a_pipe_is_named_not_waited_on(corpus, command):
    """Mutation: the dead links handed to the parser with the real files."""
    pipe = corpus / "pipe"
    os.mkfifo(pipe)
    link = corpus / "projects" / "-w-a" / "piped.jsonl"
    link.symlink_to(pipe)
    rc, out, err = _run_beside_pipe(corpus, pipe, [command])
    assert rc == errors.EXIT_OK and str(link) in out + err
    assert ("3 of 4 parsed" if command == "census" else "4 seen / 3 parsed") in out


@needs_fifo
@pytest.mark.parametrize("name", ["journal.jsonl", "agent-1.meta.json", "agent-1.jsonl"])
def test_a_subagent_file_that_is_a_link_to_a_pipe_is_named_not_waited_on(corpus, name):
    """Mutations: the file-type check dropped from the sidecars or from the
    agent files; or the failure's date read out of the pipe."""
    pipe = corpus / "pipe"
    os.mkfifo(pipe)
    folder = corpus / "projects" / "-w-a" / SID / "subagents"
    _write(folder / "agent-2.jsonl", _text("/w/a"))
    link = folder / name
    link.symlink_to(pipe)
    rc, out, _ = _run_beside_pipe(corpus, pipe, ["coverage", "--json"])
    lane = json.loads(out)["subagent"]
    assert rc == errors.EXIT_OK and lane["parsed"] == 1
    if name == "agent-1.jsonl":
        assert lane["seen"] == 2 and lane["unreadable_files"] == [str(link)]
        cov = coverage(config=make_config(projects_dir=corpus / "projects"), lanes=("subagent",))
        [failure] = cov.subagent.failures
        assert (failure.path, failure.reason, failure.detail) == (
            link, "unreadable", "not a regular file")
    else:
        assert lane["seen"] == 1
        [damage] = lane["damaged_files"]
        assert (damage["path"], damage["reason"], damage["detail"]) == (
            str(link), "unreadable", "not a regular file")


@pytest.mark.parametrize("command", ["census", "coverage"])
def test_a_corpus_of_dead_links_alone_is_nothing_read(tmp_path, command):
    """Mutations: exit 0 and "no drift" over links nobody could follow;
    exit 5, "no transcripts", for transcripts that are there; or a census
    that says it looked at 0 of them."""
    link = tmp_path / "projects" / "-w-a" / f"{SID}.jsonl"
    link.parent.mkdir(parents=True)
    link.symlink_to(tmp_path / "gone.jsonl")
    rc, out, err = _run(tmp_path, [command])
    assert rc == errors.EXIT_NOTHING_READ
    assert "no drift" not in out and str(link) in out + err
    if command == "census":
        assert "census: 1 transcripts" in out


@needs_modes
def test_census_names_an_unreadable_backup_copy(corpus):
    """The version sweep never opens a backup; only the parse pass does.

    Mutation: the parse pass's load failures left out of ``unreadable``."""
    lost = "33333333-0000-4000-8000-000000000003"
    _write(corpus / "projects" / "-w-a" / lost / "subagents" / "agent-1.jsonl", _text("/w/a"))
    copy = _write(corpus / "backup" / "-w-a" / f"{lost}.jsonl", _text("/w/a"))
    copy.chmod(0)
    try:
        rc, _, err = _run(corpus, ["census", "--preserved-root", str(corpus / "backup")])
    finally:
        copy.chmod(0o644)
    assert rc == errors.EXIT_OK
    assert "WARN 1 transcript could not be read" in err and str(copy) in err


def test_drift_wins_over_nothing_parsed(tmp_path):
    """A file whose every record is of an unknown type does not count as
    parsed, yet it was read and it is drift.

    Mutations: exit 7 checked before exit 6; "the corpus was not judged"
    printed under the DRIFT line that judges it."""
    _write(tmp_path / "projects" / "-w-a" / f"{SID}.jsonl", '{"type": "brand-new"}\n')
    rc, out, _ = _run(tmp_path, ["census"])
    assert rc == errors.EXIT_DRIFT
    assert "0 of 1 parsed" in out and "DRIFT unknown record type 'brand-new'" in out
    assert "not judged" not in out and "no drift" not in out


def test_a_transcript_that_grows_or_goes_during_a_census_is_no_error(corpus, monkeypatch):
    """Mutation: a torn last line, or a file deleted between the two passes,
    reported as unreadable."""
    growing = corpus / "projects" / "-w-a" / f"{SID}.jsonl"
    going = corpus / "projects" / "-w-b" / f"{OTHER}.jsonl"
    real = census_mod._main_files

    def listed_then_changed(*args, **kw):
        files = real(*args, **kw)
        with growing.open("a", encoding="utf-8") as fh:
            fh.write('{"type": "user", "mess')
        going.rename(corpus / "elsewhere")
        return files

    monkeypatch.setattr(census_mod, "_main_files", listed_then_changed)
    rc, out, err = _run(corpus, ["census"])
    assert (rc, err) == (errors.EXIT_OK, "")
    assert "no drift" in out


# ── selftest ────────────────────────────────────────────────────────────────


def _fixtures(tmp_path: Path, edit) -> Path:
    src = selftest.fixtures_dir()
    manifest = json.loads((src / selftest.MANIFEST_NAME).read_text())
    manifest["fixtures"] = manifest["fixtures"][:1]
    d = tmp_path / "fixtures"
    d.mkdir()
    shutil.copy(src / manifest["fixtures"][0]["file"], d)
    edit(manifest)
    (d / selftest.MANIFEST_NAME).write_text(json.dumps(manifest))
    return d


def _selftest(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = cli.main(["selftest", *argv], stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


@pytest.mark.parametrize("fixtures", [[], None, {}], ids=["empty", "null", "mapping"])
def test_selftest_fails_on_a_manifest_that_lists_no_fixtures(tmp_path, fixtures):
    """Mutation: ``all([])`` is True, so "0/0 fixtures ok" and exit 0."""
    d = _fixtures(tmp_path, lambda m: m.update(fixtures=fixtures))
    with pytest.raises(ValueError, match="lists no fixtures"):
        selftest.check(d)
    rc, out, err = _selftest("--fixtures-dir", str(d))
    assert rc == errors.EXIT_NO_PAUSES
    assert "lists no fixtures" in err and "ok" not in out
    rc, out, _ = _selftest("--fixtures-dir", str(d), "--json")
    payload = json.loads(out)
    assert rc == errors.EXIT_NO_PAUSES
    assert payload["ok"] is False and "lists no fixtures" in payload["error"]


@pytest.mark.parametrize("edit", [
    lambda e: e.pop("expect"), lambda e: e.update(expect={}), lambda e: e.update(expect=None),
    lambda e: e.update(expect=["pauses"])], ids=["absent", "empty", "null", "list"])
def test_selftest_fails_an_entry_that_pins_nothing(tmp_path, edit):
    """Mutation: ``entry.get("expect", {})`` compared over zero keys."""
    d = _fixtures(tmp_path, lambda m: edit(m["fixtures"][0]))
    results, highest = selftest.check(d)
    assert [r.ok for r in results] == [False] and highest is None
    rc, out, _ = _selftest("--fixtures-dir", str(d))
    assert rc == errors.EXIT_NO_PAUSES and "expect" in out


def test_selftest_fails_a_pin_no_fact_answers(tmp_path):
    """Mutation: a misspelt key pinned to null equals the missing fact."""
    d = _fixtures(tmp_path, lambda m: m["fixtures"][0]["expect"].update(pausess=None))
    (res,), _ = selftest.check(d)
    assert not res.ok and [k for k, *_ in res.diffs] == ["pausess"]


@pytest.mark.parametrize("plant", ["link", "folder"])
def test_a_refused_bless_still_prints_its_json_document(tmp_path, plant):
    """Mutation: the refusal raised past the JSON writer, so a script that
    asked for ``--json`` gets an empty stdout."""
    at = tmp_path / CEILING_STATE_FILE
    if plant == "link":
        at.symlink_to(tmp_path / "elsewhere")
    else:
        at.mkdir()
    rc, out, err = _selftest("--bless", "--json", "--state-dir", str(tmp_path))
    assert rc == errors.EXIT_ARGV
    payload = json.loads(out)
    assert payload["ok"] is True and payload["blessed"] is None
    assert "refusing to write" in payload["bless_refused"]
    assert "refusing to write" in err


def test_a_bless_that_works_carries_no_refusal(tmp_path):
    """The control. Mutation: ``bless_refused`` always set."""
    rc, out, _ = _selftest("--bless", "--json", "--state-dir", str(tmp_path))
    assert rc == errors.EXIT_OK
    assert json.loads(out)["bless_refused"] is None and json.loads(out)["blessed"]


# ── the published table ─────────────────────────────────────────────────────


def test_the_readme_and_errors_tables_list_every_exit_code():
    """Mutations: a code added to errors.py and to neither table; two README
    tables that each lack a code the other has, so either one misleads."""
    codes = {name: str(v) for name, v in vars(errors).items() if name.startswith("EXIT_")}
    rows = re.findall(r"^\| (\d+) \| `(EXIT_\w+)` \|", _doc("README.md"), re.MULTILINE)
    assert rows == sorted((v, name) for name, v in codes.items())
    assert re.findall(r"^ (\d)    \S", errors.__doc__ or "", re.MULTILINE) == [v for v, _ in rows]


# ── published facts that follow a constant ──────────────────────────────────


def _doc(name: str) -> str:
    return (Path(__file__).parent.parent / name).read_text(encoding="utf-8")


def test_the_readme_names_the_ceiling_in_force():
    """Mutation: the ceiling raised in records.py and not in the README."""
    assert re.findall(r"`([\d.]+)` as of this release", _doc("README.md")) == [
        VALIDATED_VERSION_CEILING]
