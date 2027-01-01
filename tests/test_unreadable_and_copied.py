"""Files nobody can read, copies of a message, pasted openers, and printed commands.

Each docstring names the mutation its test catches.
"""
from __future__ import annotations

import errno
import io
import json
import os
import shlex
import sys
import threading
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import boundary, cli, errors, selftest
from tallyhouse.config import config as make_config
from tallyhouse.preserve import unusable_roots
from tallyhouse.voice import Lane, Voice, classify, mid_turn_text

needs_modes = pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-0 file")
needs_fifo = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")

SID = "11111111-0000-4000-8000-000000000001"
SLUG = "-w-a"
BASE = {"version": "2.1.354", "timestamp": "2026-12-23T00:00:00Z", "cwd": "/w/a"}


def _user(content: object, kind: str = "user", **kw: object) -> dict:
    return {**BASE, "type": kind, "message": {"role": "user", "content": content}, **kw}


def _asst(*blocks: dict, kind: str = "assistant") -> dict:
    return {**BASE, "type": kind, "message": {"role": "assistant", "content": list(blocks)}}


def _said(text: str) -> dict:
    return {"type": "text", "text": text}


def _write(path: Path, *rows: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """One session with one readable agent file."""
    _write(tmp_path / "projects" / SLUG / f"{SID}.jsonl",
           _user("needle", promptSource="typed"), _asst(_said("done")))
    _write(_folder(tmp_path) / "agent-good.jsonl",
           _user("brief", isSidechain=True), _asst(_said("DONE: needle found")))
    (tmp_path / "state").mkdir()
    return tmp_path


def _folder(root: Path) -> Path:
    return root / "projects" / SLUG / SID / "subagents"


def _run(root: Path, argv: list[str]) -> tuple[int, str, str]:
    """The command, failing the test when it waits: opening a named pipe waits
    for a writer that never comes."""
    out, err = io.StringIO(), io.StringIO()
    done: list[int] = []
    flags = ["--projects-dir", str(root / "projects"), "--state-dir", str(root / "state")]
    worker = threading.Thread(
        target=lambda: done.append(cli.main([*argv, *flags], stdout=out, stderr=err)),
        daemon=True)
    worker.start()
    worker.join(10.0)
    if worker.is_alive():
        pipe = root / "pipe"
        while worker.is_alive():         # one release per blocked open
            os.close(os.open(pipe, os.O_RDWR | os.O_NONBLOCK))
            worker.join(0.2)
        pytest.fail(f"{argv} waited on the named pipe")
    assert done, f"{argv} ended in a traceback"
    return done[0], out.getvalue(), err.getvalue()


# ── 1. a sidecar nobody can read: named, never waited on ─────────────────────

SIDECARS = {
    "agent file": "subagents/agent-bad.jsonl",
    "meta": "subagents/agent-good.meta.json",
    "journal": "subagents/workflows/wf_1/journal.jsonl",
    "run record": "workflows/wf_1.json",
}


def _pipe(root: Path, link: Path) -> None:
    os.mkfifo(root / "pipe")
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(root / "pipe")


@needs_fifo
@pytest.mark.parametrize("name", SIDECARS.values(), ids=SIDECARS)
@pytest.mark.parametrize("command", ["subagents", "condense"])
def test_a_sidecar_linked_to_a_pipe_is_named_and_the_rest_is_answered(corpus, command, name):
    """Mutations: the file is opened before anyone asks what it is, and the
    command waits for ever; or the file is dropped without a word; or one bad
    file costs the answer about the others; or an unreadable ``.meta.json``
    leaves its agent's row looking sound."""
    link = _folder(corpus).parent / name
    _pipe(corpus, link)
    rc, out, err = _run(corpus, [command, SID])
    assert rc == errors.EXIT_OK
    assert "needle found" in out
    assert "WARN 1 damaged sidecar file" in err and str(link) in err
    assert "not a regular file" in err
    rc, out, _ = _run(corpus, [command, SID, "--json"])
    payload = json.loads(out)
    [damage] = payload["damaged_files"]
    if command == "subagents":       # its name and type are missing: the row says so
        assert [r["meta_corrupt"] for r in payload["rows"]] == [name == SIDECARS["meta"]]
    assert (rc, damage["path"], damage["reason"]) == (errors.EXIT_OK, str(link), "unreadable")


@needs_modes
@pytest.mark.parametrize("command", ["subagents", "condense"])
def test_a_refused_or_vanished_sidecar_is_named_too(corpus, command):
    """Mutation: only the pipe is handled, and a file with mode 000 or a dead
    link still ends in a traceback."""
    shut = _write(_folder(corpus) / "agent-shut.jsonl", _asst(_said("x")))
    shut.chmod(0)
    dead = _folder(corpus) / "agent-dead.jsonl"
    dead.symlink_to(corpus / "gone")
    rc, out, err = _run(corpus, [command, SID])
    assert rc == errors.EXIT_OK and "needle found" in out
    assert "WARN 2 damaged sidecar files" in err and str(shut) in err and str(dead) in err


@needs_modes
def test_a_caller_without_ondamage_is_told_by_an_error(corpus):
    """Mutation: the unreadable file is skipped even when nobody listens, so a
    Python caller gets a shorter list and never learns it."""
    shut = _write(_folder(corpus) / "agent-shut.jsonl", _asst(_said("x")))
    shut.chmod(0)
    cfg = make_config(projects_dir=corpus / "projects")
    with pytest.raises(PermissionError):
        list(tallyhouse.subagents(SID, config=cfg))
    with pytest.raises(PermissionError):
        tallyhouse.condense(SID, config=cfg)
    seen: list = []
    got = tallyhouse.condense(SID, config=cfg, ondamage=seen.append)
    assert got.agents == 1 and [d.path for d in seen] == [shut]


@needs_fifo
def test_readers_of_the_agent_lane_do_not_wait(corpus):
    """Mutation: the check sits in the subagent reader only, and ``records`` or
    ``grep`` opens the pipe through another door."""
    link = _folder(corpus) / "agent-bad.jsonl"
    _pipe(corpus, link)
    rc, _, err = _run(corpus, ["records", SID, "--subagent-lanes"])
    assert rc == errors.EXIT_NOTHING_READ and str(link) in err
    rc, _, err = _run(corpus, ["grep", "needle", "--voice", "subagent"])
    assert rc == errors.EXIT_OK and str(link) in err


# ── 2. a transcript nobody can read: a message and a code ────────────────────


@needs_modes
@pytest.mark.parametrize("command", ["records", "pauses", "answers", "condense"])
@pytest.mark.parametrize("where", ["file", "folder"])
def test_an_unreadable_session_is_a_message_and_exit_7(corpus, command, where):
    """Mutation: the ``OSError`` leaves ``main`` as a traceback, exit 1."""
    path = corpus / "projects" / SLUG / f"{SID}.jsonl"
    shut = path if where == "file" else path.parent
    mode = shut.stat().st_mode
    shut.chmod(0 if where == "file" else 0o444)
    try:
        rc, out, err = _run(corpus, [command, SID])
    finally:
        shut.chmod(mode)
    assert (rc, out) == (errors.EXIT_NOTHING_READ, "")
    assert "cannot read" in err and str(path.parent) in err and "Permission denied" in err


def test_an_error_that_names_no_file_is_not_dressed_up(corpus, monkeypatch):
    """Mutation: every ``OSError`` is caught, a closed pipe on stdout included,
    and reported as an unreadable transcript."""
    class Closed(io.StringIO):
        def write(self, _text: str) -> int:
            raise BrokenPipeError(32, "Broken pipe")

    with pytest.raises(BrokenPipeError):
        cli.main(["records", SID, "--projects-dir", str(corpus / "projects")],
                 stdout=Closed(), stderr=io.StringIO())


# ── 3. passed over in silence ────────────────────────────────────────────────


@needs_fifo
@pytest.mark.parametrize("command", ["sessions", "projects", "census", "coverage"])
def test_a_transcript_that_is_a_pipe_itself_is_named(corpus, command):
    """Mutation: only a LINK to a pipe is named. The pipe itself is neither a
    file nor a folder nor a link, and fell through every test."""
    pipe = corpus / "pipe"
    os.mkfifo(pipe)
    odd = corpus / "projects" / SLUG / "22222222-0000-4000-8000-000000000002.jsonl"
    os.rename(pipe, odd)
    os.symlink(odd, pipe)                       # where _run releases a blocked open
    rc, out, err = _run(corpus, [command])
    assert rc == errors.EXIT_OK and str(odd) in out + err
    assert "beyond the enumerated depth" not in out
    assert "link" not in (out + err).replace("dead link", "")


@needs_modes
def test_a_backup_folder_that_cannot_be_listed_is_named(corpus):
    """Mutation: only the preserve root itself is tried, so a project folder
    inside it that refuses hides the parent transcript it holds."""
    shut = corpus / "backup" / "-w-b"
    shut.mkdir(parents=True)
    (corpus / "backup" / "-w-c").mkdir()
    shut.chmod(0)
    try:
        rc, _, err = _run(corpus, ["sessions", "--preserved-root", str(corpus / "backup")])
        out = _run(corpus, ["sessions", "--json", "--preserved-root", str(corpus / "backup")])[1]
    finally:
        shut.chmod(0o755)
    assert rc == errors.EXIT_OK
    assert "WARN 1 folder in a preserve root could not be searched" in err and str(shut) in err
    assert json.loads(out)["warnings"]["unusable_preserve_roots"] == [
        {"path": str(shut), "reason": "Permission denied"}]


@needs_modes
def test_a_bad_link_in_a_backup_does_not_condemn_the_root(corpus):
    """Mutation: one entry that cannot be looked up ends the walk, so a root
    that works is called unsearchable and a shut folder after it goes unnamed.
    A link that loops, runs through a file or names what no folder can be called
    leads nowhere, and ``lost+found`` is the file system's own."""
    backup = corpus / "backup"
    hidden, shut, own = backup / "-w-hidden", backup / "-w-shut", backup / "lost+found"
    for d in (hidden / "inner", shut, own):
        d.mkdir(parents=True)
    (backup / "-a-loop").symlink_to(backup / "-a-loop")
    (backup / "-b-behind").symlink_to(hidden / "inner")
    (backup / "file.txt").write_text("x")
    (backup / "-a-through-a-file").symlink_to(backup / "file.txt" / "x")
    (backup / "-a-too-long").symlink_to("x" * 300)
    for d in (hidden, shut, own):
        d.chmod(0)
    try:
        out = _run(corpus, ["sessions", "--json", "--preserved-root", str(backup)])[1]
    finally:
        for d in (hidden, shut, own):
            d.chmod(0o755)
    rows = json.loads(out)["warnings"]["unusable_preserve_roots"]
    assert [r["path"] for r in rows] == [str(backup / "-b-behind"), str(hidden), str(shut)]


def test_a_backup_folder_that_fails_another_way_is_named(tmp_path, monkeypatch):
    """Mutation: every error but a refusal is dropped, so a link to a mount that
    went away is passed over in silence."""
    (tmp_path / "-w-gone").symlink_to(tmp_path / "mount")
    real = os.scandir

    class Entry:
        name, path = "-w-gone", str(tmp_path / "-w-gone")

        def is_dir(self) -> bool:
            raise OSError(errno.ESTALE, "Stale file handle", self.path)

    class Listing:
        def __enter__(self):
            return iter([Entry()])

        def __exit__(self, *_exc) -> None:
            return None

    monkeypatch.setattr(os, "scandir",
                        lambda p: Listing() if Path(p) == tmp_path else real(p))
    assert unusable_roots([tmp_path]) == ((tmp_path / "-w-gone", "Stale file handle"),)


def _queued(*texts: str) -> dict:
    return {**BASE, "type": "attachment", "attachment": {
        "type": "queued_command", "commandMode": "prompt", "origin": {"kind": "human"},
        "prompt": [_said(t) for t in texts]}}


def test_words_typed_beside_an_ide_block_are_the_users():
    """Mutation: the envelope test runs on the joined blocks, so a file open in
    the IDE turns a mid-turn message into machine text."""
    ide = "<ide_opened_file>sample.py</ide_opened_file>"
    rec = _queued(ide, "leave the sample file alone")
    assert mid_turn_text(rec) == "leave the sample file alone"
    assert classify(rec, lane=Lane.MAIN, trust_prompt_source=True) is Voice.HUMAN
    assert mid_turn_text(_queued(ide)) is None
    assert mid_turn_text(_queued("one ", "two")) == "one two"


@pytest.mark.parametrize("texts", [
    ("why does ", "<div>a</div> break?"),
    ("<ide_selection>x = 1</ide_selection>", "why does ", "<div>a</div> break?"),
])
def test_a_tag_the_user_typed_is_not_taken_for_an_ide_block(texts):
    """Mutation: every envelope-shaped block is left out, so typed words that
    open with a tag vanish without a word. Only the IDE's own blocks go."""
    assert mid_turn_text(_queued(*texts)) == "why does <div>a</div> break?"


@pytest.mark.parametrize("block", ["<task-notification>done</task-notification>",
                                   '<agent-message from="a">hi</agent-message>',
                                   "<system-reminder>sample</system-reminder>"])
def test_a_known_machine_block_is_never_the_users_words(block):
    """Mutations: only the IDE's blocks are left out, so a reminder after the
    typed words comes back as theirs; or machine text alone counts as typed."""
    assert mid_turn_text(_queued("leave it alone", block)) == "leave it alone"
    assert mid_turn_text(_queued("<ide_opened_file>a</ide_opened_file>", block)) is None


# ── 4. a prompt that opens with a paste is the user's ────────────────────────


def test_a_pasted_opener_is_not_envelope_drift(corpus):
    """Mutation: the drift alarm takes any ``<tag …>``. Claude Code wraps what
    the user pastes in ``<pasted_content id=…>``. An unknown tag still counts."""
    rows = [_user('<pasted_content id="ab12">\n/plan sample\n</pasted_content>',
                  promptSource="typed"), _asst(_said("ok"))]
    assert boundary.tag_shaped_human_prompts(rows, trust_prompt_source=True) == 0
    rows[0] = _user('<new_wrapper id="1">machine text</new_wrapper>', promptSource="typed")
    assert boundary.tag_shaped_human_prompts(rows, trust_prompt_source=True) == 1


@pytest.mark.parametrize("sent_by", [
    {"promptSource": "sdk"}, {}, {"promptSource": "typed", "origin": {"kind": "peer"}}])
def test_a_pasted_opener_nobody_typed_still_counts_as_drift(sent_by):
    """Mutation: the exemption asks for the tag alone. In a record the user did
    not type, the same opener is machine text in a prompt's place."""
    rec = _user('<pasted_content id="ab12">x</pasted_content>', **sent_by)
    trust = "promptSource" in sent_by
    assert boundary.tag_shaped_human_prompts([rec], trust_prompt_source=trust) == 1


def test_coverage_names_each_transcript_that_did_not_count_and_why(corpus):
    """Mutation: ``--json`` carries the counts alone, so nobody can find the files;
    or the text view gives no reason."""
    bad = _write(corpus / "projects" / SLUG / "33333333-0000-4000-8000-000000000003.jsonl",
                 {**BASE, "type": "brand-new-type"})
    rc, out, _ = _run(corpus, ["coverage", "--json"])
    lane = json.loads(out)["main"]
    assert rc == errors.EXIT_OK and lane["failures_total"] == 1
    [row] = lane["failures"]
    assert (row["path"], row["reason"], row["detail"]) == (
        str(bad), "unknown_record_type", "brand-new-type×1")
    out = _run(corpus, ["coverage"])[1]
    assert "main: 1 not parsed: unknown_record_type×1 (--json names each)\n" in out
    bad.unlink()
    assert "not parsed" not in _run(corpus, ["coverage"])[1]


# ── 5. a copy of a message is not the message ────────────────────────────────


def _copied_session(root: Path) -> Path:
    call = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "x"}}
    failed = {"type": "tool_result", "tool_use_id": "t1", "content": "no", "is_error": True}
    lost = {"type": "tool_use", "id": "t2", "name": "Read", "input": {}}
    kept = {"type": "tool_result", "tool_use_id": "t2", "content": "kept"}
    blob = "api-request-blob"
    return _write(root / "projects" / SLUG / "44444444-0000-4000-8000-000000000004.jsonl",
                  _user("go", promptSource="typed"), _asst(call), _user([failed]),
                  _asst(call, kind=blob), _user([{**failed, "content": "copy"}], kind=blob),
                  _asst(lost), _user([kept], kind=blob), _asst(_said("done")))


def test_copies_are_counted_nowhere(corpus):
    """Mutation: a call or a failed result in an ``api-request-blob`` record
    counts again."""
    path = _copied_session(corpus)
    [pause] = tallyhouse.pauses(path)
    assert (pause.tool_errors, pause.tool_calls) == (1, ["Bash", "Read"])
    assert tallyhouse.tool_errors(path) == tallyhouse.condense(path).tool_errors == 1
    rows = list(tallyhouse.records(path))
    assert [r.index for r in rows if r.tool_calls or r.tool_names] == [2, 6]
    assert [r.index for r in rows if r.tool_results] == [3]


def test_the_trace_lists_a_call_once_and_keeps_an_outcome_only_a_copy_holds(corpus):
    """Mutations: the copied call is a second event; a copied outcome replaces
    the call's own; or the copies are dropped outright, and a call whose result
    survives in a copy alone has none."""
    events = list(tallyhouse.tool_trace(_copied_session(corpus)))
    assert [(e.call.tool_use_id, e.record_index) for e in events] == [("t1", 2), ("t2", 6)]
    assert [(e.result.is_error, e.result.text) for e in events if e.result] == [
        (True, "no"), (False, "kept")]


# ── 6. the condense line runs as printed ─────────────────────────────────────


def _with_a_command_in_a_note(root: Path) -> None:
    note = {"type": "thinking", "thinking": "Please run `bash tmp_sample.sh` yourself.\n\n",
            "signature": ""}
    _write(root / "projects" / SLUG / f"{SID}.jsonl", _user("go", promptSource="typed"),
           {**_asst(note), "thinkingDisplay": "updates"}, _asst(_said("done")))


@pytest.mark.parametrize("flag", ["--projects-dir", "--state-dir", "--projects-yaml",
                                  "--preserved-root", "--corpus-map"])
def test_every_corpus_flag_survives_in_the_printed_line(tmp_path, monkeypatch, flag):
    """Mutations: a flag left out of the line, or printed apart from its value,
    so a relative path that starts with a dash reads as another flag."""
    monkeypatch.chdir(tmp_path)
    odd = tmp_path / "-odd"
    root = odd if flag == "--projects-dir" else tmp_path
    if flag == "--projects-dir":
        odd.mkdir()
    _with_a_command_in_a_note(root)
    value = {"--projects-dir": "-odd/projects", "--projects-yaml": "-roster.yaml",
             "--corpus-map": "-map.json"}.get(flag, "-dir")
    (tmp_path / "-roster.yaml").write_text("projects: []\n")
    (tmp_path / "-map.json").write_text('{"schema": "session_corpus_map/v1", "projects": []}')
    (tmp_path / "-dir").mkdir(exist_ok=True)
    given = [f"{flag}={value}"]
    if flag != "--projects-dir":
        given.append(f"--projects-dir={tmp_path / 'projects'}")
    out = io.StringIO()
    assert cli.main(["pauses", SID, *given], stdout=out, stderr=io.StringIO()) == 0
    [line] = [ln for ln in out.getvalue().splitlines() if ln.lstrip().startswith("~")]
    argv = shlex.split(line[line.index("tallyhouse condense "):])[1:]
    assert f"{flag}={value}" in argv
    shown = io.StringIO()
    assert cli.main(argv, stdout=shown, stderr=io.StringIO()) == 0
    assert "tmp_sample.sh" in shown.getvalue()


def test_a_session_path_that_starts_with_a_dash_works_as_printed(tmp_path, monkeypatch):
    """Mutation: the session is printed among the flags, not last after ``--``."""
    monkeypatch.chdir(tmp_path)
    _with_a_command_in_a_note(tmp_path)
    os.symlink(tmp_path / "projects" / SLUG, tmp_path / "-short")
    out = io.StringIO()
    assert cli.main(["pauses", "--", f"-short/{SID}.jsonl"], stdout=out, stderr=io.StringIO()) == 0
    [line] = [ln for ln in out.getvalue().splitlines() if ln.lstrip().startswith("~")]
    argv = shlex.split(line[line.index("tallyhouse condense "):])[1:]
    assert argv[-2:] == ["--", f"-short/{SID}.jsonl"]
    assert cli.main(argv, stdout=io.StringIO(), stderr=io.StringIO()) == 0


@pytest.mark.skipif(sys.platform != "linux", reason="needs a file name that is not UTF-8")
def test_a_folder_name_that_is_not_utf8_is_printed_not_raised(tmp_path):
    """Mutation: stdout stays strict, so a path Python holds as lone surrogates
    ends in ``UnicodeEncodeError``. The bytes printed are the folder's own."""
    root = Path(os.fsdecode(os.fsencode(tmp_path) + b"/caf\xe9"))
    root.mkdir()
    _with_a_command_in_a_note(root)
    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="utf-8")
    code = cli.main(["pauses", SID, "--projects-dir", str(root / "projects")],
                    stdout=out, stderr=io.StringIO())
    out.flush()
    assert code == 0 and b"caf\xe9/projects" in raw.getvalue()


# ── 7. the new record type is known, and pinned ──────────────────────────────


def test_a_declined_call_is_known_and_unvoiced(corpus):
    """Mutation: ``declined-call`` dropped from the known types, so ``census``
    reports drift; or voiced, though it holds the CLI's words only."""
    rec = {"type": "declined-call", "sessionId": SID, "call": {
        "id": "t1", "name": "WebFetch", "input": {}, "message": "denied"}}
    _write(corpus / "projects" / SLUG / f"{SID}.jsonl",
           _user("go", promptSource="typed"), _asst(_said("ok")), rec)
    assert classify(rec, lane=Lane.MAIN, trust_prompt_source=True) is None
    rc, out, _ = _run(corpus, ["census"])
    assert rc == errors.EXIT_OK and "no drift" in out
    manifest = json.loads((selftest.fixtures_dir() / selftest.MANIFEST_NAME).read_text("utf-8"))
    assert any("declined-call" in f["expect"].get("record_types", {})
               for f in manifest["fixtures"]), "no shipped transcript holds one"
