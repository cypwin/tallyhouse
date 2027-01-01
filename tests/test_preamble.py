"""What Claude did before the first prompt, for example after a slash command that
opened the session.

That work belongs to no pause; ``pauses`` names it beside the list. Each docstring
names the mutation its test catches.
"""
from __future__ import annotations

import io
import json
import shlex
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import accessors, boundary, errors
from tallyhouse.cli import main

SID = "55555555-0000-4000-8000-000000000005"
BASE = {"version": "2.1.354", "cwd": "/w/a"}


def _user(content: object, minute: int, **kw: object) -> dict:
    return {**BASE, "type": "user", "timestamp": f"2026-12-23T00:{minute:02d}:00Z",
            "message": {"role": "user", "content": content}, **kw}


def _asst(minute: int, *blocks: dict, **kw: object) -> dict:
    return {**BASE, "type": "assistant", "timestamp": f"2026-12-23T00:{minute:02d}:00Z",
            "message": {"role": "assistant", "content": list(blocks)}, **kw}


def _said(command: str) -> dict:
    return {"type": "text", "text": f"Please run:\n\n```bash\n{command}\n```\n"}


SLASH = _user("<command-message>plan</command-message>\n<command-name>/plan</command-name>", 0)
CALL = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}
FAILED = {"type": "tool_result", "tool_use_id": "t1", "content": "no", "is_error": True}
TYPED = _user("now the second part", 5, promptSource="typed")
OPENED_BY_SLASH = [SLASH, _asst(1, CALL), _user([FAILED], 2), _asst(3, _said("bash one.sh")),
                   TYPED, _asst(6, _said("bash two.sh"))]


def _write(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "projects" / "-w-a" / f"{SID}.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _cli(path: Path, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = main([*argv, "--projects-dir", str(path.parents[1])], stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def test_the_stretch_reads_like_a_pause_and_is_none_of_them(tmp_path):
    """Mutations: the stretch becomes pause 1, which renumbers every pause and
    changes every count built on them; or a field is left at its default;
    or its range runs into the first pause."""
    path = _write(tmp_path, OPENED_BY_SLASH)
    pre = tallyhouse.preamble(path)
    assert pre is not None
    assert (pre.index, pre.first_record_index, pre.end_record_index) == (0, 0, 4)
    assert (pre.trigger_kind, pre.state) == (boundary.SKILL_PREAMBLE, "closed")
    assert (pre.commands, pre.tool_calls, pre.tool_errors) == (["bash one.sh"], ["Bash"], 1)
    assert (pre.started_at, pre.ended_at) == ("2026-12-23T00:00:00Z", "2026-12-23T00:03:00Z")
    [only] = tallyhouse.pauses(path)
    assert (only.index, only.first_record_index, only.commands) == (1, 4, ["bash two.sh"])


@pytest.mark.parametrize("rows", [
    [TYPED, _asst(6, _said("bash two.sh"))],
    [SLASH, TYPED, _asst(6, _said("bash two.sh"))],
    [SLASH, _asst(1, _said("bash side.sh"), isSidechain=True), TYPED],
    [SLASH, _asst(1, _said("bash one.sh"))],
    [],
], ids=["starts typed", "nothing done", "a subagent's words", "no typed prompt", "empty file"])
def test_there_is_none_where_no_work_is_missing(tmp_path, rows):
    """Mutation: a stretch without a word of Claude's is reported, or work that
    already is a pause (a session with no typed prompt) is reported twice."""
    assert tallyhouse.preamble(_write(tmp_path, rows)) is None


def test_an_orphan_has_none(tmp_path):
    """Mutation: a missing transcript is opened, and the call raises."""
    root = tmp_path / "projects" / "-w-a" / SID / "subagents"
    root.mkdir(parents=True)
    (root / "agent-1.jsonl").write_text(json.dumps(_asst(1, _said("x"))) + "\n")
    assert tallyhouse.preamble(root.parent) is None


def test_work_without_any_user_record_before_the_prompt_still_shows(tmp_path):
    """Mutations: the stretch is looked for from its first user record, so a
    transcript that opens with Claude's work stays silent; or Claude's own words
    are given as the prompt."""
    pre = tallyhouse.preamble(_write(tmp_path, [_asst(1, _said("bash one.sh")), TYPED]))
    assert pre is not None and pre.commands == ["bash one.sh"]
    assert (pre.trigger_kind, pre.prompt) == (boundary.END_AWAITING, "")


def test_the_command_reads_the_transcript_no_more_often_than_before(tmp_path, monkeypatch):
    """Mutation: the stretch and the pauses are each parsed out of the file, so it
    is read once more."""
    path = _write(tmp_path, OPENED_BY_SLASH)
    real, loads = accessors._load_transcript, []
    monkeypatch.setattr(accessors, "_load_transcript", lambda p: loads.append(p) or real(p))
    assert _cli(path, "pauses", SID)[0] == errors.EXIT_OK
    assert len(loads) == 2                      # the WARN about the version, then the pauses


def test_the_opener_is_the_record_that_names_the_trigger(tmp_path):
    """Mutation: the prompt and start are read from the file's first record,
    which is bookkeeping in every recent transcript and holds neither."""
    pre = tallyhouse.preamble(_write(tmp_path, [{"type": "mode", "mode": "normal"},
                                                *OPENED_BY_SLASH]))
    assert pre is not None and "/plan</command-name>" in pre.prompt
    assert (pre.first_record_index, pre.started_at) == (0, "2026-12-23T00:00:00Z")


def test_the_list_of_commands_is_not_short(tmp_path):
    """Mutation: ``pauses --commands`` lists the pauses' commands alone."""
    rc, out, _ = _cli(_write(tmp_path, OPENED_BY_SLASH), "pauses", SID, "--commands")
    assert (rc, out) == (errors.EXIT_OK, "bash one.sh\nbash two.sh\n")


def test_the_text_view_names_the_stretch_first(tmp_path):
    """Mutation: the stretch is printed as an ordinary pause, or not at all."""
    path = _write(tmp_path, OPENED_BY_SLASH)
    rc, out, _ = _cli(path, "pauses", SID)
    lines = out.splitlines()
    assert rc == errors.EXIT_OK
    assert lines[0].startswith("  0  before the first prompt  cmds=1 next=0  ")
    assert lines[1] == "       $ bash one.sh"
    assert lines[2].startswith("  1  awaiting    human cmds=1 ")


def test_json_carries_it_beside_the_rows(tmp_path):
    """Mutation: it is put among ``rows``, so a caller that counts them counts
    one more; or a session without one lacks the key."""
    path = _write(tmp_path, OPENED_BY_SLASH)
    payload = json.loads(_cli(path, "pauses", SID, "--json")[1])
    assert [r["index"] for r in payload["rows"]] == [1]
    assert payload["preamble"]["index"] == 0
    assert payload["preamble"]["commands"] == ["bash one.sh"]
    assert payload["preamble"].keys() == payload["rows"][0].keys()
    path.write_text(json.dumps(TYPED) + "\n", encoding="utf-8")
    assert json.loads(_cli(path, "pauses", SID, "--json")[1])["preamble"] is None


def test_a_note_in_the_stretch_is_counted_and_its_line_shows_it(tmp_path):
    """Mutation: a command in a reworded note before the first prompt goes
    unmentioned; or the printed line names window 0, which ``condense`` refuses."""
    note = _asst(2, {"type": "thinking", "thinking": "Please run `bash tmp_note.sh` yourself.\n\n",
                     "signature": ""}, thinkingDisplay="updates")
    path = _write(tmp_path, [SLASH, _asst(1, CALL), note, TYPED, _asst(6, _said("bash two.sh"))])
    pre = tallyhouse.preamble(path)
    assert pre is not None and pre.notes_with_commands == 1
    assert "NOTE 1 progress note holds a command" in _cli(path, "pauses", SID, "--commands")[2]
    [line] = [ln for ln in _cli(path, "pauses", SID)[1].splitlines() if ln.startswith("       ~")]
    shown = io.StringIO()
    argv = shlex.split(line[line.index("tallyhouse condense "):])[1:]
    assert main(argv, stdout=shown, stderr=io.StringIO()) == errors.EXIT_OK
    assert "tmp_note.sh" in shown.getvalue()


def test_the_range_is_what_condense_calls_its_preamble(tmp_path):
    """Mutation: the two disagree about where the first pause starts."""
    path = _write(tmp_path, OPENED_BY_SLASH)
    pre = tallyhouse.preamble(path)
    text = tallyhouse.condense(path, assistant="all").text
    assert pre is not None and "[0] PREAMBLE (4 records)" in text
    assert text.index("bash one.sh") < text.index("[1] ")
