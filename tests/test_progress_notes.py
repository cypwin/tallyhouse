"""What Claude says between tool calls.

With Claude Fable 5, 5.1 and 5.2 and with Opus and Sonnet 5.5 and 5.6, a remark
longer than a sentence or two that Claude makes before a tool call can come back
as a ``thinking`` block holding a SHORTER REWRITE of it. That is a progress note: Claude's words to the user,
not its private reasoning, and not word for word. These tests pin three rules:

* a note is told from reasoning by two signs (the record's ``thinkingDisplay``
  and the word in the block's signature), never by "it has text": older models
  stored real reasoning as text;
* ``grep`` and ``condense`` show a note, always labelled as reworded;
* nothing lifts a command, a deferral or a rider out of one, and reasoning
  stays as hidden as it was.

The record shapes are those of CLI 2.1.354 with Opus 5.6 and of the older CLIs named
below; every text is invented. Two shapes come from the API's documentation:
``thinkingDisplay: "summarized"``, and two signs that disagree. Each
test's docstring names the mutation it catches.
"""
from __future__ import annotations

import base64
import io
import json
import shlex
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import Tally, Voice, boundary, condense, errors, extract, selftest
from tallyhouse import search as search_mod
from tallyhouse.census import census
from tallyhouse.cli import main
from tallyhouse.config import config as make_config
from tallyhouse.coverage import coverage
from tallyhouse.voice import Lane

SID = "44444444-4444-4444-8444-444444444444"
DAY = "2026-12-22T10:"
BOTH = ("main", "subagent")

NOTE_1 = "The sample index is stale, so I'm rebuilding it before the second check."
NOTE_2 = "Both checks agree now. Next I'm reading the walrus ledger."
SHORT = "Checking the sample drafts."
CLOSING = "Done: the sample index is fresh."
REASONING = "The user probably wants the okapi path; weigh it against the others."


# ── shapes ───────────────────────────────────────────────────────────────────


def _sig(word: str | None, *, deep: int = 0, lead: bytes = b"") -> str:
    """A block signature: a few numbered fields, then the kind of block as a
    length-prefixed word. The word starts at byte 15 or 16, or after the model's
    name at byte 96 to 114: ``deep`` places it there.
    ``None`` writes no word at all, as models did up to CLI 2.1.144. The
    rest is filler."""
    lead = lead or bytes.fromhex("080412a3080a1108241802380142")
    if deep:
        name = b"2\x0eclaude-fable-58\x01B"
        lead = bytes.fromhex("080212bf040aa80108111802")
        lead += b"\xaa" * (deep - 1 - len(lead) - len(name)) + name
    kind = bytes([len(word)]) + word.encode("ascii") if word else b""
    return base64.b64encode(lead + kind + b"\x12\x0c" + b"\xff" * 60).decode("ascii")


def _thinking(text: object, word: str | None = "narration", *, deep: int = 0) -> dict:
    return {"type": "thinking", "thinking": text, "signature": _sig(word, deep=deep)}


def _asst(*blocks: dict, ts: str = DAY + "00:00.000Z", version: str | None = "2.1.354",
          display: object = None, **kw: object) -> dict:
    rec: dict = {"type": "assistant", "timestamp": ts, "sessionId": SID, "isSidechain": False,
                 "message": {"role": "assistant", "type": "message", "model": "claude-opus-5-6",
                             "content": list(blocks)}, **kw}
    if version is not None:
        rec["version"] = version
    if display is not None:
        rec["thinkingDisplay"] = display
    return rec


def _note(text: str, ts: str = DAY + "00:00.000Z", **kw: object) -> dict:
    """A note as Claude Code writes it: its own record, and a blank line the
    API ends the text with."""
    return _asst(_thinking(text + "\n\n"), ts=ts, display="updates", **kw)


def _call(n: int, ts: str) -> dict:
    return _asst({"type": "tool_use", "id": f"toolu_{n}", "name": "Bash",
                  "input": {"command": "ls"}}, ts=ts)


def _result(n: int, ts: str) -> dict:
    return {"type": "user", "timestamp": ts, "sessionId": SID, "version": "2.1.354",
            "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"toolu_{n}", "content": "ok"}]}}


def _typed(text: str, ts: str) -> dict:
    return {"type": "user", "timestamp": ts, "sessionId": SID, "version": "2.1.354",
            "promptSource": "typed", "origin": {"kind": "human"}, "cwd": "/work/sample",
            "message": {"role": "user", "content": text}}


def _session() -> list[dict]:
    """One prompt answered over three tool calls. 1-based record numbers."""
    return [
        _typed("please check the sample index", DAY + "00:01.000Z"),               # 1
        _asst(_thinking("", "thinking"), ts=DAY + "00:02.000Z", display="updates"),  # 2
        _note(NOTE_1, DAY + "00:03.000Z"),                                         # 3
        _call(1, DAY + "00:04.000Z"), _result(1, DAY + "00:05.000Z"),              # 4, 5
        _asst({"type": "text", "text": SHORT}, ts=DAY + "00:06.000Z"),             # 6
        _call(2, DAY + "00:07.000Z"), _result(2, DAY + "00:08.000Z"),              # 7, 8
        _note(NOTE_2, DAY + "00:09.000Z"),                                         # 9
        _call(3, DAY + "00:10.000Z"), _result(3, DAY + "00:11.000Z"),              # 10, 11
        _asst({"type": "text", "text": CLOSING}, ts=DAY + "00:12.000Z"),           # 12
    ]


def _old_reasoning(text: str = REASONING, *, version: str = "2.1.119") -> dict:
    """Reasoning as older models stored it: text, no kind in the signature,
    and no ``thinkingDisplay`` on the record."""
    return _asst(_thinking(text, None), version=version)


def _write(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _corpus(tmp_path: Path, rows: list[dict], side: list[dict] | None = None):
    slug = tmp_path / "projects" / "-work-sample"
    _write(slug / f"{SID}.jsonl", rows)
    if side is not None:
        _write(slug / SID / "subagents" / "agent-abc.jsonl", side)
    return make_config(projects_dir=tmp_path / "projects", state_dir=tmp_path / "state",
                       projects_yaml=tmp_path / "state" / "projects.yaml")


def _cli(cfg, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = main([*argv, "--projects-dir", str(cfg.projects_dir),
               "--state-dir", str(cfg.state_dir)], stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def _record(rec: dict, tmp_path: Path) -> tallyhouse.Record:
    path = _write(tmp_path / "one" / f"{SID}.jsonl", [_typed("go", DAY + "00:00.000Z"), rec])
    return list(tallyhouse.records(path))[1]


# ── 1. a note is told from reasoning ─────────────────────────────────────────


def test_a_note_is_a_note_and_neither_text_nor_reasoning(tmp_path):
    """Catches a note folded into ``Record.text`` (it would be quoted as exact
    words) or left in ``Record.thinking`` (it would stay hidden as reasoning).
    The blank line the API ends a note with is not part of it."""
    rec = _record(_note(NOTE_1), tmp_path)
    assert rec.note == NOTE_1
    assert rec.text == ""
    assert rec.thinking == ""
    assert rec.voice is Voice.ASSISTANT


@pytest.mark.parametrize("deep", [0, 98, 114], ids=["byte-15", "byte-98", "byte-114"])
def test_an_older_note_is_known_by_its_signature_alone(tmp_path, deep):
    """Notes from before CLI 2.1.302 have no ``thinkingDisplay``. Catches reading only
    the newer field, and a signature head cut too short to reach a word at byte 114."""
    block = _thinking(NOTE_1, deep=deep)
    raw = base64.b64decode(block["signature"])
    assert raw.index(b"narration") == (deep or 15), "the shape this test is about"
    rec = _record(_asst(block, version="2.1.251"), tmp_path)
    assert rec.note == NOTE_1
    assert rec.thinking == ""


@pytest.mark.parametrize("signature", [None, 5, "", "%%% not base64 %%%", "é", _sig("prose")])
def test_the_display_field_alone_is_enough(tmp_path, signature):
    """Under ``updates`` the API documents that any thinking text is a progress
    update, so an unreadable or renamed signature word must not hide it.
    Catches a rule that rests on the undocumented word alone."""
    block = {"type": "thinking", "thinking": NOTE_1, "signature": signature}
    rec = _record(_asst(block, display="updates"), tmp_path)
    assert rec.note == NOTE_1
    assert rec.thinking == ""


@pytest.mark.parametrize(("word", "version", "display"), [
    (None, "2.1.119", None),                 # up to CLI 2.1.144: no word at all
    ("thinking", "2.1.186", None),           # later models: marked as reasoning
    ("thinking", "2.1.354", "summarized"),   # the user turned summaries on
])
def test_reasoning_that_holds_text_stays_reasoning(tmp_path, word, version, display):
    """Catches "a thinking block with text is a note": older models stored
    reasoning as text. Reasoning is never shown."""
    rec = _record(_asst(_thinking(REASONING, word), version=version, display=display), tmp_path)
    assert rec.note == ""
    assert rec.thinking == REASONING


def test_the_word_counts_only_as_a_field_of_its_own(tmp_path):
    """The signature is a list of length-prefixed fields, and a model's name is
    one of them. Catches the word found inside another field: a block signed
    ``thinking`` by a model named after narration is still reasoning."""
    lead = bytes.fromhex("080212bf040a") + b"2\x10claude-narration8\x01B"
    block = {"type": "thinking", "thinking": REASONING, "signature": _sig("thinking", lead=lead)}
    rec = _record(_asst(block, version="2.1.300"), tmp_path)
    assert (rec.note, rec.thinking) == ("", REASONING)


def test_signs_that_disagree_show_nothing_and_are_counted(tmp_path):
    """``updates`` says note, the signature says reasoning, and
    nobody can tell which is right. Catches either sign winning in silence:
    shown as a note it could put reasoning in Claude's mouth, filed as
    reasoning it could hide a note."""
    odd = _asst(_thinking("the okapi path", "thinking"), display="updates")
    cfg = _corpus(tmp_path, [*_session(), odd])
    rec = _record(odd, tmp_path)
    assert (rec.note, rec.thinking) == ("", "the okapi path")
    assert tallyhouse.grep("okapi", voices=list(Voice), config=cfg).hits == ()
    assert coverage(config=cfg).main.unplaced_thinking == 1


def _blob(rec: dict) -> dict:
    """The copy of an assistant message that CLI 2.1.302 and later keep in an
    ``api-request-blob`` record."""
    return {"type": "api-request-blob", "sessionId": SID, "hash": "0" * 64,
            "message": rec["message"], "version": "2.1.354", "thinkingDisplay": "updates"}


def test_a_copy_of_a_note_is_not_a_second_note(tmp_path):
    """Catches the copies counted, listed or searched as if Claude had spoken
    twice, and their empty or unplaced blocks counted as well."""
    odd = _asst(_thinking(NOTE_1, None))
    lost = _asst(_thinking("", deep=98))
    rows = [*_session(), *(_blob(r) for r in (_session()[2], odd, lost))]
    cfg = _corpus(tmp_path, rows, rows)
    path = cfg.projects_dir / "-work-sample" / f"{SID}.jsonl"
    assert [r.index for r in tallyhouse.records(path) if r.note] == [3, 9]
    assert [r.index for r in tallyhouse.records(path) if r.thinking] == []
    cov = coverage(config=cfg, lanes=BOTH)
    for lane in (cov.main, cov.subagent):
        assert (lane.notes, lane.notes_without_text, lane.unplaced_thinking) == (2, 0, 0)
    c = condense(path)
    assert (c.notes.elided_records, c.notes_without_text) == (2, 0)
    assert "stored without text" not in c.text
    facts = selftest.facts(path)
    assert (facts["notes"], facts["notes_without_text"], facts["unplaced_thinking"]) == (2, 0, 0)
    report = selftest.accessor_parity(path)
    assert (report.notes, report.ok) == (2, True)


def test_a_note_among_summaries_is_still_a_note(tmp_path):
    """Under ``summarized`` notes and reasoning both hold text, in one record
    here, and only the signature tells them apart. Catches a rule that trusts
    the display field to rule a note OUT."""
    rec = _record(_asst(_thinking(REASONING, "thinking"), _thinking(NOTE_1),
                        display="summarized"), tmp_path)
    assert rec.note == NOTE_1
    assert rec.thinking == REASONING


@pytest.mark.parametrize("block", [
    {"type": "thinking", "thinking": 5, "signature": _sig("narration")},
    {"type": "thinking", "thinking": None, "signature": ["x"]},
    {"type": "thinking"},
    {"type": "thinking", "thinking": " \n", "signature": _sig("narration")},
])
@pytest.mark.parametrize("display", ["updates", ["updates"], None])
def test_a_malformed_block_holds_no_note_and_raises_nothing(tmp_path, block, display):
    """Catches a reader that trusts a field's type, or shows a blank note."""
    rec = _record(_asst(block, display=display), tmp_path)
    assert rec.note == ""
    assert rec.thinking.strip() == ""


def test_two_notes_in_one_record_are_kept_apart(tmp_path):
    """Catches a join without a line break: words of two notes would run
    together, and grep's byte prefilter could then miss a match it made up."""
    rec = _record(_asst(_thinking(NOTE_1 + "\n\n"), _thinking(NOTE_2), display="updates"), tmp_path)
    assert rec.note == f"{NOTE_1}\n{NOTE_2}"


# ── 2. grep finds a note and says it is reworded ─────────────────────────────


def test_grep_finds_a_note_under_the_voice_that_said_it(tmp_path):
    """Catches grep reading ``Record.text`` alone, which holds no note, and offsets
    taken from another text."""
    cfg = _corpus(tmp_path, _session())
    res = tallyhouse.grep("walrus", voices=Voice.ASSISTANT, config=cfg)
    (hit,) = res.hits
    assert (hit.field, hit.voice, hit.record_index) == ("note", Voice.ASSISTANT, 9)
    assert NOTE_2[hit.match_start:hit.match_end] == "walrus"
    assert hit.span == NOTE_2[hit.span_start:hit.span_end]
    assert hit.text_chars == len(NOTE_2)


def test_grep_keeps_a_note_out_of_the_other_voices(tmp_path):
    """Catches a note searched whatever voice was asked for: the default search
    is for the user's own words."""
    cfg = _corpus(tmp_path, _session())
    others = [v for v in Voice if v is not Voice.ASSISTANT]
    assert tallyhouse.grep("walrus", config=cfg).hits == ()
    assert tallyhouse.grep("walrus", voices=others, config=cfg).hits == ()


def test_grep_never_searches_reasoning(tmp_path):
    """Catches ``thinking`` searched along with notes. All voices are asked
    for, and a regex (no byte prefilter) as well as a plain word."""
    cfg = _corpus(tmp_path, [*_session(), _old_reasoning(),
                             _asst(_thinking(REASONING, "thinking"), display="summarized")])
    for pattern in ("okapi", "okap[i]"):
        assert tallyhouse.grep(pattern, voices=list(Voice), config=cfg).hits == ()


def test_grep_finds_a_subagents_note(tmp_path):
    """Catches notes read on the main lane only."""
    side = [_typed("scout the sample ledger", DAY + "00:01.000Z"), _note(NOTE_2)]
    cfg = _corpus(tmp_path, _session()[:1], side)
    (hit,) = tallyhouse.grep("walrus", voices=Voice.SUBAGENT, config=cfg).hits
    assert (hit.field, hit.voice, hit.lane) == ("note", Voice.SUBAGENT, Lane.SIDECHAIN)


def test_grep_reports_exact_words_before_reworded_ones(tmp_path):
    """One record with both: a match in its text is reported from the text, a
    match only in its note from the note. Catches the note shadowing text."""
    both = _asst(_thinking("walrus and heron"), {"type": "text", "text": "heron only"},
                 display="updates")
    cfg = _corpus(tmp_path, [_typed("go", DAY + "00:00.000Z"), both])

    def field(pattern: str) -> list[str]:
        return [h.field for h in tallyhouse.grep(pattern, voices="assistant", config=cfg).hits]

    assert field("heron") == ["text"]
    assert field("walrus") == ["note"]


def test_the_byte_prefilter_and_the_parse_agree_on_notes(tmp_path, monkeypatch):
    """A plain word skips files by their bytes, so a match that exists only
    where two notes meet would be found by the parse and missed by the bytes.
    Catches notes joined without a line break (a plain pattern holds none)."""
    cfg = _corpus(tmp_path, [_typed("go", DAY + "00:00.000Z"),
                             _asst(_thinking("a wal"), _thinking("rus here"), display="updates")])
    fast = tallyhouse.grep("walrus", voices="assistant", config=cfg).hits
    monkeypatch.setattr(search_mod, "_prefilter", lambda *a, **kw: None)
    slow = tallyhouse.grep("walrus", voices="assistant", config=cfg).hits
    assert fast == slow == ()
    assert len(tallyhouse.grep("rus here", voices="assistant", config=cfg).hits) == 1


@pytest.mark.parametrize("pattern", ["zebra", "zebr[a]"], ids=["by-bytes", "parsed"])
def test_grep_says_when_notes_could_not_be_searched(tmp_path, pattern):
    """A "no" says what it does not cover: some notes were stored without
    their text. Catches the
    count missing from the result, the JSON or the tally, and a plain word (its
    files are skipped by their bytes) counting differently from a regex."""
    lost = _asst(_thinking("", deep=98), version="2.1.201")
    cfg = _corpus(tmp_path, [*_session(), lost, lost, lost, _blob(lost)], [*_session(), lost])
    res = tallyhouse.grep(pattern, voices="assistant", config=cfg)
    assert (res.hits, res.sessions_scanned, res.notes_without_text) == ((), 1, 3)
    assert tallyhouse.grep(pattern, voices="subagent", config=cfg).notes_without_text == 1
    assert tallyhouse.grep(pattern, voices=list(Voice), config=cfg).notes_without_text == 4
    assert tallyhouse.grep(pattern, config=cfg).notes_without_text == 0, "the human voice has none"
    _rc, _out, err = _cli(cfg, "grep", pattern, "--voice", "assistant")
    assert "NOTE 3 progress notes were stored without their text" in err
    _rc, out, _err = _cli(cfg, "grep", pattern, "--voice", "assistant", "--json")
    assert json.loads(out)["notes_without_text"] == 3
    _rc, _out, err = _cli(cfg, "grep", pattern)
    assert "progress note" not in err


@pytest.mark.parametrize("where", ["main", "side"])
def test_one_file_that_can_match_is_enough(tmp_path, where):
    """With Claude's voices asked for, grep reads every file of a session to
    count its empty notes, also after one of them could match. Catches the last
    file read deciding for all: a match in another file would be a silent 0."""
    plain = [r for r in _session() if "walrus" not in json.dumps(r)]
    cfg = _corpus(tmp_path, _session() if where == "main" else plain,
                  _session() if where == "side" else plain)
    res = tallyhouse.grep("walrus", voices=("assistant", "subagent"), config=cfg)
    assert [h.lane for h in res.hits] == [Lane.MAIN if where == "main" else Lane.SIDECHAIN]


def test_an_empty_sidechain_note_counts_for_the_subagent_voice(tmp_path):
    """Old CLIs kept a Task's records inside the main file. Catches its notes
    booked to Claude's own voice, whichever voice was asked for."""
    lost = _asst(_thinking("", deep=98), version="2.1.201", isSidechain=True)
    cfg = _corpus(tmp_path, [*_session(), lost])
    assert tallyhouse.grep("zebra", voices="assistant", config=cfg).notes_without_text == 0
    assert tallyhouse.grep("zebra", voices="subagent", config=cfg).notes_without_text == 1


def test_grep_counts_unsearchable_notes_inside_its_own_scope(tmp_path):
    """Catches notes counted that the search was never asked about: older than
    ``since``, or in a session that matched nothing because it was skipped."""
    lost = _asst(_thinking("", deep=98), version="2.1.201", ts="2026-07-01T10:00:00.000Z")
    fresh = _asst(_thinking("", deep=98), version="2.1.201", ts="2026-12-22T11:00:00.000Z")
    cfg = _corpus(tmp_path, [*_session(), lost, fresh])
    res = tallyhouse.grep("walrus", voices="assistant", since="2026-12-01", config=cfg)
    assert (len(res.hits), res.notes_without_text) == (1, 1)


@pytest.mark.parametrize("offset", [15, 16, 17], ids=["mod-0", "mod-1", "mod-2"])
def test_the_byte_check_for_notes_misses_no_alignment(offset):
    """base64 spells the word three ways, depending on where it starts. grep
    skips a file's lines unless one of the three is there. Catches a spelling
    left out, or cut to include a neighbouring byte."""
    for filler in (b"\x00", b"\xff", b"A"):
        sig = base64.b64encode(filler * (offset - 1) + b"\x09narration" + filler * 40)
        assert any(m in sig for m in search_mod._NOTE_MARKS)
    assert not any(m in base64.b64encode(b"\x08thinking" * 9) for m in search_mod._NOTE_MARKS)


@pytest.mark.parametrize("end", ["\n", "\r\n", "\r"], ids=["lf", "crlf", "cr"])
@pytest.mark.parametrize("compact", [True, False], ids=["compact", "spaced"])
def test_the_byte_check_reads_what_the_parser_reads(end, compact):
    """grep counts empty notes from a file's bytes and must agree with a parse
    of every line. Catches a line cut wrongly, a second block or line missed,
    a key order or spacing it did not expect, and a last line without an end."""
    swapped = {"type": "thinking", "signature": _sig("narration", deep=97), "thinking": ""}
    rows = [{"type": "user", "message": {"role": "user", "content": '"signature" in words'}},
            _note(NOTE_1), _asst(_thinking("", "thinking"), _thinking("")), _call(1, DAY),
            _asst(_thinking("", deep=114), _thinking("", deep=96)), _asst(swapped)]
    sep = (",", ":") if compact else (", ", ": ")
    raw = end.join(json.dumps(r, separators=sep) for r in rows).encode("utf-8")
    want = sum(boundary.unstored_notes(r) for r in rows)
    got = search_mod._unsearchable_notes(raw, sidefile=False, want=(Voice.ASSISTANT,), since=None)
    assert got == want == 4


def test_grep_output_says_a_note_is_reworded(tmp_path):
    """Catches a note printed like a reply: a reader would quote it as Claude's
    exact words."""
    cfg = _corpus(tmp_path, _session())
    rc, out, _err = _cli(cfg, "grep", "walrus|sample drafts", "--voice", "assistant")
    assert rc == errors.EXIT_OK
    exact, note = out.splitlines()
    assert "assistant (note, reworded) " in note and "walrus ledger" in note
    assert "reworded" not in exact and "Checking the sample drafts" in exact
    _rc, out, _err = _cli(cfg, "grep", "walrus", "--voice", "assistant", "--json")
    assert [r["field"] for r in json.loads(out)["rows"]] == ["note"]


# ── 3. condense counts notes, and shows them on request ──────────────────────


def _lines(text: str, word: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if word in ln]


def test_condense_counts_notes_apart_from_exact_narration(tmp_path):
    """Catches notes left out silently, or added to the ``narration`` pointer,
    which stands for word-for-word text."""
    c = condense(_write(tmp_path / f"{SID}.jsonl", _session()))
    size = len(NOTE_1) + len(NOTE_2)
    assert _lines(c.text, "notes×") == [f"notes×2 {size} chars elided (reworded)"]
    assert _lines(c.text, "narration×") == [f"narration×1 {len(SHORT)} chars elided"]
    assert NOTE_1 not in c.text and NOTE_2 not in c.text
    assert c.notes == Tally(0, 0, 2, size)


def test_condense_all_shows_notes_in_place_and_labelled(tmp_path):
    """Catches a note rendered without its label, out of file order, or still
    counted as left out."""
    c = condense(_write(tmp_path / f"{SID}.jsonl", _session()), assistant="all")
    said = [ln for ln in _lines(c.text, "CLAUDE") if ln]
    n1, n2 = len(NOTE_1), len(NOTE_2)
    assert said == [
        f"CLAUDE (note, reworded, {n1}/{n1} chars): {NOTE_1}",
        f"CLAUDE ({len(SHORT)}/{len(SHORT)} chars): {SHORT}",
        f"CLAUDE (note, reworded, {n2}/{n2} chars): {NOTE_2}",
        f"CLAUDE (closing, {len(CLOSING)}/{len(CLOSING)} chars): {CLOSING}",
    ]
    assert "notes×" not in c.text
    assert c.notes == Tally(2, n1 + n2, 0, 0)


@pytest.mark.parametrize("mode", ["closing", "all"])
def test_condense_never_shows_reasoning(tmp_path, mode):
    """Reasoning is never shown, in both modes and also when it sits
    beside a note. Catches a span built from every thinking block."""
    rows = _session()
    rows[2] = _asst(_thinking(REASONING, "thinking"), _thinking(NOTE_1), display="summarized")
    rows.insert(3, _old_reasoning())
    c = condense(_write(tmp_path / f"{SID}.jsonl", rows), assistant=mode)
    assert "okapi" not in c.text


@pytest.mark.parametrize("mode", ["closing", "all"])
@pytest.mark.parametrize("budget", [None, 1100, 800, 640])
def test_notes_do_not_disturb_the_voice_census(tmp_path, mode, budget):
    """``census`` counts ``Record.text``; ``notes`` counts notes. Catches a
    shown note booked to its record in the census (its text is 0 chars long,
    so ``elided`` went negative), and notes missing from the tally once a
    budget clips or drops them."""
    path = _write(tmp_path / f"{SID}.jsonl", [
        r for k in range(4) for r in _session()])
    c = condense(path, assistant=mode, budget_chars=budget)
    total: dict[str, int] = {}
    for r in tallyhouse.records(path):
        if r.voice is not None:
            total[r.voice.value] = total.get(r.voice.value, 0) + len(r.text)
    for voice, t in c.census.items():
        assert min(t.emitted_records, t.emitted_chars, t.elided_records, t.elided_chars) >= 0
        assert t.emitted_chars + t.elided_chars == total.get(voice, 0), voice
    assert c.notes.emitted_records + c.notes.elided_records == 8
    assert c.notes.emitted_chars + c.notes.elided_chars == 4 * (len(NOTE_1) + len(NOTE_2))
    if budget is not None:
        assert c.chars <= budget


def test_the_note_tally_covers_the_lane_whatever_the_window(tmp_path):
    """The tally covers the whole lane, like the census. Catches one that covers
    only the pauses rendered."""
    path = _write(tmp_path / f"{SID}.jsonl", [r for _ in range(3) for r in _session()])
    c = condense(path, window=(2, 2), assistant="all")
    size = len(NOTE_1) + len(NOTE_2)
    assert c.text.count("CLAUDE (note, reworded") == 2
    assert c.notes == Tally(2, size, 4, 2 * size)


def test_a_sidechain_note_is_tallied_and_left_to_the_sidechain_pointer(tmp_path):
    """Old CLIs kept a Task's records inside the main file. Such a record is
    never rendered, only counted in ``sidechain×N``. Catches its note claimed
    as one of the pause's own, or missing from the tally."""
    rows = _session()
    rows.insert(3, _note(NOTE_2, DAY + "00:03.500Z", isSidechain=True))
    c = condense(_write(tmp_path / f"{SID}.jsonl", rows), assistant="all")
    assert "sidechain×1" in c.text
    assert c.text.count("CLAUDE (note, reworded") == 2
    assert (c.notes.emitted_records, c.notes.elided_records) == (2, 1)
    lost = _asst(_thinking("", deep=98), isSidechain=True)
    c = condense(_write(tmp_path / f"{SID}.jsonl", [*_session(), lost]))
    assert "stored without text" not in c.text and c.notes_without_text == 1


@pytest.mark.parametrize("mode", ["closing", "all"])
def test_condense_says_when_a_notes_text_was_never_stored(tmp_path, mode):
    """Some notes were stored without their text.
    Catches a note nobody can read any more vanishing without a word."""
    rows = _session()
    lost = _asst(_thinking("", deep=98), version="2.1.201")
    c = condense(_write(tmp_path / f"{SID}.jsonl", [*rows[:3], lost, lost, *rows[3:]]),
                 assistant=mode)
    assert "notes×2 stored without text" in [ln.strip() for ln in c.text.splitlines()]
    assert c.notes_without_text == 2
    assert c.notes.emitted_records + c.notes.elided_records == 2


def test_condense_counts_the_notes_of_an_orphans_agents(tmp_path):
    """An orphan tree has agent files only. Catches notes counted for a main
    transcript and not for the agents of a lost one."""
    root = tmp_path / "proj" / SID
    lost = _asst(_thinking("", deep=98), version="2.1.201")
    _write(root / "subagents" / "agent-abc.jsonl", [
        _typed("scout the sample ledger", DAY + "00:01.000Z"), _note(NOTE_1), lost,
        _call(1, DAY + "00:02.000Z"), _result(1, DAY + "00:03.000Z"),
        _asst({"type": "text", "text": "STATUS: DONE\nAll read."}, ts=DAY + "00:04.000Z")])
    c = condense(root)
    assert c.orphan
    assert _lines(c.text, "notes×") == [f"notes×1 {len(NOTE_1)} chars elided (reworded)",
                                        "notes×1 stored without text"]
    assert (c.notes, c.notes_without_text) == (Tally(0, 0, 1, len(NOTE_1)), 1)


def test_condense_json_carries_the_note_counts(tmp_path):
    """Catches the counts dropped from the machine-readable output."""
    cfg = _corpus(tmp_path, _session())
    _rc, out, _err = _cli(cfg, "condense", SID, "--json", "--assistant", "all")
    payload = json.loads(out)
    assert payload["notes"]["emitted_records"] == 2
    assert payload["notes_without_text"] == 0


# ── 4. nothing is lifted out of a note ───────────────────────────────────────


def test_no_command_or_deferral_is_lifted_out_of_a_note(tmp_path):
    """A note is a rewrite, so a command in it is not exact. Most only mention
    one ("a hook refused `git add`"), but some ask the user to run it: the
    next test is about those. Catches notes fed to the extraction layer, or
    counted as a pause's prose."""
    trap = ("A hook refused it, so run this next:\n```bash\npython -m sample_fix --all\n```\n"
            "»next: read the sample ledger. Still to do: the drafts.")
    rows = _session()
    rows[8] = _note(trap)
    (p,) = tallyhouse.pauses(_write(tmp_path / f"{SID}.jsonl", rows))
    assert p.commands == []
    assert p.next_steps == []
    assert "sample_fix" not in p.body_text + p.final_text
    assert p.final_text == CLOSING


def test_pauses_says_when_a_note_holds_a_command(tmp_path):
    """Some notes that hold a command ask the user to run
    it, and may be the only place it is given. Catches
    ``pauses`` giving a short list of commands without a word. Nothing is
    lifted: the line says how many notes to go and read."""
    rows = [*_session(), *_session()]
    rows[8] = _note("The script is ready, so please run `bash deploy_1.sh` yourself.")
    rows[20] = _note("A hook refused `git add -A`; I'm adding the files by name.")
    cfg = _corpus(tmp_path, rows)
    first, second = tallyhouse.pauses(cfg.projects_dir / "-work-sample" / f"{SID}.jsonl")
    assert (first.commands, second.commands) == ([], [])
    assert (first.notes_with_commands, second.notes_with_commands) == (1, 1)
    _rc, out, _err = _cli(cfg, "pauses", SID)
    assert out.count("~ 1 progress note holds a command, reworded and not listed: "
                     "tallyhouse condense --window ") == 2
    assert "deploy_1" not in out
    _rc, out, err = _cli(cfg, "pauses", "--commands", SID)
    assert out == ""
    assert "NOTE 2 progress notes hold a command, reworded and not listed" in err
    _rc, out, _err = _cli(cfg, "pauses", SID, "--json")
    assert [r["notes_with_commands"] for r in json.loads(out)["rows"]] == [1, 1]


@pytest.mark.parametrize("by", ["id", "path"])
def test_the_printed_condense_line_shows_the_note_it_promises(tmp_path, by):
    """Runs both printed lines as they are printed. Catches the wrong pause
    number, an argument left unquoted (the folder's name holds a space), and
    the folder options dropped, without which the session is not found."""
    rows = [*_session(), *_session()]
    rows[20] = _note("The script is ready, so please run `bash deploy_2.sh` yourself.")
    cfg = _corpus(tmp_path / "sample folder", rows)
    session = SID if by == "id" else str(cfg.projects_dir / "-work-sample" / f"{SID}.jsonl")
    _rc, out, _err = _cli(cfg, "pauses", session)
    (under_the_pause,) = [ln for ln in out.splitlines() if ln.strip().startswith("~")]
    _rc, _out, err = _cli(cfg, "pauses", "--commands", session)
    (on_stderr,) = [ln for ln in err.splitlines() if ln.startswith("NOTE")]
    for printed in (under_the_pause, on_stderr):
        shown = io.StringIO()
        argv = shlex.split(printed[printed.index("tallyhouse condense "):])[1:]
        assert main(argv, stdout=shown, stderr=io.StringIO()) == errors.EXIT_OK, printed
        assert "deploy_2.sh" in shown.getvalue()


def test_pauses_is_silent_about_notes_without_a_command(tmp_path):
    """Catches a line printed for every note: it must mean something."""
    cfg = _corpus(tmp_path, _session())
    _rc, out, err = _cli(cfg, "pauses", SID)
    assert "progress note" not in out + err
    _rc, _out, err = _cli(cfg, "pauses", "--commands", SID)
    assert "progress note" not in err


# ── 5. coverage and census count them, and warn when the signs stop working ──


def test_coverage_counts_notes_in_both_lanes(tmp_path):
    """Catches notes counted in one lane only, and empty ones counted as
    readable: a "no" over them is not a real "no"."""
    lost = _asst(_thinking("", deep=98), version="2.1.201")
    cfg = _corpus(tmp_path, [*_session(), lost], [*_session(), lost, lost])
    cov = coverage(config=cfg, lanes=BOTH)
    assert (cov.main.notes, cov.main.notes_without_text) == (2, 1)
    assert (cov.subagent.notes, cov.subagent.notes_without_text) == (2, 2)
    assert (cov.main.unplaced_thinking, cov.subagent.unplaced_thinking) == (0, 0)
    _rc, out, _err = _cli(cfg, "coverage")
    assert "NOTE main: 2 progress notes, reworded · 1 more stored without text\n" in out
    assert "NOTE subagent: 2 progress notes, reworded · 2 more stored without text\n" in out
    _rc, out, _err = _cli(cfg, "coverage", "--json")
    payload = json.loads(out)
    assert payload["main"]["notes"] == 2
    assert payload["subagent"]["notes_without_text"] == 2
    assert payload["main"]["unplaced_thinking"] == 0


def test_coverage_says_nothing_about_notes_when_there_are_none(tmp_path):
    """Catches a line printed for a corpus that holds no note."""
    cfg = _corpus(tmp_path, [r for r in _session() if "thinkingDisplay" not in r])
    _rc, out, _err = _cli(cfg, "coverage")
    assert "progress note" not in out and "thinking block" not in out


@pytest.mark.parametrize("version", ["2.1.145", "2.1.400", None])
def test_text_with_neither_sign_is_drift(tmp_path, version):
    """The day the signs change, notes would go back to being invisible. Any
    thinking text that neither sign places, from a CLI newer than the last one
    known to write none, is counted, warned about and drift. Catches a rule
    that files it as reasoning in silence, an absent version included."""
    odd = _asst(_thinking(NOTE_1, None), version=version)
    cfg = _corpus(tmp_path, [*_session(), odd], [*_session(), odd])
    cov = coverage(config=cfg, lanes=BOTH)
    assert (cov.main.unplaced_thinking, cov.subagent.unplaced_thinking) == (1, 1)
    assert cov.main.notes == 2, "an unplaced block is not claimed as a note"
    _rc, out, _err = _cli(cfg, "coverage")
    assert "WARN main: 1 thinking block" in out and "WARN subagent: 1 thinking block" in out
    cen = census(config=cfg)
    assert cen.unplaced_thinking == 1 and cen.drift
    rc, out, _err = _cli(cfg, "census")
    assert rc == errors.EXIT_DRIFT
    assert "DRIFT 1 thinking block" in out
    rc, out, _err = _cli(cfg, "census", "--json")
    assert (rc, json.loads(out)["unplaced_thinking"]) == (errors.EXIT_DRIFT, 1)


def test_unplaced_text_is_still_readable_as_thinking(tmp_path):
    """Catches a block that belongs to neither field: it must show up in one."""
    rec = _record(_asst(_thinking(NOTE_1, None), version="2.1.400"), tmp_path)
    assert (rec.note, rec.thinking) == ("", NOTE_1)


@pytest.mark.parametrize("rec", [
    _old_reasoning(), _old_reasoning(version="2.1.144"),
    _asst(_thinking(REASONING, "thinking"), version="2.1.354"),
    _asst(_thinking("", None), version="2.1.354"),
], ids=["2.1.119", "2.1.144", "marked-reasoning", "empty"])
def test_known_reasoning_is_not_drift(tmp_path, rec):
    """Catches a check that fires on old blocks without a word: a warning that always
    fires is one nobody reads."""
    cfg = _corpus(tmp_path, [*_session(), rec])
    assert coverage(config=cfg).main.unplaced_thinking == 0
    assert not census(config=cfg).drift


def test_notes_are_counted_in_a_file_that_fails_on_another_count(tmp_path):
    """Catches the count placed after the scan's early exits: a record type
    nobody knows must not hide the other finding."""
    odd = _asst(_thinking(NOTE_1, None), version="2.1.354")
    cfg = _corpus(tmp_path, [*_session(), odd, {"type": "never-seen", "sessionId": SID}])
    lane = coverage(config=cfg).main
    assert lane.unknown_types == {"never-seen": 1}
    assert (lane.notes, lane.unplaced_thinking) == (2, 1)


# ── 6. records, the selftest net and the parity gate ─────────────────────────


def test_records_lists_a_note_instead_of_an_empty_row(tmp_path):
    """A grep hit names a record number, so that row must not look empty.
    Catches the ``records`` command showing only ``Record.text``."""
    long = "sample words " * 30
    rows = _session()
    rows[8] = _note(long)
    cfg = _corpus(tmp_path, rows)
    _rc, out, _err = _cli(cfg, "records", SID)
    listed = out.splitlines()
    assert listed[2].endswith(f"'' [note:{len(NOTE_1)}]")
    assert "note:" not in listed[1] + listed[5]
    _rc, out, _err = _cli(cfg, "records", SID, "--json")
    got = json.loads(out)["rows"]
    assert (got[2]["note"], got[2]["note_chars"], got[2]["note_truncated"]) == (
        NOTE_1, len(NOTE_1), False)
    assert got[8]["note"] == long[:200]
    assert (got[8]["note_chars"], got[8]["note_truncated"]) == (len(long.rstrip()), True)
    assert (got[5]["note"], got[5]["note_chars"]) == ("", 0)


F12 = "12-cli-2-1-354-progress-notes"
NEEDS_FIXTURES = pytest.mark.skipif(
    not (selftest.fixtures_dir() / selftest.MANIFEST_NAME).is_file(),
    reason="transcripts absent (wheel install without package data)",
)


@NEEDS_FIXTURES
def test_fixture_12_pins_the_notes_of_an_opus_5_6_session():
    """Catches a fixture rebuilt without notes, or one whose traps (a command
    and a ``»next:`` marker inside a note) are lifted as real.

    Mutation: ``boundary.text_of`` adds the text of a note to the exact words."""
    manifest = json.loads((selftest.fixtures_dir() / selftest.MANIFEST_NAME).read_text())
    expect = next(e for e in manifest["fixtures"] if e["file"].startswith(F12))["expect"]
    assert expect["version"] == "2.1.354"
    assert expect["unknown_types"] == []
    assert (expect["notes"], expect["notes_without_text"], expect["unplaced_thinking"]) == (3, 0, 0)
    assert expect["commands"] == 1
    path = selftest.fixtures_dir() / f"{F12}.jsonl"
    notes = [r.note for r in tallyhouse.records(path) if r.note]
    assert len(notes) == 3
    assert any("»next:" in n for n in notes) and any("`" in n for n in notes)
    assert not any(extract.riders(p.body_text) for p in tallyhouse.pauses(path))
    assert all(r.raw["thinkingDisplay"] == "updates" and r.raw["message"]["model"]
               == "claude-opus-5-6" for r in tallyhouse.records(path) if r.note)


@NEEDS_FIXTURES
def test_calling_every_thinking_text_reasoning_fails_the_selftest(monkeypatch):
    """The selftest is the gate CI runs, so it must notice the rule reverted.
    Catches a net that stays green when notes go back to being hidden."""
    monkeypatch.setattr(boundary, "_thinking_kind", lambda *a, **kw: boundary.REASONING)
    out = io.StringIO()
    rc = main(["selftest"], stdout=out, stderr=io.StringIO())
    assert rc != errors.EXIT_OK
    assert F12 in out.getvalue() and "notes" in out.getvalue()


def test_the_parity_gate_compares_notes_with_an_independent_walk(tmp_path, monkeypatch):
    """Catches a parity check that asks the accessor to confirm itself: with
    the accessor blinded, the raw walk must still see three notes."""
    rows = [*_session(), _asst(_thinking(NOTE_1, deep=98), version="2.1.251"),
            _old_reasoning(), _asst(_thinking(REASONING, "thinking"), display="summarized")]
    path = _write(tmp_path / f"{SID}.jsonl", rows)
    report = selftest.accessor_parity(path)
    assert report.ok, report.mismatches
    assert report.notes == 3
    monkeypatch.setattr(boundary, "note_of", lambda rec: "")
    blinded = selftest.accessor_parity(path)
    assert [kind for kind, _ in blinded.mismatches] == ["notes"]
    assert blinded.notes == 3
