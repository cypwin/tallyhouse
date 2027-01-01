"""What the user answered on a question page, read from where Claude Code stores
it: ``toolUseResult.answers`` and ``toolUseResult.annotations`` of the record
that holds the ``tool_result``.

Answers are read from the stored field. The display text is only the fallback, because
a double quote in it is ambiguous. Every
docstring names the mutation its test catches.
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import pytest

from tallyhouse import AnsweredQuestion, accessors, answered_questions, errors, selftest
from tallyhouse.cli import main

CLOSE = ". You can now continue with the user's answers in mind."


def _call(*questions: str, tool_id: str = "tu1", kind: str = "assistant", **extra: Any) -> dict:
    return {"type": kind, "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": tool_id, "name": "AskUserQuestion",
         "input": {"questions": [{"question": q, "header": "H", "options": [{"label": "Yes"}]}
                                 for q in questions], **extra}}]}}


def _rendered(answers: dict[str, str], notes: dict[str, str],
              previews: dict[str, str] | None = None) -> str:
    """The display text as Claude Code writes it, 2.1.186 to 2.1.354."""
    parts = []
    for q, a in answers.items():
        part = f'"{q}"=' + ("(no option selected)" if a == "(notes only)" else f'"{a}"')
        if q in (previews or {}):
            part += f" selected preview:\n{(previews or {})[q]}"
        if q in notes:
            part += f" notes: {notes[q]}"
        parts.append(part)
    return "Your questions have been answered: " + ", ".join(parts) + CLOSE


def _block(text: str, tool_id: str = "tu1", **extra: Any) -> dict:
    return {"type": "tool_result", "tool_use_id": tool_id, "content": text, **extra}


def _result(answers: Any, *, notes: dict[str, str] | None = None, tool_id: str = "tu1",
            text: str | None = None) -> dict:
    notes = notes or {}
    if text is None:
        text = _rendered(answers, notes)
    return {"type": "user", "message": {"role": "user", "content": [_block(text, tool_id)]},
            "toolUseResult": {"questions": [], "answers": answers,
                              "annotations": {q: {"notes": n} for q, n in notes.items()}}}


def _text_only(text: str, *, kind: str = "user", tool_id: str = "tu1", **extra: Any) -> dict:
    return {"type": kind, "message": {"role": "user", "content": [_block(text, tool_id, **extra)]}}


def _write(tmp_path: Path, *records: dict) -> Path:
    path = tmp_path / "sess.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def _pairs(path: Path, **kw: Any) -> list[tuple[str, str]]:
    return [(a.question, a.answer) for a in answered_questions(path, **kw)]


# ── the stored answers win ───────────────────────────────────────────────────


@pytest.mark.parametrize(("question", "answer"), [
    ('Ship "1.0" now?', "Yes"),
    ("Which name?", 'the "short" one'),
    ('Is "a" "b"?', '"quoted" whole'),
    ("Which path?", 'it says "x"="y", so neither'),
    ("Two lines?", "first\nsecond"),
])
def test_a_quote_loses_and_changes_nothing(tmp_path, question, answer):
    """Mutation: the answer is read from the display text with a pattern that
    stops at a double quote, which loses the page or cuts the answer short."""
    path = _write(tmp_path, _call(question, "Other?"), _result({question: answer, "Other?": "No"}))
    assert _pairs(path) == [(question, answer), ("Other?", "No")]


def test_the_stored_answer_wins_over_the_display_text(tmp_path):
    """Mutation: the display text is preferred, or the two are merged."""
    path = _write(tmp_path, _call("Q?"),
                  _result({"Q?": "stored"}, text=_rendered({"Q?": "shown"}, {})))
    assert _pairs(path) == [("Q?", "stored")]


def test_answers_come_in_the_order_the_page_asked(tmp_path):
    """Mutation: the stored order is used, which is not always the page's."""
    path = _write(tmp_path, _call("A?", "B?", "C?"),
                  _result({"C?": "3", "Unasked?": "4", "A?": "1", "B?": "2"}))
    assert [a.answer for a in answered_questions(path)] == ["1", "2", "3", "4"]


def test_the_asking_record_and_the_call_id_are_kept(tmp_path):
    """Mutation: a stored answer is attributed to the result record."""
    path = _write(tmp_path, _text_only("noise", tool_id="other"), _call("Q?"),
                  _text_only("noise", tool_id="other"), _result({"Q?": "Yes"}))
    (row,) = answered_questions(path)
    assert (row.record_index, row.tool_use_id, row.prefilled) == (2, "tu1", False)


def test_prefilled_is_read_beside_stored_answers(tmp_path):
    """Mutation: the stored branch forgets ``prefilled``."""
    path = _write(tmp_path, _call("Q?", answers={"Q?": "Yes"}), _result({"Q?": "Yes"}))
    assert [a.prefilled for a in answered_questions(path)] == [True]


def test_a_blank_stored_answer_is_not_an_answer(tmp_path):
    """Mutation: the blank check covers the display text only."""
    path = _write(tmp_path, _call("Q?", "R?"), _result({"Q?": "  ", "R?": "Yes"}))
    assert _pairs(path) == [("R?", "Yes")]


# ── the display text is the fallback ─────────────────────────────────────────


@pytest.mark.parametrize("stored", [
    None, [], "Yes", {}, {"answers": None}, {"answers": ["Yes"]}, {"answers": {}},
    {"answers": {'Say "hi"?': ["Yes"], "R?": "No"}},
])
def test_text_is_read_when_the_stored_answers_are_missing_or_unknown(tmp_path, stored):
    """Mutation: an absent or unknown ``toolUseResult`` ends in no answers, in a
    traceback, or in a list where the answer should be. The text still holds
    them, and a quote in a question that was asked does not hide it."""
    rec = _text_only(_rendered({'Say "hi"?': 'a "b" c', "R?": "No"}, {}))
    rec["toolUseResult"] = stored
    path = _write(tmp_path, _call('Say "hi"?', "R?"), rec)
    assert _pairs(path) == [('Say "hi"?', 'a "b" c'), ("R?", "No")]


@pytest.mark.parametrize("last", [False, True])
def test_a_preview_or_a_note_in_the_text_is_not_part_of_the_answer(tmp_path, last):
    """Mutation: the answer runs on to the last quote before the next question,
    through a preview or a note that holds quotes of its own."""
    answers = {"Q?": "Yes", "R?": "No"} if last else {"R?": "No", "Q?": "Yes"}
    text = _rendered(answers, {"R?": 'but "later"'}, {"Q?": 'print("hi")'})
    path = _write(tmp_path, _call(*answers), _text_only(text))
    assert _pairs(path) == list(answers.items())


def test_the_older_wording_of_a_note_ends_the_answer_too(tmp_path):
    """Mutation: only ``notes:`` is known. CLI 2.1.87 wrote ``user notes:``, and
    the whole note, with the next question, became part of the answer."""
    text = ('User has answered your questions: "Q?"="Yes " user notes: but "later", '
            '"R?"="No"' + CLOSE)
    path = _write(tmp_path, _call("Q?", "R?"), _text_only(text))
    assert _pairs(path) == [("Q?", "Yes "), ("R?", "No")]
    assert selftest.accessor_parity(path).ok


def test_text_naming_no_asked_question_is_read_by_the_plain_pattern(tmp_path):
    """Mutation: the fallback needs the call's own questions, so a call whose
    input is damaged loses its answers."""
    path = _write(tmp_path, _call(), _text_only(_rendered({"Q?": "Yes", "R?": "No"}, {})))
    assert _pairs(path) == [("Q?", "Yes"), ("R?", "No")]


def test_a_record_with_several_results_lends_no_page_another_pages_answers(tmp_path):
    """Mutation: ``toolUseResult`` is credited to every result in its record. It
    is one object, and only its questions say whose it is."""
    both = {"type": "user", "message": {"role": "user", "content": [
        _block(_rendered({"Q?": "Yes"}, {}), "tu1"), _block(_rendered({"R?": "No"}, {}), "tu2")]},
        "toolUseResult": {"answers": {"R?": 'No, "never"'}}}
    path = _write(tmp_path, _call("Q?"), _call("R?", tool_id="tu2"), both)
    assert _pairs(path) == [("Q?", "Yes"), ("R?", 'No, "never"')]


# ── copies of a message are not a second page ────────────────────────────────


def test_a_copied_call_is_not_a_second_page(tmp_path):
    """Mutation: a call in an ``api-request-blob`` record, which holds a copy of
    the message, is answered again under the copy's index."""
    path = _write(tmp_path, _call("Q?", kind="api-request-blob"),
                  _text_only(_rendered({"Q?": "Yes"}, {}), kind="api-request-blob"),
                  _call("Q?"), _result({"Q?": "Yes"}))
    assert [(a.answer, a.record_index) for a in answered_questions(path)] == [("Yes", 3)]
    out = io.StringIO()
    assert main(["answers", str(path), "--json"], stdout=out, stderr=io.StringIO()) == 0
    assert json.loads(out.getvalue())["questions_posed"] == 1


def test_the_result_itself_is_read_before_a_copy_of_it(tmp_path):
    """Mutation: the first result with the call's id wins, though a copy has
    neither the stored answers nor, here, the error flag."""
    copy = _text_only(_rendered({"Q?": "Yes"}, {}), kind="api-request-blob")
    stored = _write(tmp_path, _call("Q?"), copy, _result({"Q?": 'Yes, "now"'}))
    assert _pairs(stored) == [("Q?", 'Yes, "now"')]
    refused = _write(tmp_path, _call("Q?"), copy, _text_only("refused", is_error=True))
    assert _pairs(refused) == []


def test_a_copy_is_read_when_the_file_holds_no_other_result(tmp_path):
    """Mutation: copies are skipped outright, which loses the only answer."""
    path = _write(tmp_path, _call("Q?"),
                  _text_only(_rendered({"Q?": "Yes"}, {}), kind="api-request-blob"))
    assert _pairs(path) == [("Q?", "Yes")]


# ── what the user typed beside a selection, or instead of one ────────────────


def test_a_note_beside_a_selection_is_carried_verbatim(tmp_path):
    """Mutation: the note is dropped, or joined onto the answer."""
    path = _write(tmp_path, _call("Q?", "R?"),
                  _result({"Q?": "Yes", "R?": "No"}, notes={"Q?": ' only "today" '}))
    assert [(a.answer, a.notes) for a in answered_questions(path)] == [
        ("Yes", ' only "today" '), ("No", "")]


def test_a_note_without_a_selection_is_yielded_only_on_request(tmp_path):
    """Mutation: the CLI's placeholder "(notes only)" is passed off as the
    user's answer; or the page is dropped even when the caller asks for it; or
    it appears unasked."""
    path = _write(tmp_path, _call("Q?", "R?"),
                  _result({"Q?": "(notes only)", "R?": "No"}, notes={"Q?": "ask me later"}))
    assert _pairs(path) == [("R?", "No")]
    assert [(a.question, a.answer, a.notes)
            for a in answered_questions(path, notes_only=True)] == [
        ("Q?", "", "ask me later"), ("R?", "No", "")]


def test_a_blank_answer_with_a_note_reads_as_a_note_alone(tmp_path):
    """Mutation: only the placeholder is emptied, so a blank answer reaches a
    caller that tells a note alone by ``answer == ""``."""
    path = _write(tmp_path, _call("Q?"), _result({"Q?": " "}, notes={"Q?": "later"}))
    assert [(a.answer, a.notes) for a in answered_questions(path, notes_only=True)] == [
        ("", "later")]


def test_an_option_named_like_the_placeholder_is_a_real_answer(tmp_path):
    """Mutation: the placeholder is told by its words alone. An option can have
    that label, and then the text quotes it."""
    text = 'Your questions have been answered: "Q?"="(notes only)"' + CLOSE
    path = _write(tmp_path, _call("Q?"), _result({"Q?": "(notes only)"}, text=text))
    assert _pairs(path) == [("Q?", "(notes only)")]


def test_an_empty_page_without_a_note_is_never_yielded(tmp_path):
    """Mutation: ``notes_only`` lets through a page nobody answered."""
    path = _write(tmp_path, _call("Q?", "R?"), _result({"Q?": "(notes only)", "R?": ""}))
    assert list(answered_questions(path, notes_only=True)) == []


@pytest.mark.parametrize("annotations", [None, [], "x", {"Q?": None}, {"Q?": {"notes": 3}}])
def test_a_malformed_annotation_costs_the_note_not_the_answer(tmp_path, annotations):
    """Mutation: ``annotations`` is read without a type check."""
    rec = _result({"Q?": "Yes"})
    rec["toolUseResult"]["annotations"] = annotations
    path = _write(tmp_path, _call("Q?"), rec)
    assert [(a.answer, a.notes) for a in answered_questions(path)] == [("Yes", "")]


def test_a_page_read_from_the_text_keeps_its_stored_notes(tmp_path):
    """Mutation: the fallback drops ``annotations`` though the record has them,
    so one answer of an unknown type costs every note on its page."""
    rec = _result({"Q?": "Yes", "R?": "No", "S?": "(notes only)"},
                  notes={"Q?": "today", "S?": "ask me later"})
    rec["toolUseResult"]["answers"]["R?"] = ["No"]
    path = _write(tmp_path, _call("Q?", "R?", "S?"), rec)
    assert [(a.answer, a.notes) for a in answered_questions(path, notes_only=True)] == [
        ("Yes", "today"), ("No", ""), ("", "ask me later")]
    assert _pairs(path) == [("Q?", "Yes"), ("R?", "No")]


def test_notes_defaults_to_empty():
    """Mutation: the new field has no default, so a caller that builds an
    ``AnsweredQuestion`` breaks."""
    assert AnsweredQuestion("q", "a", 1, None).notes == ""


def test_the_command_shows_notes_and_pages_answered_by_a_note_alone(tmp_path):
    """Mutation: the text view, the count or ``--json`` leaves out what the user
    typed beside an answer or instead of one."""
    path = _write(tmp_path, _call("Q?", "R?"), _result(
        {"Q?": "(notes only)", "R?": "No"}, notes={"Q?": "ask me later", "R?": "for now"}))
    out, err = io.StringIO(), io.StringIO()
    assert main(["answers", str(path)], stdout=out, stderr=err) == errors.EXIT_OK
    assert out.getvalue() == (
        "#1     Q?\n       = (no option selected)\n       + note: ask me later\n"
        "#1     R?\n       = No\n       + note: for now\n")
    assert "2 answers" in err.getvalue() and "1 with a note only" in err.getvalue()
    out = io.StringIO()
    assert main(["answers", str(path), "--json"], stdout=out, stderr=io.StringIO()) == 0
    assert [(r["answer"], r["notes"]) for r in json.loads(out.getvalue())["rows"]] == [
        ("", "ask me later"), ("No", "for now")]


# ── the parity check has a source of its own ─────────────────────────────────


def _hard_page(tmp_path: Path) -> Path:
    answers = {'Say "hi"?': "Yes", "R?": 'a "b" c', "S?": "(notes only)", "T?": "No"}
    text = _rendered(answers, {"S?": 'my "own" words'}, {"T?": 'print("x")'})
    return _write(tmp_path, _call(*answers),
                  _result(answers, notes={"S?": 'my "own" words'}, text=text))


def test_parity_holds_on_a_page_full_of_quotes(tmp_path):
    """Mutation: the second reader reads the text with the pattern that stops at a
    quote, so it disagrees with a correct accessor or counts fewer answers."""
    report = selftest.accessor_parity(_hard_page(tmp_path))
    assert report.ok, report.mismatches
    assert report.answers == 3


def test_parity_fails_on_a_pattern_that_stops_at_a_quote(tmp_path, monkeypatch):
    """Mutation this test IS: the accessor reads the display text with a pattern that
    stops at a quote."""
    old = re.compile(r'"([^"]+)"\s*=\s*"([^"]+)"')
    monkeypatch.setattr(accessors, "_page_answers", lambda rec, block, asked: [
        (q, a, "") for q, a in old.findall(accessors._tool_result_text(block))])
    report = selftest.accessor_parity(_hard_page(tmp_path))
    assert [kind for kind, _ in report.mismatches] == ["answers"]


def test_parity_does_not_read_the_field_the_accessor_reads(tmp_path):
    """Mutation: the second reader takes ``toolUseResult.answers`` too, so a wrong
    reading of that field agrees with itself. Text and field differ here on
    purpose, and the check must say so."""
    path = _write(tmp_path, _call("Q?"),
                  _result({"Q?": "stored"}, text=_rendered({"Q?": "shown"}, {})))
    assert [kind for kind, _ in selftest.accessor_parity(path).mismatches] == ["answers"]


def test_parity_compares_the_notes(tmp_path, monkeypatch):
    """Mutation this test IS: the accessor stops carrying notes, or stops
    yielding a question answered with one alone. The answers all still agree."""
    path = _hard_page(tmp_path)
    real = accessors._page_answers
    monkeypatch.setattr(accessors, "_page_answers", lambda rec, block, asked: [
        (q, a, "") for q, a, _note in real(rec, block, asked)])
    assert [kind for kind, _ in selftest.accessor_parity(path).mismatches] == ["answers"]
