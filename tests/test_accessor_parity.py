"""Compares the accessors with a second, independent reader of the raw records.

``selftest.accessor_parity()`` asks ``Record.ask_user_questions``,
``Record.spawn_prompts`` and ``answered_questions`` for what a session holds, walks
the raw records on its own, and reports every difference. The shipped transcripts
hold no question page, so this file builds one, and breaks each side once to see the
check fail.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tallyhouse import accessors, selftest

FIXTURES = selftest.fixtures_dir()
NEEDS_FIXTURES = pytest.mark.skipif(
    not (FIXTURES / selftest.MANIFEST_NAME).is_file(),
    reason="transcripts absent (wheel install without package data)",
)


def _write_payload_transcript(tmp_path: Path) -> Path:
    """A real-shaped transcript with one question, one answer, one spawn.

    Record shapes copied from
    ``test_cli_records_json_renders_a_question_and_a_spawn_prompt`` in
    ``tests/test_extraction_surface.py``, plus a third record carrying a
    ``tool_result`` whose text contains the quoted ``"question"="answer"``
    pair the answer accessor (and the second reader) both key on.
    """
    t = tmp_path / "proj" / "sidparity01.jsonl"
    t.parent.mkdir(parents=True)
    records = [
        {"type": "user", "message": {"role": "user", "content": "go"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "AskUserQuestion",
             "input": {"questions": [{"question": "Ship it?", "header": "Ship",
                                      "options": [{"label": "Yes"}, {"label": "No"}]}]}},
            {"type": "tool_use", "id": "t2", "name": "Agent",
             "input": {"prompt": "Audit the repo for dead code.", "description": "audit"}},
        ]}},
        {"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1",
             "content": 'The user answered: "Ship it?"="Yes"'},
        ]}},
    ]
    t.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return t


# ── the shipped transcripts ──────────────────────────────────────────────────


@NEEDS_FIXTURES
def test_accessor_parity_is_trivially_ok_on_the_zero_payload_fixtures():
    """Mutation: any of the three accessors returning something other than
    the second reader's walk for a shipped transcript.

    These transcripts hold no question page, and only 14 a dispatch; the test
    only shows that the check runs. The two sections below prove the accessors.
    """
    paths = sorted(FIXTURES.glob("*.jsonl"))
    assert len(paths) >= 6, "the shipped transcripts were not found"
    for path in paths:
        report = selftest.accessor_parity(path)
        assert report.ok, (path.name, report.mismatches)
        spawns = 1 if path.name.startswith("14-") else 0
        assert (report.questions, report.answers, report.spawn_prompts) == (0, 0, spawns), (
            f"{path.name}: a shipped transcript now holds a question page; "
            "say so in the docstring above"
        )


# ── a page with a question, an answer and a dispatch ─────────────────────────


def test_accessor_parity_holds_and_counts_match_on_a_real_shaped_payload(tmp_path):
    """Mutation: any accessor silently dropping/duplicating the one question,
    one answer, or one spawn prompt this transcript carries.

    This transcript's counts are the NONZERO numbers planted above: accessors that
    return ``[]`` for everything would fail here.
    """
    t = _write_payload_transcript(tmp_path)
    report = selftest.accessor_parity(t)
    assert report.ok, report.mismatches
    assert report.questions == 1
    assert report.answers == 1
    assert report.spawn_prompts == 1


# ── each side broken once ────────────────────────────────────────────────────


def test_dropping_ask_user_questions_trips_a_questions_mismatch(tmp_path, monkeypatch):
    """Mutation this test IS: ``Record.ask_user_questions`` silently returns
    ``[]`` (e.g. a broken filter, a renamed field the accessor stops reading).

    Corrupts only the accessor side; the second reader in
    ``selftest.py`` still walks the raw blocks and still finds the question,
    so the two views differ and the check must name the kind.
    """
    t = _write_payload_transcript(tmp_path)
    monkeypatch.setattr(accessors.Record, "ask_user_questions", property(lambda self: []))

    report = selftest.accessor_parity(t)

    assert report.ok is False
    kinds = [kind for kind, _detail in report.mismatches]
    assert "questions" in kinds, report.mismatches
    assert "spawn_prompts" not in kinds, "only the corrupted accessor should diverge"


def test_corrupting_the_answer_reader_trips_an_answers_mismatch(tmp_path, monkeypatch):
    """Mutation this test IS: ``_page_answers`` finds nothing on a page that was
    answered (e.g. a renamed stored field with a broken text fallback).

    The second reader in ``selftest.py`` cuts the answers out of the display text on
    its own and is untouched by this monkeypatch, so corrupting only the
    accessor must surface as an "answers" mismatch, not silence.
    """
    t = _write_payload_transcript(tmp_path)
    monkeypatch.setattr(accessors, "_page_answers", lambda rec, block, asked: [])

    report = selftest.accessor_parity(t)

    assert report.ok is False
    kinds = [kind for kind, _detail in report.mismatches]
    assert "answers" in kinds, report.mismatches
    assert "questions" not in kinds, "only the corrupted accessor should diverge"
