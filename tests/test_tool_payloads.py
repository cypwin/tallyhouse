"""Questions, answers and agent prompts, read from a record.

Each docstring names the change to the accessor that the test catches.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from tallyhouse import (
    AnsweredQuestion,
    Question,
    SpawnPrompt,
    ToolCall,
    answered_questions,
)
from tallyhouse.accessors import Record
from tallyhouse.voice import Lane

# ── record builders ──────────────────────────────────────────────────────────


def _auq(questions: list[dict], tool_use_id: str = "tu1") -> dict:
    return {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": tool_use_id,
                    "name": "AskUserQuestion",
                    "input": {"questions": questions},
                }
            ],
        },
    }


def _dispatch(name: str, inp: dict, tool_use_id: str = "td1") -> dict:
    return {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": tool_use_id, "name": name, "input": inp}],
        },
    }


def _tool_result(tool_use_id: str, text: str, *, is_error: bool = False) -> dict:
    block = {"type": "tool_result", "tool_use_id": tool_use_id, "content": text}
    if is_error:
        block["is_error"] = True
    return {"type": "user", "message": {"role": "user", "content": [block]}}


def _text(text: str, kind: str = "assistant") -> dict:
    return {"type": kind, "message": {"role": kind, "content": [{"type": "text", "text": text}]}}


def _record(raw: dict) -> Record:
    return Record(
        index=1, type=raw.get("type", "?"), voice=None, lane=Lane.MAIN, text="",
        timestamp=None, is_meta=False, is_sidechain=False, prompt_source=None,
        tool_names=(), raw=raw,
    )


def _write(tmp_path: Path, records: list[dict]) -> Path:
    p = tmp_path / "sess.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return p


# ── Record.ask_user_questions ─────────────────────────────────────────────────


def test_ask_user_questions_surfaces_the_full_question_shape() -> None:
    """Text, header, ordered option LABELS, multi-select flag, and the call id.

    Catches any mutation that drops one of these — e.g. reading ``options`` as
    the raw option dicts instead of their labels, or hard-coding
    ``multi_select=False``.
    """
    rec = _record(
        _auq(
            [
                {
                    "question": "Which backends?",
                    "header": "Backends",
                    "options": [{"label": "Redis"}, {"label": "Postgres"}],
                    "multiSelect": True,
                }
            ]
        )
    )

    (q,) = rec.ask_user_questions

    assert q == Question(
        text="Which backends?",
        header="Backends",
        options=("Redis", "Postgres"),
        multi_select=True,
        tool_use_id="tu1",
    )


def test_ask_user_questions_drops_an_empty_question_but_keeps_the_rest() -> None:
    """A blank ``question`` is not a question that was asked.

    Catches removal of the empty-text filter, which would surface a phantom
    empty ``Question`` for a malformed block.
    """
    rec = _record(
        _auq(
            [
                {"question": "   ", "options": []},
                {"question": "Real one?", "options": []},
            ]
        )
    )

    texts = [q.text for q in rec.ask_user_questions]

    assert texts == ["Real one?"]


def test_ask_user_questions_is_empty_off_a_record_with_no_such_call() -> None:
    """Plain prose and other tool calls contribute nothing.

    Catches a mutation that matches the wrong tool name (e.g. any ``tool_use``),
    which would misread ordinary tool traffic as questions.
    """
    assert _record(_text("just talking")).ask_user_questions == []
    assert _record(_dispatch("Task", {"prompt": "go"})).ask_user_questions == []
    assert _record(_text("a prompt", kind="user")).ask_user_questions == []


# ── Record.spawn_prompts ──────────────────────────────────────────────────────


def test_spawn_prompts_reads_both_agent_and_task_dispatches() -> None:
    """Both dispatch tool names are carve-outs; both must be surfaced.

    Catches a mutation that matches only ``Task`` (or only ``Agent``), which
    would silently drop half the subagent dispatches.
    """
    raw = {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use", "id": "a1", "name": "Agent",
                    "input": {"prompt": "explore", "description": "scout", "subagent_type": "Explore"},
                },
                {
                    "type": "tool_use", "id": "t1", "name": "Task",
                    "input": {"prompt": "verify", "description": "check"},
                },
            ],
        },
    }

    prompts = _record(raw).spawn_prompts

    assert prompts == [
        SpawnPrompt(prompt="explore", tool_name="Agent", subagent_type="Explore",
                    description="scout", tool_use_id="a1"),
        SpawnPrompt(prompt="verify", tool_name="Task", subagent_type="",
                    description="check", tool_use_id="t1"),
    ]


def test_spawn_prompts_drops_a_dispatch_with_an_empty_prompt() -> None:
    """An empty prompt is left out.

    Catches removal of the empty-prompt filter.
    """
    rec = _record(_dispatch("Task", {"prompt": "   ", "description": "d"}))

    assert rec.spawn_prompts == []


# ── Record.tool_calls (the call half of the step→args→outcome trace) ──────────


def test_tool_calls_surfaces_name_input_and_id_in_block_order() -> None:
    """The call half, verbatim: name, the full ``input`` object, and the id
    that joins to its outcome — in block order, so an ordered trace is possible.

    Catches a mutation that reads the wrong block type, drops ``input``, or
    reorders the calls.
    """
    raw = {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "working"},
                {"type": "tool_use", "id": "c1", "name": "Read", "input": {"file_path": "/a.py"}},
                {"type": "tool_use", "id": "c2", "name": "Bash", "input": {"command": "ls"}},
            ],
        },
    }

    assert _record(raw).tool_calls == (
        ToolCall(name="Read", input={"file_path": "/a.py"}, tool_use_id="c1"),
        ToolCall(name="Bash", input={"command": "ls"}, tool_use_id="c2"),
    )


def test_tool_calls_input_is_an_empty_dict_when_absent_or_malformed() -> None:
    """A tool_use with no (or a non-dict) ``input`` yields ``{}``, never
    ``None`` — the field is always a mapping a caller can serialise.

    Catches a mutation that passes ``b.get('input')`` straight through.
    """
    raw = {
        "type": "assistant",
        "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "X"}]},
    }

    (c,) = _record(raw).tool_calls
    assert c == ToolCall(name="X", input={}, tool_use_id="c1")


def test_tool_calls_is_empty_off_a_record_with_no_tool_use() -> None:
    """Plain prose and a tool_result carry no calls.

    Catches a mutation that matches ``tool_result`` (the outcome) as a call.
    """
    assert _record(_text("just talking")).tool_calls == ()
    assert _record(_tool_result("x", "output")).tool_calls == ()


# ── Record.thinking ──────────────────────────────────────────────────────────


def test_thinking_surfaces_the_reasoning_verbatim_and_never_the_text() -> None:
    """The 'why' before a step, read from ``thinking`` blocks only — the text
    block (the utterance) stays out, because that is what ``Record.text`` is for.

    Catches a mutation that reads ``text`` instead of ``thinking``, or
    concatenates both (which would leak the utterance into the reasoning).
    """
    raw = {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Let me reason about this."},
                {"type": "text", "text": "Here is the answer."},
            ],
        },
    }

    rec = _record(raw)
    assert rec.thinking == "Let me reason about this."
    assert "answer" not in rec.thinking


def test_thinking_is_empty_off_a_record_with_none() -> None:
    """``""``, never ``None`` — a clean default for the common case.

    Catches a mutation returning ``None`` (which would break ``.strip()`` at
    every call site) or falling through to the text block.
    """
    assert _record(_text("hi")).thinking == ""
    assert _record(_tool_result("x", "out")).thinking == ""


# ── answered_questions (session-level pairing) ────────────────────────────────


def test_answered_questions_pairs_the_verbatim_answer_across_the_transcript(tmp_path: Path) -> None:
    """The whole point: lift the user's exact selected answer, paired to its
    question, from a ``tool_result`` a few records later.

    Catches a broken forward match, or reading the answer from the wrong regex
    group.
    """
    path = _write(
        tmp_path,
        [
            _text("thinking"),
            _auq([{"question": "Ship public now?", "options": []}], tool_use_id="tu1"),
            _tool_result("tu1", 'Your questions have been answered: "Ship public now?"="Yes".\n'),
        ],
    )

    (ans,) = list(answered_questions(path))

    assert ans.question == "Ship public now?"
    assert ans.answer == "Yes"
    assert ans.tool_use_id == "tu1"


def test_answered_questions_attributes_to_the_asking_record_not_the_result(tmp_path: Path) -> None:
    """``record_index`` is the 1-based index of the AUQ record, even with
    records between the call and its result.

    Catches a mutation that attributes the answer to the ``tool_result``
    record's index — the two differ by the gap, so the bug is invisible when
    they are adjacent.
    """
    path = _write(
        tmp_path,
        [
            _text("intro"),                                     # 1
            _auq([{"question": "Q?", "options": []}], "tu1"),   # 2  <- asking record
            _text("more work"),                                 # 3
            _text("still working"),                             # 4
            _tool_result("tu1", 'answered: "Q?"="A".'),         # 5  <- result record
        ],
    )

    (ans,) = list(answered_questions(path))

    assert ans.record_index == 2


def test_answered_questions_skips_an_unquoted_answer(tmp_path: Path) -> None:
    """The user typed a note instead of picking
    an option, so there is NO verbatim selection to lift.

    Catches any loosening of the quoted-answer requirement,
    which would fabricate an answer of ``(no option selected) notes: ...``.
    """
    path = _write(
        tmp_path,
        [
            _auq([{"question": "Where should it go?", "options": []}], "tu1"),
            _tool_result(
                "tu1",
                'The user answered: "Where should it go?"=(no option selected) '
                "notes: 'in the docs folder'",
            ),
        ],
    )

    assert list(answered_questions(path)) == []


def test_answered_questions_skips_an_error_result(tmp_path: Path) -> None:
    """An ``is_error`` result is a rejected/interrupted call — nothing verbatim
    was answered, even if the text happens to contain a quoted pair.

    Catches removal of the ``is_error`` guard.
    """
    path = _write(
        tmp_path,
        [
            _auq([{"question": "Q?", "options": []}], "tu1"),
            _tool_result("tu1", 'answered: "Q?"="Yes".', is_error=True),
        ],
    )

    assert list(answered_questions(path)) == []


def test_answered_questions_lifts_every_pair_in_a_multi_question_result(tmp_path: Path) -> None:
    """A single AskUserQuestion call can pose several questions; the result
    carries several ``"q"="a"`` pairs, and all are decisions.

    Catches a mutation that uses ``.search`` (first pair only) rather than
    ``.finditer`` (every pair).
    """
    path = _write(
        tmp_path,
        [
            _auq([{"question": "A?", "options": []}, {"question": "B?", "options": []}], "tu1"),
            _tool_result("tu1", 'answered: "A?"="one" "B?"="two".'),
        ],
    )

    pairs = [(a.question, a.answer) for a in answered_questions(path)]

    assert pairs == [("A?", "one"), ("B?", "two")]


def test_answered_questions_yields_nothing_when_no_result_id_matches(tmp_path: Path) -> None:
    """A result for a DIFFERENT ``tool_use_id`` is not this call's answer.

    Catches a mutation that pairs a call with any nearby ``tool_result``
    regardless of id.
    """
    path = _write(
        tmp_path,
        [
            _auq([{"question": "Q?", "options": []}], "tu1"),
            _tool_result("OTHER", 'answered: "Q?"="Yes".'),
        ],
    )

    assert list(answered_questions(path)) == []


def test_answered_questions_matches_forward_from_after_the_call(tmp_path: Path) -> None:
    """The search starts strictly AFTER the call, so a same-id result sitting
    before it (impossible in a real transcript, but the guard must hold) is
    ignored and the later, real result wins.

    Catches a mutation that searches from index 0 instead of ``i + 1`` — which
    would return the ``EARLY`` decoy.
    """
    path = _write(
        tmp_path,
        [
            _tool_result("tu1", 'answered: "Q?"="EARLY".'),   # 1  before the call
            _auq([{"question": "Q?", "options": []}], "tu1"),  # 2  the call
            _tool_result("tu1", 'answered: "Q?"="LATE".'),     # 3  after the call
        ],
    )

    (ans,) = list(answered_questions(path))

    assert ans.answer == "LATE"
    assert ans.record_index == 2


def test_answered_questions_is_lazy(tmp_path: Path) -> None:
    """Declared as an iterator: a generator, not a list."""
    path = _write(tmp_path, [_text("nothing here")])

    assert inspect.isgenerator(answered_questions(path))


# ── the exported types are frozen value objects ──────────────────────────────


def test_the_payload_dataclasses_are_frozen() -> None:
    """The value objects can't be changed."""
    import dataclasses

    import pytest

    q = Question(text="q", header="", options=(), multi_select=False, tool_use_id=None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        q.text = "changed"  # type: ignore[misc]


# ── over whole transcripts ───────────────────────────────────────────────────


def test_the_accessors_hold_over_the_shipped_transcripts() -> None:
    """The accessors return well-typed values wherever a payload is present, and none
    where there is none.

    Mutation: ``spawn_prompts`` does not read ``Agent`` calls."""
    from tallyhouse import records as public_records
    from tallyhouse import selftest

    paths = sorted(selftest.fixtures_dir().glob("*.jsonl"))
    assert len(paths) >= 6
    spawned = 0
    for path in paths:
        for rec in public_records(path):
            for q in rec.ask_user_questions:
                assert isinstance(q, Question) and q.text.strip()
            for s in rec.spawn_prompts:
                spawned += 1
                assert isinstance(s, SpawnPrompt) and s.prompt.strip()
                assert s.tool_name in ("Agent", "Task")
        for a in answered_questions(path):
            assert isinstance(a, AnsweredQuestion)
            assert a.answer.strip() and 1 <= a.record_index
    assert spawned == 1, "transcript 14 dispatches one agent"
