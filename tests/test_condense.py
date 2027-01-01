"""Tests for ``condense()``, one session as text within a budget.

Each docstring names the change to the code that the test catches. The sessions are
the shipped transcript 14, the three of ``invented_sessions.py`` (the fixture
``invented``), those under ``tests/corpus_fake``, and trees built in ``tmp_path``.
"""
from __future__ import annotations

import io
import json
import math
import shutil
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import (
    EXIT_ARGV,
    BudgetTooSmall,
    Condensed,
    SlugMiss,
    Tally,
    TallyhouseError,
    Voice,
    condense,
)
from tallyhouse.cli import main as cli_main
from tallyhouse.condense import _size

SHIPPED = Path(tallyhouse.__file__).parent / "_fixtures" / "transcripts"
#: Two prompts, with a slash command, a teammate's message and one agent.
F14 = SHIPPED / "14-cli-2-1-119-older-shapes.jsonl"
FAKE = Path(__file__).parent / "corpus_fake"
FAKE_SESSION = FAKE / "projects" / "-fake-home-alpha" / "11111111-1111-1111-1111-111111111111.jsonl"


# ── builders ─────────────────────────────────────────────────────────────────


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _user(text: str, ts: str | None = None, **extra: object) -> dict:
    rec: dict = {"type": "user", "message": {"role": "user", "content": text}}
    if ts:
        rec["timestamp"] = ts
    rec.update(extra)
    return rec


def _assistant(text: str | None = None, tools: tuple[str, ...] = (), ts: str | None = None) -> dict:
    content: list[dict] = []
    if text is not None:
        content.append({"type": "text", "text": text})
    for i, name in enumerate(tools):
        content.append({"type": "tool_use", "id": f"tu-{name}-{i}", "name": name, "input": {}})
    rec: dict = {"type": "assistant", "message": {"role": "assistant", "content": content}}
    if ts:
        rec["timestamp"] = ts
    return rec


def _result(text: str, *, is_error: bool = False, ts: str | None = None) -> dict:
    block: dict = {"type": "tool_result", "tool_use_id": "tu", "content": text}
    if is_error:
        block["is_error"] = True
    rec: dict = {"type": "user", "message": {"role": "user", "content": [block]}}
    if ts:
        rec["timestamp"] = ts
    return rec


ENRICHMENT = "<enrichment>\nContext that a hook put in front.\n</enrichment>"
BRIEF = "Find the three call sites of foo() and report each with file:line.\n"
REPORT = "STATUS: DONE\n\nFound the three call sites:\n- a.py:10\n- b.py:22\n- c.py:7\n"


def _orphan_tree(tmp_path: Path) -> Path:
    """``<proj>/orphan-sid/subagents/agent-scout.jsonl`` with NO sibling .jsonl."""
    root = tmp_path / "proj" / "orphan-sid"
    jl = _jsonl(root / "subagents" / "agent-scout.jsonl", [
        _user(ENRICHMENT, "2026-08-21T10:00:00Z"),
        _user(BRIEF, "2026-08-21T10:00:01Z"),
        _assistant("Looking.", ("Read",), ts="2026-08-21T10:00:02Z"),
        _result("permission denied", is_error=True),
        _assistant(None, ("Read", "Bash")),
        _result("ok"),
        _assistant(REPORT, ts="2026-08-21T10:00:09Z"),
    ])
    jl.with_suffix(".meta.json").write_text(
        json.dumps({"name": "scout", "agentType": "Explore"}), encoding="utf-8")
    return root


def _journal_tree(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "proj" / "journal-sid"
    stored = json.dumps({"summary": "the headline", "detail": "long body"})
    _jsonl(root / "subagents" / "workflows" / "wf_x" / "journal.jsonl", [
        {"type": "started", "agentId": "a1", "key": "review"},
        {"type": "result", "agentId": "a1", "key": "review", "result": stored},
    ])
    return root, stored


def _nested_tree(tmp_path: Path, session: Path) -> Path:
    """``session`` re-laid as an archive's ``<uuid>/<uuid>.jsonl`` +
    ``<uuid>/<uuid>/subagents/``; returns the OUTER dir."""
    uuid = "03030303-0000-4000-8000-000000000003"
    outer = tmp_path / "archive" / "slug" / uuid
    outer.mkdir(parents=True)
    shutil.copy(session, outer / f"{uuid}.jsonl")
    shutil.copytree(session.with_suffix(""), outer / uuid)
    return outer


def _lines(c: Condensed) -> list[str]:
    return c.text.split("\n")


def _total(path: Path, voice: Voice) -> tuple[int, int]:
    recs = [r for r in tallyhouse.records(path) if r.voice is voice]
    return len(recs), sum(len(r.text) for r in recs)


# ── voice-faithful rendering ─────────────────────────────────────────────────


def test_fake_corpus_renders_the_human_prompt_verbatim_with_its_source_tag():
    """Mutation: HUMAN head labelled from ``Pause.prompt`` / tag hard-coded.

    One typed prompt: its voice and source on the head line, every HUMAN char
    emitted."""
    c = condense(FAKE_SESSION)

    assert c.orphan is False
    assert "[1] HUMAN (typed): please help with the fake task" in _lines(c)
    assert c.human_chars == len("please help with the fake task")
    assert c.census["human"] == Tally(1, c.human_chars, 0, 0)
    assert c.pauses == 1 and c.drop_stage == 0 and c.truncated is False


def test_injected_pointer_carries_kind_size_and_first_line():
    """Mutation: ``injected_kind`` keyed on body text (every isMeta record
    reported as its tag), or the kind/quote dropped from the pointer.

    Transcript 14 holds an ``isMeta`` skill body (84 chars) and command envelopes.
    Tag, never filter: the FACT of each injection survives — kind, size, first 80
    chars."""
    c = condense(F14)

    assert any(
        line.startswith('    [injected meta 84 chars elided: "Base directory for this skill:')
        for line in _lines(c)
    ), c.text
    assert any(
        line.startswith('    [injected skill_preamble 90 chars elided: "<command-message>sample-notes</command-message>')
        for line in _lines(c)
    ), c.text
    # The quote is the whitespace-flattened first 80 chars — one declared transform.
    quote = next(line for line in _lines(c) if "skill_preamble 90" in line)
    assert quote.endswith('"]') and len(quote.split(': "', 1)[1]) <= 80 + 2


def test_preamble_block_precedes_pause_one_and_is_censused(invented):
    """Mutation: records before pause 1's ``first_record_index`` skipped.

    The abandoned session opens with an ``isMeta`` caveat (195 chars) before its
    first prompt. It renders as ``[0] PREAMBLE`` and the INJECTED census still
    totals 4 — nothing before the first prompt is lost."""
    c = condense(invented.abandoned)
    lines = _lines(c)

    i0 = lines.index("[0] PREAMBLE (1 records)")
    assert lines[i0 + 1].startswith('    [injected meta 195 chars elided: "<local-command-caveat>')
    assert lines[i0 + 2].startswith("[1] ")
    assert c.census["injected"].emitted_records + c.census["injected"].elided_records == 4


def test_human_head_is_the_raw_record_text_not_the_stripped_prompt(invented):
    """Mutation: ``Pause.prompt`` (stripped) used for the HUMAN span.

    Every prompt of the long session ends in blank lines. Rule (a):
    byte-verbatim, and ``human_chars`` equals the ``Record.text`` sum."""
    c = condense(invented.long)
    n, chars = _total(invented.long, Voice.HUMAN)

    assert (n, chars) == (3, 13470)
    assert c.human_chars == chars
    assert c.census["human"] == Tally(3, 13470, 0, 0)
    # An older file has no promptSource: the tag says so (``shape``),
    # it is not invented. Mutation: tag hard-coded to ``typed``.
    assert any(line.startswith("[3] HUMAN (shape): ") for line in _lines(c))
    assert "(typed" not in c.text


def test_interleaving_is_kept_claude_of_pause_one_precedes_head_of_pause_two(invented):
    """Mutation: user turns and assistant text rendered as two flat lists.

    Prompts and answers stay in order: pause n's head, its CLAUDE line, then pause
    n+1's head."""
    kinds = [line.strip().split(" ", 2)[0 if line.startswith(" ") else 1]
             for line in _lines(condense(invented.long))
             if line.startswith(("[", "    CLAUDE (closing,"))]

    assert kinds == ["HUMAN", "CLAUDE"] * 3


def test_tools_line_is_first_use_order_and_the_rendering_is_deterministic(tmp_path: Path, invented):
    """Mutation: tools line built from a ``set`` / sorted; census from a dict in
    observed order. Two calls give the same bytes."""
    a, b = condense(invented.long), condense(invented.long)

    assert a.text == b.text and a.census == b.census and a.runs == b.runs
    tools = [line for line in _lines(a) if line.startswith("    tools: ")]
    assert tools[0] == "    tools: Bash×1 Read×1   tool_errors: 1"  # Bash was called first

    # First-use order is not alphabetical order: Read before Bash stays so.
    path = _jsonl(tmp_path / "p" / "s.jsonl", [
        _user("go", promptSource="typed"),
        _assistant(None, ("Read",)), _result("a"),
        _assistant(None, ("Bash", "Read")), _result("b"),
        _assistant("done"),
    ])
    assert "    tools: Read×2 Bash×1   tool_errors: 0" in _lines(condense(path))


def test_census_has_all_seven_voices_in_declaration_order_even_when_absent(invented):
    """Mutation: census keyed by observed voices only.

    The headless session has no HUMAN, SUBAGENT or TEAMMATE record; the
    keys are still there, zeroed, in ``Voice`` order."""
    c = condense(invented.headless)

    assert list(c.census) == [v.value for v in Voice]
    assert c.census["human"] == Tally(0, 0, 0, 0)
    assert c.census["teammate"] == Tally(0, 0, 0, 0)


@pytest.mark.parametrize("name", [*(p.name for p in sorted(SHIPPED.glob("*.jsonl"))),
                                  "long", "headless", "abandoned"])
def test_census_is_total_over_the_main_file(name: str, invented):
    """Mutation: ``injected="pointer"`` records not counted as elided.

    For every voice, emitted + elided equals the number of records of that
    voice in the main file, and the chars equal their ``len(Record.text)`` sum."""
    path = getattr(invented, name) if hasattr(invented, name) else SHIPPED / name
    c = condense(path)
    for v in Voice:
        n, chars = _total(path, v)
        t = c.census[v.value]
        assert t.emitted_records + t.elided_records == n, (path.name, v)
        assert t.emitted_chars + t.elided_chars == chars, (path.name, v)


def test_closing_line_always_carries_shown_over_total(invented):
    """Mutation: the ``(closing, shown/total chars)`` marker dropped when
    nothing was clipped. The long session's replies are 1,409 chars (clipped to
    600)."""
    c = condense(invented.long)
    assert any(line.startswith("    CLAUDE (closing, 600/1,409 chars): ") for line in _lines(c))
    c_full = condense(invented.long, assistant_trunc=10_000)
    assert any(line.startswith("    CLAUDE (closing, 1,409/1,409 chars): ") for line in _lines(c_full))
    assert c_full.census["assistant"].emitted_records >= 1


def test_narration_pointer_in_closing_mode_and_every_block_in_all_mode(tmp_path: Path):
    """Mutation: narration pointer omitted (narration silently vanishes).

    Two assistant text blocks between tool calls: ``closing`` mode points at
    them; ``all`` mode renders each as its own CLAUDE line, in file order."""
    path = _jsonl(tmp_path / "p" / "s.jsonl", [
        _user("do it", promptSource="typed", ts="2026-08-21T09:00:00Z"),
        _assistant("Let me read.", ("Read",)),
        _result("file body"),
        _assistant("Now the test.", ("Bash",)),
        _result("1 passed"),
        _assistant("All done."),
    ])
    closing = condense(path)
    every = condense(path, assistant="all")

    assert "    narration×2 25 chars elided" in _lines(closing)
    assert "    CLAUDE (closing, 9/9 chars): All done." in _lines(closing)
    assert "narration×" not in every.text
    assert "    CLAUDE (12/12 chars): Let me read." in _lines(every)
    assert "    CLAUDE (13/13 chars): Now the test." in _lines(every)
    assert every.census["assistant"] == Tally(3, 34, 0, 0)
    assert closing.census["assistant"] == Tally(1, 9, 2, 25)


def test_pause_tool_errors_and_record_tool_results_are_field_reads(tmp_path: Path):
    """Mutation: ``Pause.tool_errors`` left 0 / ``Record.tool_results`` drops
    ``is_error``. One ``is_error`` result shows on the tools line, in
    ``Condensed.tool_errors``, and on the record."""
    path = _jsonl(tmp_path / "p" / "s.jsonl", [
        _user("run it", promptSource="typed"),
        _assistant("Running.", ("Bash",)),
        _result("boom", is_error=True),
        _assistant("It failed."),
    ])
    c = condense(path)
    (pause,) = list(tallyhouse.pauses(path))
    rec = list(tallyhouse.records(path))[2]

    assert "    tools: Bash×1   tool_errors: 1" in _lines(c)
    assert c.tool_errors == 1 and pause.tool_errors == 1
    assert "tool_errors=1" in _lines(c)[0]
    assert rec.tool_results[0].is_error is True and rec.tool_results[0].text == "boom"
    assert next(tallyhouse.records(path)).tool_results == ()


def test_subagents_block_keeps_the_status_marker_verbatim(invented):
    """Mutation: the SUBAGENTS entry drops its ``(shown/total chars)`` marker
    or rewrites ``?`` as a friendlier word. The headless session's two agents report
    no status token; ``?`` is the structural answer and stays."""
    c = condense(invented.headless)
    last = _lines(c)[-1]
    flat = [len(" ".join(r.report_text.split())) for r in tallyhouse.subagents(invented.headless)]

    assert flat == [1_583, 743]
    assert last.startswith("SUBAGENTS (2): [workflow-subagent] ? (200/1,583 chars) \"")
    assert " · [workflow-subagent] ? (200/743 chars) \"" in last
    assert c.agents == 2
    assert c.runs == Tally(0, 400, 2, sum(flat) - 400)


def test_subagents_omit_keeps_the_count_and_counts_every_run_elided(invented):
    """Mutation: ``subagents="omit"`` drops the block entirely (a filter)."""
    c = condense(invented.headless, subagents="omit")

    assert _lines(c)[-1] == "SUBAGENTS (2): elided"
    assert c.runs == Tally(0, 0, 2, 1_583 + 743)


def test_injected_omit_collapses_to_one_aggregate_pointer(invented):
    """Mutation: ``injected="omit"`` emits nothing (a filter).

    Pause 2 of the abandoned session holds two records the CLI wrote after its
    head; the aggregate pointer says so, at its position."""
    c = condense(invented.abandoned, injected="omit")
    lines = _lines(c)
    i2 = next(i for i, line in enumerate(lines) if line.startswith("[2] "))

    assert lines[i2 + 1] == "    injected×2 307 chars elided"
    assert c.census["injected"].elided_records == 4


def test_injected_verbatim_renders_the_body_as_a_clipped_span():
    """Mutation: ``injected="verbatim"`` ignored (pointer rendered anyway)."""
    c = condense(F14, injected="verbatim")

    assert any(
        line.startswith("    INJECTED (skill_preamble, 90/90 chars): <command-message>sample-notes")
        for line in _lines(c)
    ), c.text
    assert c.census["injected"].emitted_records == 5


# ── the budget ladder ────────────────────────────────────────────────────────


def test_stage_1_clips_the_pasted_head_before_any_closing_prose(invented):
    """Mutation: stage 1 removed (PASTED/TEAMMATE spans untouched until stage 2).

    The headless session's head is a 6,735-char ``PROMPT (sdk)`` — PASTED by
    voice. A budget that fits once the head is capped at 600 lands at
    ``drop_stage == 1`` with the closing prose still at its default clip."""
    natural = condense(invented.headless).natural_chars
    c = condense(invented.headless, budget_chars=natural - 6000)

    assert c.drop_stage == 1 and c.truncated is True
    assert _lines(c)[2].startswith("[1] PROMPT (sdk, 600/6,735 chars): # SAMPLE BRIEF")
    assert any(line.startswith("    CLAUDE (closing, 600/") for line in _lines(c))
    assert c.human_chars == 0 and c.chars <= natural - 6000


def test_stage_2_clips_closing_prose_while_every_human_char_survives(invented):
    """Mutation: stage order swapped (HUMAN clipped before closing prose).

    The long session: 13,470 HUMAN chars, three closing spans at 600. A budget 500
    under natural fits once the shared cap halves to 300 — stage 2, and
    ``human_chars`` unchanged."""
    natural = condense(invented.long).natural_chars
    c = condense(invented.long, budget_chars=natural - 500)

    assert c.drop_stage == 2 and c.truncated is True
    assert c.human_chars == 13470
    assert any(line.startswith("    CLAUDE (closing, 300/") for line in _lines(c))


def test_truncated_is_false_without_a_budget_and_true_from_stage_one():
    """Mutation: ``truncated`` left False after a drop."""
    c0 = condense(F14)
    assert c0.truncated is False and c0.drop_stage == 0 and c0.chars == c0.natural_chars

    c2 = condense(F14, budget_chars=c0.natural_chars - 400)
    assert c2.drop_stage >= 1 and c2.truncated is True


def test_budget_bounds_the_text_and_natural_chars_is_constant_across_a_sweep(invented):
    """Mutation: ``budget_chars`` exceeded by one char (``<`` vs ``<=`` in the
    fit check); ``natural_chars`` recomputed per budget; step 5 left out, so that a
    whole pause goes where shorter prompts would have been enough.

    Stages must also be monotone as the budget falls — a ladder that jumps
    back is choosing by something other than size."""
    natural = condense(invented.long).natural_chars
    stages: list[int] = []
    for budget in range(natural + 100, 500, -300):
        c = condense(invented.long, budget_chars=budget)
        assert c.chars <= budget, budget
        assert c.natural_chars == natural
        assert c.truncated is (c.drop_stage >= 1)
        stages.append(c.drop_stage)
    assert stages == sorted(stages)
    assert stages[0] == 0 and stages[-1] == 7
    assert 5 in stages, "long prompts are cut before a whole pause is dropped"

    # The exact boundary: a budget one char under a stage result must not be
    # answered with that result.
    c2 = condense(invented.long, budget_chars=natural - 500)
    c3 = condense(invented.long, budget_chars=c2.chars - 1)
    assert c3.chars <= c2.chars - 1


def test_stage_6_drops_middle_pauses_and_keeps_first_and_last(invented):
    """Mutation: stage 6 drops from the end (pause 3 before pause 2).

    The long session has three pauses. At the first budget that reaches stage 6 the
    text holds pause 1 and pause 3 with the elision marker between them."""
    natural = condense(invented.long).natural_chars
    hit = None
    for budget in range(natural, 500, -50):
        c = condense(invented.long, budget_chars=budget)
        if c.drop_stage == 6:
            hit = c
            break
    assert hit is not None, "no budget reached stage 6"
    lines = _lines(hit)
    heads = [line[:3] for line in lines if line.startswith("[")]

    assert heads == ["[1]", "[… ", "[3]"]
    assert any(line.startswith("[… pauses 2–2 elided, ") for line in lines)
    assert hit.pauses == 2
    # Pause 2's prompt is elided, not lost: the census still totals 13,470 HUMAN chars.
    h = hit.census["human"]
    assert h.emitted_chars + h.elided_chars == 13470 and h.emitted_records + h.elided_records == 3


def test_stage_6_never_drops_the_last_pause(tmp_path: Path):
    """Mutation: stage 6 may drop every pause but the first (``[1:-1]`` read as
    ``[1:]`` in the budget ladder).

    Five equal pauses, so that stage 6 drops one after the other. At every budget
    that ends there the first and the last are still in the text."""
    path = _jsonl(tmp_path / "p" / "s.jsonl", [
        row for n in range(1, 6)
        for row in (_user(f"part {n}", promptSource="typed"), _assistant(f"Reply {n}."))])
    natural = condense(path).natural_chars
    seen = set()
    for budget in range(natural, 0, -1):
        try:
            c = condense(path, budget_chars=budget)
        except BudgetTooSmall:
            break
        if c.drop_stage == 6:
            seen.add(c.pauses)
            heads = [line[:3] for line in _lines(c) if line.startswith("[")]
            assert (heads[0], heads[-1]) == ("[1]", "[5]"), (budget, heads)
    assert len(seen) > 1, "stage 6 has to drop more than one pause for this to say something"


def test_budget_too_small_is_loud_and_argv_class():
    """Mutation: ``BudgetTooSmall`` replaced by returning the empty string."""
    with pytest.raises(BudgetTooSmall) as info:
        condense(F14, budget_chars=10)
    assert info.value.exit_code == EXIT_ARGV
    assert isinstance(info.value, TallyhouseError)


def test_est_tokens_is_ceil_of_chars_over_three_point_five():
    """Mutation: ``CHARS_PER_TOKEN`` changed to 4."""
    c = condense(F14)

    assert Condensed.CHARS_PER_TOKEN == 3.5
    assert c.est_tokens == math.ceil(c.chars / 3.5)
    assert c.est_tokens != math.ceil(c.chars / 4)


def test_size_pointer_format_rounds_half_up_to_one_decimal():
    """Mutation: ``_size`` uses float rounding (banker's) or a thousands
    separator."""
    assert _size(245) == "245" and _size(999) == "999"
    assert _size(1000) == "1.0k" and _size(1050) == "1.1k" and _size(1049) == "1.0k"
    assert _size(6702) == "6.7k" and _size(11710) == "11.7k" and _size(3070) == "3.1k"
    # Half UP, in integers: 2,250 is exactly representable and banker's rounding
    # would say 2.2k; 1,150 is not, and float rounding would say 1.1k.
    assert _size(2250) == "2.3k" and _size(1150) == "1.2k"


# ── orphans and directories ──────────────────────────────────────────────────


def test_orphan_directory_renders_one_entry_per_run_with_real_content(tmp_path: Path):
    """Mutation: ``dispatch_prompt`` takes the first user record (the
    ``<enrichment>`` envelope) instead of the first SUBAGENT-voiced one; or the
    orphan path returns the stub."""
    root = _orphan_tree(tmp_path)
    c = condense(root)
    lines = _lines(c)

    assert c.orphan is True and c.human_chars == 0 and c.pauses == 0
    assert c.session_id == "orphan-sid" and c.agents == 1 and c.tool_errors == 1
    assert lines[0] == "ORPHAN orphan-sid agents=1 tool_errors=1"
    assert lines[1] == "SPAN: 2026-08-21T10:00:00Z..2026-08-21T10:00:09Z"
    assert lines[2] == "[Explore] DONE agent-scout lane=agent_file"
    assert lines[3].startswith(
        f'    [injected unknown_envelope {len(ENRICHMENT)} chars elided: "<enrichment> Context')
    # Byte-verbatim (rule a): the brief's trailing newline is kept, so the span
    # spills onto a second physical line — one grammar line.
    assert f"\n    DISPATCH: {BRIEF}" in c.text
    assert "    narration×1 8 chars elided" in lines
    assert "    tools: Read×2 Bash×1   tool_errors: 1" in lines
    assert c.text.endswith(f"    REPORT (closing, {len(REPORT)}/{len(REPORT)} chars): {REPORT}")
    # Census is over the agent-file lane: DISPATCH + REPORT emitted under
    # SUBAGENT; the narration record and the tool_use-only record are elided.
    assert c.census["subagent"] == Tally(2, len(BRIEF) + len(REPORT), 2, 8)
    assert c.census["injected"] == Tally(0, 0, 1, len(ENRICHMENT))
    assert c.census["tool"].elided_records == 2
    assert c.runs == Tally(1, len(REPORT), 0, 0)


def test_orphan_agent_run_exposes_the_five_agent_file_reads(tmp_path: Path):
    """Mutation: ``AgentRun.dispatch_prompt`` / ``report_text`` / ``tool_counts``
    / ``tool_errors`` / ``started_at`` left at their defaults."""
    root = _orphan_tree(tmp_path)
    (run,) = list(tallyhouse.subagents(root))

    assert run.dispatch_prompt == BRIEF
    assert run.report_text == REPORT
    assert run.tool_counts == {"Read": 2, "Bash": 1}
    assert list(run.tool_counts) == ["Read", "Bash"]
    assert run.tool_errors == 1
    assert run.started_at == "2026-08-21T10:00:00Z"


def test_orphan_records_and_pauses_are_empty_not_errors(tmp_path: Path):
    """Mutation: ``records()`` / ``pauses()`` raise on an orphan directory
    (empty main lane, agent-file lane under ``subagent_lanes``)."""
    root = _orphan_tree(tmp_path)

    assert list(tallyhouse.records(root)) == []
    assert list(tallyhouse.pauses(root)) == []
    side = list(tallyhouse.records(root, subagent_lanes=True))
    assert len(side) == 7 and all(r.lane is tallyhouse.VoiceLane.SIDECHAIN for r in side)
    assert list(tallyhouse.answered_questions(root)) == []


def test_wrong_directory_raises_slug_miss_never_an_empty_orphan(tmp_path: Path):
    """Mutation: a directory without ``subagents/`` renders an empty ORPHAN.

    ``workflows/`` alone holds run records and no agent output."""
    (tmp_path / "workflows").mkdir()
    with pytest.raises(SlugMiss) as info:
        condense(tmp_path)
    assert "workflows/" in info.value.hint
    with pytest.raises(SlugMiss):
        list(tallyhouse.records(tmp_path))


def test_orphan_with_a_window_is_an_error(tmp_path: Path):
    """Mutation: ``window`` silently ignored on an orphan."""
    with pytest.raises(TallyhouseError):
        condense(_orphan_tree(tmp_path), window=(1, 1))


def test_nested_archive_outer_dir_resolves_to_the_session_file(tmp_path: Path, invented):
    """Mutation: an archive's outer ``<uuid>/`` folder treated as an orphan
    (ladder rung 1 skipped)."""
    outer = _nested_tree(tmp_path, invented.headless)
    c = condense(outer)

    assert c.orphan is False
    assert c.session_id == outer.name
    assert c.agents == 2 and c.pauses == 1
    assert c.text.replace(outer.name, invented.headless.stem) == condense(invented.headless).text


def test_live_session_dir_resolves_via_its_sibling_file(tmp_path: Path):
    """Mutation: ladder rung 2 (``<dir>.parent/<dir.name>.jsonl``) skipped."""
    src = _jsonl(tmp_path / "p" / "sid.jsonl", [_user("hi", promptSource="typed"),
                                                _assistant("hello")])
    (tmp_path / "p" / "sid" / "subagents").mkdir(parents=True)
    c = condense(tmp_path / "p" / "sid")

    assert c.orphan is False and c.session_id == "sid" and c.human_chars == 2
    assert condense(str(src)).text == c.text


def test_journal_lane_entry_renders_the_stored_result_verbatim(tmp_path: Path):
    """Mutation: journal REPORT rendered from the summary-first composite
    (``_stringify_result``: summary twice); a journal entry given a
    ``DISPATCH:`` phrase."""
    root, stored = _journal_tree(tmp_path)
    c = condense(root)
    lines = _lines(c)

    assert lines[1] == "[review] ? a1 lane=journal"
    assert lines[2] == f"    REPORT (closing, {len(stored):,}/{len(stored):,} chars): {stored}"
    assert "DISPATCH" not in c.text
    assert c.text.count("the headline") == 1
    assert c.runs == Tally(1, len(stored), 0, 0)
    assert c.census["subagent"] == Tally(0, 0, 0, 0)   # no agent-file record to census


def test_orphan_with_subagents_dir_but_no_runs_is_a_true_zero(tmp_path: Path):
    """Mutation: an empty ``subagents/`` raises like a wrong path."""
    root = tmp_path / "p" / "empty-sid"
    (root / "subagents").mkdir(parents=True)
    c = condense(root)

    assert c.orphan is True and c.agents == 0
    assert c.text == "ORPHAN empty-sid agents=0 tool_errors=0"


def test_orphan_id_prefix_resolves_through_the_projects_dir(tmp_path: Path):
    """Mutation: the id-prefix search stops at ``*.jsonl`` and never tries
    ``<prefix>*/subagents/``."""
    _orphan_tree(tmp_path)
    cfg = tallyhouse.config(projects_dir=tmp_path, state_dir=tmp_path / "state")
    c = condense("orphan-s", config=cfg)

    assert c.orphan is True and c.session_id == "orphan-sid"


# The block and the prompt in ONE user record, voiced INJECTED because it opens
# with ``<enrichment>``. In ``_orphan_tree`` each has a record of its own.
WRAPPED_BRIEF = "Find the three call sites of foo() and report each.\n"
ENRICH_WRAPPED = (
    '<enrichment>\nid="sample-1"\nnotes:\n  - a long note that a hook put in front\n'
    "</enrichment>\n\n" + WRAPPED_BRIEF
)


def _orphan_one_record_enrichment(tmp_path: Path) -> Path:
    """An orphan whose agent file embeds the brief INSIDE the ``<enrichment>``
    envelope record — one record, INJECTED-voiced."""
    root = tmp_path / "proj" / "orphan-1rec"
    jl = _jsonl(root / "subagents" / "agent-subd.jsonl", [
        _user(ENRICH_WRAPPED, "2026-08-21T10:00:00Z"),
        _assistant("Looking.", ("Read",), ts="2026-08-21T10:00:02Z"),
        _assistant(REPORT, ts="2026-08-21T10:00:09Z"),
    ])
    jl.with_suffix(".meta.json").write_text(
        json.dumps({"name": "subd", "agentType": "general-purpose"}), encoding="utf-8")
    return root


def test_dispatch_prompt_recovers_the_brief_embedded_in_the_enrichment_record(tmp_path: Path):
    """Mutation: ``dispatch_prompt`` = 'first SUBAGENT-voiced user record' only,
    so a brief embedded after ``</enrichment>`` in the INJECTED envelope record
    is lost (dispatch_prompt == '').

    The recovered brief is the text after the envelope closes, verbatim."""
    root = _orphan_one_record_enrichment(tmp_path)
    (run,) = list(tallyhouse.subagents(root))

    assert run.dispatch_prompt == WRAPPED_BRIEF
    # The two-record shape is unaffected: a pure envelope yields no brief tail,
    # so the separate SUBAGENT record still supplies the dispatch.
    (two,) = list(tallyhouse.subagents(_orphan_tree(tmp_path)))
    assert two.dispatch_prompt == BRIEF


def test_orphan_one_record_enrichment_splits_envelope_and_dispatch(tmp_path: Path):
    """Mutation: the one-record enrichment renders whole as a single injected
    pointer, burying the brief in an 80-char quote (and, for a large envelope,
    showing 0 brief chars). The render must SPLIT it: the envelope to a pointer
    sized to the machinery only, the brief to its own DISPATCH line — one record,
    two grammar lines, sharing one rec id so the census stays total."""
    root = _orphan_one_record_enrichment(tmp_path)
    c = condense(root)
    envelope = ENRICH_WRAPPED[: ENRICH_WRAPPED.rfind(WRAPPED_BRIEF)]

    # The pointer is sized to the envelope, NOT the whole record; the brief is
    # verbatim on a DISPATCH line (byte-verbatim: its trailing newline spills to
    # a second physical line — still one grammar line).
    assert any(
        line.startswith(f'    [injected unknown_envelope {_size(len(envelope))} chars elided: "<enrichment>')
        for line in _lines(c)
    ), c.text
    assert f"\n    DISPATCH: {WRAPPED_BRIEF}" in c.text

    # The census is total: the one INJECTED record is emitted for its
    # brief chars and elided for its envelope chars, split across the two lines.
    assert c.census["injected"] == Tally(0, len(WRAPPED_BRIEF), 1, len(envelope))
    assert c.human_chars == 0 and c.orphan is True
    for v in Voice:
        recs = [r for r in tallyhouse.records(root, subagent_lanes=True) if r.voice is v]
        t = c.census[v.value]
        assert t.emitted_records + t.elided_records == len(recs), v
        assert t.emitted_chars + t.elided_chars == sum(len(r.text) for r in recs), v


def _orphan_two_agent_files(tmp_path: Path) -> Path:
    """An orphan with TWO agent files, each a two-record enrichment + report,
    with DISTINCT briefs and reports so a cross-file record-id COLLISION is
    detectable in the census."""
    root = tmp_path / "proj" / "orphan-2files"
    for name, brief, report in (
        ("scoutA", "Brief A: find the alpha call sites.\n", "STATUS: DONE\nalpha at a.py:10\n"),
        ("scoutB", "Brief B: audit the beta module thoroughly and at length.\n",
         "STATUS: DONE_WITH_CONCERNS\nbeta at b.py:22 and c.py:7 and d.py:99\n"),
    ):
        jl = _jsonl(root / "subagents" / f"agent-{name}.jsonl", [
            _user("<enrichment>\nctx\n</enrichment>", "2026-08-21T10:00:00Z"),
            _user(brief, "2026-08-21T10:00:01Z"),
            _assistant(report, ts="2026-08-21T10:00:09Z"),
        ])
        jl.with_suffix(".meta.json").write_text(
            json.dumps({"name": name, "agentType": "Explore"}), encoding="utf-8")
    return root


def test_multi_agent_file_orphan_gives_every_lane_record_a_unique_id(tmp_path: Path):
    """Mutation: the orphan record-id scheme numbers per file (ids restart at 1)
    instead of running on across agent files, so file 2's records collide with
    file 1's, ``shown_by_rec`` merges, and the census miscounts.

    With unique cross-file ids the SUBAGENT census is exactly the two briefs and
    two reports emitted, and totality holds over the whole agent-file lane."""
    root = _orphan_two_agent_files(tmp_path)
    c = condense(root)

    assert c.orphan is True and c.agents == 2
    assert "agent-scoutA lane=agent_file" in c.text and "agent-scoutB lane=agent_file" in c.text
    assert "alpha at a.py:10" in c.text and "beta at b.py:22 and c.py:7 and d.py:99" in c.text

    briefs = len("Brief A: find the alpha call sites.\n") \
        + len("Brief B: audit the beta module thoroughly and at length.\n")
    reports = len("STATUS: DONE\nalpha at a.py:10\n") \
        + len("STATUS: DONE_WITH_CONCERNS\nbeta at b.py:22 and c.py:7 and d.py:99\n")
    assert c.census["subagent"] == Tally(4, briefs + reports, 0, 0)

    # Total over the combined agent-file lane — an id collision
    # would break this because two records would share one ``shown_by_rec`` slot.
    for v in Voice:
        recs = [r for r in tallyhouse.records(root, subagent_lanes=True) if r.voice is v]
        t = c.census[v.value]
        assert t.emitted_records + t.elided_records == len(recs), v
        assert t.emitted_chars + t.elided_chars == sum(len(r.text) for r in recs), v


# ── window ───────────────────────────────────────────────────────────────────


def test_window_attaches_runs_to_the_pause_they_started_under(tmp_path: Path, invented):
    """Mutation: ``window`` ignores run attachment (lists every run).

    The headless session under ``window=(1, 1)`` lists both runs. A two-pause
    session whose pause 2 starts AFTER the runs lists none under ``(2, 2)``."""
    c = condense(invented.headless, window=(1, 1))
    assert _lines(c)[0].endswith("pauses=1..1 of 1 agents=2 tool_errors=0")
    assert _lines(c)[-1].startswith("SUBAGENTS (2): ")

    src = _jsonl(tmp_path / "p" / "sid.jsonl", [
        _user("first", ts="2026-08-21T09:00:00Z", promptSource="typed"),
        _assistant("ok one", ts="2026-08-21T09:00:05Z"),
        _user("second", ts="2026-08-21T12:00:00Z", promptSource="typed"),
        _assistant("ok two", ts="2026-08-21T12:00:05Z"),
    ])
    _jsonl(src.parent / "sid" / "subagents" / "agent-early.jsonl", [
        _user("brief", "2026-08-21T09:00:01Z"),
        _assistant("STATUS: DONE early", ts="2026-08-21T09:00:03Z"),
    ])
    w1 = condense(src, window=(1, 1))
    w2 = condense(src, window=(2, 2))

    assert _lines(w1)[-1].startswith('SUBAGENTS (1): [agent-early] DONE (18/18 chars) "STATUS: DONE early"')
    assert _lines(w2)[-1] == "SUBAGENTS (0):"
    assert "[1] HUMAN" not in w2.text and "[2] HUMAN (typed): second" in w2.text
    assert w2.pauses == 1 and w2.human_chars == len("second")
    assert _lines(w2)[0].endswith("pauses=2..2 of 2 agents=1 tool_errors=0")
    # Census stays total: pause 1's prompt is elided, not forgotten.
    assert w2.census["human"] == Tally(1, 6, 1, 5)
    with pytest.raises(TallyhouseError):
        condense(src, window=(2, 3))


# ── public surface and CLI ───────────────────────────────────────────────────


def test_condense_is_public():
    """Mutation: ``condense`` left off ``__all__`` / shadowed by its module."""
    import inspect

    assert inspect.isfunction(tallyhouse.condense)
    for name in ("condense", "Condensed", "Tally", "ToolResult", "BudgetTooSmall"):
        assert name in tallyhouse.__all__, name


def _cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = cli_main(argv, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def test_cli_condense_subcommand_text_json_and_budget(invented):
    """Mutation: subcommand missing; ``--budget-chars`` / ``--injected`` not
    threaded through; JSON payload lacking a number."""
    common = ["--projects-dir", str(FAKE / "projects"), "--state-dir", str(FAKE / "state")]
    rc, out, _ = _cli(["condense", "1111", *common])
    assert rc == 0
    assert out.rstrip("\n") == condense(FAKE_SESSION).text

    rc, out, _ = _cli(["condense", str(invented.abandoned), "--json", "--injected", "omit", *common])
    assert rc == 0
    payload = json.loads(out)
    assert payload["schema"] == "tallyhouse-condense/v1"
    for key in ("chars", "natural_chars", "est_tokens", "human_chars", "census", "runs",
                "truncated", "drop_stage", "orphan", "pauses", "agents", "tool_errors", "text"):
        assert key in payload, key
    assert "injected×2 307 chars elided" in payload["text"]
    assert list(payload["census"]) == [v.value for v in Voice]

    natural = condense(invented.long).natural_chars
    rc, out, _ = _cli(["condense", str(invented.long), "--json", "--budget-chars", str(natural - 500), *common])
    assert rc == 0 and json.loads(out)["drop_stage"] == 2

    rc, _, err = _cli(["condense", str(invented.long), "--budget-chars", "10", *common])
    assert rc == EXIT_ARGV and "budget_chars=10" in err


def test_cli_condense_help_names_no_internal_paths():
    """Mutation: a default or help string leaking a machine path."""
    import contextlib

    from tallyhouse.cli import build_parser

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), pytest.raises(SystemExit):
        build_parser().parse_args(["condense", "--help"])
    assert "--budget-chars" in buf.getvalue()
    assert "/home" + "/" not in buf.getvalue()
