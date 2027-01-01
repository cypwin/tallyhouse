"""Text that Claude Code wrote never reads as the user's.

Five ways in which it could, each with tests: an SDK prompt counted as a human
prompt, an envelope trusted for its ``promptSource``, an invisible character in front
of an envelope, teammate text in a mid-turn attachment, and a question page answered
inside the tool call itself.

Half of these tests guard the other side: words the user did type must stay
HUMAN, whatever tag they mention, paste or follow.

Every record is synthetic: real record shapes, invented text. Each test's
docstring names the mutation it catches.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from tallyhouse import AnsweredQuestion, answered_questions, boundary, condense, errors
from tallyhouse.cli import main
from tallyhouse.voice import Lane, Voice, classify, mid_turn_text, voice_census, voices

SID = "00000000-0000-4000-8000-0000000000fa"
ZWSP, ZWNJ, ZWJ, BOM = "\u200b", "\u200c", "\u200d", "\ufeff"
TEAMMATE = "Another Claude session sent a message:\nthe sample build is done"
PEER_TAGS = ("agent-message", "cross-session-message", "teammate-message")


def _user(content: object, **kw: object) -> dict:
    return {"type": "user", "sessionId": SID, "version": "2.1.302", "cwd": "/work/demo",
            "timestamp": "2026-12-01T10:00:00.000Z",
            "message": {"role": "user", "content": content}, **kw}


def _assistant(content: list[dict]) -> dict:
    return {"type": "assistant", "sessionId": SID, "version": "2.1.302",
            "timestamp": "2026-12-01T10:01:00.000Z",
            "message": {"role": "assistant", "content": content}}


def _text(text: str) -> dict:
    return {"type": "text", "text": text}


def _queued(prompt: object, **att: object) -> dict:
    return {"type": "attachment", "sessionId": SID,
            "attachment": {"type": "queued_command", "commandMode": "prompt",
                           "prompt": prompt, **att}}


def _voice(rec: dict, *, trust: bool = True) -> Voice | None:
    return classify(rec, lane=Lane.MAIN, trust_prompt_source=trust)


def _kind(rec: dict, *, trust: bool = True) -> str | None:
    return boundary.classify_user_record(rec, trust_prompt_source=trust)


def _write(tmp_path: Path, recs: list[dict]) -> Path:
    path = tmp_path / f"{SID}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return path


# ── an SDK prompt has its own trigger kind ───────────────────────────────────


def test_sdk_prompt_is_its_own_kind_and_agrees_with_the_voice_layer():
    """Mutation: an ``sdk`` record that looks like a brief returns
    ``human_prompt`` again, while the voice layer says PASTED."""
    rec = _user("Audit the sample module.", promptSource="sdk")
    assert _kind(rec) == boundary.SDK_PROMPT == "sdk_prompt"
    assert _voice(rec) is Voice.PASTED
    assert boundary.SDK_PROMPT in boundary.TRIGGER_KINDS


def test_sdk_kind_needs_a_trusted_prompt_source():
    """Mutation: ``sdk_prompt`` given out when ``promptSource`` is not trusted,
    a field that mode promises not to read."""
    assert _kind(_user("Audit the sample module.", promptSource="sdk"), trust=False) \
        == boundary.HUMAN_PROMPT


def test_trigger_census_counts_sdk_prompts_apart_from_human_ones():
    """Mutation: the census folds ``sdk`` prompts into ``human_prompt``."""
    recs = [_user("typed words", promptSource="typed"),
            _user("brief one", promptSource="sdk"),
            _user("brief two", promptSource="sdk")]
    assert boundary.trigger_census(recs, trust_prompt_source=True) == {
        "human_prompt": 1, "sdk_prompt": 2}


def test_sdk_prompts_still_start_pauses_beside_typed_ones():
    """Mutation: ``starts_pause`` left at ``human_prompt`` alone. In a file
    holding both, the unattended run's work folds into the typed pause (and the
    fallback cannot help: a human prompt exists)."""
    recs = [_user("typed words", promptSource="typed"),
            _assistant([_text("first reply")]),
            _user("Audit the sample module.", promptSource="sdk"),
            _assistant([_text("second reply")])]
    ps = boundary.segment(recs, trust_prompt_source=True)
    assert [(p.trigger_kind, p.origin, p.final_text) for p in ps] == [
        ("human_prompt", "human", "first reply"), ("sdk_prompt", "sdk", "second reply")]


def test_condense_labels_an_sdk_head_as_a_prompt(tmp_path):
    """Mutation: ``condense`` still looks for ``human_prompt`` when it labels an
    SDK head, so it renders as ``PASTED (sdk_prompt)``."""
    path = _write(tmp_path, [_user("Audit the sample module.", promptSource="sdk"),
                             _assistant([_text("done")])])
    assert "[1] PROMPT (sdk): Audit the sample module." in condense(path).text


def test_the_tag_shaped_count_still_covers_sdk_prompts():
    """Mutation: the count of tag-shaped prompts takes ``human_prompt`` only, so a
    new envelope stamped ``sdk`` opens pauses without a warning."""
    rec = _user('<NewWrapper kind="x">\nbody', promptSource="sdk")
    assert _kind(rec) == boundary.SDK_PROMPT
    assert boundary.tag_shaped_human_prompts([rec], trust_prompt_source=True) == 1


# ── what a record opens with is checked before promptSource ──────────────────


@pytest.mark.parametrize("src", ["typed", "queued"])
@pytest.mark.parametrize("tag", sorted(boundary._ENVELOPE_TO_KIND))
def test_known_envelope_outranks_a_human_prompt_source(tag, src):
    """Mutation: ``typed``/``queued`` trusted before the envelope test, in
    either layer."""
    rec = _user(f"<{tag}>x</{tag}>", promptSource=src)
    assert _kind(rec) == boundary._ENVELOPE_TO_KIND[tag]
    assert _voice(rec) is Voice.INJECTED


def test_teammate_text_outranks_a_human_prompt_source():
    """Mutation: the untagged teammate marker left out of the check that runs
    before ``promptSource``."""
    rec = _user(TEAMMATE, promptSource="typed")
    assert _kind(rec) == boundary.TEAMMATE_MESSAGE
    assert _voice(rec) is Voice.TEAMMATE


@pytest.mark.parametrize("trust", [True, False])
def test_compact_summary_flag_outranks_everything(trust):
    """Mutation: ``isCompactSummary`` not read. The text carries no compact
    marker, so only the flag can tell in either kind of file."""
    rec = _user("Summary: the sample work so far.", promptSource="typed", isCompactSummary=True)
    assert _kind(rec, trust=trust) == boundary.COMPACT_BOUNDARY
    assert _voice(rec, trust=trust) is Voice.PASTED


@pytest.mark.parametrize("text", [
    "<html>\n<body>why does this render wrong?</body>",
    '<pasted_content id="ab12">\nsample log\n</pasted_content>\nwhat is this?',
    "why did <command-name>/plan</command-name> show up here?",
    "look:\n<system-reminder>sample</system-reminder>",
    "This session is being continued from a previous conversation, you said. Why?",
    f"why is there an {TEAMMATE}",
])
def test_typed_words_stay_human(text):
    """Mutation: the check before ``promptSource`` widened from the known
    envelopes at the START to any tag, to a tag further in, or to the compact
    marker's wording. ``<pasted_content …>`` is a real shape: the CLI wraps
    what the user pastes, at the head of a prompt they typed."""
    for src in ("typed", "queued"):
        rec = _user(text, promptSource=src)
        assert _kind(rec) == boundary.HUMAN_PROMPT
        assert _voice(rec) is Voice.HUMAN


def test_typed_words_after_a_machine_block_stay_human():
    """Mutation: the envelope test runs on the joined text. The IDE puts an
    ``<ide_opened_file>`` block in front of the words the user typed, in the
    same record; those words must not be lost. All blocks machine: injected."""
    ide = _text("<ide_opened_file>sample.py</ide_opened_file>")
    mixed = _user([ide, _text("rename this function")], promptSource="typed")
    assert _kind(mixed) == boundary.HUMAN_PROMPT
    assert _voice(mixed) is Voice.HUMAN
    alone = _user([ide, _text("  \n")], promptSource="typed")
    assert _kind(alone) == boundary.SYSTEM_REMINDER
    assert _voice(alone) is Voice.INJECTED


def test_typed_image_without_text_stays_human():
    """Mutation: "no text block is the user's" read as "every block is
    machine text", so an image sent alone loses its voice."""
    rec = _user([{"type": "image", "source": {}}], promptSource="typed")
    assert _voice(rec) is Voice.HUMAN


@pytest.mark.parametrize("src", ["typed", "queued"])
@pytest.mark.parametrize("kind", ["image", "document"])
@pytest.mark.parametrize("attached_first", [True, False])
def test_attachment_beside_a_machine_block_stays_human(attached_first, kind, src):
    """Mutation: non-text blocks ignored when deciding that every block is
    machine text. A screenshot sent while a file is open in the IDE has one
    text block, the CLI's; the image is still the user's."""
    content = [_text("<ide_opened_file>sample.py</ide_opened_file>"),
               {"type": kind, "source": {}}]
    rec = _user(content[::-1] if attached_first else content, promptSource=src)
    assert _kind(rec) == boundary.HUMAN_PROMPT
    assert _voice(rec) is Voice.HUMAN


def test_attachment_beside_a_machine_block_starts_its_own_pause():
    """Mutation: as above, seen from the pause layer: the reply to the image is
    folded into the pause before it."""
    shot = [_text("<ide_opened_file>sample.py</ide_opened_file>"),
            {"type": "image", "source": {}}]
    recs = [_user("typed words", promptSource="typed"), _assistant([_text("one")]),
            _user(shot, promptSource="typed"), _assistant([_text("two")])]
    assert [p.final_text for p in boundary.segment(recs, trust_prompt_source=True)] \
        == ["one", "two"]


def test_compact_summary_flag_outranks_an_attachment():
    """Mutation: the attachment check placed before ``isCompactSummary``, which
    is a field and settles the record whatever blocks it holds."""
    rec = _user([_text("Summary: sample."), {"type": "image", "source": {}}],
                promptSource="typed", isCompactSummary=True)
    assert _kind(rec) == boundary.COMPACT_BOUNDARY
    assert _voice(rec) is Voice.PASTED


# ── invisible characters do not hide an envelope ─────────────────────────────


@pytest.mark.parametrize("lead", [
    ZWSP, BOM, f" {ZWSP}\n{ZWJ} ", ZWNJ * 500, "\u00ad", "\u202a", "\u2066"],
    ids=["zwsp", "bom", "mixed-with-space", "long-run", "soft-hyphen", "bidi", "isolate"])
@pytest.mark.parametrize("trust", [True, False])
def test_leading_format_characters_do_not_hide_machine_text(lead, trust):
    """Mutation: the opener test uses ``lstrip()`` alone (no category Cf), or
    strips a single character, or only a fixed-width head of the text."""
    src = {"promptSource": "typed"} if trust else {}
    env = _user(f"{lead}<task-notification>x</task-notification>", **src)
    assert _kind(env, trust=trust) == boundary.TASK_NOTIFICATION
    assert _voice(env, trust=trust) is Voice.INJECTED
    assert boundary.injected_kind(env) == boundary.TASK_NOTIFICATION
    mate = _user(lead + TEAMMATE, **src)
    assert _kind(mate, trust=trust) == boundary.TEAMMATE_MESSAGE
    assert _voice(mate, trust=trust) is Voice.TEAMMATE
    assert boundary.is_envelope_text(f"{lead}<some-new-tag>x")


def test_format_characters_inside_the_tag_do_not_hide_it():
    """Mutation: only a leading run is stripped, so ``<task-<ZWSP>notification>``
    still passes as typed-looking text."""
    rec = _user(f"<task-{ZWSP}notification>x")
    assert _kind(rec, trust=False) == boundary.TASK_NOTIFICATION
    assert _voice(rec, trust=False) is Voice.INJECTED


def test_other_untrusted_openers_see_through_format_characters():
    """Mutation: the interrupt marker, the compact marker or the unknown-tag
    count still tested on ``lstrip()`` text."""
    assert _kind(_user(ZWSP + "[Request interrupted by user]"), trust=False) \
        == boundary.INTERRUPTED
    assert _kind(_user(ZWSP + boundary._COMPACT_MARKERS[0]), trust=False) \
        == boundary.COMPACT_BOUNDARY
    assert _kind(_user(ZWSP + "<some_future_tag>x"), trust=False) == boundary.UNKNOWN_ENVELOPE


def test_pause_interrupted_sees_through_format_characters():
    """Mutation: ``segment``'s interrupt check keeps ``lstrip()``."""
    recs = [_user("typed words", promptSource="typed"),
            _user(ZWSP + "[Request interrupted by user]")]
    [pause] = boundary.segment(recs, trust_prompt_source=True)
    assert pause.interrupted is True


def test_the_tag_shaped_count_sees_through_format_characters():
    """Mutation: ``tag_shaped_human_prompts`` keeps ``lstrip()``."""
    rec = _user(f'{ZWSP}<NewWrapper kind="x">y')
    assert boundary.tag_shaped_human_prompts([rec], trust_prompt_source=False) == 1


def test_interrupt_redelivery_sees_through_format_characters():
    """Mutation: ``voice._is_interrupt`` keeps ``lstrip()``, so the re-delivered
    copy of one message counts twice."""
    recs = [_queued("make it blue", origin={"kind": "human"}),
            _user(ZWSP + "[Request interrupted by user]"),
            _user("make it blue", promptSource="typed")]
    assert voices(recs, trust_prompt_source=True)[0] is None


def test_format_characters_stay_in_the_returned_text(tmp_path):
    """Mutation: the stripped copy leaks out of the test into returned text,
    which breaks an emoji joined by U+200D."""
    family = f"\U0001f469{ZWJ}\U0001f4bb"
    text = f"{ZWSP}ship it {family}"
    assert mid_turn_text(_queued(text)) == text
    rec = _user(text)
    assert boundary.user_text(rec) == text
    assert _voice(rec, trust=False) is Voice.HUMAN
    [pause] = boundary.segment([rec, _assistant([_text("ok")])], trust_prompt_source=False)
    assert pause.prompt == text
    assert family in condense(_write(tmp_path, [rec])).text


# ── teammate text in a mid-turn attachment ───────────────────────────────────


@pytest.mark.parametrize("origin", [{}, {"origin": {"kind": "human"}}], ids=["absent", "human"])
@pytest.mark.parametrize("text", [
    TEAMMATE, ZWSP + TEAMMATE,
    *(f'<{tag} from="sample">done</{tag}>' for tag in PEER_TAGS)])
def test_teammate_text_mid_turn_is_not_the_user(text, origin):
    """Mutation: ``mid_turn_text`` without a teammate check, or with the plain
    marker only. Real teammate traffic in this carrier opens with a tag that
    has ATTRIBUTES, which the envelope pattern does not match."""
    for prompt in (text, [_text(text)]):
        rec = _queued(prompt, **origin)
        assert mid_turn_text(rec) is None
        assert _voice(rec) is None


@pytest.mark.parametrize("text", [
    "tell the other session: <agent-message from=\"a\"> is a tag",
    '<pasted_content id="ab12">\nsample\n</pasted_content>\nuse this',
])
def test_mid_turn_words_that_mention_or_paste_stay_human(text):
    """Mutation: the teammate check unanchored, or widened to every tag with
    attributes; the CLI's own ``<pasted_content …>`` wrapper is the user's."""
    rec = _queued(text, origin={"kind": "human"})
    assert mid_turn_text(rec) == text
    assert _voice(rec) is Voice.HUMAN


@pytest.mark.parametrize("tag", PEER_TAGS)
def test_teammate_tag_with_attributes_in_a_user_record(tag):
    """Mutation: the two layers use different teammate checks, so an untrusted
    file reads ``<agent-message from=…>`` as a human prompt."""
    rec = _user(f'<{tag} from="sample">done</{tag}>')
    assert _kind(rec, trust=False) == boundary.TEAMMATE_MESSAGE
    assert _voice(rec, trust=False) is Voice.TEAMMATE
    assert voice_census([rec], trust_prompt_source=False) == {"teammate": 1}


@pytest.mark.parametrize("tag", PEER_TAGS)
def test_tagged_brief_in_an_agent_file_stays_the_dispatch(tag):
    """Mutation: the tagged teammate check applied to the SIDECHAIN lane. A
    teammate's agent file opens with ``<teammate-message teammate_id=…>``: that
    record IS its dispatch, and ``dispatch_prompt`` looks for the first SUBAGENT
    voice. The untagged marker keeps its TEAMMATE voice in both lanes."""
    brief = _user(f'<{tag} teammate_id="lead">audit the sample</{tag}>', isSidechain=True)
    assert classify(brief, lane=Lane.SIDECHAIN, trust_prompt_source=False) is Voice.SUBAGENT
    assert classify(_user(TEAMMATE), lane=Lane.SIDECHAIN, trust_prompt_source=False) \
        is Voice.TEAMMATE


# ── a question page whose answers were already in the call ───────────────────


def _ask(tool_id: str, question: str, **extra: object) -> list[dict]:
    return [
        _assistant([{"type": "tool_use", "id": tool_id, "name": "AskUserQuestion",
                     "input": {"questions": [{"question": question, "header": "H",
                                              "options": [{"label": "Blue"}, {"label": "Red"}],
                                              "multiSelect": False}], **extra}}]),
        _user([{"type": "tool_result", "tool_use_id": tool_id,
                "content": f'The user answered: "{question}"="Blue"'}]),
    ]


@pytest.fixture
def pages(tmp_path) -> Path:
    return _write(tmp_path, [
        *_ask("toolu_1", "Which colour?"),
        *_ask("toolu_2", "Which shade?", answers={"Which shade?": "Blue"}),
        *_ask("toolu_3", "Which tint?", answers={}),
    ])


def test_answered_question_says_when_the_call_carried_the_answer(pages):
    """Mutation: ``prefilled`` never set, set on every row, or set by an empty
    ``answers`` object, which fills nothing in."""
    assert [(a.question, a.answer, a.prefilled) for a in answered_questions(pages)] == [
        ("Which colour?", "Blue", False), ("Which shade?", "Blue", True),
        ("Which tint?", "Blue", False)]


def test_prefilled_defaults_to_false():
    """Mutation: the new field has no default, so a caller that builds the
    four-field ``AnsweredQuestion`` breaks."""
    assert AnsweredQuestion("q", "a", 1, None).prefilled is False


def test_prefilled_survives_a_malformed_answers_value(tmp_path):
    """Mutation: ``answers`` read as an object without a type check. A value of
    the wrong type is still something the call carried."""
    path = _write(tmp_path, _ask("toolu_1", "Which colour?", answers="Blue"))
    assert [a.prefilled for a in answered_questions(path)] == [True]


def test_cli_answers_marks_prefilled_rows_only(pages):
    """Mutation: the text view prints a prefilled answer exactly like a chosen
    one, or the count on stderr leaves it out."""
    out, err = io.StringIO(), io.StringIO()
    assert main(["answers", str(pages)], stdout=out, stderr=err) == errors.EXIT_OK
    lines = [ln for ln in out.getvalue().splitlines() if ln.startswith("#")]
    assert [("[prefilled]" in ln) for ln in lines] == [False, True, False]
    assert "1 prefilled" in err.getvalue()


def test_cli_answers_json_carries_prefilled(pages):
    """Mutation: ``answers --json`` drops the field."""
    out = io.StringIO()
    assert main(["answers", str(pages), "--json"], stdout=out, stderr=io.StringIO()) \
        == errors.EXIT_OK
    assert [r["prefilled"] for r in json.loads(out.getvalue())["rows"]] == [False, True, False]
