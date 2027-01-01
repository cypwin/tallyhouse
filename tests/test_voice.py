"""Who wrote a record, decided from its fields.

The order matters: TOOL and INJECTED outrank a trusted HUMAN ``promptSource``, and a
subagent's own tool results are TOOL, never SUBAGENT. The last part runs whole
transcripts through ``records.load`` + ``voice_census``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

import tallyhouse.selftest as selftest_mod
from tallyhouse.records import load as _load_transcript
from tallyhouse.voice import Lane, Voice, classify, lane_of, voice_census, voices

# `tallyhouse.records` is the public function, not the module: import names from the
# module, as above.


def _user(text="hello", **kw):
    rec = {"type": "user", "message": {"content": [{"type": "text", "text": text}]}}
    rec.update(kw)
    return rec


def _tool_result_rec(**kw):
    rec = {"type": "user", "message": {"content": [{"type": "tool_result", "content": "ok"}]}}
    rec.update(kw)
    return rec


def _assistant(text="ok", **kw):
    rec = {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}
    rec.update(kw)
    return rec


def test_assistant_is_assistant_on_main_lane():
    rec = _assistant()
    assert classify(rec, lane=Lane.MAIN, trust_prompt_source=False) is Voice.ASSISTANT


def test_assistant_is_subagent_on_sidechain_lane():
    rec = _assistant()
    assert classify(rec, lane=Lane.SIDECHAIN, trust_prompt_source=False) is Voice.SUBAGENT


def test_non_user_non_assistant_types_have_no_voice():
    rec = {"type": "mode"}
    assert classify(rec, lane=Lane.MAIN, trust_prompt_source=False) is None


def test_tool_result_wins_even_with_trusted_typed_prompt_source():
    """TOOL beats a trusted promptSource — the CLI handing back tool output
    is never the human speaking, even when the record carries promptSource."""
    rec = _tool_result_rec(promptSource="typed")
    assert classify(rec, lane=Lane.MAIN, trust_prompt_source=True) is Voice.TOOL


def test_is_meta_is_injected():
    rec = _user("<system-banner>x</system-banner>", isMeta=True)
    assert classify(rec, lane=Lane.MAIN, trust_prompt_source=False) is Voice.INJECTED


def test_typed_prompt_source_is_human_only_when_trusted_and_main_lane():
    rec = _user("hello", promptSource="typed")
    assert classify(rec, lane=Lane.MAIN, trust_prompt_source=True) is Voice.HUMAN
    # sidechain never earns HUMAN even with a trusted promptSource -- nobody
    # types into a subagent transcript.
    assert classify(rec, lane=Lane.SIDECHAIN, trust_prompt_source=True) is not Voice.HUMAN


def test_heuristic_mode_ignores_the_promptsource_field_entirely():
    """When the caller says "don't trust promptSource" (a pre-v2.1.168 file),
    the field must play NO role -- not even when it happens to say "typed".
    The record still resolves HUMAN here, but via the shape path, not the
    field; a record whose *shape* is machinery must NOT ride a stray field
    value to HUMAN."""
    plain = _user("hello", promptSource="typed")
    assert classify(plain, lane=Lane.MAIN, trust_prompt_source=False) is Voice.HUMAN

    envelope = _user("<command-name>/effort</command-name>", promptSource="typed")
    assert classify(envelope, lane=Lane.MAIN, trust_prompt_source=False) is Voice.INJECTED


def test_teammate_marker_is_teammate():
    rec = _user("Another Claude session sent a message: hi")
    assert classify(rec, lane=Lane.MAIN, trust_prompt_source=False) is Voice.TEAMMATE


def test_envelope_shaped_text_is_injected():
    rec = _user("<command-name>/effort</command-name>")
    assert classify(rec, lane=Lane.MAIN, trust_prompt_source=False) is Voice.INJECTED


def test_system_prompt_source_is_injected():
    rec = _user("some machinery text", promptSource="system")
    assert classify(rec, lane=Lane.MAIN, trust_prompt_source=True) is Voice.INJECTED


def test_sidechain_lane_falls_through_to_subagent():
    rec = _user("plain text from a subagent transcript")
    assert classify(rec, lane=Lane.SIDECHAIN, trust_prompt_source=False) is Voice.SUBAGENT


def test_plain_untagged_main_lane_text_is_pasted_when_promptsource_is_trusted():
    """PASTED is the trust-mode catch-all: a MAIN-lane record that is not
    typed/queued, not meta, not tool_result, not envelope- or teammate-shaped
    -- e.g. `promptSource` missing on an otherwise-trusted (post-v2.1.168)
    file, or holding a stray value."""
    rec = _user("just some pasted text")
    assert classify(rec, lane=Lane.MAIN, trust_prompt_source=True) is Voice.PASTED


def test_plain_untagged_main_lane_text_is_human_under_the_heuristic_fallback():
    """A file without `promptSource` can still have prompts: HUMAN then goes by the
    shape of the text. Mutation: such text falls through to PASTED."""
    rec = _user("just some plain human-authored prompt, no envelope in sight")
    assert classify(rec, lane=Lane.MAIN, trust_prompt_source=False) is Voice.HUMAN


def test_lane_of_reads_is_sidechain_field():
    assert lane_of({"isSidechain": True}) is Lane.SIDECHAIN
    assert lane_of({"isSidechain": False}) is Lane.MAIN
    assert lane_of({}) is Lane.MAIN
    assert lane_of({}, from_sidefile=True) is Lane.SIDECHAIN


def test_voice_census_counts_every_record():
    records = [
        _user("hi", promptSource="typed"),
        _tool_result_rec(),
        _assistant(),
        {"type": "mode"},
    ]
    census = voice_census(records, trust_prompt_source=True)
    assert census == {"assistant": 1, "human": 1, "none": 1, "tool": 1}


# ── whole transcripts ────────────────────────────────────────────────────────


def _fixture_files() -> list[Path]:
    return sorted(selftest_mod.fixtures_dir().glob("*.jsonl"))


@pytest.mark.parametrize("path", _fixture_files(), ids=lambda p: p.name)
def test_fixture_voice_census_has_no_none_bucket_for_user_or_assistant_records(path):
    """Every user/assistant record must classify to SOME Voice: a wider ``None``
    bucket would hide real utterances.

    One attachment shape is an utterance too: a message
    typed while Claude works (``voice.mid_turn_text``). Those are the ONLY
    non-user/assistant records allowed out of the ``None`` bucket."""
    from tallyhouse.voice import mid_turn_text

    t = _load_transcript(path)
    trust = t.boundary_rule == "promptSource"
    census = voice_census(t.records, trust_prompt_source=trust)
    utterance_types = {"user", "assistant"}
    n_utterances = sum(1 for r in t.records if r.get("type") in utterance_types)
    n_mid_turn = sum(1 for r, v in zip(t.records, voices(t.records, trust_prompt_source=trust))
                     if v is Voice.HUMAN and mid_turn_text(r) is not None)
    n_classified = sum(v for k, v in census.items() if k != "none")
    assert n_classified == n_utterances + n_mid_turn


def test_a_transcript_without_promptsource_still_has_human_records():
    """Transcript 14 carries no ``promptSource``. Mutation: the shape heuristic no longer
    yields HUMAN."""
    [path] = selftest_mod.fixtures_dir().glob("14-*.jsonl")
    t = _load_transcript(path)
    assert t.boundary_rule == "heuristic"
    census = voice_census(t.records, trust_prompt_source=False)
    assert census["human"] == 2
