"""The self-test, and proof that it fails when a rule is taken away.

The tests that matter most revert a rule on purpose and ask for the pinned key that
moves:

* without the teammate rule another session's message is taken for a prompt, and
  transcript 14 has one pause too many;
* without the envelope rule 14's command records become prompts;
* without trust in ``promptSource`` only 14 still passes.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from tallyhouse import boundary, errors, selftest
from tallyhouse.cli import main
from tallyhouse.records import VALIDATED_VERSION_CEILING

FIXTURES = selftest.fixtures_dir()
NEEDS_FIXTURES = pytest.mark.skipif(
    not (FIXTURES / selftest.MANIFEST_NAME).is_file(),
    reason="transcripts absent (wheel install without package data)",
)


def _run(argv, **kw):
    out, err = io.StringIO(), io.StringIO()
    rc = main(argv, stdout=out, stderr=err, **kw)
    return rc, out.getvalue(), err.getvalue()


def _failed(out: str) -> list[str]:
    """The numbers of the transcripts that a ``selftest`` run calls FAIL. The name alone
    is printed for one that passes, too."""
    return [line.split()[1][:2] for line in out.splitlines() if line.split()[:1] == ["FAIL"]]


# ── the shipped transcripts pass ─────────────────────────────────────────────


@NEEDS_FIXTURES
def test_selftest_passes_on_every_frozen_transcript():
    rc, out, _ = _run(["selftest"])
    assert rc == errors.EXIT_OK
    assert "FAIL" not in out
    results, highest = selftest.check()
    assert len(results) >= 6, "the package ships six invented fixtures"
    assert f"{len(results)}/{len(results)} fixtures ok" in out
    assert highest == VALIDATED_VERSION_CEILING, (
        "the pinned ceiling must equal the newest version a transcript PROVES"
    )


@NEEDS_FIXTURES
def test_fixtures_cover_both_boundary_rules_and_the_subagent_lane(invented):
    """The six shipped files and the three invented sessions together cover both ways
    of finding prompts, agents, a workflow, commands, a teammate and a session without
    a reply."""
    facts = [selftest.facts(p) for p in (
        *sorted(FIXTURES.glob("*.jsonl")), invented.long, invented.headless, invented.abandoned)]
    assert len(facts) >= 9
    assert {f["boundary_rule"] for f in facts} == {"heuristic", "promptSource"}
    assert {"human", "sdk", "unknown"} <= {f["session_origin"] for f in facts}
    assert any(f["workflow_runs"] for f in facts), "no workflow run read"
    assert any(f["subagent_reports"] for f in facts), "no agent report read"
    assert any(f["commands"] for f in facts), "no command read"
    assert any(not f["has_assistant_records"] for f in facts), "no session without a reply"
    assert any("teammate_message" in f["trigger_census"] for f in facts)
    assert all(f["tag_shaped_human_prompts"] == 0 for f in facts)
    assert all(f["unparsable_lines"] == 0 for f in facts)
    assert all(f["unknown_types"] == [] for f in facts)


# ── they fail when a rule is reverted ────────────────────────────────────────


@NEEDS_FIXTURES
def test_reverting_the_teammate_rule_fails_the_selftest(monkeypatch):
    """Without the rule a message of another session counts as a prompt."""
    monkeypatch.setattr(boundary, "_TEAMMATE_PLAIN", "\x00 never matches")
    rc, out, _ = _run(["selftest"])

    assert rc == errors.EXIT_NO_PAUSES
    assert _failed(out) == ["14"]
    assert "pauses: pinned 2, got 3" in out


@NEEDS_FIXTURES
def test_reverting_the_envelope_rule_fails_the_selftest(monkeypatch):
    """Without the rule CLI envelopes count as prompts."""
    import re

    monkeypatch.setattr(boundary, "_ENVELOPE", re.compile(r"^\x00never"))
    monkeypatch.setattr(boundary, "_ENVELOPE_SHAPED", re.compile(r"^\x00never"))
    rc, out, _ = _run(["selftest"])

    assert rc == errors.EXIT_NO_PAUSES
    assert "14" in _failed(out)
    assert "trigger_census" in out


@NEEDS_FIXTURES
def test_reverting_the_promptsource_trust_leg_fails_the_selftest(monkeypatch):
    """`typed`/`queued` no longer start pauses.

    Every shipped transcript but 14 takes the trust path, so this revert must drag
    the provable ceiling down to 14's version.
    """
    monkeypatch.setattr(boundary, "_HUMAN_SOURCES", frozenset())
    monkeypatch.setattr(boundary, "_PAUSE_SOURCES", frozenset({"sdk"}))
    rc, out, _ = _run(["selftest"])

    assert rc == errors.EXIT_NO_PAUSES
    assert _failed(out) == ["09", "10", "11", "12", "13"]
    results, highest = selftest.check()
    assert [r.name[:2] for r in results if r.ok] == ["14"]
    assert highest == "2.1.119"


F09 = "09-cli-2-1-302-mid-turn"


@NEEDS_FIXTURES
def test_fixture_09_pins_the_2_1_302_types_and_the_mid_turn_voice():
    """The record types that came with 2.1.302 are known
    (no unknown types) and the mid-turn message is ONE human record, its
    interrupt re-delivery none, its queue/blob copies none."""
    entry = next(e for e in json.loads((FIXTURES / selftest.MANIFEST_NAME).read_text())["fixtures"]
                 if e["file"].startswith(F09))
    expect = entry["expect"]
    assert expect["version"] == "2.1.302"
    assert expect["unknown_types"] == []
    for kind in ("api-request", "api-request-blob", "api-request-shape",
                 "agent-color", "continued-in"):
        assert expect["record_types"].get(kind, 0) >= 1, kind
    assert expect["voice_census"]["human"] == 4, "3 typed prompts + 1 mid-turn message"
    assert expect["pauses"] == 3, "a mid-turn message never starts a pause"


@NEEDS_FIXTURES
def test_reverting_the_mid_turn_rule_fails_the_selftest(monkeypatch):
    """Without the rule a message typed while Claude works has no voice.

    Every shipped transcript but 14 carries one, so the revert must drag the
    provable ceiling down to 14's version."""
    from tallyhouse import voice

    monkeypatch.setattr(voice, "_QUEUED_COMMAND", "\x00 never matches")
    rc, out, _ = _run(["selftest"])
    assert rc != errors.EXIT_OK
    assert F09 in out
    assert "voice_census" in out
    results, highest = selftest.check()
    assert [r.name[:2] for r in results if r.ok] == ["14"]
    assert highest == "2.1.119"


@NEEDS_FIXTURES
def test_reverting_the_interrupt_redelivery_rule_fails_the_selftest(monkeypatch):
    """Without the echo rule the re-submitted message counts twice."""
    from tallyhouse import voice

    monkeypatch.setattr(voice, "_is_interrupt", lambda rec: False)
    rc, out, _ = _run(["selftest"])
    assert rc != errors.EXIT_OK
    assert F09 in out
    assert "voice_census" in out


F10 = "10-cli-2-1-350-relocated"
F11 = "11-cli-2-1-354-wire-inputs"
NEW_TYPES = ("api-request-route", "call-started", "session-owner", "relocated", "tools-used")


@NEEDS_FIXTURES
@pytest.mark.parametrize(("stem", "version"), [(F10, "2.1.350"), (F11, "2.1.354")])
def test_fixtures_10_and_11_pin_the_new_types_at_their_own_version(stem, version):
    """Each file carries the five record types that ``09`` does not hold, plus one
    mid-turn message of the user among machine traffic.

    Mutation caught: a fixture rebuilt without one of the five types, or with
    an expectation that lets a peer, hook or notification text count as the
    user's."""
    entry = next(e for e in json.loads((FIXTURES / selftest.MANIFEST_NAME).read_text())["fixtures"]
                 if e["file"].startswith(stem))
    expect = entry["expect"]
    assert expect["version"] == version
    assert expect["unknown_types"] == []
    for kind in NEW_TYPES:
        assert expect["record_types"].get(kind, 0) >= 1, kind
    assert expect["voice_census"]["human"] == 3, "2 typed prompts + 1 mid-turn message"
    assert expect["pauses"] == 2
    assert expect["commands"] == 1


@NEEDS_FIXTURES
def test_fixtures_10_and_11_differ_where_the_two_clis_differ():
    """2.1.354 writes `wireToolInputs` beside every tool call; 2.1.350 never does.

    Mutation caught: one shape written under two version numbers, which would
    raise the ceiling to 2.1.354 on a file that shows nothing about it."""
    def calls(stem):
        rows = [json.loads(x) for x in (FIXTURES / f"{stem}.jsonl").read_text().splitlines()]
        return [r for r in rows if r["type"] == "assistant"
                and r["message"]["content"][0]["type"] == "tool_use"]

    old, new = calls(F10), calls(F11)
    assert old and not any("wireToolInputs" in r for r in old)
    assert new and all("wireToolInputs" in r for r in new)


@NEEDS_FIXTURES
@pytest.mark.parametrize("kind", NEW_TYPES)
def test_forgetting_a_new_type_fails_the_selftest(monkeypatch, kind):
    """Mutation caught: any of the five dropped from KNOWN_RECORD_TYPES. Both
    fixtures must fail, so the provable ceiling falls back to 2.1.302."""
    from tallyhouse.records import KNOWN_RECORD_TYPES

    monkeypatch.delitem(KNOWN_RECORD_TYPES, kind)
    rc, out, _ = _run(["selftest"])
    assert rc != errors.EXIT_OK
    assert F10 in out and F11 in out
    assert "unknown_types" in out
    _results, highest = selftest.check()
    assert highest == "2.1.302"


@NEEDS_FIXTURES
def test_a_mismatch_names_the_key_that_moved(tmp_path):
    """A failure must name the key that moved."""
    manifest = json.loads((FIXTURES / selftest.MANIFEST_NAME).read_text())
    manifest["fixtures"] = manifest["fixtures"][:1]
    manifest["fixtures"][0]["expect"]["pauses"] = 999
    (tmp_path / selftest.MANIFEST_NAME).write_text(json.dumps(manifest))
    name = manifest["fixtures"][0]["file"]
    (tmp_path / name).write_bytes((FIXTURES / name).read_bytes())

    results, highest = selftest.check(tmp_path)
    assert results[0].ok is False
    assert ("pauses", 999, 3) in results[0].diffs
    assert highest is None, "a failing fixture must not bless its own version"


@NEEDS_FIXTURES
def test_bless_refuses_and_writes_nothing_when_a_fixture_fails(tmp_path):
    """`--bless` only records what passed: a failing run cannot raise
    the ceiling. Reuses the mismatch-manifest trick above as the fixtures dir,
    and points --state-dir at a clean dir to prove nothing is written."""
    from tallyhouse.records import CEILING_STATE_FILE

    manifest = json.loads((FIXTURES / selftest.MANIFEST_NAME).read_text())
    manifest["fixtures"] = manifest["fixtures"][:1]
    manifest["fixtures"][0]["expect"]["pauses"] = 999
    fx = tmp_path / "fixtures"
    state = tmp_path / "state"
    fx.mkdir()
    (fx / selftest.MANIFEST_NAME).write_text(json.dumps(manifest))
    name = manifest["fixtures"][0]["file"]
    (fx / name).write_bytes((FIXTURES / name).read_bytes())

    rc, out, err = _run(["selftest", "--bless",
                         "--fixtures-dir", str(fx), "--state-dir", str(state)])
    assert rc == errors.EXIT_NO_PAUSES
    assert "refusing to bless" in err
    assert "blessed ceiling ->" not in out
    assert not (state / CEILING_STATE_FILE).exists(), "a refused bless must write nothing"


# ── nothing to check is an error ─────────────────────────────────────────────


def test_absent_manifest_exits_3_and_names_the_path(tmp_path):
    """Not 'no fixtures ok': a run over nothing must not pass."""
    rc, out, err = _run(["selftest", "--fixtures-dir", str(tmp_path)])
    assert rc == errors.EXIT_NO_PAUSES
    assert str(tmp_path / selftest.MANIFEST_NAME) in err
    assert "fixtures ok" not in out


def test_wrong_manifest_schema_is_an_error_not_a_skip(tmp_path: Path):
    (tmp_path / selftest.MANIFEST_NAME).write_text('{"schema": "something/v9"}')
    with pytest.raises(ValueError, match="something/v9"):
        selftest.check(tmp_path)


def test_the_manifest_is_tagged_with_this_packages_name():
    """Like every other format of the package. Mutation: another tag in the code and in
    the file at once, which every other test would accept."""
    manifest = json.loads((FIXTURES / selftest.MANIFEST_NAME).read_text("utf-8"))
    assert manifest["schema"] == selftest.MANIFEST_SCHEMA == "tallyhouse-fixtures/v1"
