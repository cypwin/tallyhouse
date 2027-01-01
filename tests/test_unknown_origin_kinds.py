"""A queued message with an unknown ``origin.kind`` may be user text without a voice,
so it is counted and shown.

``voice.mid_turn_text`` voices a ``queued_command`` attachment as the user
only when ``attachment.origin`` is absent or ``origin.kind == "human"``. The check for
unknown record types cannot see a new kind, because ``attachment`` is a known type.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from tallyhouse import errors, voice
from tallyhouse.census import census
from tallyhouse.cli import main as cli_main
from tallyhouse.config import config as make_config
from tallyhouse.coverage import coverage

SID = "33333333-3333-3333-3333-333333333333"


def _pair() -> list[dict]:
    return [
        {"type": "user", "version": "2.1.200", "promptSource": "typed",
         "timestamp": "2026-01-01T00:00:00Z", "sessionId": SID,
         "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}},
        {"type": "assistant", "version": "2.1.200",
         "timestamp": "2026-01-01T00:00:01Z", "sessionId": SID,
         "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}},
    ]


def _queued(origin: object = None, *, mode: str | None = "prompt",
            prompt: str = "owner words") -> dict:
    att: dict = {"type": "queued_command", "prompt": prompt}
    if mode is not None:
        att["commandMode"] = mode
    if origin is not None:
        att["origin"] = origin
    return {"type": "attachment", "attachment": att, "sessionId": SID,
            "timestamp": "2026-01-01T00:00:02Z"}


def _corpus(tmp_path: Path, main_extra: list[dict], side_extra: list[dict] | None = None):
    slug = tmp_path / "projects" / "-proj-origin"
    slug.mkdir(parents=True)
    (slug / f"{SID}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in _pair() + main_extra), encoding="utf-8")
    if side_extra is not None:
        sub = slug / SID / "subagents"
        sub.mkdir(parents=True)
        (sub / "agent-abc.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in _pair() + side_extra), encoding="utf-8")
    return make_config(projects_dir=tmp_path / "projects", state_dir=tmp_path / "state",
                       projects_yaml=tmp_path / "state" / "projects.yaml")


# ── the pinned sets ──────────────────────────────────────────────────────────


def test_known_sets_hold_the_known_kinds():
    assert {"human", "peer", "task-notification", voice.ORIGIN_ABSENT} == set(
        voice.KNOWN_QUEUED_ORIGIN_KINDS)
    assert {"human", "coordinator", "task-notification", voice.ORIGIN_ABSENT} == set(
        voice.SIDE_QUEUED_ORIGIN_KINDS)
    assert all(n > 0 for n in voice.KNOWN_QUEUED_ORIGIN_KINDS.values())
    assert all(n > 0 for n in voice.SIDE_QUEUED_ORIGIN_KINDS.values())


@pytest.mark.parametrize("rec, expected", [
    (_queued(), voice.ORIGIN_ABSENT),
    (_queued({"kind": "human"}), "human"),
    (_queued({"kind": "owner-v2"}), "owner-v2"),
    (_queued({"nokind": 1}), voice.ORIGIN_NO_KIND),
    (_queued("human"), voice.ORIGIN_NOT_A_DICT),
    (_pair()[0], None),
    ({"type": "attachment", "attachment": {"type": "hook_success"}}, None),
])
def test_queued_origin_kind(rec, expected):
    assert voice.queued_origin_kind(rec) == expected


def test_unknown_origin_kinds_counts_only_outside_the_known_set():
    recs = _pair() + [
        _queued(), _queued({"kind": "human"}), _queued({"kind": "peer"}),
        _queued({"kind": "task-notification"}, mode="task-notification"),
        _queued({"kind": "owner-v2"}), _queued({"kind": "owner-v2"}),
        _queued({"kind": "coordinator"}, mode=None),
    ]
    assert voice.unknown_origin_kinds(recs) == {"owner-v2": 2, "coordinator": 1}
    assert voice.unknown_origin_kinds(recs, known=voice.SIDE_QUEUED_ORIGIN_KINDS) == {
        "owner-v2": 2, "peer": 1}


# ── coverage() surfaces it ───────────────────────────────────────────────────


def test_unknown_origin_kind_shows_in_coverage(tmp_path):
    cfg = _corpus(tmp_path, [_queued({"kind": "owner-v2"}), _queued({"kind": "human"})])
    cov = coverage(config=cfg, lanes=("main",))
    assert cov.main.unknown_origin_kinds == {"owner-v2": 1}
    assert cov.main.unknown_origin_prompts == 1
    assert cov.unknown_origin_prompts == 1


def test_known_origin_kinds_raise_nothing(tmp_path):
    cfg = _corpus(tmp_path, [
        _queued(), _queued({"kind": "human"}), _queued({"kind": "peer"}),
        _queued({"kind": "task-notification"}, mode="task-notification"),
    ], side_extra=[_queued({"kind": "coordinator"}, mode=None),
                   _queued({"kind": "human"}, mode=None)])
    cov = coverage(config=cfg, lanes=("main", "subagent"))
    assert cov.main.unknown_origin_kinds == {}
    assert cov.subagent.unknown_origin_kinds == {}
    assert cov.unknown_origin_prompts == 0
    # The file still parses: this is a count, not a parse failure.
    assert cov.main.parsed == cov.main.seen == 1


def test_subagent_lane_is_checked_against_its_own_set(tmp_path):
    cfg = _corpus(tmp_path, [], side_extra=[_queued({"kind": "peer"}, mode=None)])
    cov = coverage(config=cfg, lanes=("main", "subagent"))
    assert cov.main.unknown_origin_kinds == {}
    assert cov.subagent.unknown_origin_kinds == {"peer": 1}


def test_unknown_kind_still_counted_in_a_file_with_an_unknown_record_type(tmp_path):
    """The unknown-type branch ``continue``s early; the origin count must not
    be skipped by it."""
    cfg = _corpus(tmp_path, [_queued({"kind": "owner-v2"}), {"type": "brand-new"}])
    cov = coverage(config=cfg, lanes=("main",))
    assert cov.main.unknown_types == {"brand-new": 1}
    assert cov.main.unknown_origin_kinds == {"owner-v2": 1}


def test_voicing_of_known_kinds_unchanged():
    assert voice.mid_turn_text(_queued()) == "owner words"
    assert voice.mid_turn_text(_queued({"kind": "human"})) == "owner words"
    assert voice.mid_turn_text(_queued({"kind": "peer"})) is None
    assert voice.mid_turn_text(
        _queued({"kind": "task-notification"}, mode="task-notification")) is None
    # An unknown kind is still unvoiced — it is counted, never guessed.
    assert voice.mid_turn_text(_queued({"kind": "owner-v2"})) is None


# ── CLI: coverage --json, coverage text, census drift ────────────────────────


def _cli(argv: list[str]) -> tuple[int, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = cli_main(argv, stdout=out, stderr=err)
    return rc, out.getvalue()


def _args(tmp_path: Path) -> list[str]:
    return ["--projects-dir", str(tmp_path / "projects"),
            "--state-dir", str(tmp_path / "state")]


def test_coverage_json_carries_unknown_origin_kinds(tmp_path):
    _corpus(tmp_path, [_queued({"kind": "owner-v2"})])
    rc, out = _cli(["coverage", "--json"] + _args(tmp_path))
    assert rc == errors.EXIT_OK
    payload = json.loads(out)
    assert payload["main"]["unknown_origin_kinds"] == {"owner-v2": 1}
    assert payload["subagent"]["unknown_origin_kinds"] == {}


def test_coverage_text_warns_on_unknown_origin_kind(tmp_path):
    _corpus(tmp_path, [_queued({"kind": "owner-v2"})])
    _, out = _cli(["coverage"] + _args(tmp_path))
    assert "WARN main: 1 queued_command attachment(s) with an unknown origin.kind" in out
    assert "owner-v2×1" in out


def test_coverage_text_silent_on_known_kinds(tmp_path):
    _corpus(tmp_path, [_queued({"kind": "human"})])
    _, out = _cli(["coverage"] + _args(tmp_path))
    assert "origin.kind" not in out


def test_census_drifts_on_unknown_origin_kind(tmp_path):
    cfg = _corpus(tmp_path, [_queued({"kind": "owner-v2"})])
    res = census(config=cfg)
    assert res.unknown_types == {}
    assert res.unknown_origin_kinds == {"owner-v2": 1}
    assert res.drift is True
    rc, out = _cli(["census"] + _args(tmp_path))
    assert rc == errors.EXIT_DRIFT
    assert "DRIFT unknown queued_command origin.kind 'owner-v2' ×1" in out
    rc, out = _cli(["census", "--json"] + _args(tmp_path))
    assert json.loads(out)["unknown_origin_kinds"] == {"owner-v2": 1}


def test_census_clean_on_known_kinds(tmp_path):
    cfg = _corpus(tmp_path, [_queued({"kind": "human"}), _queued()])
    res = census(config=cfg)
    assert res.unknown_origin_kinds == {}
    assert res.drift is False
