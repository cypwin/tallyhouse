"""Only the oldest 1,000 failures are kept; the total and the oldest date stay exact.

Each scan keeps the ``MAX_KEPT_FAILURES`` OLDEST ``ParseFailure`` (undated ones
evicted first) and reports the exact count in ``LaneCoverage.failures_total``.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from tallyhouse.config import config as make_config
from tallyhouse.coverage import ParseFailure, ScanLane, coverage

cov_mod = importlib.import_module("tallyhouse.coverage")

N = 12
# A permutation of 1..12: scan (file-name) order differs from date order.
_DAYS = [(i * 7) % N + 1 for i in range(N)]


def _stamp(day: int) -> str:
    return f"2026-01-{day:02d}T00:00:00Z"


def _bogus(path: Path, day: int) -> None:
    path.write_text(json.dumps({"type": "zzz-bogus", "timestamp": _stamp(day)}) + "\n",
                    encoding="utf-8")


def _main_corpus(tmp_path: Path):
    slug = tmp_path / "projects" / "-proj"
    slug.mkdir(parents=True)
    for i, day in enumerate(_DAYS):
        _bogus(slug / f"s{i:02d}.jsonl", day)
    return make_config(projects_dir=tmp_path / "projects")


def _subagent_corpus(tmp_path: Path):
    slug = tmp_path / "projects" / "-proj"
    slug.mkdir(parents=True)
    for i, day in enumerate(_DAYS):
        sid = f"s{i:02d}"
        (slug / f"{sid}.jsonl").write_text(
            json.dumps({"type": "user", "timestamp": "2026-02-01T00:00:00Z",
                        "message": {"role": "user", "content": "hi"}}) + "\n",
            encoding="utf-8")
        sub = slug / sid / "subagents"
        sub.mkdir(parents=True)
        _bogus(sub / "agent-a.jsonl", day)
    return make_config(projects_dir=tmp_path / "projects")


def _lane(cfg, which: str):
    cov = coverage(config=cfg, lanes=("main", "subagent"))
    return cov.main if which == "main" else cov.subagent


@pytest.fixture(params=["main", "subagent"])
def lane_case(request, tmp_path):
    build = _main_corpus if request.param == "main" else _subagent_corpus
    return request.param, build(tmp_path)


def test_oldest_dated_failures_survive_the_cap(lane_case, monkeypatch):
    which, cfg = lane_case
    monkeypatch.setattr(cov_mod, "MAX_KEPT_FAILURES", 3)
    lane = _lane(cfg, which)
    kept = sorted(f.when for f in lane.failures)
    assert kept == [_stamp(1), _stamp(2), _stamp(3)]
    assert lane.oldest_failure == _stamp(1)


def test_the_cap_holds(lane_case, monkeypatch):
    which, cfg = lane_case
    monkeypatch.setattr(cov_mod, "MAX_KEPT_FAILURES", 5)
    assert len(_lane(cfg, which).failures) == 5


def test_failures_total_is_exact_above_the_cap(lane_case, monkeypatch):
    which, cfg = lane_case
    monkeypatch.setattr(cov_mod, "MAX_KEPT_FAILURES", 2)
    lane = _lane(cfg, which)
    assert len(lane.failures) == 2
    assert lane.failures_total == N


def test_kept_failures_stay_in_scan_order(lane_case, monkeypatch):
    which, cfg = lane_case
    monkeypatch.setattr(cov_mod, "MAX_KEPT_FAILURES", 10_000)
    everything = _lane(cfg, which).failures
    monkeypatch.setattr(cov_mod, "MAX_KEPT_FAILURES", 4)
    kept = _lane(cfg, which).failures
    assert len(kept) == 4
    assert list(kept) == [f for f in everything if f in set(kept)]
    # Scan order is not date order here, so a date sort would have failed this.
    assert [f.when for f in kept] != sorted(f.when for f in kept)


def test_output_is_unchanged_below_the_cap(lane_case, monkeypatch):
    which, cfg = lane_case
    monkeypatch.setattr(cov_mod, "MAX_KEPT_FAILURES", 10_000)
    below = _lane(cfg, which)
    assert below.failures_total == N == len(below.failures)
    assert below.oldest_failure == _stamp(1)
    assert below.line().endswith(f"oldest failure {_stamp(1)}")
    monkeypatch.setattr(cov_mod, "MAX_KEPT_FAILURES", 1)
    capped = _lane(cfg, which)
    # The headline text does not depend on the cap.
    assert capped.line() == below.line()


def test_default_cap_is_1000():
    assert cov_mod.MAX_KEPT_FAILURES == 1000


def test_undated_failures_are_evicted_before_dated_ones(lane_case, monkeypatch):
    which, cfg = lane_case
    monkeypatch.setattr(cov_mod, "MAX_KEPT_FAILURES", 4)
    real = cov_mod._first_failure_date

    def _undate_even(path):
        when, src = real(path)
        name = path.parent.parent.name if path.parent.name == "subagents" else path.stem
        if int(name[1:3]) % 2 == 0:
            return None, "unknown"
        return when, src

    monkeypatch.setattr(cov_mod, "_first_failure_date", _undate_even)
    lane = _lane(cfg, which)
    # 6 dated (odd index) + 6 undated; K=4 keeps only dated ones.
    assert len(lane.failures) == 4
    assert all(f.when for f in lane.failures)
    assert lane.failures_total == N


def test_all_undated_total_feeds_the_unknown_text(lane_case, monkeypatch):
    which, cfg = lane_case
    monkeypatch.setattr(cov_mod, "MAX_KEPT_FAILURES", 3)
    monkeypatch.setattr(cov_mod, "_first_failure_date", lambda p: (None, "unknown"))
    lane = _lane(cfg, which)
    assert len(lane.failures) == 3
    assert lane.oldest_failure == f"unknown ({N} failures carry no date)"


def test_a_dated_failure_beats_a_kept_undated_one_regardless_of_arrival_order(monkeypatch):
    """The keeper itself: undated first, dated later must still displace it."""
    monkeypatch.setattr(cov_mod, "MAX_KEPT_FAILURES", 2)
    keeper = cov_mod._FailureKeeper()

    def mk(i, when):
        return ParseFailure(path=Path(f"f{i}"), lane=ScanLane.MAIN, reason="r", when=when)

    keeper.add(mk(0, None))
    keeper.add(mk(1, None))
    keeper.add(mk(2, _stamp(9)))
    keeper.add(mk(3, _stamp(5)))
    keeper.add(mk(4, _stamp(7)))
    assert keeper.total == 5
    assert keeper.oldest() == _stamp(5)
    assert sorted(f.when for f in keeper.kept()) == [_stamp(5), _stamp(7)]
    assert [f.path.name for f in keeper.kept()] == ["f3", "f4"]
