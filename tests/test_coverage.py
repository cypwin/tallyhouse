"""Tests for ``coverage()``."""
from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from tallyhouse import boundary, selftest
from tallyhouse.config import config as make_config
from tallyhouse.coverage import ScanLane, coverage
from tallyhouse.errors import NoCorpus

FAKE_ROOT = Path(__file__).parent / "corpus_fake"


def test_coverage_floor_on_the_shipped_transcripts():
    # coverage() scans a *projects_dir* of slug-directories; the shipped set lies
    # directly under "transcripts/", so its parent serves as a
    # single-slug projects_dir for this check.
    cfg = make_config(projects_dir=selftest.fixtures_dir().parent)
    cov = coverage(config=cfg, lanes=("main",))
    assert cov.main.seen >= 6
    assert cov.main.unknown_schema == 0
    assert cov.main.parsed == cov.main.seen


def test_reverting_the_envelope_rule_drops_the_coverage(monkeypatch):
    """A share that can never fall says nothing. Break the CLI-envelope rule the
    way ``test_selftest.py::test_reverting_the_envelope_rule_fails_the_selftest``
    does, and the *coverage tally itself* must show it: parsed count drops, ratio
    drops below 1.0, and the failures carry the right reason and file.
    """
    cfg = make_config(projects_dir=selftest.fixtures_dir().parent)

    before = coverage(config=cfg, lanes=("main",))
    assert before.main.parsed == before.main.seen
    assert before.main.ratio == pytest.approx(1.0)

    monkeypatch.setattr(boundary, "_ENVELOPE", re.compile(r"^\x00never"))
    monkeypatch.setattr(boundary, "_ENVELOPE_SHAPED", re.compile(r"^\x00never"))
    after = coverage(config=cfg, lanes=("main",))

    assert after.main.seen == before.main.seen, "the denominator must not move"
    assert after.main.parsed < before.main.parsed
    assert after.main.ratio < 1.0
    reasons = {f.reason for f in after.main.failures}
    assert "envelope_drift" in reasons
    failed_names = {f.path.name for f in after.main.failures if f.reason == "envelope_drift"}
    assert "14-cli-2-1-119-older-shapes.jsonl" in failed_names


def test_zero_seen_is_an_error_not_a_clean_bill_of_health(tmp_path):
    """No transcript at all raises. An empty (or misconfigured) projects_dir must
    not return a Coverage whose zero-denominator ``.ratio`` defaults to 1.0 and
    reads exactly like a clean 100% pass.
    """
    empty_dir = tmp_path / "empty-projects"
    empty_dir.mkdir()
    cfg = make_config(projects_dir=empty_dir)
    with pytest.raises(NoCorpus):
        coverage(config=cfg, lanes=("main",))

    # Same for a projects_dir that does not exist at all.
    cfg2 = make_config(projects_dir=tmp_path / "does-not-exist")
    with pytest.raises(NoCorpus):
        coverage(config=cfg2, lanes=("main",))


def test_line_reports_the_documented_one_liner_shape():
    """Pins the literal shape of the line:

        120 seen / 118 parsed / 2 unknown-schema · oldest failure 2026-03-02

    against the shipped transcripts (which parse clean, so no "oldest failure"
    suffix is expected) and demonstrates the suffix appears once a failure
    exists.
    """
    fixtures = selftest.fixtures_dir()
    cfg = make_config(projects_dir=fixtures.parent)
    cov = coverage(config=cfg, lanes=("main",))
    line = cov.main.line()
    assert re.search(r"[\d,]+ seen / [\d,]+ parsed / [\d,]+ unknown-schema", line)
    assert "oldest failure" not in line, "a clean scan carries no failure date"

    empty_dir = Path(__file__).parent / "corpus_fake" / "projects"
    cfg2 = make_config(projects_dir=empty_dir)
    cov2 = coverage(config=cfg2, lanes=("main",))
    if cov2.main.oldest_failure:
        assert "oldest failure" in cov2.main.line()


def test_by_slug_breakdown_gives_each_project_folder_its_own_row():
    """Each project folder has its own row, so a drop can be found."""
    cfg = make_config(
        projects_dir=FAKE_ROOT / "projects",
        state_dir=FAKE_ROOT / "state",
        projects_yaml=FAKE_ROOT / "state" / "projects.yaml",
    )
    cov = coverage(config=cfg, lanes=("main",))
    assert cov.main.by_slug, "a lane scan with seen > 0 must report per-slug rows"
    assert sum(s.seen for s in cov.main.by_slug.values()) == cov.main.seen
    assert sum(s.parsed for s in cov.main.by_slug.values()) == cov.main.parsed
    # Every slug this synthetic corpus declares must show up as its own row.
    seen_slugs = {p.name for p in (FAKE_ROOT / "projects").iterdir() if p.is_dir()}
    assert set(cov.main.by_slug) == seen_slugs
    worst = cov.main.worst_slugs()
    assert all(w.seen > 0 for w in worst)


def _fake_cfg():
    return make_config(
        projects_dir=FAKE_ROOT / "projects",
        state_dir=FAKE_ROOT / "state",
        projects_yaml=FAKE_ROOT / "state" / "projects.yaml",
    )


def test_sample_never_reports_the_full_depth_check():
    """With ``sample`` the depth check is skipped and says so. The fake corpus has 4
    files across 4 slug dirs: a walk to full depth would see all 4 and
    ``sample=1`` reads 1, so a check that ran would report 3 files falsely.
    """
    cfg = _fake_cfg()

    full = coverage(config=cfg, lanes=("main",))
    assert full.files_beyond_depth == (), "the fake corpus has nothing genuinely beyond depth"
    assert full.depth_tripwire_scope == "full"
    assert full.sample is None

    sampled = coverage(config=cfg, lanes=("main",), sample=1)
    assert sampled.main.seen == 1, "sample=1 must actually truncate the main lane"
    assert sampled.files_beyond_depth == (), (
        "a sampled run must never look like a full run: the untouched "
        "3 files must NOT be reported as lying too deep"
    )
    assert sampled.sample == 1
    assert "sample" in sampled.depth_tripwire_scope and "1" in sampled.depth_tripwire_scope
    assert sampled.depth_tripwire_scope != full.depth_tripwire_scope, (
        "the output must say which mode ran, not read identically to a full scan"
    )


def test_full_run_still_computes_beyond_depth(tmp_path):
    """An unsampled run does check. A .jsonl that lies deeper than any folder the
    enumeration reads must surface. Uses a private corpus (not the shared one), so
    changing it can't race another test.
    """
    slug_dir = tmp_path / "projects" / "-fake-slug"
    slug_dir.mkdir(parents=True)
    (slug_dir / "11111111-1111-1111-1111-111111111111.jsonl").write_text(
        '{"type": "user"}\n', encoding="utf-8"
    )
    nested = slug_dir / "nested"
    nested.mkdir()
    orphan = nested / "orphan.jsonl"
    orphan.write_text('{"type": "user"}\n', encoding="utf-8")

    cfg = make_config(projects_dir=tmp_path / "projects")
    cov = coverage(config=cfg, lanes=("main",))
    assert cov.depth_tripwire_scope == "full"
    assert orphan in cov.files_beyond_depth


def test_zero_seen_lane_renders_na_not_100_percent():
    """A lane that was never scanned must not print a perfect score.
    The fake corpus has real main-lane files and zero ``subagents/`` dirs, so
    ``lanes=("main", "subagent")`` reproduces "main lane real, subagent lane
    legitimately empty" without raising (that is a real all-clear, not a
    misconfiguration).
    """
    cfg = _fake_cfg()
    cov = coverage(config=cfg, lanes=("main", "subagent"))
    assert cov.subagent.seen == 0
    assert math.isnan(cov.subagent.ratio), "a zero-denominator ratio must not read as 1.0 (100%)"
    line = cov.subagent.line()
    assert "100.0000%" not in line
    assert "n/a" in line
    # And a threshold check against the NaN ratio must fail closed, not open.
    assert not (cov.subagent.ratio >= 0.99)


def test_subagent_only_lane_on_empty_corpus_still_raises(tmp_path):
    """No transcript at all raises, whichever lane was asked for.

    Mutation: the check conditioned on ``"main" in lanes``.
    """
    empty_dir = tmp_path / "empty-projects"
    empty_dir.mkdir()
    cfg = make_config(projects_dir=empty_dir)
    with pytest.raises(NoCorpus):
        coverage(config=cfg, lanes=("subagent",))


def test_stranded_slug_failure_is_isolated_but_visible(monkeypatch):
    """An exception in ``fold.stranded_slugs`` must not discard the rest of the scan,
    and must not read as a clean "none found": ``stranded_slugs_error`` is set and
    mentions the failure.
    """
    import tallyhouse.fold as fold_mod

    def _boom(*, config=None):
        raise RuntimeError("stranded-slug detector exploded")

    monkeypatch.setattr(fold_mod, "stranded_slugs", _boom)
    cfg = _fake_cfg()
    cov = coverage(config=cfg, lanes=("main",))
    assert cov.stranded_slugs == (), "isolated failure degrades to empty, not a crash"
    assert cov.stranded_slugs_error is not None
    assert "stranded-slug detection failed" in cov.stranded_slugs_error
    assert "RuntimeError" in cov.stranded_slugs_error


def test_scan_lane_is_not_voice_lane():
    """``voice.Lane`` says whether a record is the session's own or an agent's
    (MAIN/SIDECHAIN); ``coverage.ScanLane`` says which SCAN PARTITION a file
    was counted in (MAIN/SUBAGENT). They must stay distinct types — an ``is``
    comparison across them must never silently agree, even though both members
    happen to share the string value ``"main"``.
    """
    from tallyhouse.voice import Lane as VoiceLane

    assert ScanLane is not VoiceLane
    assert ScanLane.MAIN is not VoiceLane.MAIN
    assert ScanLane.MAIN.value == VoiceLane.MAIN.value == "main"  # shared shape, not identity



def test_observed_version_is_the_max_across_the_lane(tmp_path):
    """The coverage tally surfaces the newest CLI version any transcript
    claimed, so the CLI can print the WARN about it without a second scan.
    Two files at different versions — the max wins, by version_parts order."""
    from tallyhouse.records import version_exceeds_ceiling

    slug = tmp_path / "projects" / "-fake-ver"
    slug.mkdir(parents=True)
    (slug / ("a" * 32 + ".jsonl")).write_text(
        '{"type": "user", "version": "2.1.100", "promptSource": "typed", '
        '"message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}}\n'
        '{"type": "assistant", "version": "2.1.100", '
        '"message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}}\n',
        encoding="utf-8")
    (slug / ("b" * 32 + ".jsonl")).write_text(
        '{"type": "user", "version": "9.9.9", "promptSource": "typed", '
        '"message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}}\n'
        '{"type": "assistant", "version": "9.9.9", '
        '"message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}}\n',
        encoding="utf-8")

    cfg = make_config(projects_dir=tmp_path / "projects")
    cov = coverage(config=cfg, lanes=("main",))
    assert cov.observed_version == "9.9.9"
    assert cov.main.observed_version == "9.9.9"
    assert version_exceeds_ceiling(cov.observed_version, "2.1.227") is True


def test_observed_version_below_ceiling_raises_no_band():
    """The fake corpus is all one older version — the field surfaces it, and it is
    NOT above the validated ceiling, so no WARN is printed for it."""
    from tallyhouse.records import version_exceeds_ceiling

    cov = coverage(config=_fake_cfg(), lanes=("main",))
    assert cov.observed_version == "2.1.200"
    assert version_exceeds_ceiling(cov.observed_version, "2.1.227") is False


def test_observed_version_is_none_when_no_record_names_a_version(tmp_path):
    """A very old file names no version anywhere — the field stays
    None (never '' or a guess), which reads as 'cannot be above the ceiling'."""
    from tallyhouse.records import version_exceeds_ceiling

    slug = tmp_path / "projects" / "-fake-nover"
    slug.mkdir(parents=True)
    (slug / ("c" * 32 + ".jsonl")).write_text(
        '{"type": "user", "promptSource": "typed", '
        '"message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}}\n'
        '{"type": "assistant", '
        '"message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}}\n',
        encoding="utf-8")
    cov = coverage(config=make_config(projects_dir=tmp_path / "projects"), lanes=("main",))
    assert cov.observed_version is None
    assert version_exceeds_ceiling(cov.observed_version, "2.1.227") is False


def test_journal_files_are_accounted_shapes_not_depth_hits(tmp_path):
    """A workflow's `journal.jsonl` is a known shape and is not reported as lying
    too deep; a file of that name elsewhere is. Journals are in no lane count: their
    `result` text already comes out through the subagent lane.
    """
    slug_dir = tmp_path / "projects" / "-fake-slug"
    sid = "22222222-2222-2222-2222-222222222222"
    (slug_dir / sid).mkdir(parents=True)
    (slug_dir / f"{sid}.jsonl").write_text('{"type": "user"}\n', encoding="utf-8")
    wf = slug_dir / sid / "subagents" / "workflows" / "wf_abc-123"
    wf.mkdir(parents=True)
    journal = wf / "journal.jsonl"
    journal.write_text('{"event": "agent_completed"}\n', encoding="utf-8")

    stray_dir = slug_dir / "nested"
    stray_dir.mkdir()
    stray = stray_dir / "journal.jsonl"
    stray.write_text('{"event": "agent_completed"}\n', encoding="utf-8")

    cfg = make_config(projects_dir=tmp_path / "projects")
    cov = coverage(config=cfg, lanes=("main",))
    assert cov.depth_tripwire_scope == "full"
    assert journal not in cov.files_beyond_depth, (
        "a session's workflow journal is a shape the codebase reads; "
        "reporting it as beyond-depth would be false"
    )
    assert stray in cov.files_beyond_depth, (
        "the recognition is the session-subagents SHAPE, not the file NAME"
    )
