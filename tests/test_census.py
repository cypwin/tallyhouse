"""The check for record types and versions that this package does not know.

``Census.drift`` is what a cron line tests (``tallyhouse census --json || notify…``),
so a false-clean census is worse than no census at all.

Six facts are pinned here:

1. A clean corpus (known types, versions at/below the ceiling) reports no
   drift, in both the Python call and the CLI exit code / text.
2. An above-ceiling corpus groups transcripts by claimed version with
   correct counts, and a file whose records SPAN two versions (a session
   that outlived a CLI upgrade mid-file) groups entirely under its newest.
3. An unknown record type drifts on its own — even with every version at or
   below the ceiling, i.e. ``above_ceiling`` empty.
4. The nested layout (``<slug>/<sid>/<sid>.jsonl``) is counted; a
   corpus holding ONLY a nested file must not read as empty.
5. ``--json`` is valid JSON, schema-tagged ``tallyhouse-census/v1``, its
   ``drift`` key always mirrors the exit code, and ``sample`` is recorded
   verbatim (including staying ``None`` when never passed).
6. A ``--bless`` override (``records.write_blessed_ceiling``) that covers the
   corpus max silences drift — census reads the ceiling IN FORCE, never the
   bare ``VALIDATED_VERSION_CEILING`` constant.

Three of the six are also reverted on purpose, to see the test fail: the version
sweep's MAX-of-file rule, the nested layout, and the blessed ceiling. The count of
unknown types comes from ``coverage()`` and is tested there.
"""
from __future__ import annotations

import importlib
import io
import json
from pathlib import Path

from tallyhouse import errors
from tallyhouse.cli import main as cli_main
from tallyhouse.config import config as make_config
from tallyhouse.records import VALIDATED_VERSION_CEILING, write_blessed_ceiling

# ``tallyhouse/__init__.py`` re-exports ``from .census import census as
# census``, which shadows the submodule attribute on the package (`import
# tallyhouse.census as x` would silently bind `x` to the FUNCTION, not the
# module). ``importlib`` sidesteps the shadow and gets the real module, whose
# private ``_VERSION_RE`` / ``_file_version`` the mutation tests below patch.
census_mod = importlib.import_module("tallyhouse.census")

SAFE_VERSION = "2.1.200"   # older than the ceiling
ABOVE_A = "9.9.9"          # above the ceiling
ABOVE_B = "9.9.10"         # above ABOVE_A too


# ── fake-corpus builders ─────────────────────────────────────────────────────


def _pair(sid: str, version: str) -> str:
    """A minimal user+assistant record pair: a legitimate, KNOWN-type turn."""
    user = {"type": "user", "version": version, "promptSource": "typed",
            "timestamp": "2026-01-01T00:00:00Z", "sessionId": sid,
            "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}}
    asst = {"type": "assistant", "version": version,
            "timestamp": "2026-01-01T00:00:01Z", "sessionId": sid,
            "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}}
    return json.dumps(user) + "\n" + json.dumps(asst) + "\n"


def _write_live(slug_dir: Path, sid: str, text: str) -> Path:
    """``<slug>/<sid>.jsonl`` — the live on-disk layout."""
    slug_dir.mkdir(parents=True, exist_ok=True)
    f = slug_dir / f"{sid}.jsonl"
    f.write_text(text, encoding="utf-8")
    return f


def _write_nested(slug_dir: Path, sid: str, text: str) -> Path:
    """``<slug>/<sid>/<sid>.jsonl`` — an archive's nested layout."""
    outer = slug_dir / sid
    outer.mkdir(parents=True, exist_ok=True)
    f = outer / f"{sid}.jsonl"
    f.write_text(text, encoding="utf-8")
    return f


def _cfg(tmp_path: Path):
    return make_config(
        projects_dir=tmp_path / "projects",
        state_dir=tmp_path / "state",
        projects_yaml=tmp_path / "state" / "projects.yaml",
    )


def _corpus_args(tmp_path: Path, *extra: str) -> list[str]:
    return ["--projects-dir", str(tmp_path / "projects"),
            "--state-dir", str(tmp_path / "state"), *extra]


def _cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = cli_main(argv, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def _above_ceiling_corpus(tmp_path: Path) -> None:
    """One slug: two single-version files at ABOVE_A, plus one file that
    SPANS ABOVE_A -> ABOVE_B (a session that outlived a CLI upgrade
    mid-file). Only known record types, so the only drift is above_ceiling."""
    slug = tmp_path / "projects" / "-proj-above"
    _write_live(slug, "above-a", _pair("above-a", ABOVE_A))
    _write_live(slug, "above-b", _pair("above-b", ABOVE_A))
    _write_live(slug, "above-span", _pair("above-span", ABOVE_A) + _pair("above-span", ABOVE_B))


def _unknown_type_corpus(tmp_path: Path) -> None:
    """A brand-new record type at a SAFE (at-or-below-ceiling) version."""
    slug = tmp_path / "projects" / "-proj-unknown"
    text = _pair("unk-file", SAFE_VERSION) + json.dumps(
        {"type": "totally-new-type", "version": SAFE_VERSION, "sessionId": "unk-file"}
    ) + "\n"
    _write_live(slug, "unk-file", text)


# ── 1. clean corpus: no drift ────────────────────────────────────────────────


def test_clean_corpus_has_no_drift(tmp_path):
    """Two slugs, only known types, versions at/below the ceiling: the happy
    path this whole module exists to say 'nothing to see' for."""
    slug_a = tmp_path / "projects" / "-proj-alpha"
    slug_b = tmp_path / "projects" / "-proj-beta"
    _write_live(slug_a, "clean-a", _pair("clean-a", SAFE_VERSION))
    _write_live(slug_b, "clean-b", _pair("clean-b", SAFE_VERSION))

    res = census_mod.census(config=_cfg(tmp_path))
    assert res.drift is False
    assert res.above_ceiling == {}
    assert res.unknown_types == {}
    assert res.scanned == 2


def test_clean_corpus_cli_exits_ok_and_prints_no_drift_line(tmp_path):
    slug = tmp_path / "projects" / "-proj-alpha"
    _write_live(slug, "clean-a", _pair("clean-a", SAFE_VERSION))

    rc, out, _ = _cli(["census"] + _corpus_args(tmp_path))
    assert rc == errors.EXIT_OK
    assert "no drift: the shipped constants still describe your transcripts" in out


# ── 2. above-ceiling grouping, correct counts, and span-under-max ───────────


def test_above_ceiling_files_group_by_version_with_correct_counts(tmp_path):
    _above_ceiling_corpus(tmp_path)
    res = census_mod.census(config=_cfg(tmp_path))
    assert res.above_ceiling == {ABOVE_A: 2, ABOVE_B: 1}
    assert res.drift is True


def test_a_file_spanning_two_versions_groups_under_the_max(tmp_path):
    """The 'above-span' file carries records at both ABOVE_A and ABOVE_B —
    its own count must land entirely under ABOVE_B (the version that wrote
    its tail), never split, and never counted under its opening version."""
    _above_ceiling_corpus(tmp_path)
    res = census_mod.census(config=_cfg(tmp_path))
    assert res.above_ceiling[ABOVE_B] == 1, "the span file alone is the whole ABOVE_B count"
    assert res.above_ceiling[ABOVE_A] == 2, "the span file must not ALSO land under its opener"


def test_above_ceiling_corpus_cli_exits_drift_and_names_the_versions(tmp_path):
    _above_ceiling_corpus(tmp_path)
    rc, out, _ = _cli(["census"] + _corpus_args(tmp_path))
    assert rc == errors.EXIT_DRIFT
    assert f"{ABOVE_A}×2" in out
    assert f"{ABOVE_B}×1" in out


def test_reverting_max_version_selection_breaks_the_span_grouping(tmp_path, monkeypatch):
    """Mutation: replace the MAX-of-``findall`` version scan with a naive
    'first match wins' ``re.search``. The
    span file must then be reported under its OPENING version instead of the
    one that actually wrote its tail."""
    slug = tmp_path / "projects" / "-proj-span-only"
    _write_live(slug, "span-only", _pair("span-only", ABOVE_A) + _pair("span-only", ABOVE_B))

    def _naive_first_match(path):
        m = census_mod._VERSION_RE.search(path.read_bytes())
        return m.group(1).decode() if m else None

    monkeypatch.setattr(census_mod, "_file_version", _naive_first_match)
    res = census_mod.census(config=_cfg(tmp_path))
    assert res.above_ceiling == {ABOVE_A: 1}, (
        "the naive first-match scan reports the file under its OPENING version, "
        "not the version that actually wrote its tail"
    )


# ── 3. unknown record type drifts on its own ─────────────────────────────────


def test_unknown_type_record_drifts_with_above_ceiling_empty(tmp_path):
    _unknown_type_corpus(tmp_path)
    res = census_mod.census(config=_cfg(tmp_path))
    assert res.unknown_types == {"totally-new-type": 1}
    assert res.above_ceiling == {}
    assert res.drift is True


def test_unknown_type_corpus_cli_exits_drift(tmp_path):
    _unknown_type_corpus(tmp_path)
    rc, out, _ = _cli(["census"] + _corpus_args(tmp_path))
    assert rc == errors.EXIT_DRIFT
    assert "DRIFT unknown record type 'totally-new-type' ×1" in out


def test_something_new_in_the_format_says_where_to_report_it(tmp_path):
    """Mutations: the line dropped from ``census`` or from ``coverage``; or printed when
    only the version is new, which needs a newer package and no report; or a name promised
    where the JSON holds a count alone, as for a ``thinking`` block of no known kind."""
    said = "never the transcript, at https://github.com/cypwin/tallyhouse/issues"
    _unknown_type_corpus(tmp_path / "new-type")
    _above_ceiling_corpus(tmp_path / "new-version")
    for command in ("census", "coverage"):
        assert said in _cli([command] + _corpus_args(tmp_path / "new-type"))[1], command
        assert said not in _cli([command] + _corpus_args(tmp_path / "new-version"))[1], command
        out = _cli([command, "--json"] + _corpus_args(tmp_path / "new-type"))[1]
        assert "totally-new-type" in out and said not in out

    _write_live(tmp_path / "new-thinking" / "projects" / "-proj-thinking", "odd-file", json.dumps(
        {"type": "assistant", "version": SAFE_VERSION, "sessionId": "odd-file", "message": {
            "role": "assistant", "content": [{"type": "thinking", "thinking": "sample words"}]}}) + "\n")
    where = _corpus_args(tmp_path / "new-thinking")
    assert json.loads(_cli(["coverage", "--json"] + where)[1])["main"]["unplaced_thinking"] == 1
    for command in ("census", "coverage"):
        [line] = [x for x in _cli([command] + where)[1].splitlines() if said in x]
        assert "counts what is new" in line and "names it" not in line, command


# ── 4. the nested layout is counted ──────────────────────────────────────────


def test_nested_layout_file_is_counted(tmp_path):
    """``<slug>/<sid>/<sid>.jsonl`` with NO live-layout counterpart. Both
    ``scanned`` and the version sweep must reach it, not just read the corpus as
    empty."""
    slug = tmp_path / "projects" / "-proj-nested"
    _write_nested(slug, "nest-file", _pair("nest-file", ABOVE_A))

    res = census_mod.census(config=_cfg(tmp_path))
    assert res.scanned == 1
    assert res.above_ceiling == {ABOVE_A: 1}


def test_reverting_nested_layout_support_goes_blind(tmp_path, monkeypatch):
    """Mutation: swap ``census.session_files`` for a depth-1-only glob. The
    nested file, and the drift it carries, silently disappear from both
    ``scanned`` and ``above_ceiling``."""
    slug = tmp_path / "projects" / "-proj-nested-mut"
    _write_nested(slug, "nest-file-2", _pair("nest-file-2", ABOVE_A))

    def _depth1_only(project_dir: Path, *, onerror=None):
        return sorted(project_dir.glob("*.jsonl"))

    monkeypatch.setattr(census_mod, "session_files", _depth1_only)
    res = census_mod.census(config=_cfg(tmp_path))
    assert res.scanned == 0
    assert res.above_ceiling == {}, "the nested file's drift silently vanishes under a one-level glob"


# ── 5. --json: valid, schema-tagged, drift mirrors the exit code ────────────


def test_json_payload_drift_true_mirrors_exit_drift_and_records_sample(tmp_path):
    _above_ceiling_corpus(tmp_path)
    rc, out, _ = _cli(["census", "--json", "--sample", "3"] + _corpus_args(tmp_path))
    payload = json.loads(out)  # raises if this is not valid JSON

    assert payload["schema"] == "tallyhouse-census/v1"
    assert payload["sample"] == 3, "sample must be recorded verbatim, not silently dropped"
    assert payload["drift"] is True
    assert rc == errors.EXIT_DRIFT
    assert payload["drift"] == (rc == errors.EXIT_DRIFT)


def test_json_payload_drift_false_mirrors_exit_ok_with_sample_none_by_default(tmp_path):
    slug = tmp_path / "projects" / "-proj-clean-json"
    _write_live(slug, "clean-json", _pair("clean-json", SAFE_VERSION))
    rc, out, _ = _cli(["census", "--json"] + _corpus_args(tmp_path))
    payload = json.loads(out)

    assert payload["drift"] is False
    assert payload["sample"] is None, "no --sample was passed; it must not default to 0 or ''"
    assert rc == errors.EXIT_OK
    assert payload["drift"] == (rc == errors.EXIT_DRIFT)


# ── 6. blessed-override interaction: ceiling IN FORCE, not the constant ─────


def test_blessed_override_raises_the_ceiling_in_force(tmp_path):
    """A --bless override covering the corpus max silences the census — it
    respects the ceiling IN FORCE (records.blessed_ceiling), not the pinned
    VALIDATED_VERSION_CEILING constant."""
    slug = tmp_path / "projects" / "-proj-blessed"
    _write_live(slug, "bless-file", _pair("bless-file", ABOVE_A))
    write_blessed_ceiling(ABOVE_A, state_dir=tmp_path / "state")

    res = census_mod.census(config=_cfg(tmp_path))
    assert res.ceiling_in_force == ABOVE_A
    assert res.above_ceiling == {}
    assert res.drift is False


def test_blessed_override_cli_exits_ok(tmp_path):
    slug = tmp_path / "projects" / "-proj-blessed"
    _write_live(slug, "bless-file", _pair("bless-file", ABOVE_A))
    write_blessed_ceiling(ABOVE_A, state_dir=tmp_path / "state")

    rc, _out, _ = _cli(["census"] + _corpus_args(tmp_path))
    assert rc == errors.EXIT_OK


def test_reverting_to_the_pinned_constant_ignores_the_blessed_override(tmp_path, monkeypatch):
    """Mutation: census() reads records.VALIDATED_VERSION_CEILING directly
    instead of calling blessed_ceiling(cfg.state_dir) — the entire reason
    --bless exists is to raise the ceiling in force without a code
    change. Same corpus + override as the pin above; forcing blessed_ceiling
    to ignore the override and always answer the bare constant reproduces
    exactly that regression."""
    slug = tmp_path / "projects" / "-proj-blessed-mut"
    _write_live(slug, "bless-file-2", _pair("bless-file-2", ABOVE_A))
    write_blessed_ceiling(ABOVE_A, state_dir=tmp_path / "state")

    monkeypatch.setattr(census_mod, "blessed_ceiling", lambda *_a, **_k: VALIDATED_VERSION_CEILING)
    res = census_mod.census(config=_cfg(tmp_path))
    assert res.ceiling_in_force == VALIDATED_VERSION_CEILING
    assert res.above_ceiling == {ABOVE_A: 1}
    assert res.drift is True
