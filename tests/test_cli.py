"""The ``tallyhouse`` command: output, exit codes and the WARN about newer versions."""
from __future__ import annotations

import io
import json
from pathlib import Path

from tallyhouse import cli, errors, selftest
from tallyhouse.cli import main

FAKE_ROOT = Path(__file__).parent / "corpus_fake"


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    rc = main(argv, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def _fake_args(*extra):
    return [
        "--projects-dir", str(FAKE_ROOT / "projects"),
        "--state-dir", str(FAKE_ROOT / "state"),
        "--projects-yaml", str(FAKE_ROOT / "state" / "projects.yaml"),
        *extra,
    ]


def _all_fixtures_ok() -> str:
    """The all-pass line, counted from the manifest so a new fixture moves it."""
    manifest = json.loads((selftest.fixtures_dir() / selftest.MANIFEST_NAME).read_text())
    n = len(manifest["fixtures"])
    assert n >= 6, "the shipped manifest lost fixtures"
    return f"{n}/{n} fixtures ok"


def test_selftest_exits_ok_on_the_shipped_fixtures():
    """Mutation caught: a shipped fixture that fails, or one the run skips."""
    rc, out, _ = _run(["selftest"])
    assert rc == errors.EXIT_OK
    assert _all_fixtures_ok() in out


def test_projects_subcommand_lists_the_fake_corpus():
    rc, out, _ = _run(["projects"] + _fake_args())
    assert rc == errors.EXIT_OK
    assert "alpha" in out
    assert "undeclared" in out


def test_projects_subcommand_json():
    rc, out, _ = _run(["projects", "--json"] + _fake_args())
    assert rc == errors.EXIT_OK
    payload = json.loads(out)
    assert payload["schema"] == "tallyhouse-projects/v1"
    rows = payload["rows"]
    names = {r["name"] for r in rows}
    assert names == {"alpha", "undeclared"}


def test_canonical_subcommand_resolves_alias():
    rc, out, _ = _run(["canonical", "legacy-name"] + _fake_args())
    assert rc == errors.EXIT_OK
    assert "alpha" in out


def test_canonical_subcommand_unknown_name_is_argv_error():
    rc, _, err = _run(["canonical", "no-such-project"] + _fake_args())
    assert rc == errors.EXIT_ARGV
    assert "no-such-project" in err


def test_sessions_subcommand_lists_fake_sessions():
    rc, out, _ = _run(["sessions"] + _fake_args())
    assert rc == errors.EXIT_OK
    assert "alpha" in out
    assert "undeclared" in out


def test_coverage_subcommand_runs_against_fake_corpus():
    rc, out, _ = _run(["coverage"] + _fake_args())
    assert rc == errors.EXIT_OK
    assert "main:" in out


# --- the order of the rows ----------------------------------------------------

def test_records_subcommand_preserves_file_order():
    rc, out, _ = _run(
        ["records", "11111111-1111-1111-1111-111111111111"] + _fake_args())
    assert rc == errors.EXIT_OK
    indices = [int(line.split()[0]) for line in out.splitlines() if line.strip()]
    assert indices == sorted(indices)
    assert indices[0] == 1


def test_records_subcommand_json_matches_text_order():
    rc, out, _ = _run(
        ["records", "--json", "11111111-1111-1111-1111-111111111111"] + _fake_args())
    assert rc == errors.EXIT_OK
    payload = json.loads(out)
    assert payload["schema"] == "tallyhouse-records/v1"
    rows = payload["rows"]
    assert [r["index"] for r in rows] == sorted(r["index"] for r in rows)


def test_bad_subcommand_is_argv_error():
    out, err = io.StringIO(), io.StringIO()
    rc = main(["not-a-real-command"], stdout=out, stderr=err)
    assert rc == errors.EXIT_ARGV


# --- main() must map every TallyhouseError subclass to its documented
# exit code, not just the two it happens to import by name. A traceback
# escaping main() means exit code 1, which the table in errors.py never
# promises — the CLI would be breaking its own documented contract. ---

def test_classifier_failure_maps_to_its_documented_exit_code(monkeypatch):
    def _boom(*a, **k):
        raise errors.ClassifierFailure("zero pauses over >=1 assistant record")

    monkeypatch.setattr(cli, "run_coverage", _boom)
    rc, _out, err = _run(["coverage"] + _fake_args())
    assert rc == errors.EXIT_NO_PAUSES
    assert "zero pauses" in err


def test_bare_tallyhouse_error_does_not_escape_as_a_traceback(monkeypatch):
    # A subclass main() has never heard of by name must still be caught by
    # virtue of deriving from TallyhouseError — that is the whole point of
    # catching the base class instead of an explicit tuple.
    class SomeFutureError(errors.TallyhouseError):
        exit_code = errors.EXIT_ARGV

    def _boom(*a, **k):
        raise SomeFutureError("unforeseen fail-loud condition", hint="check the thing")

    monkeypatch.setattr(cli, "run_coverage", _boom)
    rc, _out, err = _run(["coverage"] + _fake_args())
    assert rc == errors.EXIT_ARGV
    assert "unforeseen fail-loud condition" in err
    assert "check the thing" in err


# --- `selftest` reads the shipped transcripts only and never touches Config, so
# the folder options are rejected rather than silently ignored. ---

def test_selftest_rejects_corpus_flags_rather_than_silently_ignoring_them(capsys):
    # argparse itself reports the error straight to the real sys.stderr
    # (not the injected TextIO) before main()'s try/except is even reached.
    rc, _out, _err = _run(["selftest", "--projects-dir", "/tmp"])
    assert rc == errors.EXIT_ARGV
    assert "unrecognized arguments" in capsys.readouterr().err


def test_selftest_accepts_only_fixtures_dir():
    rc, _out, _err = _run(["selftest", "--fixtures-dir", str(cli.selftest.fixtures_dir())])
    assert rc == errors.EXIT_OK


# --- The coverage printer must never let a suppressed check or a failed
# detector read as a clean result. `coverage()` carries three fields that say
# "this scan did less than a full one" (sample, depth_tripwire_scope,
# stranded_slugs_error); if the CLI drops them, a sampled run renders
# identically to a full one and a crashed stranded-slug detector renders
# identically to "no stranded slugs found". ---

def _degraded_coverage(**over):
    from tallyhouse.coverage import Coverage, LaneCoverage, ScanLane

    kwargs = {
        "main": LaneCoverage(lane=ScanLane.MAIN, seen=3, parsed=3),
        "subagent": LaneCoverage(lane=ScanLane.SUBAGENT),  # seen == 0 -> NaN ratio
        "scanned_at": "2026-08-13T00:00:00Z",
        "elapsed_s": 0.1,
        "projects_dir": FAKE_ROOT,
    }
    kwargs.update(over)
    return Coverage(**kwargs)


def _rendered(cov, as_json):
    buf = io.StringIO()
    cli._print_coverage(cov, buf, as_json)
    return buf.getvalue()


def test_sampled_run_says_so_instead_of_reading_as_a_full_tally():
    cov = _degraded_coverage(sample=50, depth_tripwire_scope="skipped (sample=50)")
    text = _rendered(cov, as_json=False)
    assert "sample=50" in text
    assert "NOT checked" in text, "a suppressed depth check must not render as silence"

    payload = json.loads(_rendered(cov, as_json=True))
    assert payload["sample"] == 50
    assert payload["depth_tripwire_scope"] == "skipped (sample=50)"
    assert payload["files_beyond_depth"] == []  # empty because NOT CHECKED


def test_full_run_emits_no_sampling_or_depth_notes():
    text = _rendered(_degraded_coverage(), as_json=False)
    assert "sample" not in text
    assert "NOT checked" not in text
    assert json.loads(_rendered(_degraded_coverage(), as_json=True))["sample"] is None


def test_failed_stranded_slug_detection_is_warned_not_swallowed():
    cov = _degraded_coverage(stranded_slugs_error="OSError: permission denied")
    text = _rendered(cov, as_json=False)
    assert "stranded-slug detection FAILED" in text
    assert "permission denied" in text
    assert "not 'none present'" in text

    payload = json.loads(_rendered(cov, as_json=True))
    assert payload["stranded_slugs_error"] == "OSError: permission denied"
    assert payload["stranded_slugs"] == []  # empty *because it failed*


def test_clean_run_reports_no_stranded_slug_error():
    assert json.loads(_rendered(_degraded_coverage(), as_json=True))["stranded_slugs_error"] is None


def test_a_nan_ratio_serialises_as_null_not_as_invalid_json():
    """A lane that saw nothing has a NaN ratio. `json.dumps` writes NaN
    as the bare token `NaN`, which is not valid JSON — every strict reader
    (jq, any non-Python program) either rejects the document or coerces a
    number-shaped token. It must be `null`."""
    out = _rendered(_degraded_coverage(), as_json=True)
    assert "NaN" not in out

    def _reject(token):
        raise AssertionError(f"non-JSON constant {token!r} in the payload")

    payload = json.loads(out, parse_constant=_reject)
    assert payload["subagent"]["ratio"] is None
    assert payload["subagent"]["seen"] == 0
    assert payload["main"]["ratio"] == 1.0


# --- one name and one version number ------------------------------------------

def test_coverage_json_schema_tag_carries_the_packages_name():
    """The schema tag is a contract that a reader of the JSON matches on."""
    payload = json.loads(_rendered(_degraded_coverage(), as_json=True))
    assert payload["schema"] == "tallyhouse-coverage/v1"


def test_version_in_pyproject_and_package_agree():
    """The version stands in two files and must agree. Parsed with a regex rather than ``tomllib`` so the
    3.10 leg of the matrix can run it; skipped from a wheel install, where
    there is no pyproject to compare against."""
    import re

    import pytest

    import tallyhouse

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if not pyproject.is_file():
        pytest.skip("no pyproject.toml beside tests/ (installed wheel)")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"),
                      re.MULTILINE)
    assert match, "pyproject.toml has no [project] version line"
    assert tallyhouse.__version__ == match.group(1)


# ── the WARN about a newer version, and `selftest --bless` ───────────────────

_SID = "99999999-9999-9999-9999-999999999999"


def _above_ceiling_corpus(tmp_path: Path) -> tuple[Path, Path]:
    """A one-session corpus whose records claim a CLI version far above the
    validated ceiling, plus a CLEAN state dir (so ``blessed_ceiling`` falls back
    to the pinned constant and 9.9.9 genuinely exceeds it). Returns
    (projects_dir, state_dir)."""
    slug = tmp_path / "projects" / "-tmp-above-ceiling"
    slug.mkdir(parents=True)
    (slug / f"{_SID}.jsonl").write_text(
        json.dumps({"type": "user", "version": "9.9.9", "promptSource": "typed",
                    "timestamp": "2026-08-21T00:00:00Z",
                    "message": {"role": "user",
                                "content": [{"type": "text", "text": "do the thing"}]}}) + "\n"
        + json.dumps({"type": "assistant", "version": "9.9.9",
                      "timestamp": "2026-08-21T00:00:01Z",
                      "message": {"role": "assistant",
                                  "content": [{"type": "text", "text": "done"}]}}) + "\n",
        encoding="utf-8",
    )
    return tmp_path / "projects", tmp_path / "state"


def _corpus_args(projects: Path, state: Path, *extra) -> list[str]:
    return ["--projects-dir", str(projects), "--state-dir", str(state), *extra]


def test_records_prints_the_ceiling_band_above_content(tmp_path):
    projects, state = _above_ceiling_corpus(tmp_path)
    rc, out, _ = _run(["records", _SID] + _corpus_args(projects, state))
    assert rc == errors.EXIT_OK
    assert out.startswith("WARN parser validated only to CLI"), "the WARN must sit ABOVE the content"
    assert "9.9.9" in out and "selftest --bless" in out


def test_records_json_puts_the_band_on_stderr_and_keeps_stdout_valid_json(tmp_path):
    projects, state = _above_ceiling_corpus(tmp_path)
    rc, out, err = _run(["records", _SID, "--json"] + _corpus_args(projects, state))
    assert rc == errors.EXIT_OK
    json.loads(out)  # stdout stays a valid JSON document — the WARN never leaks in
    assert "WARN parser validated" in err, "a --json run still warns, on stderr"


def test_pauses_commands_never_writes_the_band_to_stdout(tmp_path):
    """`pauses --commands` is piped straight into a shell; a WARN line on stdout
    would be executed as a command. It must go to stderr."""
    projects, state = _above_ceiling_corpus(tmp_path)
    rc, out, err = _run(["pauses", _SID, "--commands"] + _corpus_args(projects, state))
    assert rc == errors.EXIT_OK
    assert "WARN" not in out
    assert "WARN parser validated" in err


def test_coverage_band_and_json_carry_the_observed_version(tmp_path):
    projects, state = _above_ceiling_corpus(tmp_path)
    rc, out, _ = _run(["coverage"] + _corpus_args(projects, state))
    assert rc == errors.EXIT_OK
    assert out.startswith("WARN parser validated only to CLI")

    rc, out, _ = _run(["coverage", "--json"] + _corpus_args(projects, state))
    assert rc == errors.EXIT_OK
    payload = json.loads(out)
    assert payload["observed_version"] == "9.9.9"
    assert payload["ceiling_exceeded"] is True
    assert payload["ceiling_in_force"]  # the pinned constant (no bless in this state dir)


def test_no_band_when_within_the_ceiling():
    """The fake corpus is all pre-ceiling — no WARN about the version, ever."""
    rc, out, err = _run(["coverage"] + _fake_args())
    assert rc == errors.EXIT_OK
    assert "WARN parser validated" not in out and "WARN parser validated" not in err


def test_selftest_bless_writes_the_ceiling_on_an_all_pass_run(tmp_path):
    from tallyhouse.records import CEILING_STATE_FILE, VALIDATED_VERSION_CEILING, blessed_ceiling
    rc, out, _ = _run(["selftest", "--bless", "--state-dir", str(tmp_path)])
    assert rc == errors.EXIT_OK
    assert _all_fixtures_ok() in out
    assert "blessed ceiling ->" in out
    assert (tmp_path / CEILING_STATE_FILE).is_file()
    # The newest PASSING fixture is the current pinned ceiling — blessing records it.
    assert blessed_ceiling(tmp_path) == VALIDATED_VERSION_CEILING
