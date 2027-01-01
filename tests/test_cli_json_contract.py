"""Every ``--json`` payload carries a versioned ``schema`` tag
(``tallyhouse-<subcommand>/v1``).

List-shaped payloads envelope their rows as ``{"schema": ..., "rows": [...]}``.
``selftest --json`` gets its own part: a healthy run, a planted failure (proving that
it is noticed), and a refused ``--bless`` on that failure. ``records``/``pauses
--json`` cut text to 200 characters and say so.

Each test's docstring names the mutation it would catch.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import errors, selftest
from tallyhouse.cli import main
from tallyhouse.records import VALIDATED_VERSION_CEILING

FAKE_ROOT = Path(__file__).parent / "corpus_fake"
SESSION = "11111111-1111-1111-1111-111111111111"


def _run(argv, **kw):
    out, err = io.StringIO(), io.StringIO()
    rc = main(argv, stdout=out, stderr=err, **kw)
    return rc, out.getvalue(), err.getvalue()


def _fake_args(*extra):
    return [
        "--projects-dir", str(FAKE_ROOT / "projects"),
        "--state-dir", str(FAKE_ROOT / "state"),
        "--projects-yaml", str(FAKE_ROOT / "state" / "projects.yaml"),
        *extra,
    ]


# ── 1. schema-tag sweep ──────────────────────────────────────────────────────
#
# One argv per subcommand that carries a `schema` tag, against the fake
# corpus, so that every tag is swept in one pass.

_SCHEMA_SWEEP = [
    ("sessions", ["sessions", "--json", *_fake_args()]),
    ("projects", ["projects", "--json", *_fake_args()]),
    ("canonical", ["canonical", "--json", "alpha", *_fake_args()]),
    ("coverage", ["coverage", "--json", *_fake_args()]),
    ("records", ["records", "--json", SESSION, *_fake_args()]),
    ("pauses", ["pauses", "--json", SESSION, *_fake_args()]),
    ("subagents", ["subagents", "--json", SESSION, *_fake_args()]),
    ("answers", ["answers", "--json", SESSION, *_fake_args()]),
    ("grep", ["grep", "--json", "fake task", *_fake_args()]),
    ("selftest", ["selftest", "--json"]),
]


@pytest.mark.parametrize("cmd, argv", _SCHEMA_SWEEP, ids=[c for c, _ in _SCHEMA_SWEEP])
def test_json_payload_carries_its_versioned_schema_tag(cmd, argv):
    """Mutation: any subcommand's `--json` writer drops or misnames its `schema`
    key. A program matching on `tallyhouse-<cmd>/v1` would silently stop
    routing that payload with no error anywhere."""
    rc, out, _err = _run(argv)
    assert rc == errors.EXIT_OK, out
    payload = json.loads(out)
    assert payload["schema"] == f"tallyhouse-{cmd}/v1"


# ── 2. selftest --json shape on a healthy run ───────────────────────────────

def test_selftest_json_reports_all_pass_with_full_fixture_shape():
    """Mutation: a fixture row loses one of its verdict keys, or the ceiling
    fields stop agreeing with `records.VALIDATED_VERSION_CEILING` (the
    payload silently drifting from its own pinned constant)."""
    rc, out, _err = _run(["selftest", "--json"])
    assert rc == errors.EXIT_OK
    payload = json.loads(out)
    assert payload["ok"] is True
    fixtures = payload["fixtures"]
    assert len(fixtures) >= 6, "the shipped manifest lost fixtures"
    expected_keys = {"name", "ok", "missing", "error", "summary", "diffs"}
    for row in fixtures:
        assert set(row) == expected_keys, f"fixture row keys drifted: {sorted(row)}"
        assert row["ok"] is True
        assert row["diffs"] == []
    assert payload["highest_passing_version"] == VALIDATED_VERSION_CEILING
    assert payload["pinned_ceiling"] == VALIDATED_VERSION_CEILING
    assert payload["blessed"] is None, "no --bless was passed"


# ── 3. selftest --json planted-failure arm — watch it fail ─────────────────
#
# Reuses the mismatch-manifest trick from test_selftest.py's
# test_a_mismatch_names_the_key_that_moved: one real fixture, its pinned
# `pauses` expectation corrupted to 999, which the check must notice.

def _planted_failure_fixtures(tmp_path: Path) -> Path:
    manifest = json.loads(
        (selftest.fixtures_dir() / selftest.MANIFEST_NAME).read_text())
    manifest["fixtures"] = manifest["fixtures"][:1]
    manifest["fixtures"][0]["expect"]["pauses"] = 999
    (tmp_path / selftest.MANIFEST_NAME).write_text(json.dumps(manifest))
    name = manifest["fixtures"][0]["file"]
    (tmp_path / name).write_bytes(
        (selftest.fixtures_dir() / name).read_bytes())
    return tmp_path


def test_selftest_json_planted_failure_stays_valid_json_and_names_the_key(tmp_path):
    """Mutation: a failing fixture corrupts stdout (a WARN leaking in, a
    traceback, non-JSON text) instead of staying a clean document that names
    exactly what moved — this is `check()`'s own watch-it-fail case, exercised
    through the CLI's `--json` writer rather than the bare accessor."""
    fx = _planted_failure_fixtures(tmp_path)
    rc, out, _err = _run(["selftest", "--json", "--fixtures-dir", str(fx)])
    assert rc == errors.EXIT_NO_PAUSES
    payload = json.loads(out)  # stdout stays valid JSON even on failure
    assert payload["ok"] is False
    (diffs,) = (row["diffs"] for row in payload["fixtures"])
    assert {"key": "pauses", "pinned": 999, "got": 3} in diffs
    assert payload["blessed"] is None


# ── 4. selftest --json --bless on the same planted failure ─────────────────

def test_selftest_json_bless_refuses_on_the_planted_failure_stderr_only(tmp_path):
    """Mutation: a refused `--bless` leaks its refusal text onto stdout (which
    must stay a clean JSON document a script can always parse), or `blessed`
    stops being `null` when the run failed."""
    fx = _planted_failure_fixtures(tmp_path)
    state = tmp_path / "state"
    rc, out, err = _run(
        ["selftest", "--json", "--bless", "--fixtures-dir", str(fx), "--state-dir", str(state)])
    assert rc == errors.EXIT_NO_PAUSES
    payload = json.loads(out)  # bless refusal must not corrupt stdout
    assert payload["blessed"] is None
    assert "refusing to bless" in err
    assert "refusing to bless" not in out


# ── 5. truncation honesty — records/pauses --json ───────────────────────────
#
# Real-shaped single-record sessions (cwd/version/promptSource/timestamp/
# sessionId, matching the envelope test_extraction_surface.py builds), one
# with a prompt over the 200-char display clip and one under it.

LONG_PROMPT = (
    "We need to migrate the legacy ingestion pipeline off the old queue and "
    "onto the new event bus, handling backpressure, retries, dead-letter "
    "routing, and full replay from stored checkpoints without losing events "
    "or double-processing anything already committed downstream."
)
assert len(LONG_PROMPT) > 200, "fixture must actually exceed the display clip"

SHORT_PROMPT = "please help with the short task"
assert len(SHORT_PROMPT) < 200, "fixture must actually stay under the display clip"


def _write_session(tmp_path: Path, name: str, prompt: str, sid: str) -> Path:
    t = tmp_path / name / "proj" / f"{sid}.jsonl"
    t.parent.mkdir(parents=True)
    t.write_text(
        json.dumps({
            "type": "user", "message": {"content": prompt},
            "cwd": "/fake-home/trunc", "version": "2.1.200",
            "promptSource": "typed", "timestamp": "2026-01-01T00:00:00Z",
            "sessionId": sid,
        }) + "\n"
        + json.dumps({
            "type": "assistant",
            "message": {"content": [{"type": "text", "text": "Done."}]},
            "timestamp": "2026-01-01T00:01:00Z",
        }) + "\n",
        encoding="utf-8",
    )
    return t


def _args_for(t: Path) -> list[str]:
    return ["--projects-dir", str(t.parent), "--state-dir", str(t.parent),
            "--projects-yaml", str(t.parent / "p.yaml")]


def test_records_json_reports_the_true_length_of_a_long_prompt(tmp_path):
    """Mutation: `text_chars`/`text_truncated` hardcoded, or computed against
    the already-clipped `text` field instead of the true `rec.text` length —
    would report a truncated record as untruncated."""
    t = _write_session(tmp_path, "long", LONG_PROMPT,
                       "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    rc, out, _err = _run(["records", "--json", str(t), *_args_for(t)])
    assert rc == errors.EXIT_OK, out
    rows = json.loads(out)["rows"]
    user_row = next(r for r in rows if r["type"] == "user")
    assert user_row["text_chars"] == len(LONG_PROMPT)
    assert user_row["text_truncated"] is True
    assert len(user_row["text"]) == 200
    assert user_row["text"] == LONG_PROMPT[:200]


def test_records_json_reports_a_short_prompt_as_untruncated(tmp_path):
    """Mutation: `text_truncated` always True (or a stale flag never
    recomputed per-row) — a genuinely short record must not read as clipped."""
    t = _write_session(tmp_path, "short", SHORT_PROMPT,
                       "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
    rc, out, _err = _run(["records", "--json", str(t), *_args_for(t)])
    assert rc == errors.EXIT_OK, out
    rows = json.loads(out)["rows"]
    user_row = next(r for r in rows if r["type"] == "user")
    assert user_row["text_chars"] == len(SHORT_PROMPT)
    assert user_row["text_truncated"] is False
    assert user_row["text"] == SHORT_PROMPT


def test_pauses_json_reports_the_true_length_of_a_long_prompt(tmp_path):
    """Mutation: `prompt_chars`/`prompt_truncated` on the pause row diverge
    from records' — the same clip contract must hold on both surfaces."""
    t = _write_session(tmp_path, "long2", LONG_PROMPT,
                       "cccccccc-cccc-cccc-cccc-cccccccccccc")
    rc, out, _err = _run(["pauses", "--json", str(t), *_args_for(t)])
    assert rc == errors.EXIT_OK, out
    rows = json.loads(out)["rows"]
    assert rows, "one human prompt must open exactly one pause"
    row = rows[0]
    assert row["prompt_chars"] == len(LONG_PROMPT)
    assert row["prompt_truncated"] is True
    assert len(row["prompt"]) == 200
    assert row["prompt"] == LONG_PROMPT[:200]


def test_pauses_json_reports_a_short_prompt_as_untruncated(tmp_path):
    """Mutation: `prompt_truncated` always True — a short pause prompt must
    not read as clipped."""
    t = _write_session(tmp_path, "short2", SHORT_PROMPT,
                       "dddddddd-dddd-dddd-dddd-dddddddddddd")
    rc, out, _err = _run(["pauses", "--json", str(t), *_args_for(t)])
    assert rc == errors.EXIT_OK, out
    rows = json.loads(out)["rows"]
    assert rows
    row = rows[0]
    assert row["prompt_chars"] == len(SHORT_PROMPT)
    assert row["prompt_truncated"] is False
    assert row["prompt"] == SHORT_PROMPT


# ── 6. --version ─────────────────────────────────────────────────────────────
#
# argparse's built-in `version` action writes straight to the real
# `sys.stdout` and raises `SystemExit(0)` from inside `parse_args` — before
# main()'s own try/except, and past the injected `stdout` TextIO entirely
# (confirmed: the injected stream stays empty). `capsys` is the only way to
# observe it, same reasoning test_cli.py applies to argparse's own stderr.

def test_version_flag_exits_ok_and_prints_the_package_version(capsys):
    """Mutation: `--version` dropped from the parser (argparse then raises
    SystemExit(2) as an unrecognized flag), or the printed string drifts from
    `tallyhouse.__version__` (a second copy of the version going stale)."""
    rc, out, err = _run(["--version"])
    assert rc == errors.EXIT_OK
    assert out == "" and err == "", "argparse's version action bypasses the injected streams"
    captured = capsys.readouterr()
    assert captured.out.strip() == f"tallyhouse {tallyhouse.__version__}"
