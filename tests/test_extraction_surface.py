"""Commands, paths, refs and next steps, for pauses and for agents, in Python and on
the command line. Each docstring names the mutation it catches.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import tallyhouse
from tallyhouse import accessors
from tallyhouse.boundary import Pause
from tallyhouse.cli import main
from tallyhouse.config import config as make_config
from tallyhouse.coverage import LaneCoverage, ScanLane, SlugCoverage
from tallyhouse.fold import StrandedSlug

FAKE_ROOT = Path(__file__).parent / "corpus_fake"
SESSION = "11111111-1111-1111-1111-111111111111"

PROSE = (
    "DONE — shipped.\n"
    "Run:\n```bash\npytest -q\n```\n"
    "Edited ~/projects/app/src/app/cli.py on feat/new-report "
    "(commit 4b1dc0de).\n"
    "Next step: wire the CLI once the tests pass. TODO: document it in the README.\n"
)


def _run(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = main(argv, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def _fake_args() -> list[str]:
    return ["--projects-dir", str(FAKE_ROOT / "projects"),
            "--state-dir", str(FAKE_ROOT / "state"),
            "--projects-yaml", str(FAKE_ROOT / "state" / "projects.yaml")]


# ── next_steps, and the same fields on Pause and AgentRun ───────────────────

def test_pause_exposes_next_steps_from_its_prose():
    """Mutation: ``Pause.next_steps`` removed, or wired to ``[]``."""
    p = Pause(index=0, final_text=PROSE)
    assert p.next_steps == [
        "Next step: wire the CLI once the tests pass.",
        "TODO: document it in the README.",
    ], "deferrals come back whole, with their condition attached"
    assert Pause(index=0, final_text="All green.").next_steps == []


def test_pause_next_steps_falls_back_to_body_text_like_paths_and_refs():
    """Mutation: ``self.final_text or self.body_text`` -> ``self.final_text``."""
    p = Pause(index=0, final_text="", body_text="Still to do: re-run the gate.")
    assert p.next_steps == ["Still to do: re-run the gate."]


def test_agent_run_has_the_same_extraction_fields_as_pause():
    """Mutation: any of ``AgentRun.paths`` / ``.refs`` / ``.next_steps`` missing
    or returning ``[]``.

    A caller iterating pauses and subagents with one code path needs the
    same five derived fields on both."""
    run = accessors.AgentRun(agent_id="a1", final_text=PROSE)
    pause = Pause(index=0, final_text=PROSE)
    for name in ("commands", "paths", "refs", "next_steps", "headline"):
        assert hasattr(run, name), f"AgentRun.{name} missing"
        assert hasattr(pause, name), f"Pause.{name} missing"
    assert run.commands == pause.commands == ["pytest -q"]
    assert run.paths == pause.paths == ["~/projects/app/src/app/cli.py"]
    assert set(run.refs) == set(pause.refs) >= {"feat/new-report", "4b1dc0de"}
    assert run.next_steps == pause.next_steps
    assert run.next_steps, "the fixture prose carries two deferrals"


# ── stranded_slugs is a top-level call ───────────────────────────────────────

def test_stranded_slugs_is_exported_and_runs_without_a_coverage_scan():
    """Mutation: ``stranded_slugs`` dropped from ``__init__`` / ``__all__``. It needs
    only the slug index, not a full ``coverage()`` scan."""
    assert "stranded_slugs" in tallyhouse.__all__
    cfg = make_config(projects_dir=FAKE_ROOT / "projects", state_dir=FAKE_ROOT / "state",
                      projects_yaml=FAKE_ROOT / "state" / "projects.yaml")
    got = tallyhouse.stranded_slugs(config=cfg)
    assert isinstance(got, tuple)
    for s in got:
        assert isinstance(s, StrandedSlug)


# ── worst_slugs ──────────────────────────────────────────────────────────────

def _lane(rows: dict[str, tuple[int, int]]) -> LaneCoverage:
    by_slug = {
        slug: SlugCoverage(slug=slug, seen=seen, parsed=parsed)
        for slug, (seen, parsed) in rows.items()
    }
    return LaneCoverage(lane=ScanLane.MAIN,
                        seen=sum(s.seen for s in by_slug.values()),
                        parsed=sum(s.parsed for s in by_slug.values()),
                        by_slug=by_slug)


def test_worst_slugs_orders_blindest_first_and_ignores_unseen():
    """Mutations: sort key reversed; the ``seen > 0`` filter dropped; ``n`` ignored."""
    lane = _lane({"clean": (10, 10), "half": (4, 2), "blind": (3, 0),
                  "bigger-half": (8, 4), "never-seen": (0, 0)})
    got = [s.slug for s in lane.worst_slugs(3)]
    assert got == ["blind", "bigger-half", "half"], (
        "lowest ratio first; equal ratios break by MORE seen first; unseen excluded")
    assert [s.slug for s in lane.worst_slugs(1)] == ["blind"]
    assert "never-seen" not in [s.slug for s in lane.worst_slugs(10)]


def test_cli_coverage_worst_flag_prints_the_blindest_slugs():
    """Mutation: ``--worst`` parsed but never rendered."""
    rc, out, _ = _run(["coverage", "--worst", "2", *_fake_args()])
    assert rc == 0
    assert "blindest" in out, out
    rc, out, _ = _run(["coverage", *_fake_args()])
    assert "blindest" not in out, "no flag, no extra lines"


def test_cli_coverage_json_carries_worst_slugs_per_lane():
    """Mutation: ``worst_slugs`` key dropped from the JSON payload."""
    rc, out, _ = _run(["coverage", "--json", "--worst", "3", *_fake_args()])
    assert rc == 0
    payload = json.loads(out)
    assert payload["schema"] == "tallyhouse-coverage/v1"
    assert set(payload["worst_slugs"]) == {"main", "subagent"}
    for row in payload["worst_slugs"]["main"]:
        assert set(row) == {"slug", "seen", "parsed", "ratio"}


# ── pauses and subagents on the command line ─────────────────────────────────

def test_cli_pauses_lists_every_pause_with_state_and_commands():
    """Mutation: subcommand missing, or ``--json`` rows lacking the extraction
    fields."""
    rc, out, _ = _run(["pauses", SESSION[:8], *_fake_args()])
    assert rc == 0, out
    lines = [line for line in out.splitlines() if line.strip()]
    assert lines, "the fake session has at least one pause"

    rc, out, _ = _run(["pauses", "--json", SESSION[:8], *_fake_args()])
    assert rc == 0
    payload = json.loads(out)
    assert payload["schema"] == "tallyhouse-pauses/v1"
    rows = payload["rows"]
    assert rows
    expected = {"index", "state", "origin", "trigger_kind", "started_at", "ended_at",
                "first_record_index", "end_record_index", "prompt", "prompt_chars",
                "prompt_truncated", "headline",
                "commands", "paths", "refs", "next_steps", "tool_calls",
                "interrupted", "tool_errors",
                "notes_with_commands"}
    for row in rows:
        assert set(row) == expected, f"pause row keys drifted: {sorted(row)}"
        assert row["state"] in {"closed", "awaiting", "in_progress"}


def test_cli_pauses_commands_flag_prints_only_the_commands():
    """Mutation: ``--commands`` ignored. It prints the commands of a session,
    one per line, and nothing else."""
    rc, out, _ = _run(["pauses", "--commands", SESSION[:8], *_fake_args()])
    assert rc == 0
    for line in out.splitlines():
        assert not line.startswith(" "), "commands mode prints bare lines only"


def test_cli_subagents_lists_runs_with_status_and_join(tmp_path):
    """Mutation: subcommand missing; ``--json`` row lacking ``status`` / ``run``."""
    t = tmp_path / "proj" / "sid1234.jsonl"
    t.parent.mkdir(parents=True)
    t.write_text(json.dumps({"type": "user", "message": {"content": "go"}}) + "\n",
                 encoding="utf-8")
    side = t.parent / t.stem
    j = side / "subagents" / "workflows" / "wf_abc" / "journal.jsonl"
    j.parent.mkdir(parents=True)
    j.write_text("".join(json.dumps(r) + "\n" for r in [
        {"type": "started", "agentId": "a1", "key": "ran"},
        {"type": "result", "agentId": "a1", "key": "ran", "result": PROSE},
        {"type": "started", "agentId": "a2", "key": "lost"},
    ]), encoding="utf-8")
    (side / "workflows").mkdir()
    (side / "workflows" / "wf_abc.json").write_text(json.dumps(
        {"runId": "wf_abc", "workflowName": "demo", "status": "completed", "agentCount": 2}),
        encoding="utf-8")
    args = ["--projects-dir", str(tmp_path), "--state-dir", str(tmp_path),
            "--projects-yaml", str(tmp_path / "p.yaml")]

    rc, out, _ = _run(["subagents", str(t), *args])
    assert rc == 0, out
    assert "INCOMPLETE" in out
    assert "DONE" in out

    rc, out, _ = _run(["subagents", "--json", str(t), *args])
    rows = {r["name"]: r for r in json.loads(out)["rows"]}
    assert rows["lost"]["status"] == "INCOMPLETE"
    assert rows["ran"]["status"] == "DONE"
    assert rows["ran"]["commands"] == ["pytest -q"]
    assert rows["ran"]["next_steps"]
    assert rows["ran"]["run"]["run_id"] == "wf_abc"
    assert rows["ran"]["run"]["agent_count"] == 2


# ── records on the command line ──────────────────────────────────────────────

def test_cli_records_json_carries_tool_payload_accessors():
    """Mutation: ``ask_user_questions`` / ``spawn_prompts`` / ``tool_names``
    missing from the ``records --json`` row."""
    rc, out, _ = _run(["records", "--json", SESSION[:8], *_fake_args()])
    assert rc == 0
    payload = json.loads(out)
    assert payload["schema"] == "tallyhouse-records/v1"
    rows = payload["rows"]
    assert rows
    expected = {"index", "type", "voice", "lane", "text", "text_chars",
                "text_truncated", "tool_names",
                "note", "note_chars", "note_truncated",
                "ask_user_questions", "spawn_prompts"}
    for row in rows:
        assert set(row) == expected, f"record row keys drifted: {sorted(row)}"
        assert isinstance(row["ask_user_questions"], list)
        assert isinstance(row["spawn_prompts"], list)


def test_cli_records_json_renders_a_question_and_a_spawn_prompt(tmp_path):
    """Mutation: the payload lists emitted empty regardless of content."""
    t = tmp_path / "proj" / "sid5678.jsonl"
    t.parent.mkdir(parents=True)
    t.write_text("".join(json.dumps(r) + "\n" for r in [
        {"type": "user", "message": {"role": "user", "content": "go"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "AskUserQuestion",
             "input": {"questions": [{"question": "Ship it?", "header": "Ship",
                                      "options": [{"label": "Yes"}, {"label": "No"}]}]}},
            {"type": "tool_use", "id": "t2", "name": "Agent",
             "input": {"prompt": "Audit the repo for dead code.", "description": "audit"}},
        ]}},
    ]), encoding="utf-8")
    args = ["--projects-dir", str(tmp_path), "--state-dir", str(tmp_path),
            "--projects-yaml", str(tmp_path / "p.yaml")]
    rc, out, _ = _run(["records", "--json", str(t), *args])
    assert rc == 0, out
    rows = json.loads(out)["rows"]
    asst = rows[1]
    assert asst["ask_user_questions"] == [
        {"text": "Ship it?", "header": "Ship", "options": ["Yes", "No"]}]
    assert asst["spawn_prompts"] == [
        {"tool_name": "Agent", "prompt": "Audit the repo for dead code."}]
    assert asst["tool_names"] == ["AskUserQuestion", "Agent"]


# ── the examples run ─────────────────────────────────────────────────────────


def _example(name: str, *args: str) -> subprocess.CompletedProcess[str]:
    example = Path(__file__).resolve().parents[1] / "examples" / name
    return subprocess.run([sys.executable, str(example), *args],
                          capture_output=True, text=True, timeout=60, check=False)


def test_the_commands_example_prints_the_commands_of_a_session():
    """Mutation: the example is deleted, or drifts off the public API."""
    proc = _example("commands_from_session.py", SESSION[:8], *_fake_args())
    assert proc.returncode == 0, proc.stderr
    assert "pause" in proc.stdout.lower()


def test_the_commands_example_shows_what_came_before_the_first_prompt(tmp_path):
    """Mutation: ``preamble()`` left out, so a command that Claude gave after the slash
    command that opened the session is missing from the list."""
    slug = tmp_path / "projects" / "-work-sample"
    slug.mkdir(parents=True)
    (slug / "opened-by-slash.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [
        {"type": "user", "message": {"role": "user", "content": "<command-name>/plan</command-name>"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "text", "text": "Run:\n```bash\ngit status --short\n```"}]}},
        {"type": "user", "promptSource": "typed", "message": {"role": "user", "content": "thanks"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "text", "text": "Done."}]}},
    ]), encoding="utf-8")
    proc = _example("commands_from_session.py", "opened", "--projects-dir", str(slug.parent),
                    "--state-dir", str(tmp_path))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("before the first prompt")
    assert "  $ git status --short\n" in proc.stdout


def test_the_commands_example_says_when_the_main_transcript_is_gone(tmp_path):
    """Mutation: an orphan reads as an empty session, though its agents' files are there."""
    agents = tmp_path / "projects" / "-work-sample" / "gone-session" / "subagents"
    agents.mkdir(parents=True)
    (agents / "agent-a1.jsonl").write_text('{"type": "user"}\n', encoding="utf-8")
    proc = _example("commands_from_session.py", "gone", "--projects-dir", str(tmp_path / "projects"),
                    "--state-dir", str(tmp_path))
    assert proc.returncode == tallyhouse.EXIT_ORPHAN
    assert proc.stdout == "" and "main transcript is gone" in proc.stderr


def test_the_size_example_chooses_by_what_fits(invented):
    """Mutation: the choice read from the size on disk, or the text sent differs from the
    text measured."""
    big = _example("choose_model_by_size.py", str(invented.long))
    small = _example("choose_model_by_size.py", str(invented.long), "--fast-window", "9000")
    assert (big.returncode, small.returncode) == (0, 0), big.stderr + small.stderr
    assert "route     FAST   drop_stage=0" in big.stdout
    assert "route     HEAVY   drop_stage=0" in small.stdout
    assert "size      15,723 chars sent" in small.stdout


def test_the_size_example_ends_in_one_line_when_nothing_fits(invented):
    """Mutation: the second ``condense()`` call is not guarded, so two limits that are too
    small end in a traceback."""
    proc = _example("choose_model_by_size.py", str(invented.long),
                    "--fast-window", "200", "--heavy-window", "250")
    assert proc.returncode == tallyhouse.EXIT_ARGV
    assert "Traceback" not in proc.stderr and "budget_chars=250" in proc.stderr
