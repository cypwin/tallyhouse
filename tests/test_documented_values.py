"""Documented values and types: what a call returns, not only that it answers.

The first line of each docstring names the change that the test catches. One change
per test, so that a failure says which one moved.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import accessors, fold, identity
from tallyhouse.cli import main
from tallyhouse.config import Config, default_projects_dir
from tallyhouse.config import config as make_config
from tallyhouse.coverage import LaneCoverage, SlugCoverage
from tallyhouse.errors import SlugMiss
from tallyhouse.records import iter_json_lines
from tallyhouse.records import load as load_transcript
from tallyhouse.sessions import sessions as list_sessions

FAKE_ROOT = Path(__file__).parent / "corpus_fake"


@pytest.fixture
def cfg() -> Config:
    return make_config(
        projects_dir=FAKE_ROOT / "projects",
        state_dir=FAKE_ROOT / "state",
        projects_yaml=FAKE_ROOT / "state" / "projects.yaml",
    )


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _tiny_session(path: Path, *, cwd: str = "/fake-home/alpha") -> None:
    """A two-record transcript: one human prompt, one assistant reply."""
    _jsonl(path, [
        {"type": "user", "uuid": "u1", "timestamp": "2026-01-01T00:00:00Z",
         "cwd": cwd, "version": "2.1.227", "sessionId": path.stem,
         "message": {"role": "user", "content": "hello"}},
        {"type": "assistant", "uuid": "a1", "timestamp": "2026-01-01T00:00:01Z",
         "cwd": cwd, "version": "2.1.227", "sessionId": path.stem,
         "message": {"role": "assistant",
                     "content": [{"type": "text", "text": "done"}]}},
    ])


# ── accepted_names ───────────────────────────────────────────────────────────

def test_accepted_names_returns_a_frozenset_not_a_set(cfg):
    """Mutation: ``frozenset(...)`` -> ``set(...)`` in ``identity.accepted_names``.

    The docstring promises ``frozenset[str]``; a caller that hashes the
    result (a dict key, a member of another set) breaks on a mutable ``set``,
    and ``==`` does not tell the two apart."""
    names = identity.accepted_names("alpha", projects_yaml=cfg.projects_yaml)
    assert type(names) is frozenset
    assert names == {"alpha", "legacy-name"}
    hash(names)  # the property the type promises

    absent = identity.accepted_names("nobody", projects_yaml=cfg.projects_yaml)
    assert type(absent) is frozenset, "the truthful-absence arm must keep the type too"
    assert absent == {"nobody"}


# ── the ratio of an empty lane ───────────────────────────────────────────────

@pytest.mark.parametrize("cls", [LaneCoverage, SlugCoverage])
def test_empty_lane_ratio_is_nan_not_a_perfect_score(cls):
    """Mutation: ``float("nan")`` -> ``1.0`` in the ``ratio`` property.

    A lane that saw nothing has no ratio. ``1.0`` would read as "every file
    parsed" for a lane that was never scanned."""
    fields = {f.name for f in dataclasses.fields(cls)}
    kwargs = {k: v for k, v in {"lane": "main", "slug": "s", "seen": 0, "parsed": 0}.items()
              if k in fields}
    empty = cls(**kwargs)
    assert math.isnan(empty.ratio), f"{cls.__name__}.ratio on zero seen must be NaN"
    assert empty.ratio != 1.0

    kwargs.update(seen=4, parsed=3)
    assert cls(**kwargs).ratio == 0.75, "the non-empty arm is an ordinary quotient"


# ── lines that do not parse ──────────────────────────────────────────────────

def test_torn_line_is_counted_not_dropped(tmp_path):
    """Mutation: ``yield None, False`` -> ``continue`` in ``iter_json_lines``.

    A torn final line is normal for a session being written right now. The
    promise at records.py is that the count is SURFACED, never hidden — a
    ``continue`` would zero ``unparsable_lines`` everywhere while every record
    still parsed, so nothing else in the suite would notice."""
    p = tmp_path / "torn.jsonl"
    p.write_text(
        json.dumps({"type": "user", "message": {"content": "ok"}}) + "\n"
        + '{"type": "assistant", "message": {"content": [{"type": "te'  # torn mid-line
        + "\n"
        + json.dumps({"type": "assistant",
                      "message": {"content": [{"type": "text", "text": "fine"}]}}) + "\n",
        encoding="utf-8",
    )
    pairs = list(iter_json_lines(p))
    assert len(pairs) == 3, "the torn line must be yielded, not skipped"
    assert pairs[1] == (None, False)

    t = load_transcript(p)
    assert t.unparsable_lines == 1
    assert len(t.records) == 2


# ── what AgentRun derives from its text ──────────────────────────────────────

def _agent_run(**over) -> accessors.AgentRun:
    base = {"agent_id": "a1",
            "final_text": "STATUS: ok\nRun:\n```bash\npytest -q\npython3 -m ruff check .\n```\n"}
    base.update(over)
    return accessors.AgentRun(**base)


def test_public_agent_run_reports_incomplete_for_a_vanished_agent():
    """Mutation: drop the ``if self.incomplete: return "INCOMPLETE"`` arm from
    the public ``accessors.AgentRun.status``.

    An agent that was dispatched and never reported must never read
    as a normal completion."""
    assert _agent_run(incomplete=True, final_text="").status == "INCOMPLETE"
    assert _agent_run(incomplete=True).status == "INCOMPLETE", \
        "incomplete wins even when stale text carries a status token"
    assert _agent_run(incomplete=False).status != "INCOMPLETE"


def test_public_agent_run_derives_commands_and_headline_from_final_text():
    """Mutations: ``commands`` -> ``[]``; ``headline`` -> ``final_text`` uncut
    or un-flattened. Pins the public wrapper's other two derived fields."""
    run = _agent_run()
    assert run.commands == ["pytest -q", "python3 -m ruff check ."]
    assert run.headline == "STATUS: ok Run: ```bash pytest -q python3 -m ruff check . ```", \
        "headline is whitespace-flattened"
    long = _agent_run(final_text="x " * 300)
    assert len(long.headline) == 200, "headline is cut at 200 characters"


# ── $CLAUDE_PROJECTS_DIR ─────────────────────────────────────────────────────

def test_default_projects_dir_reads_the_documented_env_var(monkeypatch, tmp_path):
    """Mutation: ``CLAUDE_PROJECTS_DIR`` renamed in ``config.default_projects_dir``.

    The variable is documented; without it the package reads the wrong folder."""
    custom = tmp_path / "elsewhere" / "projects"
    monkeypatch.setenv("CLAUDE_PROJECTS_DIR", str(custom))
    assert default_projects_dir() == custom

    monkeypatch.delenv("CLAUDE_PROJECTS_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert default_projects_dir() == tmp_path / ".claude" / "projects"


# ── pauses() is lazy ─────────────────────────────────────────────────────────

def test_pauses_is_lazy_and_typed_as_an_iterator(cfg):
    """Mutation: ``return iter(boundary.segment(...))`` -> ``return list(...)``.

    The call is documented as an iterator; a list would read the whole session at
    once."""
    got = accessors.pauses("11111111", config=cfg)
    assert isinstance(got, Iterator), f"pauses() returned {type(got).__name__}, not an iterator"
    assert not isinstance(got, list)
    first = next(got, None)
    assert first is not None, "the fake corpus session has at least one pause"


# ── projects() is a sorted list ──────────────────────────────────────────────

def test_projects_is_a_list_sorted_by_name(cfg):
    """Mutations: ``sorted(..., key=name)`` reversed or dropped; ``list`` -> ``tuple``.

    Documented "Sorted by name" and typed ``list[Canonical]``."""
    got = fold.projects(config=cfg)
    assert type(got) is list
    names = [c.name for c in got]
    assert names == sorted(names), f"projects() is documented sorted-by-name, got {names}"
    assert len(names) >= 2, "the fake corpus has at least two folded projects"


# ── frozen values ────────────────────────────────────────────────────────────

def test_config_is_frozen():
    """Mutation: ``@dataclass(frozen=True)`` -> ``@dataclass`` on ``Config``.

    A Config is passed by reference through every call; a caller mutating one
    mid-scan would silently change what a later call reads."""
    cfg = make_config(projects_dir=Path("/a"), state_dir=Path("/b"), projects_yaml=Path("/c"))
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.projects_dir = Path("/elsewhere")  # type: ignore[misc]


def test_canonical_slugs_and_aliases_are_tuples(cfg):
    """Mutation: ``Canonical.slugs`` / ``.aliases`` ``tuple`` -> ``list``.

    ``Canonical`` is frozen and hashable only while its collections are; a
    list field makes ``hash(canonical)`` raise at the first set/dict use."""
    can = fold.canonical("alpha", config=cfg)
    assert can is not None
    assert type(can.slugs) is tuple
    assert type(can.aliases) is tuple
    assert type(can.cwds) is tuple
    hash(can)


# ── sessions and agents ──────────────────────────────────────────────────────

def test_resolve_session_path_matches_id_prefix_and_misses_loudly(cfg, tmp_path):
    """Mutations: prefix match -> exact match; ``raise SlugMiss`` -> return None.

    A session id is routinely given as its 8-char prefix (every CLI line prints
    one). A miss must be ``SlugMiss`` (exit 4), never a silent ``None`` that
    surfaces later as an unrelated ``TypeError``."""
    hit = accessors._resolve_session("2222", cfg).path
    assert hit.name == "22222222-2222-2222-2222-222222222222.jsonl"

    with pytest.raises(SlugMiss):
        accessors._resolve_session("deadbeef", cfg)

    # A Path or absolute string short-circuits the search entirely.
    p = tmp_path / "x.jsonl"
    _tiny_session(p)
    assert accessors._resolve_session(p, cfg).path == p
    assert accessors._resolve_session(str(p), cfg).path == p


def test_subagents_joins_each_report_to_its_workflow_run(tmp_path):
    """Mutation: ``run=runs.get(ar.workflow)`` -> ``run=None``.

    The join is what makes a Workflow run's record (agent count, tokens, status)
    reachable from its agents."""
    t = tmp_path / "proj" / "sid1234.jsonl"
    _tiny_session(t)
    side = t.parent / t.stem
    _jsonl(side / "subagents" / "workflows" / "wf_abc" / "journal.jsonl", [
        {"type": "started", "agentId": "a1", "key": "k1"},
        {"type": "result", "agentId": "a1", "key": "k1", "result": "STATUS: ok"},
        {"type": "started", "agentId": "a2", "key": "k2"},
    ])
    (side / "workflows").mkdir(parents=True)
    (side / "workflows" / "wf_abc.json").write_text(json.dumps({
        "runId": "wf_abc", "workflowName": "demo", "status": "completed",
        "agentCount": 2, "durationMs": 10, "totalTokens": 5, "totalToolCalls": 1,
    }), encoding="utf-8")

    cfg = make_config(projects_dir=tmp_path, state_dir=tmp_path, projects_yaml=tmp_path / "p.yaml")
    got = list(accessors.subagents(t, config=cfg))
    assert {a.name for a in got} == {"k1", "k2"}, "both journal agents, deduped"
    for a in got:
        assert a.run is not None, f"{a.name} must be joined to its run"
        assert a.run.run_id == "wf_abc"
        assert a.run.agent_count == 2
    by = {a.name: a for a in got}
    assert by["k2"].status == "INCOMPLETE"
    assert by["k1"].status != "INCOMPLETE"


def test_sessions_are_newest_mtime_first_and_eager_fills_header_fields(tmp_path):
    """Mutations: sort reversed/dropped; ``eager`` fields left ``None``.

    Documented "newest-mtime first"; ``eager=True`` promises ``cwd`` /
    ``version`` / ``started_at`` from the header rather than ``None``."""
    proj = tmp_path / "projects" / "-fake-home-alpha"
    old = proj / "aaaaaaaa-0000-0000-0000-000000000000.jsonl"
    new = proj / "bbbbbbbb-0000-0000-0000-000000000000.jsonl"
    _tiny_session(old)
    _tiny_session(new)
    os.utime(old, (1_000_000, 1_000_000))
    os.utime(new, (2_000_000, 2_000_000))
    cfg = make_config(projects_dir=tmp_path / "projects", state_dir=FAKE_ROOT / "state",
                      projects_yaml=FAKE_ROOT / "state" / "projects.yaml")

    lazy = list(list_sessions(config=cfg))
    assert [s.session_id[:8] for s in lazy] == ["bbbbbbbb", "aaaaaaaa"]
    assert lazy[0].version is None, "lazy rows do not read the header"

    eager = list(list_sessions(config=cfg, eager=True))
    assert [s.session_id[:8] for s in eager] == ["bbbbbbbb", "aaaaaaaa"]
    assert eager[0].cwd == "/fake-home/alpha"
    assert eager[0].version == "2.1.227"
    assert eager[0].started_at == "2026-01-01T00:00:00Z"
    assert eager[0].project == "alpha"


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    import io

    out, err = io.StringIO(), io.StringIO()
    rc = main(argv, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def _fake_args() -> list[str]:
    return ["--projects-dir", str(FAKE_ROOT / "projects"),
            "--state-dir", str(FAKE_ROOT / "state"),
            "--projects-yaml", str(FAKE_ROOT / "state" / "projects.yaml")]


def test_cli_sessions_json_carries_every_documented_field():
    """Mutation: a key dropped or renamed in the ``sessions --json`` row.

    The row is what a shell script reads with ``jq``; its keys are the contract."""
    rc, out, _ = _run_cli(["sessions", "--json", *_fake_args()])
    assert rc == 0
    payload = json.loads(out)
    assert payload["schema"] == "tallyhouse-sessions/v1"
    rows = payload["rows"]
    assert rows, "the fake corpus has sessions"
    expected = {"session_id", "path", "slug", "project", "size_bytes", "mtime", "orphan"}
    for row in rows:
        assert set(row) == expected, f"row keys drifted: {sorted(row)}"
        assert row["orphan"] is False, "a ref with a main-lane file is never an orphan"
    assert any(r["project"] == "alpha" for r in rows)


def test_cli_records_subagent_lanes_flag_reaches_the_accessor(monkeypatch):
    """Mutation: ``subagent_lanes=args.subagent_lanes`` -> hard-coded ``False``.

    The option must reach the call."""
    seen: dict = {}

    def fake_records(session, *, config=None, subagent_lanes=False):
        seen["subagent_lanes"] = subagent_lanes
        return iter(())

    monkeypatch.setattr(accessors, "records", fake_records)
    rc, _, _ = _run_cli(["records", "--subagent-lanes", "11111111", *_fake_args()])
    assert rc == 0
    assert seen["subagent_lanes"] is True

    rc, _, _ = _run_cli(["records", "11111111", *_fake_args()])
    assert rc == 0
    assert seen["subagent_lanes"] is False


def test_public_surface_exports_the_names_these_tests_lean_on():
    """Guard for this file itself: everything asserted above is reached through
    names the package exports, so a refactor that renames one fails here with a
    clear message rather than as an ImportError at collection."""
    for name in ("AgentRun", "Config", "config", "pauses", "projects", "sessions",
                 "subagents", "records", "SlugMiss"):
        assert hasattr(tallyhouse, name), name
