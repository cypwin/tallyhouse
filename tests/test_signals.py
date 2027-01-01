"""``tool_errors()``, ``trigger_census()`` and ``voice_census()``: three counts of
stored fields.

Each honours the FILE's ``boundary_rule`` the way ``records()`` does, never a global
trust setting. Each docstring names the mutation its test catches. The sessions are the
shipped transcripts, those of ``invented_sessions.py``, and a small tree built in
``tmp_path`` with one main-lane error and one agent-file error, also as an orphan.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import Voice, condense, records, tool_errors, trigger_census, voice_census
from tallyhouse import voice as voice_mod
from tallyhouse.boundary import trigger_census as boundary_trigger_census
from tallyhouse.records import load

SHIPPED = Path(tallyhouse.__file__).parent / "_fixtures" / "transcripts"
EXPECT = {f["file"]: f["expect"]["trigger_census"]
          for f in json.loads((SHIPPED / "expectations.json").read_text())["fixtures"]}
EXPECT |= {"long": {"human_prompt": 3}, "headless": {"sdk_prompt": 1, "task_notification": 1},
           "abandoned": {"human_prompt": 2, "skill_preamble": 2}}


@pytest.fixture(params=sorted(EXPECT), ids=lambda name: name.split("-")[0])
def named(request, invented) -> tuple[str, Path]:
    """Each shipped transcript and each invented session, by name."""
    return request.param, getattr(invented, request.param, SHIPPED / request.param)


# ── builders ─────────────────────────────────────────────────────────────────


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _user(text: str, **extra: object) -> dict:
    rec: dict = {"type": "user", "message": {"role": "user", "content": text}}
    rec.update(extra)
    return rec


def _assistant(text: str | None = None, tools: tuple[str, ...] = ()) -> dict:
    content: list[dict] = []
    if text is not None:
        content.append({"type": "text", "text": text})
    for i, name in enumerate(tools):
        content.append({"type": "tool_use", "id": f"tu-{name}-{i}", "name": name, "input": {}})
    return {"type": "assistant", "message": {"role": "assistant", "content": content}}


def _result(text: str, *, is_error: bool = False) -> dict:
    block: dict = {"type": "tool_result", "tool_use_id": "tu", "content": text}
    if is_error:
        block["is_error"] = True
    return {"type": "user", "message": {"role": "user", "content": [block]}}


MAIN_ROWS = [
    _user("fix the failing test", promptSource="typed", timestamp="2026-08-21T10:00:00Z"),
    _assistant("Looking.", ("Read", "Bash")),
    _result("ok"),
    _result("command not found", is_error=True),          # the one main-lane error
    _assistant(None, ("Edit",)),
    _result("ok"),
    _assistant("Done: fixed the import.", ()),
]
AGENT_ROWS = [
    _user("Find the call sites of foo().", timestamp="2026-08-21T10:00:03Z"),
    _assistant("Searching.", ("Grep",)),
    _result("permission denied", is_error=True),          # the one agent-file error
    _assistant(None, ("Read",)),
    _result("ok"),
    _assistant("STATUS: DONE\n\nTwo call sites."),
]


def _tree(tmp_path: Path, *, orphan: bool = False) -> Path:
    """``<proj>/sid.jsonl`` + ``<proj>/sid/subagents/agent-scout.jsonl``; with
    ``orphan=True`` only the subagent dir exists and the ROOT is returned."""
    root = tmp_path / "proj" / "sid-0001"
    _jsonl(root / "subagents" / "agent-scout.jsonl", AGENT_ROWS)
    if orphan:
        return root
    return _jsonl(tmp_path / "proj" / "sid-0001.jsonl", MAIN_ROWS)


def _trust(path: Path) -> bool:
    return load(path).boundary_rule == "promptSource"


# ── tool_errors ──────────────────────────────────────────────────────────────


def test_tool_errors_counts_only_results_flagged_is_error(tmp_path):
    """Mutation: the wrapper sums ``len(r.tool_results)`` (every result) instead
    of ``boundary.tool_error_count`` — the main lane holds 3 results, 1 flagged."""
    assert tool_errors(_tree(tmp_path), subagent_lanes=False) == 1


def test_tool_errors_includes_the_subagent_lane_by_default(tmp_path):
    """Mutation: ``subagent_lanes`` dropped on the floor (agent files never read)
    — the agent file's error is the second one."""
    assert tool_errors(_tree(tmp_path)) == 2


def test_tool_errors_main_lane_only_on_request(tmp_path):
    """Mutation: ``subagent_lanes=False`` ignored (agent files always read)."""
    assert tool_errors(_tree(tmp_path), subagent_lanes=False) == 1


def test_tool_errors_on_an_orphan_is_the_agent_files_alone(tmp_path):
    """Mutation: orphan directories raise or the agent lane is skipped on an
    orphan — 1, not an error, not 0."""
    assert tool_errors(_tree(tmp_path, orphan=True)) == 1
    assert tool_errors(_tree(tmp_path, orphan=True), subagent_lanes=False) == 0


def test_tool_errors_counts_the_flag_and_not_the_key(invented):
    """The long session holds six results with ``is_error``, one of them true.
    Mutation: ``is_error`` test weakened to presence of the key / any result."""
    assert tool_errors(invented.long) == 1


@pytest.mark.parametrize("which", ["tree", "orphan", "long", "headless"])
def test_tool_errors_agrees_with_condense(tmp_path, invented, which):
    """One number, two doors. ``condense().tool_errors`` is summed over
    rendered records + attached runs; the accessor over ``records()``. Mutation:
    either side counts a lane the other does not."""
    target = _tree(tmp_path, orphan=which == "orphan") if which in ("tree", "orphan") \
        else getattr(invented, which)
    assert tool_errors(target) == condense(target).tool_errors


# ── trigger_census ───────────────────────────────────────────────────────────


def test_trigger_census_returns_the_boundary_functions_numbers(named):
    """The wrapper adds session resolution and per-file trust, nothing else.
    Pinned twice: against ``boundary.trigger_census`` called with the file's
    own rule, and against the numbers in ``EXPECT``. Mutation: a kind
    dropped, or counts taken from ``pauses()`` (which ignores non-prompt kinds)."""
    name, path = named
    t = load(path)
    expected = boundary_trigger_census(t.records, trust_prompt_source=_trust(path))
    assert trigger_census(path) == expected
    assert trigger_census(path) == EXPECT[name]


def test_trigger_census_trusts_prompt_source_per_file(tmp_path):
    """A typed prompt that OPENS with a tag is a human prompt when the file
    carries ``promptSource``,
    and machinery by shape when it does not. Mutation: trust hardcoded
    ``False`` — the typed ``<html>`` paste becomes ``unknown_envelope``."""
    trusted = _jsonl(tmp_path / "t.jsonl", [
        _user("<html><body>why does this render blank?</body></html>", promptSource="typed"),
        _assistant("Because …"),
    ])
    shape_only = _jsonl(tmp_path / "s.jsonl", [
        _user("<html><body>why does this render blank?</body></html>"),
        _assistant("Because …"),
    ])
    assert trigger_census(trusted) == {"human_prompt": 1}
    assert trigger_census(shape_only) == {"unknown_envelope": 1}


def test_trigger_census_counts_hard_interrupts(tmp_path):
    """The CLI writes ``[Request interrupted`` itself.
    Mutation: the interrupt record counted as ``human_prompt`` (shape check
    skipped) or dropped."""
    path = _jsonl(tmp_path / "i.jsonl", [
        _user("run the whole suite", promptSource="typed"),
        _assistant(None, ("Bash",)),
        _user("[Request interrupted by user for tool use]"),
        _user("no, only the fast ones", promptSource="typed"),
        _assistant("Running the fast ones."),
    ])
    assert trigger_census(path) == {"human_prompt": 2, "interrupted": 1}


def test_trigger_census_keys_are_sorted(tmp_path):
    """The keys are sorted, so two calls give the same JSON. Mutation:
    ``dict(sorted(...))`` removed — first-seen order puts ``interrupted``
    before ``human_prompt`` here."""
    path = _jsonl(tmp_path / "o.jsonl", [
        _user("[Request interrupted by user]"),
        _user("try again", promptSource="typed"),
        _assistant("Again."),
    ])
    assert list(trigger_census(path)) == ["human_prompt", "interrupted"]


def test_trigger_census_on_an_orphan_is_empty(tmp_path):
    """Agent files have no pauses. Mutation: the orphan's agent-file dispatch
    prompt counted as a ``human_prompt``, or the orphan root raising."""
    assert trigger_census(_tree(tmp_path, orphan=True)) == {}


# ── voice_census ─────────────────────────────────────────────────────────────


def test_voice_census_returns_the_voice_functions_numbers(named):
    """Same wrapper contract. The long session (heuristic) and the headless one
    (promptSource, sdk-origin) disagree under the wrong trust — the first turns its 3
    HUMAN records PASTED under ``trust=True``; the second turns its sdk PASTED record
    HUMAN under ``trust=False``. Mutations: trust hardcoded either way."""
    path = named[1]
    t = load(path)
    assert voice_census(path) == voice_mod.voice_census(t.records, trust_prompt_source=_trust(path))


def test_voice_census_trust_is_per_file_not_global(invented):
    """The two sessions that make the previous test bite, spelled out."""
    long, headless = voice_census(invented.long), voice_census(invented.headless)
    assert long["human"] == 3 and "pasted" not in long
    assert headless["pasted"] == 1 and "human" not in headless


def test_voice_census_adds_agent_files_only_on_request(invented):
    """The headless session's two agent files hold 6 records voiced SUBAGENT. Default:
    main lane only (no ``subagent`` key). ``subagent_lanes=True``: the main
    census plus each agent file read as a SIDECHAIN side-file. Mutations: the
    flag ignored either way; agent files read with ``from_sidefile=False``
    (their assistant records would count as ASSISTANT, not SUBAGENT)."""
    main = voice_census(invented.headless)
    both = voice_census(invented.headless, subagent_lanes=True)
    assert "subagent" not in main
    assert both["subagent"] == 6
    assert both["assistant"] == main["assistant"]
    expected = dict(main)
    for jl in sorted((invented.headless.with_suffix("") / "subagents").rglob("agent-*.jsonl")):
        rows = [json.loads(line) for line in jl.read_text(encoding="utf-8").splitlines() if line.strip()]
        for k, v in voice_mod.voice_census(rows, trust_prompt_source=False, from_sidefile=True).items():
            expected[k] = expected.get(k, 0) + v
    assert both == dict(sorted(expected.items()))


def test_voice_census_keys_are_sorted_across_lanes(invented):
    """The keys are sorted even when the agent lane
    adds keys after the main lane did. Mutation: the final ``sorted`` removed —
    ``subagent`` would then trail ``tool`` (insertion order), not precede it."""
    keys = list(voice_census(invented.headless, subagent_lanes=True))
    assert keys == sorted(keys)
    assert keys.index("subagent") < keys.index("tool")


def test_voice_census_totals_match_records(tmp_path):
    """Census is total: every record ``records()`` yields is counted exactly
    once, in both lane modes. Mutation: a voice key dropped, or the agent lane
    enumerated from a different glob than ``records()`` uses."""
    tree = _tree(tmp_path)
    for lanes in (False, True):
        recs = list(records(tree, subagent_lanes=lanes))
        census = voice_census(tree, subagent_lanes=lanes)
        assert sum(census.values()) == len(recs)
        for v in Voice:
            assert census.get(v.value, 0) == sum(1 for r in recs if r.voice is v)


def test_voice_census_on_an_orphan_is_the_agent_files(tmp_path):
    """Orphan: main lane contributes nothing; the agent-file lane is there on
    request. ``human`` is absent: no agent-file record is voiced
    HUMAN. Mutation: the orphan root raising, or
    the agent lane voiced as MAIN."""
    root = _tree(tmp_path, orphan=True)
    assert voice_census(root) == {}
    census = voice_census(root, subagent_lanes=True)
    assert "human" not in census
    assert census == {"subagent": 4, "tool": 2}


# ── public surface ───────────────────────────────────────────────────────────


def test_signals_are_on_the_public_surface():
    """Reachable as ``tallyhouse.<call>`` (the import rule) and declared in
    ``__all__``; each is the accessor function itself, not a module."""
    for name in ("tool_errors", "trigger_census", "voice_census"):
        assert name in tallyhouse.__all__
        fn = getattr(tallyhouse, name)
        assert inspect.isfunction(fn), name
    assert tallyhouse.tool_errors is tool_errors


def test_signal_signatures_are_keyword_only_after_session():
    """``config`` and ``subagent_lanes`` are keyword-only, like every other
    call. Mutation: a positional ``subagent_lanes`` slot."""
    for fn in (tool_errors, trigger_census, voice_census):
        params = list(inspect.signature(fn).parameters.values())
        assert params[0].name == "session"
        assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params[1:]), fn.__name__
    assert inspect.signature(tool_errors).parameters["subagent_lanes"].default is True
    assert inspect.signature(voice_census).parameters["subagent_lanes"].default is False
