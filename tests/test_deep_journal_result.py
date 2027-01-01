"""A workflow journal ``result`` nested past Python's recursion limit.

A very deep ``result`` is printed whole, with the text ``json.dumps`` would give, by
an encoder that does not recurse. Raising would lose every other agent of the session
over one row, and reading the row as an unparsable line would turn a reported agent
into "dispatched, never reported".

The deep values are written by hand: ``json.dumps`` itself cannot build them
on every supported Python.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from tallyhouse.records import parse_object
from tallyhouse.subagents import _stringify_result, collect, journal_report_text


def _nested_lists(depth: int, leaf: object = "x") -> object:
    value: object = leaf
    for _ in range(depth):
        value = [value]
    return value


def _indented(depth: int, leaf_text: str = '"x"') -> str:
    """What ``json.dumps(_nested_lists(depth), indent=2)`` prints, built
    without recursion."""
    opens = [("  " * i) + "[" for i in range(depth)]
    closes = [("  " * i) + "]" for i in reversed(range(depth))]
    return "\n".join([*opens, ("  " * depth) + leaf_text, *closes])


def test_the_expected_text_helper_matches_json_dumps_where_it_can():
    """Guards the text the deep tests compare against.

    Mutation caught: a comparison that drifts from ``json.dumps``'s layout."""
    assert _indented(40) == json.dumps(_nested_lists(40), indent=2)


def test_a_result_nested_past_the_stack_renders_whole():
    """Mutation caught: re-serialising with the recursive ``json.dumps`` only,
    so a deep value raises ``RecursionError``."""
    depth = 5_000
    assert journal_report_text(_nested_lists(depth)) == _indented(depth)
    assert _stringify_result(_nested_lists(depth)) == _indented(depth)


def test_a_deep_object_with_a_summary_still_leads_with_it():
    """Mutation caught: the summary-first branch keeping the recursive encoder."""
    deep = {"summary": "the headline", "detail": _nested_lists(5_000)}
    text = _stringify_result(deep)
    assert text.startswith("the headline\n\n{\n")
    assert text.count("[") == 5_000


def test_the_fallback_prints_exactly_what_json_dumps_prints():
    """The non-recursive encoder stands in for ``json.dumps``, so
    its output must be indistinguishable: same layout, escaping, numbers,
    empty containers, tuples and ``default=str`` objects.

    Mutation caught: any layout or escaping difference in the fallback."""
    from tallyhouse.subagents import _dumps_without_recursion

    sample = {
        "a": [1, 2.5, -0.0, 1e300, True, False, None, "é\n\"q\"", [], {}],
        "nested": {"t": (1, [2, {"k": "v"}]), "p": Path("/x/y")},
        "": float("inf"), "n": float("nan"), "big": 10**30,
    }
    assert _dumps_without_recursion(sample) == json.dumps(sample, indent=2, default=str)
    assert _dumps_without_recursion(sample, indent=False) == json.dumps(sample, default=str)
    for leaf in ("s", 7, None, [], {}):
        assert _dumps_without_recursion(leaf) == json.dumps(leaf, indent=2, default=str)
        assert _dumps_without_recursion(leaf, indent=False) == json.dumps(leaf, default=str)


@pytest.mark.parametrize("depth", [100_000, 1_000_000])
def test_a_string_result_holding_too_deep_json_is_kept_as_written(depth):
    """A result STRING that looks like JSON is decoded for its summary. One
    nested past the decoder's limit is returned verbatim, as an unparsable
    string already is. Python 3.14 with a stack of 16 MB does read 100,000 levels;
    there the text would be too large, and the string is kept as well.

    Mutations caught: catching only ``JSONDecodeError`` around that decode (by the
    million everywhere); printing what 3.14 could read, which takes 20 GB."""
    deep_text = "[" * depth + "]" * depth
    same = _stringify_result(deep_text) == deep_text, journal_report_text(deep_text) == deep_text
    assert same == (True, True)


def _deep_journal_session(tmp_path: Path, depth: int) -> tuple[Path, str]:
    t = tmp_path / "proj" / "sid-deep.jsonl"
    t.parent.mkdir(parents=True)
    t.write_text(
        '{"type": "user", "message": {"content": "go"}, "promptSource": "typed", '
        '"timestamp": "2026-01-01T00:00:00Z"}\n', encoding="utf-8")
    journal = t.parent / t.stem / "subagents" / "workflows" / "wf_deep" / "journal.jsonl"
    journal.parent.mkdir(parents=True)
    deep_line = ('{"type": "result", "agentId": "a2", "key": "deep", "result": '
                 + "[" * depth + '"x"' + "]" * depth + "}")
    journal.write_text(
        '{"type": "started", "agentId": "a1", "key": "shallow"}\n'
        '{"type": "result", "agentId": "a1", "key": "shallow", "result": "fine"}\n'
        '{"type": "started", "agentId": "a2", "key": "deep"}\n'
        + deep_line + "\n", encoding="utf-8")
    return t, deep_line


def test_one_deep_journal_row_does_not_take_the_session_down(tmp_path):
    """End to end, 1,500 deep: the
    shallow agent is reported, and so is the deep one. Where this Python's
    decoder cannot read the deep line at all, it is an unparsable line like
    any other, and the agent reads as dispatched and never reported.

    Mutation caught: any reader on the path still re-serialising recursively."""
    import tallyhouse

    depth = 1_500
    t, deep_line = _deep_journal_session(tmp_path, depth)
    runs = {r.name: r for r in collect(t)}
    assert runs["shallow"].final_text == "fine"
    if parse_object(deep_line) is not None:
        assert runs["deep"].incomplete is False
        assert runs["deep"].report_text == _indented(depth)
    else:
        assert runs["deep"].incomplete is True

    accessor_runs = {r.name: r for r in tallyhouse.subagents(t)}
    assert set(accessor_runs) == {"shallow", "deep"}
    condensed = tallyhouse.condense(t)
    assert "shallow" in condensed.text


def _module():
    """The module; ``tallyhouse.subagents`` as an attribute is the function."""
    return importlib.import_module("tallyhouse.subagents")


def test_indentation_that_would_fill_the_memory_is_left_out(monkeypatch):
    """Each level adds its own indentation, so the text grows with the square of the
    depth: 100,000 levels, 200 KB in the journal, came to 20 GB. Past the limit the
    value is still whole, on one line.

    Mutations caught: no limit; a limit that is off by one level; a value cut short."""
    monkeypatch.setattr(_module(), "_MAX_INDENTATION", 2 * 50 * 50)   # 50 levels of one item
    assert journal_report_text(_nested_lists(50)) == _indented(50)
    assert journal_report_text(_nested_lists(51)) == "[" * 51 + '"x"' + "]" * 51
    assert _stringify_result({"summary": "s", "d": _nested_lists(51)}) == (
        's\n\n{"summary": "s", "d": ' + "[" * 51 + '"x"' + "]" * 51 + "}")


def test_many_items_far_down_count_as_well(monkeypatch):
    """Mutation caught: a limit on the depth alone. Forty levels are few, but each of
    the 1,000 items at the bottom gets a line with the indentation of all forty."""
    monkeypatch.setattr(_module(), "_MAX_INDENTATION", 2 * 50 * 50)
    wide: object = list(range(1_000))
    for _ in range(39):
        wide = {"k": wide}
    assert journal_report_text(wide) == json.dumps(wide)
    assert journal_report_text(list(range(1_000))) == json.dumps(list(range(1_000)), indent=2)


def test_a_string_result_past_the_limit_is_kept_as_written(monkeypatch):
    """Mutation caught: printing it again on one line, which changes its spacing."""
    monkeypatch.setattr(_module(), "_MAX_INDENTATION", 2 * 50 * 50)
    text = "[ " * 51 + "7" + " ]" * 51
    assert _stringify_result(text) == text
    assert _stringify_result("[ " * 50 + '"x"' + " ]" * 50) == _indented(50)
    led = '{"summary" : " s ", "d":' + text + "}"
    assert _stringify_result(led) == "s\n\n" + led


def test_a_journal_row_as_deep_as_python_3_14_reads_stays_small(tmp_path):
    """Python 3.14 reads 50,000 levels and more, as many as its stack holds; 3.12 and
    3.13 stop near 10,000, older ones near 1,000. With the real limit, end to end.

    Mutation caught: the limit missing on the way from the journal to the report."""
    depth = 30_000
    t, deep_line = _deep_journal_session(tmp_path, depth)
    deep = {r.name: r for r in collect(t)}["deep"]
    if parse_object(deep_line) is None:
        assert deep.incomplete is True
    else:
        same = deep.report_text == "[" * depth + '"x"' + "]" * depth
        assert same, f"{len(deep.report_text or ''):,} characters"


def test_the_limit_stops_inside_a_level():
    """Mutation caught: looking at the limit only after a whole level, which can hold
    millions of items past it."""
    class Unread(list):
        def __iter__(self):
            raise AssertionError("read past the limit")

    assert _module()._indentation_over([[1], Unread([1])], 5) is True


def test_a_value_that_holds_itself_is_refused_as_json_dumps_refuses_it():
    """It has no end, so it is past every limit, and must not be printed for ever."""
    value: list = []
    value.append(value)
    with pytest.raises(ValueError, match="Circular"):
        journal_report_text(value)
