"""``Pause.first_record_index`` / ``end_record_index``.

``records[first_record_index:end_record_index]`` are the records of a pause. The end is
exclusive. ``segment()`` finds the starts in three ways (the main rule and two
fallbacks), and each of them is covered below.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

from tallyhouse import selftest
from tallyhouse.boundary import SKILL_PREAMBLE
from tallyhouse.boundary import segment as _segment


def segment(records):
    """These records carry no ``promptSource``, so ``trust_prompt_source`` makes
    no difference here."""
    return _segment(records, trust_prompt_source=True)


def _human(text: str) -> dict:
    return {"type": "user", "message": {"role": "user", "content": text}}


def _assistant(text: str) -> dict:
    return {
        "type": "assistant",
        "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
    }


def _meta(text: str) -> dict:
    return {"type": "user", "isMeta": True, "message": {"role": "user", "content": text}}


def _ranges(records: list[dict]) -> list[tuple[int | None, int | None]]:
    return [(p.first_record_index, p.end_record_index) for p in segment(records)]


def test_the_range_is_half_open_and_slices_the_pause() -> None:
    """The contract, stated as the slice a caller will write."""
    records = [_human("one"), _assistant("a"), _human("two"), _assistant("b")]

    pauses = segment(records)

    assert _ranges(records) == [(0, 2), (2, 4)]
    for p in pauses:
        seg = records[p.first_record_index:p.end_record_index]
        assert seg[0] is records[p.first_record_index]
        assert len(seg) == p.end_record_index - p.first_record_index


def test_the_last_pause_ends_at_len_records_not_len_minus_one() -> None:
    """Mutation: an inclusive end, one short at the last pause.
    """
    records = [_human("one"), _assistant("a"), _assistant("b")]

    (first, end), = _ranges(records)

    assert end == len(records)
    assert records[first:end] == records
    # The inclusive misreading would be an IndexError here.
    assert end - 1 == len(records) - 1


def test_ranges_are_contiguous_from_the_first_pause_to_the_end() -> None:
    """The ranges follow each other without a gap, from the first pause to the end of
    the file. Records before the first prompt belong to no pause.
    """
    records = [
        _human("one"), _assistant("a"),
        _human("two"), _assistant("b"), _assistant("c"),
        _human("three"), _assistant("d"),
    ]

    ranges = _ranges(records)

    # Contiguous, and running to the end of the file.
    assert ranges[-1][1] == len(records)
    for (_, end), (nxt, _) in pairwise(ranges):
        assert end == nxt
    # The first range starts where the first pause starts — here 0 only
    # because this fixture opens with a prompt.
    assert ranges[0][0] == 0, "this session opens with a prompt"


def test_the_range_matches_the_text_the_pause_reports() -> None:
    """The range must address the SAME records the pause was built from.

    Guards against a range that is internally consistent but offset — the
    failure a cardinality-only check cannot see.
    """
    records = [
        _human("first prompt"), _assistant("alpha"),
        _human("second prompt"), _assistant("beta"),
    ]

    for p in segment(records):
        head = records[p.first_record_index]
        assert head["message"]["content"] == p.prompt


def test_fallback_one_a_session_without_a_prompt_is_cut_at_its_other_triggers() -> None:
    """Path 2: no prompt at all, only slash commands.

    Mutation: ``starts`` is not filled from ``k is not None``. The last resort then
    makes one pause of the whole file.
    """
    records = [
        _human("<command-name>/sort</command-name>"), _assistant("sorted"),
        _human("<command-name>/list</command-name>"), _assistant("listed"),
    ]

    assert _ranges(records) == [(0, 2), (2, 4)]
    assert [p.trigger_kind for p in segment(records)] == [SKILL_PREAMBLE, SKILL_PREAMBLE]


@pytest.mark.parametrize("records", [
    [_assistant("alpha"), _assistant("beta"), _assistant("gamma")],
    [_meta("<injected_memory>brief</injected_memory>"), _assistant("work")],
], ids=["no user record", "a user record of no kind"])
def test_fallback_two_synthetic_whole_file_pause_spans_everything(records) -> None:
    """Path 3: assistant work with no classifiable user record anywhere.

    ``starts = [0]`` and the single pause must address the WHOLE file — the
    case where an off-by-one would silently truncate the only turn there is.
    """
    pauses = segment(records)

    assert len(pauses) == 1
    assert pauses[0].first_record_index == 0
    assert pauses[0].end_record_index == len(records)


def test_every_pause_from_segment_carries_a_populated_range() -> None:
    """No path may leave the fields at their ``None`` default.

    ``None`` means "not produced by ``segment()``"; if a real path leaked a
    ``None`` the caller would read it as that, and silently skip the turn.
    """
    corpora = [
        [_human("one"), _assistant("a")],
        [_meta("brief"), _assistant("a")],
        [_assistant("a"), _assistant("b")],
        [_human("one"), _assistant("a"), _human("two"), _assistant("b")],
    ]

    for records in corpora:
        for p in segment(records):
            assert p.first_record_index is not None, records
            assert p.end_record_index is not None, records
            assert 0 <= p.first_record_index < p.end_record_index <= len(records)


def _snapshot_records_and_pauses(path, scratch):
    """Read ``path`` ONCE and feed both computations from that one snapshot.

    ``records.load`` and the public ``pauses()`` each open the file on their
    own, and each is internally consistent. A session that is being written grows
    between two reads, so called back to back they read two different files.
    Copying the bytes first makes both reads see the same
    file. Raises ``OSError`` if the source cannot be read.
    """
    from tallyhouse import pauses as public_pauses
    from tallyhouse.records import load

    snap = scratch / path.name
    snap.write_bytes(path.read_bytes())
    return load(snap).records, list(public_pauses(snap))


def _growing_reads(monkeypatch, live) -> None:
    """Make ``live`` grow by one prompt and reply before EVERY transcript read:
    a deterministic stand-in for a session being written during the run."""
    import importlib
    import json

    # Not `from tallyhouse import records`: the package re-exports the
    # `records()` accessor under that name, shadowing the module.
    records_mod = importlib.import_module("tallyhouse.records")

    real = records_mod.iter_json_lines

    def grow_then_read(path):
        with live.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(_human("more")) + "\n")
            fh.write(json.dumps(_assistant("reply")) + "\n")
        return real(path)

    monkeypatch.setattr(records_mod, "iter_json_lines", grow_then_read)


def _write_transcript(path, recs) -> None:
    import json

    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


def test_reading_a_growing_file_twice_disagrees(tmp_path, monkeypatch) -> None:
    """A session that is being written grows between two reads."""
    from tallyhouse import pauses as public_pauses
    from tallyhouse.records import load

    live = tmp_path / "live.jsonl"
    _write_transcript(live, [_human("one"), _assistant("a")])
    _growing_reads(monkeypatch, live)

    records = load(live).records
    ps = list(public_pauses(live))

    assert ps[-1].end_record_index != len(records)


def test_the_snapshot_is_consistent_while_the_file_grows(tmp_path, monkeypatch) -> None:
    """The fix: read the bytes once, feed both computations from the copy."""
    live = tmp_path / "live.jsonl"
    _write_transcript(live, [_human("one"), _assistant("a")])
    scratch = tmp_path / "snap"
    scratch.mkdir()
    _growing_reads(monkeypatch, live)

    records, ps = _snapshot_records_and_pauses(live, scratch)

    assert ps
    assert ps[-1].end_record_index == len(records)


@pytest.mark.parametrize("path", sorted(selftest.fixtures_dir().glob("*.jsonl")), ids=lambda p: p.name[:2])
def test_the_range_holds_over_the_shipped_transcripts(path) -> None:
    """The properties above on whole transcripts. Two of them open with records before
    the first prompt.

    Mutation: ``segment()`` starts the first pause at 0, or ends one early."""
    from tallyhouse import pauses as public_pauses
    from tallyhouse.records import load

    records, ps = load(path).records, list(public_pauses(path))

    assert ps and ps[-1].end_record_index == len(records)
    for a, b in pairwise(ps):
        assert a.end_record_index == b.first_record_index
    for p in ps:
        assert 0 <= p.first_record_index < p.end_record_index <= len(records)
        assert records[p.first_record_index]["type"] == "user"


def test_the_default_stays_none_for_a_hand_built_pause() -> None:
    """Constructing a ``Pause`` without a range still works."""
    from tallyhouse.boundary import Pause

    p = Pause(index=1)

    assert p.first_record_index is None
    assert p.end_record_index is None


def test_the_range_count_matches_the_pause_count() -> None:
    """As many ranges as pauses.
    """
    records = [
        _human("one"), _assistant("a"),
        _human("two"), _assistant("b"),
        _human("three"), _assistant("c"),
    ]

    pauses = segment(records)

    assert len({p.first_record_index for p in pauses}) == len(pauses)
