"""tests/test_grep_prefilter.py — grep skips a file only when its raw bytes
prove no record in it can match.

Parsing is the slow part of a search. For a pattern that is a
plain literal, a file whose bytes cannot hold a match need not be parsed at
all. "Cannot" has to be exact, or the skip is a false negative, so each case
below is a way a match hides from a naive byte search:

* JSON escapes: a ``"`` is written ``\\"``, a non-ASCII character may be
  ``\\u00e9``, a ``/`` may be ``\\/``. A literal holding any character an
  encoder might escape is not prefiltered.
* Joined text: a record's text is joined from several text blocks, so a
  phrase can straddle two blocks and exist in no single JSON string.
* Case-insensitive search: Python's ``re`` matches ``İ`` and ``ı`` to ``i``,
  ``ſ`` to ``s`` and the Kelvin sign to ``k``, raw or ``\\u``-escaped.

Every case asserts the hit is found AND equals the unfiltered search.

Every record is synthetic; shapes mirror CLI 2.1.302, text is invented.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import Voice, fold
from tallyhouse import search as search_mod
from tallyhouse.config import config as make_config

CWD = "/fake-home/theta"
SLUG = "-fake-home-theta"


def _sid(n: int) -> str:
    return f"{n:08d}-0000-4000-8000-000000000000"


def _rec(sid: str, n: int, **kw: object) -> dict:
    rec = {"uuid": f"r-{n}", "sessionId": sid, "cwd": CWD, "version": "2.1.302",
           "timestamp": f"2026-12-14T10:{n:02d}:00.000Z"}
    rec.update(kw)
    return rec


def _typed(sid: str, n: int, content: object) -> dict:
    return _rec(sid, n, type="user", promptSource="typed", origin={"kind": "human"},
                message={"role": "user", "content": content})


def _reply(sid: str, n: int, *texts: str) -> dict:
    return _rec(sid, n, type="assistant", message={
        "role": "assistant", "content": [{"type": "text", "text": t} for t in texts]})


def _dump(rec: dict, style: str) -> str:
    if style == "node":                       # what Claude Code writes
        return json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
    if style == "python":                     # an archive re-serialised by Python
        return json.dumps(rec)
    if style == "escaped-slash":              # an encoder that escapes "/"
        return json.dumps(rec).replace("/", "\\/")
    raise ValueError(style)


class Corpus:
    def __init__(self, root: Path) -> None:
        self.projects = root / "projects"
        self.cfg = make_config(projects_dir=self.projects, state_dir=root / "state",
                               projects_yaml=root / "state" / "projects.yaml")
        self.n = 0

    def session(self, records: list[dict], *, style: str = "node",
                agent: list[dict] | None = None) -> str:
        self.n += 1
        sid = _sid(self.n)
        f = self.projects / SLUG / f"{sid}.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        fix = [{**r, "sessionId": sid} for r in records]
        f.write_text("".join(_dump(r, style) + "\n" for r in fix), encoding="utf-8")
        if agent is not None:
            a = self.projects / SLUG / sid / "subagents" / "agent-a1.jsonl"
            a.parent.mkdir(parents=True)
            side = [{**r, "sessionId": sid, "isSidechain": True} for r in agent]
            a.write_text("".join(_dump(r, style) + "\n" for r in side), encoding="utf-8")
        fold.clear_cache()
        return sid


@pytest.fixture
def corpus(tmp_path: Path) -> Corpus:
    c = Corpus(tmp_path)
    # Background sessions that hold nothing to find: the prefilter skips them.
    for i in range(3):
        c.session([_typed("x", 1, f"unrelated prompt {i}"), _reply("x", 2, "ok")])
    return c


def _both(corpus: Corpus, monkeypatch, pattern: str, **kw):
    """The search with the prefilter, and the same search without it."""
    with_pre = tallyhouse.grep(pattern, config=corpus.cfg, **kw)
    monkeypatch.setattr(search_mod, "_prefilter", lambda *a, **k: None)
    without = tallyhouse.grep(pattern, config=corpus.cfg, **kw)
    monkeypatch.undo()
    return with_pre, without


def test_the_prefilter_skips_files_that_cannot_match(corpus, monkeypatch):
    """Known positive for the speed-up itself: only the one session whose
    bytes hold the literal is parsed, and the answer is unchanged."""
    sid = corpus.session([_typed("x", 1, "could a local model write it?")])
    opened: list[str] = []
    real = search_mod._records_of

    def counting(res, **kw):
        opened.append(res.path.stem)
        return real(res, **kw)

    monkeypatch.setattr(search_mod, "_records_of", counting)
    res = tallyhouse.grep("local model", config=corpus.cfg)
    monkeypatch.undo()
    assert opened == [sid]
    assert res.sessions_scanned == 4 and [h.session_id for h in res.hits] == [sid]
    with_pre, without = _both(corpus, monkeypatch, "local model")
    assert with_pre == without


@pytest.mark.parametrize("style", ["node", "python"])
@pytest.mark.parametrize("where", ["typed-blocks", "reply-blocks", "tool-result", "mid-turn"])
def test_a_phrase_straddling_two_text_blocks_is_found(corpus, monkeypatch, style, where):
    """Mutation caught: skipping a file because no single JSON string holds
    the phrase, when the record's text joins two blocks that do."""
    halves = [{"type": "text", "text": "could a loc"}, {"type": "image", "source": {}},
              {"type": "text", "text": "al model help"}]
    if where == "typed-blocks":
        recs = [_typed("x", 1, halves)]
        voices: tuple[Voice, ...] = (Voice.HUMAN,)
    elif where == "reply-blocks":
        recs = [_typed("x", 1, "go"), _reply("x", 2, "could a loc", "al model help")]
        voices = (Voice.ASSISTANT,)
    elif where == "tool-result":
        recs = [_typed("x", 1, "go"),
                _rec("x", 2, type="assistant", message={"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {}}]}),
                _rec("x", 3, type="user", message={"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": halves}]})]
        voices = (Voice.TOOL,)
    else:
        recs = [_typed("x", 1, "go"),
                _rec("x", 2, type="attachment", attachment={
                    "type": "queued_command", "commandMode": "prompt",
                    "origin": {"kind": "human"}, "prompt": halves})]
        voices = (Voice.HUMAN,)
    sid = corpus.session(recs, style=style)
    with_pre, without = _both(corpus, monkeypatch, "local model", voices=voices)
    assert [h.session_id for h in with_pre.hits] == [sid]
    assert with_pre == without


@pytest.mark.parametrize("style", ["node", "python"])
@pytest.mark.parametrize("mate", ["İ", "ı", "ſ", "K"])
def test_a_non_ascii_case_mate_is_found_under_ignore_case(corpus, monkeypatch, style, mate):
    """Mutation caught: an ASCII-only lower-casing of the bytes, which misses
    the four non-ASCII characters Python's re matches to i, s and k."""
    word = {"İ": "İndex", "ı": "ındex", "ſ": "ſearch",
            "K": "Kelvin"}[mate]
    pattern = {"İ": "index", "ı": "index", "ſ": "search", "K": "kelvin"}[mate]
    sid = corpus.session([_typed("x", 1, f"what about {word} here")], style=style)
    with_pre, without = _both(corpus, monkeypatch, pattern, ignore_case=True)
    assert [h.session_id for h in with_pre.hits] == [sid]
    assert with_pre == without


def test_ascii_case_is_folded_under_ignore_case(corpus, monkeypatch):
    sid = corpus.session([_typed("x", 1, "A LOCAL MODEL, maybe")])
    with_pre, without = _both(corpus, monkeypatch, "local model", ignore_case=True)
    assert [h.session_id for h in with_pre.hits] == [sid]
    assert with_pre == without


@pytest.mark.parametrize(("pattern", "text", "style"), [
    ('say "local"', 'did you say "local" there', "node"),        # \" in every encoder
    ("café", "meet at the café", "python"),                      # é under ensure_ascii
    ("tmp/claude", "look in tmp/claude please", "escaped-slash"),  # \/ in some encoders
    ("a<b", "is a<b true", "node"),                              # < in Go's encoder
    ("local.model", "a local model", "node"),                    # a regex, not a literal
])
def test_a_literal_an_encoder_may_escape_is_not_prefiltered(corpus, monkeypatch,
                                                             pattern, text, style):
    """Mutation caught: prefiltering a literal whose characters may appear
    escaped in the file, so the bytes never hold it verbatim."""
    sid = corpus.session([_typed("x", 1, text)], style=style)
    assert search_mod._prefilter(re.compile(pattern), pattern, ignore_case=False) is None
    res = tallyhouse.grep(pattern, config=corpus.cfg)
    assert [h.session_id for h in res.hits] == [sid]


def test_the_subagent_lane_is_prefiltered_on_its_own_files(corpus, monkeypatch):
    """Mutation caught: deciding on the main file's bytes alone when the
    subagent lane is searched too."""
    sid = corpus.session([_typed("x", 1, "fan out")],
                         agent=[_typed("x", 1, "brief: find the local model"),
                                _reply("x", 2, "found it")])
    with_pre, without = _both(corpus, monkeypatch, "local model", voices=Voice.SUBAGENT)
    assert [h.session_id for h in with_pre.hits] == [sid]
    assert with_pre == without


def test_the_case_mate_table_is_what_this_python_matches():
    """The hard-coded table must equal what this interpreter's ``re`` does:
    a Unicode update could add a mate, and CI runs 3.10 to 3.14."""
    letters = re.compile("[A-Za-z]", re.IGNORECASE)
    derived: dict[str, set[str]] = {}
    for cp in range(0x80, sys.maxunicode + 1):
        ch = chr(cp)
        if letters.fullmatch(ch):
            for c in "abcdefghijklmnopqrstuvwxyz":
                if re.fullmatch(c, ch, re.IGNORECASE):
                    derived.setdefault(c, set()).add(ch)
    assert derived == {k: set(v) for k, v in search_mod._CASE_MATES.items()}


def _raw_session(corpus: Corpus, body: bytes) -> str:
    corpus.n += 1
    sid = _sid(corpus.n)
    f = corpus.projects / SLUG / f"{sid}.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(body)
    fold.clear_cache()
    return sid


def _line(rec: dict) -> bytes:
    return json.dumps(rec, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


@pytest.mark.parametrize(("before", "after"), [
    (b"\r", b"\n"),                 # records split by a bare CR, as the reader splits them
    (b"\n", b"\x0c\n"),             # trailing form feed, stripped by the reader
    (b"\n\x0b", b"\n"),             # leading vertical tab
    (b"\n", "\u00a0".encode()),     # trailing no-break space
    (b"\n", "\u2028".encode()),     # trailing line separator (not a line break for the reader)
    (b"\n", "\u0085".encode()),     # trailing NEL
], ids=["bare-cr", "form-feed", "vertical-tab", "nbsp", "u2028", "nel"])
def test_a_straddle_on_a_line_the_reader_trims_or_splits_is_found(corpus, monkeypatch,
                                                                   before, after):
    """Mutation caught: the joined-text check splitting on ``\\n`` only and
    parsing the raw line, where the reader splits on any newline and strips
    whitespace, so the record parses for the reader and not for the check."""
    first = _line(_typed("x", 1, "go"))
    blocks = _line(_typed("x", 2, [{"type": "text", "text": "foo"},
                                   {"type": "text", "text": "bar"}]))
    sid = _raw_session(corpus, first + before + blocks + after)
    with_pre, without = _both(corpus, monkeypatch, "foobar")
    assert [h.session_id for h in without.hits] == [sid]
    assert with_pre == without


def test_a_deeply_nested_record_with_two_text_blocks_does_not_crash_grep(corpus, monkeypatch):
    """Mutation caught: a recursive walk of the record, which overflows the
    stack on a value nested a few hundred deep and aborts the whole grep."""
    rec = _typed("x", 1, [{"type": "text", "text": "foo"}, {"type": "text", "text": "bar"}])
    rec["x"] = "DEEP"
    # Spliced in as text: before Python 3.12 ``json.dumps`` cannot write it.
    deep = b"[" * 3000 + b"1" + b"]" * 3000
    line = _line(rec).replace(b'"DEEP"', deep)
    assert deep in line
    _raw_session(corpus, line + b"\n")
    with_pre, without = _both(corpus, monkeypatch, "zzz")
    assert with_pre == without and with_pre.hits == ()
