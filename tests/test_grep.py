"""tests/test_grep.py — ``tallyhouse.grep()`` and ``tallyhouse grep``.

"Have we discussed X?" — a caller-supplied regex over voice-scoped records,
human voice by default. The known-positive core: the same words are planted in
a typed human message, a long human message, a mid-turn human message, a skill
body, a hook attachment, a ``<command-name>`` envelope, Claude's reply and a
tool result. Only the three human records may come back, and a zero must say
how much it searched — so an empty answer can be trusted.

Every record is synthetic; shapes mirror CLI 2.1.302 key for key, text is
invented. Each test's docstring names the mutation it would catch.
"""
from __future__ import annotations

import io
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import Voice, errors
from tallyhouse import search as search_mod
from tallyhouse.cli import main
from tallyhouse.config import config as make_config
from tallyhouse.search import parse_since

FAKE_ROOT = Path(__file__).parent / "corpus_fake"
NEW_SID = "aaaaaaaa-0000-4000-8000-000000000001"
OLD_SID = "bbbbbbbb-0000-4000-8000-000000000002"
NEEDLE = "paper boat"
LONG_PAD = "x" * 4500
LONG_TEXT = LONG_PAD + f" could a {NEEDLE} cross the lake? " + "y" * 480
NEW_MTIME = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc).timestamp()
OLD_MTIME = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc).timestamp()


def _base(sid: str, ts: str, **kw: object) -> dict:
    rec = {"parentUuid": None, "isSidechain": False, "userType": "external",
           "entrypoint": "cli", "cwd": "/fake-home/alpha", "sessionId": sid,
           "version": "2.1.302", "gitBranch": "main", "timestamp": ts}
    rec.update(kw)
    return rec


def _typed(sid: str, ts: str, text: str, n: int) -> dict:
    return _base(sid, ts, type="user", uuid=f"u-{n}", promptId=f"p-{n}",
                 message={"role": "user", "content": text},
                 origin={"kind": "human"}, promptSource="typed")


def _new_session() -> list[dict]:
    """Record index (1-based, file order) → voice, in the comments."""
    s, d = NEW_SID, "2026-12-14T10:"
    return [
        # 1 HUMAN, but before the --since cutoff used below (record-level filter)
        _typed(s, "2026-11-01T09:00:00.000Z", f"early note on a {NEEDLE}", 1),
        # 2 INJECTED: a skill body (isMeta)
        _base(s, d + "01:00.000Z", type="user", uuid="m-2", isMeta=True,
              message={"role": "user", "content": f"Skill body: when to use a {NEEDLE}."}),
        # 3 voice None: hook output riding an attachment. A raw grep of the
        #   file matches it; tallyhouse never reads it as text (realism only —
        #   record 11 is the one that proves unvoiced text is not searched)
        _base(s, d + "02:00.000Z", type="attachment", uuid="h-3",
              attachment={"type": "hook_additional_context",
                          "content": [f"advertise: {NEEDLE} skill"]}),
        # 4 INJECTED: a slash-command envelope in the user lane
        _base(s, d + "03:00.000Z", type="user", uuid="c-4",
              message={"role": "user",
                       "content": f"<command-name>/plan</command-name> {NEEDLE}"}),
        # 5 HUMAN: the planted known positive
        _typed(s, d + "04:00.000Z", f"can we send a {NEEDLE} across then?", 5),
        # 6 ASSISTANT: same words in Claude's reply, with an AskUserQuestion call
        _base(s, d + "05:00.000Z", type="assistant", uuid="a-6",
              message={"role": "assistant", "type": "message", "model": "claude-x",
                       "stop_reason": "tool_use", "content": [
                           {"type": "text", "text": f"A {NEEDLE} could do it."},
                           {"type": "tool_use", "id": "toolu_6", "name": "AskUserQuestion",
                            "input": {"questions": [{
                                "question": "Which boat is ready?",
                                "header": "Boat",
                                "options": [{"label": "A paper boat"},
                                            {"label": "A raft"}]}]}}]}),
        # 7 TOOL: the question page's answer, and the same words
        _base(s, d + "06:00.000Z", type="user", uuid="r-7",
              message={"role": "user", "content": [{
                  "type": "tool_result", "tool_use_id": "toolu_6",
                  "content": 'User has answered your questions: '
                             '"Which boat is ready?"="A paper boat". '
                             "You can now continue."}]}),
        # 8 HUMAN: a long message, the needle 4,500 chars in
        _typed(s, d + "07:00.000Z", LONG_TEXT, 8),
        # 9 HUMAN, mid-turn: a queued_command attachment
        _base(s, d + "08:00.000Z", type="attachment", uuid="q-9",
              attachment={"type": "queued_command", "commandMode": "prompt",
                          "prompt": f"btw a {NEEDLE} twice: {NEEDLE}",
                          "origin": {"kind": "human"}, "humanTurn": True}),
        _base(s, d + "09:00.000Z", type="assistant", uuid="a-10",
              message={"role": "assistant", "type": "message", "model": "claude-x",
                       "stop_reason": "end_turn",
                       "content": [{"type": "text", "text": "Noted."}]}),
        # 11 voice None, yet carrying text: never searched, whatever the voices
        _base(s, d + "10:00.000Z", type="system", uuid="s-11",
              message={"content": f"system note: {NEEDLE}"}),
    ]


def _old_session() -> list[dict]:
    s, here = OLD_SID, "/fake-home/undeclared"
    return [
        _typed(s, "2026-01-02T10:00:00.000Z", f"an old thought about a {NEEDLE}", 1)
        | {"cwd": here},
        _base(s, "2026-01-02T10:01:00.000Z", type="assistant", uuid="a-2", cwd=here,
              message={"role": "assistant", "type": "message", "model": "claude-x",
                       "stop_reason": "end_turn",
                       "content": [{"type": "text", "text": "ok"}]}),
    ]


def _write(path: Path, recs: list[dict], mtime: float) -> None:
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    os.utime(path, (mtime, mtime))


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    shutil.copytree(FAKE_ROOT, root)
    for f in (root / "projects").glob("*/*.jsonl"):     # the shared fake sessions: old
        os.utime(f, (OLD_MTIME, OLD_MTIME))
    _write(root / "projects" / "-fake-home-alpha" / f"{NEW_SID}.jsonl",
           _new_session(), NEW_MTIME)
    _write(root / "projects" / "-fake-home-undeclared" / f"{OLD_SID}.jsonl",
           _old_session(), OLD_MTIME)
    return root


@pytest.fixture
def cfg(corpus: Path):
    return make_config(projects_dir=corpus / "projects", state_dir=corpus / "state",
                       projects_yaml=corpus / "state" / "projects.yaml")


def _cli(corpus: Path, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = main([*argv,
               "--projects-dir", str(corpus / "projects"),
               "--state-dir", str(corpus / "state"),
               "--projects-yaml", str(corpus / "state" / "projects.yaml")],
              stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def _hits_in(res, sid: str) -> list[int]:
    return [h.record_index for h in res.hits if h.session_id == sid]


# ── 1. the known positive ────────────────────────────────────────────────────

def test_finds_the_planted_human_message_and_skips_the_same_words_elsewhere(cfg):
    """Mutation: the default scope widens past Voice.HUMAN (or ignores voice),
    so hook output, skill bodies, envelopes, Claude's reply and tool output
    crowd the answer. A plain grep over the files would return all of them."""
    res = tallyhouse.grep(NEEDLE, config=cfg)
    assert _hits_in(res, NEW_SID) == [1, 5, 8, 9]
    assert {h.voice for h in res.hits} == {Voice.HUMAN}
    assert _hits_in(res, OLD_SID) == [1]


def test_a_long_human_message_is_found_deep_inside(cfg):
    """Mutation: a length cap or a head-only read of each message."""
    hit = next(h for h in tallyhouse.grep(NEEDLE, config=cfg).hits
               if h.session_id == NEW_SID and h.record_index == 8)
    assert hit.text_chars == len(LONG_TEXT)
    assert hit.match_start == LONG_TEXT.index(NEEDLE)


def test_a_mid_turn_message_is_a_human_hit_and_says_so(cfg):
    """Mutation: grep reads only `user` records, so a message typed while Claude
    worked (a queued_command attachment) is never searched."""
    hit = next(h for h in tallyhouse.grep(NEEDLE, config=cfg).hits
               if h.session_id == NEW_SID and h.record_index == 9)
    assert hit.is_mid_turn is True
    assert hit.match_count == 2


def test_other_voices_are_one_argument_away(cfg):
    """Mutation: `voices` is ignored, or a TOOL record is searched through its
    `text` (always empty: tool output lives in `tool_results`), so a caller can
    never reach Claude's reply or a question-page answer."""
    res = tallyhouse.grep(NEEDLE, voices=(Voice.ASSISTANT, Voice.TOOL), config=cfg)
    assert _hits_in(res, NEW_SID) == [6, 7]
    assert [(h.voice, h.field) for h in res.hits if h.session_id == NEW_SID] == [
        (Voice.ASSISTANT, "text"), (Voice.TOOL, "tool_results")]


def test_unvoiced_records_are_never_searched_even_with_every_voice(cfg):
    """Mutation: voice None (hook attachments, bookkeeping) slips into an
    all-voices search, so CLI machinery answers "where did I say Y?"."""
    res = tallyhouse.grep(NEEDLE, voices=tuple(Voice), config=cfg)
    assert 3 not in _hits_in(res, NEW_SID)
    assert 11 not in _hits_in(res, NEW_SID)
    assert {2, 4, 6, 7} <= set(_hits_in(res, NEW_SID))


# ── 2. the span is verbatim ──────────────────────────────────────────────────

def test_span_and_match_are_verbatim_slices_of_the_record_text(cfg):
    """Mutation: the span is re-worded, stripped or flattened in the API (the
    one allowed flattening is the CLI's text line)."""
    texts = {r.index: r.text for r in tallyhouse.records(NEW_SID, config=cfg)}
    for h in tallyhouse.grep(NEEDLE, context=10, config=cfg).hits:
        if h.session_id != NEW_SID:
            continue
        text = texts[h.record_index]
        assert h.match == text[h.match_start:h.match_end] == NEEDLE
        assert h.span == text[h.span_start:h.span_end]
        assert h.span_start == max(0, h.match_start - 10)
        assert h.span_end == min(len(text), h.match_end + 10)


def test_ignore_case_is_the_callers_choice_never_a_default(cfg):
    """Mutation: the pattern is lower-cased or compiled IGNORECASE behind the
    caller's back."""
    assert tallyhouse.grep("PAPER BOAT", config=cfg).hits == ()
    assert len(tallyhouse.grep("PAPER BOAT", ignore_case=True, config=cfg).hits) == 5


# ── 3. scope: project and since ──────────────────────────────────────────────

def test_project_scopes_through_the_fold(cfg):
    """Mutation: `project` is matched as a bare slug, or ignored, so the other
    project's session leaks in."""
    res = tallyhouse.grep(NEEDLE, project="alpha", config=cfg)
    assert {h.session_id for h in res.hits} == {NEW_SID}
    assert {h.project for h in res.hits} == {"alpha"}


def test_since_skips_untouched_files_and_older_records(cfg):
    """Mutation: `since` filters files only (record 1, typed before the cutoff
    in a recently touched file, comes back) or records only (every old file is
    still parsed and none is counted as skipped)."""
    res = tallyhouse.grep(NEEDLE, since="2026-12-01", config=cfg)
    assert _hits_in(res, NEW_SID) == [5, 8, 9]
    assert _hits_in(res, OLD_SID) == []
    assert res.sessions_scanned == 1
    assert res.sessions_skipped == 5


def test_unknown_project_raises_rather_than_returning_empty(cfg):
    """Mutation: an unresolvable project name yields zero hits, which reads as
    "never discussed" when the truth is "did not look"."""
    with pytest.raises(errors.SlugMiss):
        tallyhouse.grep(NEEDLE, project="no-such-project", config=cfg)


# ── 4. an empty answer says what was searched ────────────────────────────────

def test_zero_hits_still_reports_how_many_sessions_were_searched(cfg):
    """Mutation: the result drops its scan tally, so an empty `hits` cannot be
    told apart from a scan that never ran."""
    res = tallyhouse.grep("never said anywhere", config=cfg)
    assert res.hits == ()
    assert res.sessions_scanned == 6
    assert res.unreadable == ()
    assert res.truncated is False


def test_limit_stops_the_scan_and_says_so(cfg):
    """Mutation: `limit` truncates silently (truncated stays False)."""
    res = tallyhouse.grep(NEEDLE, limit=2, config=cfg)
    assert len(res.hits) == 2
    assert res.truncated is True


def test_an_unreadable_session_is_reported_not_dropped(cfg, monkeypatch):
    """Mutation: a session that fails to load is skipped silently, so its
    hits vanish with no trace."""
    real = search_mod._records_of

    def flaky(res, **kw):
        if res.path.stem == OLD_SID:
            raise OSError("simulated read failure")
        return real(res, **kw)

    monkeypatch.setattr(search_mod, "_records_of", flaky)
    res = tallyhouse.grep(NEEDLE, config=cfg)
    assert [sid for sid, _ in res.unreadable] == [OLD_SID]
    assert "simulated read failure" in res.unreadable[0][1]
    assert _hits_in(res, NEW_SID) == [1, 5, 8, 9]


def test_an_empty_pattern_is_refused(cfg):
    """Mutation: an empty pattern is accepted and matches every record — a
    search with no caller's pattern."""
    with pytest.raises(ValueError):
        tallyhouse.grep("", config=cfg)


# ── 5. --since parsing ───────────────────────────────────────────────────────

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("text, expected", [
    ("30d", datetime(2026, 11, 16, 12, 0, tzinfo=timezone.utc)),
    ("12h", datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)),
    ("2w", datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)),
    ("2026-11-01", datetime(2026, 11, 1, tzinfo=timezone.utc)),
    ("2026-11-01T08:30:00Z", datetime(2026, 11, 1, 8, 30, tzinfo=timezone.utc)),
])
def test_since_accepts_relative_spans_and_iso_dates(text, expected):
    """Mutation: a unit is mis-scaled (d read as hours) or a bare date is read
    as local time instead of UTC midnight."""
    assert parse_since(text, now=NOW) == expected


@pytest.mark.parametrize("text", ["", "30", "3x", "yesterday", "2026-13-01"])
def test_since_refuses_what_it_cannot_read(text):
    """Mutation: an unreadable --since falls back to "no cutoff", widening the
    search without telling the caller."""
    with pytest.raises(ValueError):
        parse_since(text, now=NOW)


# ── 6. the CLI ───────────────────────────────────────────────────────────────

def test_cli_prints_one_line_per_hit_and_a_tally_on_stderr(corpus):
    """Mutation: the text form loses a pointer (date, project, session id,
    record index, voice), or the tally moves onto stdout and pollutes it."""
    rc, out, err = _cli(corpus, "grep", "across then")
    assert rc == errors.EXIT_OK
    lines = out.splitlines()
    assert len(lines) == 1
    line = lines[0]
    for token in ("2026-12-14T10:04Z", "alpha", NEW_SID[:8], "#5", "human",
                  f"can we send a {NEEDLE} across then?"):
        assert token in line, (token, line)
    assert "1 hit" in err and "sessions scanned" in err


def test_cli_flattens_the_span_and_marks_clipped_ends(corpus):
    """Mutation: the clip markers vanish, so a span reads as the whole message."""
    rc, out, _ = _cli(corpus, "grep", "could a paper", "-C", "5")
    assert rc == errors.EXIT_OK
    assert out.splitlines()[0].endswith("…xxxx could a paper boat…")


def test_cli_zero_hits_is_loud(corpus):
    """Mutation: an empty result prints nothing at all — indistinguishable from
    a scan that never ran."""
    rc, out, err = _cli(corpus, "grep", "never said anywhere")
    assert rc == errors.EXIT_OK
    assert out == ""
    assert "0 hits" in err and "6 sessions scanned" in err


def test_cli_json_envelope_carries_rows_and_the_scan_tally(corpus):
    """Mutation: the payload drops its schema tag, a row key, or the tally that
    makes an empty `rows` trustworthy."""
    rc, out, _ = _cli(corpus, "grep", NEEDLE, "--json", "--since", "2026-12-01",
                      "--voice", "human", "--voice", "tool")
    assert rc == errors.EXIT_OK
    payload = json.loads(out)
    assert payload["schema"] == "tallyhouse-grep/v1"
    assert payload["pattern"] == NEEDLE
    assert payload["voices"] == ["human", "tool"]
    assert payload["since"] == "2026-12-01T00:00:00+00:00"
    assert payload["sessions_scanned"] == 1
    assert payload["sessions_skipped"] == 5
    assert payload["sessions_orphaned"] == 0
    assert payload["unreadable"] == []
    assert payload["truncated"] is False
    assert [r["record_index"] for r in payload["rows"]] == [5, 7, 8, 9]
    row = payload["rows"][0]
    assert set(row) >= {
        "session_id", "project", "slug", "path", "timestamp", "record_index",
        "voice", "lane", "is_mid_turn", "field", "match", "match_start", "match_end",
        "match_count", "span", "span_start", "span_end", "text_chars"}


def test_cli_voice_all_reads_every_voice(corpus):
    """Mutation: `--voice all` is not expanded and matches nothing."""
    rc, out, _ = _cli(corpus, "grep", NEEDLE, "--voice", "all", "--json",
                      "--project", "alpha")
    assert rc == errors.EXIT_OK
    voices = {r["voice"] for r in json.loads(out)["rows"]}
    assert voices == {"human", "injected", "assistant", "tool"}


@pytest.mark.parametrize("argv", [
    ("grep", "(unclosed"),
    ("grep", NEEDLE, "--since", "yesterday"),
    ("grep", ""),
])
def test_cli_bad_pattern_or_since_is_an_argv_error(corpus, argv):
    """Mutation: a bad regex or --since crashes with a traceback (exit 1), or
    is swallowed into an empty result (exit 0)."""
    rc, out, err = _cli(corpus, *argv)
    assert rc == errors.EXIT_ARGV
    assert out == ""
    assert err


# ── 7. tallyhouse answers ────────────────────────────────────────────────────

def test_cli_answers_lists_each_question_with_the_verbatim_answer(corpus):
    """Mutation: the `answers` subcommand drops the question or the answer, or
    prints the option list instead of what was chosen."""
    rc, out, _ = _cli(corpus, "answers", NEW_SID)
    assert rc == errors.EXIT_OK
    assert "Which boat is ready?" in out
    assert "A paper boat" in out
    assert "A raft" not in out


def test_cli_answers_json_carries_its_schema_and_rows(corpus):
    """Mutation: `answers --json` loses its schema tag or a row key."""
    rc, out, _ = _cli(corpus, "answers", NEW_SID, "--json")
    assert rc == errors.EXIT_OK
    payload = json.loads(out)
    assert payload["schema"] == "tallyhouse-answers/v1"
    assert payload["rows"] == [{
        "record_index": 6, "question": "Which boat is ready?",
        "answer": "A paper boat", "tool_use_id": "toolu_6", "prefilled": False, "notes": ""}]


# ── 8. orphans and backups ───────────────────────────────────────────────────

ORPHAN_SID = "cccccccc-0000-4000-8000-000000000003"
RECOVERED_SID = "dddddddd-0000-4000-8000-000000000004"


def _agent_file(root: Path, text: str, ts: str, mtime: float) -> None:
    sub = root / "subagents"
    sub.mkdir(parents=True, exist_ok=True)
    f = sub / "agent-z.jsonl"
    f.write_text(
        json.dumps({"type": "user", "message": {"role": "user", "content": "brief"},
                    "timestamp": ts}) + "\n"
        + json.dumps({"type": "assistant", "timestamp": ts,
                      "message": {"role": "assistant",
                                  "content": [{"type": "text", "text": text}]}}) + "\n",
        encoding="utf-8")
    os.utime(f, (mtime, mtime))


@pytest.fixture
def orphan_corpus(corpus: Path, tmp_path: Path):
    """Two orphan roots in -fake-home-undeclared: one whose parent survives in
    a backup (recoverable), one with no parent anywhere (a true orphan whose
    only text is a subagent's report)."""
    slug = corpus / "projects" / "-fake-home-undeclared"
    _agent_file(slug / ORPHAN_SID, f"report: a {NEEDLE} did it",
                "2026-12-10T00:00:00.000Z", NEW_MTIME)
    _agent_file(slug / RECOVERED_SID, "report: done", "2026-12-10T00:00:00.000Z", NEW_MTIME)
    backup = tmp_path / "backup" / "-fake-home-undeclared"
    backup.mkdir(parents=True)
    _write(backup / f"{RECOVERED_SID}.jsonl",
           [_typed(RECOVERED_SID, "2026-12-10T00:00:00.000Z",
                   f"recovered: should a {NEEDLE} do it?", 1) | {"cwd": "/fake-home/undeclared"}],
           NEW_MTIME)

    def cfg_for(*, recover: bool):
        return make_config(projects_dir=corpus / "projects", state_dir=corpus / "state",
                           projects_yaml=corpus / "state" / "projects.yaml",
                           preserve_roots=[backup.parent] if recover else None)
    return cfg_for


def test_a_parent_recovered_from_a_preserve_root_is_searched(orphan_corpus):
    """Mutation: grep enumerates without `include_orphans`, so preserve-root
    recovery never runs and `--preserved-root` silently does nothing."""
    res = tallyhouse.grep(NEEDLE, config=orphan_corpus(recover=True))
    assert _hits_in(res, RECOVERED_SID) == [1]


def test_grep_looks_a_session_up_in_the_preserve_roots_once(orphan_corpus, monkeypatch):
    """Mutation: grep's since-skip, prefilter and record read each resolve
    the session again, so an orphan with no backup copy is searched for in
    every preserve root up to four times (each a two-level glob over a backup
    tree) instead of once by the listing and once by grep."""
    import importlib

    from tallyhouse import accessors
    sessions_mod = importlib.import_module("tallyhouse.sessions")  # the name is also a function
    calls: list[str] = []

    def counting(real):
        def wrapper(sid, roots):
            calls.append(str(sid))
            return real(sid, roots)
        return wrapper

    monkeypatch.setattr(accessors, "_recover_parent", counting(accessors._recover_parent))
    monkeypatch.setattr(sessions_mod, "recover_parent", counting(sessions_mod.recover_parent))
    cfg = orphan_corpus(recover=True)
    # An old root holding a fresh agent file: the since-skip must look inside.
    root = cfg.projects_dir / "-fake-home-undeclared" / ORPHAN_SID
    os.utime(root, (OLD_MTIME, OLD_MTIME))
    res = tallyhouse.grep(NEEDLE, voices=Voice.SUBAGENT, since="2026-12-01", config=cfg)
    assert _hits_in(res, ORPHAN_SID)
    assert calls.count(ORPHAN_SID) == 2


def test_a_session_grep_cannot_resolve_is_reported_and_the_scan_goes_on(
        corpus, cfg, monkeypatch):
    """Mutation: grep resolves a session outside its try block, so one
    session whose resolution fails (an OSError from a preserve-root lookup)
    aborts the whole corpus scan."""
    real = search_mod._resolve_session

    def failing(ref, c):
        if ref.session_id == OLD_SID:
            raise OSError("simulated preserve-root failure")
        return real(ref, c)

    monkeypatch.setattr(search_mod, "_resolve_session", failing)
    res = tallyhouse.grep(NEEDLE, config=cfg)
    assert [sid for sid, _ in res.unreadable] == [OLD_SID]
    assert _hits_in(res, NEW_SID) == [1, 5, 8, 9]


def test_a_true_orphan_is_counted_not_silently_skipped(orphan_corpus):
    """Mutation: orphan trees drop out of the tally, so a human-voice search
    reads as having covered them."""
    res = tallyhouse.grep(NEEDLE, config=orphan_corpus(recover=False))
    assert res.sessions_orphaned == 2
    assert _hits_in(res, ORPHAN_SID) == []


def test_a_true_orphan_is_searched_when_subagent_voice_is_asked(orphan_corpus):
    """Mutation: orphan roots are never opened, so a subagent's report that
    outlived its parent transcript can never be found."""
    res = tallyhouse.grep(NEEDLE, voices=(Voice.SUBAGENT,), config=orphan_corpus(recover=False))
    assert [h.session_id for h in res.hits] == [ORPHAN_SID]
    assert res.sessions_orphaned == 0


def test_since_with_subagent_voice_watches_the_agent_files_too(corpus):
    """Mutation: the mtime skip reads the main file alone, so a session whose
    subagent wrote after the cutoff is skipped as "untouched"."""
    root = corpus / "projects" / "-fake-home-undeclared" / OLD_SID
    _agent_file(root, f"late report on a {NEEDLE}", "2026-12-12T00:00:00.000Z", NEW_MTIME)
    cfg = make_config(projects_dir=corpus / "projects", state_dir=corpus / "state",
                      projects_yaml=corpus / "state" / "projects.yaml")
    res = tallyhouse.grep(NEEDLE, voices=(Voice.SUBAGENT,), since="2026-12-01", config=cfg)
    assert [h.session_id for h in res.hits] == [OLD_SID]


def test_one_voice_passed_bare_is_one_voice(cfg):
    """Mutation: a bare `Voice` (a str enum) is iterated as characters, so
    `voices=Voice.HUMAN` searches nothing and reports zero hits as trustworthy."""
    res = tallyhouse.grep(NEEDLE, voices=Voice.HUMAN, config=cfg)
    assert res.voices == (Voice.HUMAN,)
    assert len(res.hits) == 5


def test_an_unknown_voice_is_refused(cfg):
    """Mutation: an unknown voice name is kept and matches nothing, silently."""
    with pytest.raises(ValueError):
        tallyhouse.grep(NEEDLE, voices=("humans",), config=cfg)


def test_a_naive_since_datetime_is_refused(cfg):
    """Mutation: a naive datetime is read as UTC, so a local-time cutoff in any
    zone east of UTC lands in the future and skips nearly everything."""
    with pytest.raises(ValueError):
        tallyhouse.grep(NEEDLE, since=datetime(2026, 12, 1), config=cfg)  # noqa: DTZ001 — naive on purpose


def test_an_out_of_range_since_is_a_value_error():
    """Mutation: `--since 1000000d` escapes as OverflowError, a traceback."""
    with pytest.raises(ValueError):
        parse_since("1000000d", now=NOW)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-0 file")
def test_an_unreadable_transcript_is_reported_and_the_scan_goes_on(corpus, cfg):
    """Mutation: grep lets the loader's OSError escape, so one file it cannot
    open aborts the whole corpus scan. (A line that is not a JSON object no
    longer makes a session unreadable: the loader counts it as unparsable.)"""
    bad = corpus / "projects" / "-fake-home-alpha" / "eeeeeeee-0000-4000-8000-000000000005.jsonl"
    _write(bad, [_typed("eeeeeeee", "2026-12-14T00:00:00.000Z", NEEDLE, 1)], NEW_MTIME)
    bad.chmod(0)
    try:
        res = tallyhouse.grep(NEEDLE, config=cfg)
    finally:
        bad.chmod(0o644)
    assert [sid for sid, _ in res.unreadable] == ["eeeeeeee-0000-4000-8000-000000000005"]
    assert res.unreadable[0][1].startswith("PermissionError")
    assert _hits_in(res, NEW_SID) == [1, 5, 8, 9]


def test_a_reader_error_other_than_oserror_is_reported_and_the_scan_goes_on(
        corpus, cfg, monkeypatch):
    """Mutation: grep catches only OSError/ValueError, so a payload a reader
    trips on (an AttributeError or TypeError deep in the voice ladder) aborts
    the whole corpus scan."""
    real = search_mod._records_of

    def tripping(res, **kw):
        if res.path.stem == OLD_SID:
            raise TypeError("a payload the reader could not read")
        return real(res, **kw)

    monkeypatch.setattr(search_mod, "_records_of", tripping)
    res = tallyhouse.grep(NEEDLE, config=cfg)
    assert res.unreadable == ((OLD_SID, "TypeError: a payload the reader could not read"),)
    assert _hits_in(res, NEW_SID) == [1, 5, 8, 9]


@pytest.mark.parametrize(("broken", "words"), [
    ((OLD_SID,), "WARN 1 session could not be read and was not searched:\n"),
    ((OLD_SID, NEW_SID), "WARN 2 sessions could not be read and were not searched:\n"),
], ids=["one", "two"])
def test_cli_names_the_sessions_it_could_not_read(corpus, monkeypatch, broken, words):
    """Mutations: the WARN dropped, so the tally alone looks complete; or one session
    "were" not searched."""
    real = search_mod._records_of

    def tripping(res, **kw):
        if res.path.stem in broken:
            raise TypeError("a payload the reader could not read")
        return real(res, **kw)

    monkeypatch.setattr(search_mod, "_records_of", tripping)
    rc, _, err = _cli(corpus, "grep", NEEDLE)
    assert rc == errors.EXIT_OK and words in err
    assert all(sid in err for sid in broken)


def test_a_record_nested_past_the_stack_is_reported_and_the_scan_goes_on(
        corpus, cfg, monkeypatch):
    """Mutation: grep's except tuple leaves out RecursionError, which a value
    nested deeper than the interpreter's stack raises from any recursive
    reader, so one such record aborts the whole corpus scan."""
    real = search_mod._records_of

    def tripping(res, **kw):
        if res.path.stem == OLD_SID:
            raise RecursionError("maximum recursion depth exceeded")
        return real(res, **kw)

    monkeypatch.setattr(search_mod, "_records_of", tripping)
    res = tallyhouse.grep(NEEDLE, config=cfg)
    assert [sid for sid, _ in res.unreadable] == [OLD_SID]
    assert _hits_in(res, NEW_SID) == [1, 5, 8, 9]


def test_cli_tally_names_orphans_it_did_not_open(orphan_corpus, corpus):
    """Mutation: the text tally omits orphan trees, so they vanish from view."""
    rc, _, err = _cli(corpus, "grep", NEEDLE)
    assert rc == errors.EXIT_OK
    assert "2 orphan trees not searched" in err


def test_cli_answers_says_when_there_is_nothing(corpus):
    """Mutation: `answers` on a session with no question pages prints nothing
    at all, which looks the same as a session it could not read."""
    rc, out, err = _cli(corpus, "answers", OLD_SID)
    assert rc == errors.EXIT_OK
    assert out == ""
    assert "# 0 answers" in err and "0 questions posed" in err


# ── 9. damaged records ───────────────────────────────────────────────────────

NULL_SID = "ffffffff-0000-4000-8000-000000000006"


def _null_text_session(corpus: Path, *, where: str) -> None:
    """A transcript with one null text block: in the assistant reply (the
    voice ladder trips on it) or in the tool_result (only the tool-result
    reader does, so `records()` itself still loads it)."""
    s, d = NULL_SID, "2026-12-14T11:"
    reply = None if where == "assistant" else "ok"
    result = None if where == "tool" else "ok"
    _write(corpus / "projects" / "-fake-home-alpha" / f"{NULL_SID}.jsonl", [
        _typed(s, d + "00:00.000Z", "go", 1),
        _base(s, d + "01:00.000Z", type="assistant", uuid="a-2",
              message={"role": "assistant", "type": "message", "model": "claude-x",
                       "stop_reason": "tool_use", "content": [
                           {"type": "text", "text": reply},
                           {"type": "tool_use", "id": "toolu_n", "name": "Bash",
                            "input": {"command": "ls"}}]}),
        _base(s, d + "02:00.000Z", type="user", uuid="r-3",
              message={"role": "user", "content": [{
                  "type": "tool_result", "tool_use_id": "toolu_n",
                  "content": [{"type": "text", "text": result}]}]}),
    ], NEW_MTIME)


def test_a_null_tool_result_text_reads_as_empty_not_unreadable(corpus, cfg):
    """Mutation: `_tool_result_text` joins a null text block and raises, so a
    session with one malformed tool result is lost to a TOOL search."""
    _null_text_session(corpus, where="tool")
    res = tallyhouse.grep(NEEDLE, voices=(Voice.HUMAN, Voice.TOOL), config=cfg)
    assert res.unreadable == ()
    assert _hits_in(res, NEW_SID) == [1, 5, 7, 8, 9]


def test_an_error_while_matching_is_reported_and_the_scan_goes_on(cfg, monkeypatch):
    """Mutation: the per-record match runs outside the per-session catch, so
    one record that cannot be matched aborts the scan and loses every hit."""
    real = search_mod._match

    def flaky(rx, rec, ref, **kw):
        if ref.session_id == OLD_SID:
            raise TypeError("simulated malformed record")
        return real(rx, rec, ref, **kw)

    monkeypatch.setattr(search_mod, "_match", flaky)
    res = tallyhouse.grep(NEEDLE, config=cfg)
    assert [sid for sid, _ in res.unreadable] == [OLD_SID]
    assert _hits_in(res, NEW_SID) == [1, 5, 8, 9]


@pytest.mark.parametrize("lenient_is_dir", [False, True], ids=["is_dir-raises", "is_dir-lenient"])
def test_an_unreadable_session_root_is_reported_under_since(corpus, cfg, monkeypatch,
                                                            lenient_is_dir):
    """Mutation: the `since` freshness check reads the agent files outside the
    per-session catch (one unreadable folder aborts the whole scan), or trusts
    `Path.is_dir()` to raise on a permission error — a Python whose `is_dir`
    answers False instead (the lenient variant) reads the folder as absent,
    skips the session as untouched, and says nothing. The session's main file
    predates the cutoff, so only the freshness check can reach the folder."""
    if lenient_is_dir:
        real_is_dir = Path.is_dir

        def lenient(self, *a, **kw):
            try:
                return real_is_dir(self, *a, **kw)
            except OSError:
                return False

        monkeypatch.setattr(Path, "is_dir", lenient)
    root = corpus / "projects" / "-fake-home-undeclared" / OLD_SID
    _agent_file(root, "report", "2026-12-14T10:00:00.000Z", NEW_MTIME)
    root.chmod(0)
    try:
        res = tallyhouse.grep(NEEDLE, voices=(Voice.HUMAN, Voice.SUBAGENT),
                              since="2026-12-01", config=cfg)
    finally:
        root.chmod(0o755)
    assert [sid for sid, _ in res.unreadable] == [OLD_SID]
    assert _hits_in(res, NEW_SID) == [5, 8, 9]


def test_cli_answers_survives_a_malformed_session_and_still_counts(corpus):
    """Mutation: the questions-posed count re-reads the session through the
    voice ladder, so a null text block that `answers` itself never touches
    turns a clean run into a traceback."""
    _null_text_session(corpus, where="assistant")
    rc, _out, err = _cli(corpus, "answers", NULL_SID)
    assert rc == errors.EXIT_OK
    assert "# 0 answers · 0 questions posed" in err


def test_cli_answers_json_carries_the_questions_posed_count(corpus):
    """Mutation: `answers --json` has no posed count, so an empty `rows` is
    ambiguous between "no question pages" and "no quoted answers"."""
    rc, out, _ = _cli(corpus, "answers", NEW_SID, "--json")
    assert rc == errors.EXIT_OK
    assert json.loads(out)["questions_posed"] == 1



def test_cli_answers_survives_malformed_question_payloads(corpus):
    """Mutation: a null text block in the question page's own tool_result, or
    an AskUserQuestion whose `input`, `questions` or `question` has the wrong
    type, turns `answers` into a traceback (exit 1) instead of a count."""
    s, d = NULL_SID, "2026-12-14T11:"
    _write(corpus / "projects" / "-fake-home-alpha" / f"{NULL_SID}.jsonl", [
        _typed(s, d + "00:00.000Z", "go", 1),
        _base(s, d + "01:00.000Z", type="assistant", uuid="a-2",
              message={"role": "assistant", "type": "message", "model": "claude-x",
                       "stop_reason": "tool_use", "content": [
                           {"type": "tool_use", "id": "toolu_q", "name": "AskUserQuestion",
                            "input": {"questions": [{"question": "Ship it?",
                                                     "options": [{"label": "Yes"}]}]}},
                           {"type": "tool_use", "id": "toolu_s", "name": "AskUserQuestion",
                            "input": "not an object"},
                           {"type": "tool_use", "id": "toolu_t", "name": "AskUserQuestion",
                            "input": {"questions": 5}},
                           {"type": "tool_use", "id": "toolu_u", "name": "AskUserQuestion",
                            "input": {"questions": [{"question": 5}, "not a dict"]}}]}),
        _base(s, d + "02:00.000Z", type="user", uuid="r-3",
              message={"role": "user", "content": [
                  {"type": "tool_result", "tool_use_id": "toolu_q",
                   "content": [{"type": "text", "text": None},
                               {"type": "text", "text": '"Ship it?"="Yes"'}]}]}),
    ], NEW_MTIME)
    rc, out, err = _cli(corpus, "answers", NULL_SID)
    assert rc == errors.EXIT_OK, err
    assert "Ship it?" in out and "= Yes" in out
    assert "# 1 answer · 1 question posed" in err
