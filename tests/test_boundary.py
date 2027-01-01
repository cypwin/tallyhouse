"""How a transcript is cut into pauses.

  1. A slash command writes up to three records of its own; none is a prompt.
  2. A message of another session arrives UNTAGGED, as a plain user record.
  3. `promptSource` precedence: `typed` beats shape (protects `<html>` pastes),
     but `sdk` does NOT (the CLI stamps it on task-notifications too).
  4. Unknown envelopes are reported, never promoted to prompts.
  5. Three-valued state: closed / awaiting / in_progress.
  6. Turn-final prose stops at the last tool-bearing record...
  7. ...but COMMANDS do not, or a command stated before it is lost.
  8. A session driven by a program still segments.
  9. File order, never timestamp order (non-monotonic across /compact).
"""
from __future__ import annotations

from tallyhouse import boundary


def _user(text, **kw):
    rec = {"type": "user", "message": {"content": text}}
    rec.update(kw)
    return rec


def _assistant(text="", tools=(), **kw):
    content = []
    if text:
        content.append({"type": "text", "text": text})
    for name in tools:
        content.append({"type": "tool_use", "name": name, "input": {}})
    rec = {"type": "assistant", "message": {"content": content}}
    rec.update(kw)
    return rec


def _tool_result():
    return {"type": "user", "message": {"content": [{"type": "tool_result", "content": "ok"}]}}


def _seg(records, trust=False):
    return boundary.segment(records, trust_prompt_source=trust)


# ── 1. the CLI-envelope exclusion ────────────────────────────────────────────


def test_slash_command_envelope_does_not_manufacture_pauses():
    """A slash command writes up to three user records; none is a prompt."""
    records = [
        _user("real prompt"),
        _assistant("working", tools=["Bash"]),
        _user("<command-name>effort</command-name>"),
        _user("<command-args>high</command-args>"),
        _user("<local-command-stdout>effort set</local-command-stdout>"),
        _assistant("done"),
    ]
    pauses = _seg(records)
    assert len(pauses) == 1
    assert pauses[0].prompt == "real prompt"


def test_every_envelope_tag_is_classified_as_machinery():
    for tag in (
        "local-command-stdout", "local-command-caveat", "command-name",
        "command-message", "command-args", "bash-input", "bash-stdout",
        "bash-stderr", "system-reminder", "task-notification",
        "teammate-message", "ide_opened_file", "injected_memory",
    ):
        kind = boundary.classify_user_record(_user(f"<{tag}>x</{tag}>"), trust_prompt_source=False)
        assert kind != boundary.HUMAN_PROMPT, f"{tag} classified as a human prompt"


# ── 2. untagged teammate traffic ─────────────────────────────────────────────


def test_teammate_traffic_is_untagged_and_must_still_be_excluded():
    """Cross-session messages arrive as PLAIN user records with no tag."""
    records = [
        _user("real prompt"),
        _assistant("ok"),
        _user("Another Claude session sent a message:\nidle notification"),
        _assistant("noted"),
    ]
    pauses = _seg(records)
    assert len(pauses) == 1
    assert boundary.classify_user_record(
        records[2], trust_prompt_source=False
    ) == boundary.TEAMMATE_MESSAGE


# ── 3. promptSource precedence ───────────────────────────────────────────────


def test_typed_prompt_source_beats_shape_so_html_pastes_survive():
    """`typed` says that a person typed it — trust it.

    Shape-first would misread a human pasting `<html>` as machinery.
    """
    rec = _user("<html>\n<body>why does this render wrong?</body>", promptSource="typed")
    assert boundary.classify_user_record(rec, trust_prompt_source=True) == boundary.HUMAN_PROMPT


def test_sdk_prompt_source_does_not_bypass_shape():
    """The CLI stamps `sdk` on task notifications too."""
    rec = _user("<task-notification>\n<task-id>abc</task-id>", promptSource="sdk")
    assert boundary.classify_user_record(
        rec, trust_prompt_source=True
    ) == boundary.TASK_NOTIFICATION


def test_system_prompt_source_is_not_a_pause():
    rec = _user("some CLI-generated text", promptSource="system")
    assert boundary.classify_user_record(rec, trust_prompt_source=True) is None


# ── 4. unknown envelopes ─────────────────────────────────────────────────────


def test_unknown_envelope_is_reported_not_promoted():
    """An unknown tag must not raise the count of pauses."""
    rec = _user("<some_future_tag>\nmachinery we have never seen")
    assert boundary.classify_user_record(
        rec, trust_prompt_source=False
    ) == boundary.UNKNOWN_ENVELOPE


def test_the_tag_shaped_count_is_zero_on_clean_input():
    records = [_user("plain human prompt"), _assistant("hi")]
    assert boundary.tag_shaped_human_prompts(records, trust_prompt_source=False) == 0


# ── 5. three-valued state ────────────────────────────────────────────────────


def test_state_is_three_valued():
    """Conflating `awaiting` with `in_progress` makes a live session look unclosed."""
    closed = _seg([_user("a"), _assistant("done a"), _user("b"), _assistant("done b")])
    assert closed[0].state == "closed"
    assert closed[1].state == "awaiting"

    live = _seg([_user("a"), _assistant("", tools=["Bash"]), _tool_result()])
    assert live[0].state == "in_progress"


# ── 6/7. turn-final prose vs commands ────────────────────────────────────────


def test_final_text_stops_at_the_last_tool_bearing_record():
    records = [
        _user("go"),
        _assistant("thinking out loud", tools=["Bash"]),
        _tool_result(),
        _assistant("the closing statement"),
    ]
    pause = _seg(records)[0]
    assert pause.final_text == "the closing statement"
    assert "thinking out loud" not in pause.final_text


def test_commands_are_recovered_from_prose_before_the_last_tool_call():
    """Mutation: commands read from ``final_text`` alone. Claude states a step for
    the user and then keeps working; the step must still be in the list."""
    cmd = ("cd ~/projects/app/scripts && "
           "STAGE=1 mv deploy.sh.new deploy.sh && "
           "chmod +x deploy.sh")
    records = [
        _user("ship it"),
        _assistant(f"Three manual steps. Step 1:\n\n```bash\n{cmd}\n```\n"),
        _assistant("", tools=["Bash"]),
        _tool_result(),
        _assistant("All done."),
    ]
    pause = _seg(records)[0]
    assert pause.final_text == "All done."
    assert cmd in pause.commands, "a command before the last tool call was lost"


def test_command_is_never_truncated():
    """A clipped command is a WRONG command — it half-completes an install."""
    cmd = "cd /a/b/c && mv one.staged one && mv two.staged two && chmod +x one"
    records = [_user("go"), _assistant(f"```\n{cmd}\n```")]
    assert _seg(records)[0].commands == [cmd]


# ── 8. agent-driven sessions ─────────────────────────────────────────────────


def test_session_with_no_human_prompt_still_segments():
    """A session driven by a program has no prompt of a person. Returning [] for it
    would report "nothing here" for a session full of work.
    """
    records = [
        _user("<injected_memory>\nsample brief"),
        _assistant("did the work"),
    ]
    pauses = _seg(records)
    assert len(pauses) == 1
    assert pauses[0].final_text == "did the work"


def test_assistant_only_transcript_yields_one_synthetic_pause():
    """Every user record is isMeta or tool output."""
    records = [
        _user("<system-reminder>banner", isMeta=True),
        _tool_result(),
        _assistant("the recovered output"),
    ]
    pauses = _seg(records)
    assert len(pauses) == 1
    assert pauses[0].trigger_kind == boundary.END_AWAITING
    assert pauses[0].final_text == "the recovered output"


def test_truly_empty_transcript_yields_no_pause():
    """No assistant records at all is a TRUE zero, and must stay one."""
    assert _seg([_user("<system-reminder>x", isMeta=True)]) == []


# ── 9. ordering and sidechains ───────────────────────────────────────────────


def test_file_order_is_used_not_timestamp_order():
    """Timestamps are non-monotonic across a /compact boundary."""
    records = [
        _user("first", timestamp="2026-01-02T00:00:00Z"),
        _assistant("A", timestamp="2026-01-02T00:00:01Z"),
        _user("second", timestamp="2026-01-01T00:00:00Z"),   # earlier!
        _assistant("B", timestamp="2026-01-01T00:00:01Z"),
    ]
    pauses = _seg(records)
    assert [p.prompt for p in pauses] == ["first", "second"]


def test_sidechain_records_are_counted_not_rendered():
    records = [
        _user("go"),
        _assistant("nested agent chatter", isSidechain=True),
        _assistant("real answer"),
    ]
    pause = _seg(records)[0]
    assert pause.final_text == "real answer"
    assert pause.sidechain_records == 1


def test_tool_result_only_user_record_is_not_a_prompt():
    assert boundary.classify_user_record(_tool_result(), trust_prompt_source=False) is None


def test_interrupt_marker_is_tagged():
    rec = _user("[Request interrupted by user]")
    assert boundary.classify_user_record(rec, trust_prompt_source=False) == boundary.INTERRUPTED
