"""How commands, paths and refs are read out of text.

  1. Blocks of ANY tag count: most blocks carry no tag.
  2. A ```yaml block yields nothing, but via the command-head filter, not via
     the fence tag.
  3. Output lines inside a console fence are not commands.
  4. `docs/...` is NOT a branch, since prose says "docs/guide.md" too often.
  5. No command is a valid answer.
  6. DONE_WITH_CONCERNS must not report as a clean DONE.
"""
from __future__ import annotations

from tallyhouse import extract

# Made-up homes: absolute home folders are what the extractor looks for. Put together
# from two parts, so that a scan for home paths does not stop at them.
LINUX_HOME = "/home" + "/alice"
MAC_HOME = "/Users" + "/alice"

# ── fences ───────────────────────────────────────────────────────────────────


def test_untagged_fence_is_a_shell_candidate():
    """Most blocks carry no tag."""
    text = "Run this:\n\n```\ngit status\n```\n"
    assert extract.commands(text) == ["git status"]


def test_bash_tagged_fence_also_works():
    assert extract.commands("```bash\npytest -q\n```") == ["pytest -q"]


def test_yaml_fence_yields_nothing_via_the_command_head_filter():
    text = "```yaml\nname: build\non: push\n```"
    assert extract.commands(text) == []


def test_output_lines_in_a_console_fence_are_not_commands():
    text = "```console\n$ git status\nOn branch main\nnothing to commit\n```"
    assert extract.commands(text) == ["git status"]


def test_comment_lines_are_skipped_but_real_commands_beside_them_are_not():
    assert extract.commands("```\n# just a note\nls -la\n```") == ["ls -la"]
    assert extract.commands("```\n# only a comment here\n```") == []


def test_inline_backtick_span_is_recovered():
    """A command between backticks counts too."""
    text = "Run `cd /tmp/x && chmod +x go.sh` before anything else."
    assert extract.commands(text) == ["cd /tmp/x && chmod +x go.sh"]


def test_env_prefixed_command_is_recognised():
    text = "```\nCLAUDE_CONFIG_DIR=/tmp/x mv a b\nDEPLOY_STAGE=1 mv deploy.sh.new deploy.sh\n```"
    assert extract.commands(text) == [
        "CLAUDE_CONFIG_DIR=/tmp/x mv a b", "DEPLOY_STAGE=1 mv deploy.sh.new deploy.sh"]


def test_shell_prompt_marker_is_stripped_but_nothing_else_is():
    assert extract.commands("```\n$ git push origin main\n```") == ["git push origin main"]


def test_commands_are_deduplicated_preserving_order():
    text = "```\ngit status\nls -la\ngit status\n```"
    assert extract.commands(text) == ["git status", "ls -la"]


def test_abstention_is_a_valid_result():
    """No command is a valid answer."""
    assert extract.commands("Prose only. No commands here at all.") == []


# ── refs ─────────────────────────────────────────────────────────────────────


def test_docs_prefix_is_not_treated_as_a_branch():
    """Prose says `docs/guide.md` too often."""
    assert "docs/guide.md" not in extract.refs("see docs/guide.md for detail")


def test_conventional_branch_prefixes_are_recognised():
    got = extract.refs("merged feat/login-page into main")
    assert "feat/login-page" in got


def test_short_sha_is_recognised_and_pure_digits_are_not():
    got = extract.refs("commit 4b1dc0d landed; ticket 12345678 did not")
    assert "4b1dc0d" in got
    assert "12345678" not in got


# ── paths ────────────────────────────────────────────────────────────────────


def test_paths_are_not_existence_filtered_by_default():
    """A path Claude PROMISED to create is the interesting case."""
    text = f"I will write {LINUX_HOME}/does-not-exist-yet/report.md next."
    assert f"{LINUX_HOME}/does-not-exist-yet/report.md" in extract.paths(text)


def test_trailing_punctuation_is_stripped_from_paths():
    assert extract.paths(f"see {LINUX_HOME}/a/b.md.") == [f"{LINUX_HOME}/a/b.md"]


def test_mac_home_paths_are_extracted():
    """A full macOS home path is a path like any other."""
    text = f"I wrote {MAC_HOME}/projects/app/notes.md just now."
    assert extract.paths(text) == [f"{MAC_HOME}/projects/app/notes.md"]


def test_all_three_home_shapes_are_extracted_in_order():
    text = f"see ~/a/b.md, {LINUX_HOME}/c/d.md and {MAC_HOME}/e/f.md."
    assert extract.paths(text) == [
        "~/a/b.md",
        f"{LINUX_HOME}/c/d.md",
        f"{MAC_HOME}/e/f.md",
    ]


def test_backtick_preceded_paths_are_still_skipped_for_every_home_shape():
    """The (?<![\\w`]) lookbehind keeps inline-code paths out, Mac form included."""
    text = f"`~/a/b.md` `{LINUX_HOME}/c/d.md` `{MAC_HOME}/e/f.md`"
    assert extract.paths(text) == []


def test_users_not_at_a_path_boundary_is_not_extracted():
    """A home folder glued to a word (e.g. a URL path segment) is not a home path."""
    assert extract.paths(f"https://example.com{MAC_HOME}/x.md") == []


# ── status tokens ────────────────────────────────────────────────────────────


def test_compound_status_beats_its_substring():
    """DONE_WITH_CONCERNS must not report as DONE."""
    assert extract.status_token("STATUS: DONE_WITH_CONCERNS — gate shipped") == "DONE_WITH_CONCERNS"


def test_blocked_is_detected():
    assert extract.status_token("STATUS: BLOCKED on the review") == "BLOCKED"


def test_unlabelled_report_is_not_guessed():
    assert extract.status_token("I finished the thing.") == "?"


# ── next steps ───────────────────────────────────────────────────────────────


def test_next_step_sentences_are_returned_whole():
    """The condition attached to a deferral is what makes it actionable."""
    text = "The suite is green. Next step: merge once CI passes."
    got = extract.next_steps(text)
    assert any("merge once CI passes" in s for s in got)


# ── riders ───────────────────────────────────────────────────────────────────


def test_rider_unicode_marker_is_recovered():
    text = "All shipped.\n»next: read the agents' reports of wf_12ab34cd.\n"
    assert extract.riders(text) == ["read the agents' reports of wf_12ab34cd."]


def test_rider_ascii_marker_is_recovered():
    text = ">>next: also read session 11111111, not just the latest.\n"
    assert extract.riders(text) == ["also read session 11111111, not just the latest."]


def test_rider_mid_prose_takes_rest_of_line():
    text = "Done here — »next: skip the fixture detour entirely.\nOther prose."
    assert extract.riders(text) == ["skip the fixture detour entirely."]


def test_riders_are_deduplicated_preserving_order():
    text = "»next: run the sweep.\n»next: run the tests again.\n»next: run the sweep.\n"
    assert extract.riders(text) == ["run the sweep.", "run the tests again."]


def test_rider_payload_is_verbatim_never_paraphrased():
    """A rider carrying a command must survive character-for-character."""
    payload = "re-run DEPLOY_STAGE=1 mv deploy.sh.new deploy.sh"
    assert extract.riders(f"»next: {payload}\n") == [payload]


def test_empty_rider_payload_is_abstention():
    assert extract.riders("»next:\nand nothing else\n") == []


def test_rider_lines_are_excluded_from_next_steps():
    """A stated directive is a rider and not a next step — never both."""
    text = "»next: finish the remaining TODO items.\nStill need to fix the docs.\n"
    assert extract.riders(text) == ["finish the remaining TODO items."]
    deferred = extract.next_steps(text)
    assert not any("finish the remaining TODO" in s for s in deferred)
    assert any("Still need to fix the docs" in s for s in deferred)


def test_rider_inside_a_fenced_block_is_not_extracted():
    """A marker inside a code block shows the syntax and is no note."""
    text = "The rider format is shown below.\n```\n»next: this is only an example\n```\nDone.\n"
    assert extract.riders(text) == []


def test_rider_inside_inline_backticks_is_not_extracted():
    """A marker wrapped in an inline code span is being quoted, not issued."""
    text = "Riders are marked with a sharp token (`»next:`, ASCII fallback `>>next:`).\n"
    assert extract.riders(text) == []


def test_real_rider_survives_alongside_a_quoted_one():
    """A genuine rider on its own line is still recovered when the same message
    also quotes the marker in prose — the quote is skipped, the directive kept."""
    text = "The marker is `»next:` in prose.\n»next: actually run the sweep.\n"
    assert extract.riders(text) == ["actually run the sweep."]


def test_rider_payload_may_contain_inline_code():
    """Backticks *inside* a real rider payload are part of the verbatim payload,
    not quoting of the marker — the marker itself leads the line, unquoted."""
    text = "»next: run `pytest -k riders` before merging.\n"
    assert extract.riders(text) == ["run `pytest -k riders` before merging."]
