"""The tag list of the envelopes has one source.

The `_ENVELOPE` pattern is built from the keys of the `_ENVELOPE_TO_KIND` dict; these
tests keep the two from drifting apart.
"""
from __future__ import annotations

import re

from tallyhouse import boundary

# The tag list, pinned: a tag that is dropped would turn CLI text into a prompt.
_KNOWN_TODAY = {
    "local-command-stdout", "local-command-caveat", "command-name",
    "command-message", "command-args", "bash-input", "bash-stdout",
    "bash-stderr", "system-reminder", "task-notification", "teammate-message",
    "ide_opened_file", "ide_selection", "injected_memory",
}


def _regex_tags() -> set[str]:
    """The tags the live `_ENVELOPE` pattern lists, read from its source."""
    body = re.search(r"\(\?P<tag>(.*)\)>", boundary._ENVELOPE.pattern).group(1)
    return {re.sub(r"\\(.)", r"\1", t) for t in body.split("|")}


def test_regex_and_dict_list_the_same_tags():
    assert _regex_tags() == set(boundary._ENVELOPE_TO_KIND)


def test_known_tags_unchanged():
    assert set(boundary._ENVELOPE_TO_KIND) == _KNOWN_TODAY
    for tag in _KNOWN_TODAY:
        m = boundary._ENVELOPE.match(f"<{tag}>body")
        assert m and m.group("tag") == tag


def test_regex_is_rebuilt_from_a_dict_that_gains_a_tag():
    """A tag added to the dict alone is matched — the drift cannot recur."""
    kinds = {**boundary._ENVELOPE_TO_KIND, "new-envelope": boundary.SYSTEM_REMINDER}
    rebuilt = boundary._build_envelope(kinds)
    m = rebuilt.match("<new-envelope>x")
    assert m and m.group("tag") == "new-envelope"
    assert not boundary._build_envelope(boundary._ENVELOPE_TO_KIND).match(
        "<new-envelope>x"
    )


def test_build_escapes_tags_and_is_deterministic():
    a = boundary._build_envelope({"a.b": "k", "c-d": "k"})
    b = boundary._build_envelope({"c-d": "k", "a.b": "k"})
    assert a.pattern == b.pattern
    assert a.match("<a.b>") and not a.match("<aXb>")
