"""Versions, slugs, record types and where a session came from.

Imports pull specific names from ``tallyhouse.records`` rather than the module
object itself: ``tallyhouse.records`` (the attribute) is the public ``records()``
accessor once ``tallyhouse`` is imported, not this submodule — see
``tallyhouse.records`` vs. ``from tallyhouse.records import ...`` in the package
docs. Only ``from tallyhouse.records import <name>`` (or ``sys.modules``)
reaches the submodule reliably from outside the package.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tallyhouse.records import (
    CEILING_STATE_FILE,
    VALIDATED_VERSION_CEILING,
    SlugMiss,
    blessed_ceiling,
    classify_origin,
    observed_version,
    resolve_project_dir,
    version_exceeds_ceiling,
    version_parts,
    write_blessed_ceiling,
)


def test_version_parts_orders_numerically_not_lexically():
    """`"2.1.9" > "2.1.170"` as strings — backwards exactly where it matters."""
    assert version_parts("2.1.170") == [2, 1, 170]
    assert version_parts("2.1.9") < version_parts("2.1.170")
    assert version_exceeds_ceiling("2.1.228", "2.1.227") is True
    assert version_exceeds_ceiling("2.1.9", "2.1.170") is False
    assert version_exceeds_ceiling(None, "2.1.170") is False


def test_blessed_ceiling_defaults_to_the_pinned_constant(tmp_path: Path):
    assert blessed_ceiling(tmp_path) == VALIDATED_VERSION_CEILING


def test_blessed_ceiling_can_raise(tmp_path: Path):
    write_blessed_ceiling("2.1.400", state_dir=tmp_path)
    assert blessed_ceiling(tmp_path) == "2.1.400"


def test_blessed_ceiling_never_lowers_below_what_fixtures_prove(tmp_path: Path):
    """An override is permission to trust MORE, never licence to warn less."""
    write_blessed_ceiling("1.0.0", state_dir=tmp_path)
    assert blessed_ceiling(tmp_path) == VALIDATED_VERSION_CEILING


def test_corrupt_ceiling_file_falls_back_to_the_constant(tmp_path: Path):
    (tmp_path / CEILING_STATE_FILE).write_text("{not json")
    assert blessed_ceiling(tmp_path) == VALIDATED_VERSION_CEILING


def test_observed_version_takes_the_max_not_the_header(tmp_path: Path):
    """A session resumed under a newer CLI names the newer version only in a LATER
    record. A header-first read would report the old one and the WARN would never
    be printed — so ``observed_version`` takes the max over all records."""
    recs = [
        {"type": "user", "version": "2.1.100"},
        {"type": "assistant", "version": "2.1.240"},   # the resume, deeper in
        {"type": "assistant", "version": "2.1.5"},
    ]
    assert observed_version(recs) == "2.1.240"
    # By version_parts order, never lexical: "2.1.9" must beat "2.1.170".
    assert observed_version([{"version": "2.1.170"}, {"version": "2.1.9"}]) == "2.1.170"


def test_observed_version_is_none_without_any_version():
    """A pre-versioning archive file names no version anywhere. None (not '')
    so ``version_exceeds_ceiling`` reads it as 'cannot be above the ceiling'."""
    assert observed_version([{"type": "user"}, {"type": "assistant"}]) is None
    assert version_exceeds_ceiling(observed_version([{"type": "user"}]), "2.1.227") is False


def test_observed_version_ignores_non_string_versions():
    """A malformed record carrying a non-string version is skipped, not crashed
    on — the max still comes from the well-formed records."""
    assert observed_version([{"version": 5}, {"version": "2.1.9"}, {"version": None}]) == "2.1.9"


def test_slug_resolves_without_its_leading_dash(tmp_path: Path):
    """Every slug starts with '-', so argparse refuses the ones we print."""
    projects = tmp_path / "projects"
    (projects / "-home-alice-projects-pondweed").mkdir(parents=True)

    got = resolve_project_dir(
        projects_dir=projects, slug="home-alice-projects-pondweed")
    assert got.name == "-home-alice-projects-pondweed"

    exact = resolve_project_dir(
        projects_dir=projects, slug="-home-alice-projects-pondweed")
    assert exact == got


def test_an_undashed_slug_that_matches_nothing_still_exits_4(tmp_path: Path):
    """A slug that matches nothing still raises."""
    projects = tmp_path / "projects"
    (projects / "-home-alice-projects-pondweed").mkdir(parents=True)
    with pytest.raises(SlugMiss):
        resolve_project_dir(projects_dir=projects, slug="nope-not-a-project")


# ── a session opened with a slash command has no `promptSource` ──────────────
#
# Since CLI 2.1.237 the record of a slash command carries
# `origin: {"kind": "human"}` but no `promptSource`. `origin.kind` is read only when
# `promptSource` is absent, which stays the stronger sign.


def _user(**kw):
    return {"type": "user", **kw}


def test_origin_kind_human_classifies_a_slash_opened_session():
    """No promptSource, origin.kind=human -> human."""
    recs = [_user(origin={"kind": "human"}), {"type": "assistant"}]
    assert classify_origin(recs) == "human"


def test_prompt_source_beats_origin_kind_when_both_present():
    """A record can carry promptSource=sdk WITH origin.kind=human; `promptSource`
    wins."""
    assert classify_origin([_user(promptSource="sdk", origin={"kind": "human"})]) == "sdk"
    assert classify_origin([_user(promptSource="typed", origin={"kind": "human"})]) == "human"


def test_task_notification_keeps_scanning_like_prompt_source_system():
    """origin.kind=task-notification is machine-injected content: it must not
    decide the session either way — a later real prompt does."""
    recs = [_user(origin={"kind": "task-notification"}),
            _user(promptSource="typed")]
    assert classify_origin(recs) == "human"
    assert classify_origin([_user(origin={"kind": "task-notification"})]) == "unknown"


def test_absent_both_is_still_first_class_unknown():
    """Pre-2.1.168 files carry neither field; unknown must stay visible."""
    assert classify_origin([_user(), _user(promptSource="typed")]) == "unknown"


def test_an_unrecognised_origin_kind_is_not_trusted():
    """A future kind value must not be guessed into a bucket."""
    recs = [_user(origin={"kind": "robot"}), _user(promptSource="typed")]
    assert classify_origin(recs) == "unknown"


# ── the known record types ───────────────────────────────────────────────────


@pytest.mark.parametrize("kind", [
    "bridge-session",
    "api-request", "api-request-blob", "api-request-shape", "agent-color", "continued-in",
])
def test_the_2_1_302_record_types_are_known_on_the_main_lane(kind: str):
    """Record types that came with CLI 2.1.302, and `bridge-session`, which no shipped
    transcript holds.

    Mutation: any one of them dropped from KNOWN_RECORD_TYPES."""
    from tallyhouse.records import KNOWN_RECORD_TYPES

    assert KNOWN_RECORD_TYPES.get(kind, 0) > 0


@pytest.mark.parametrize("kind", [
    "api-request", "api-request-blob", "api-request-shape", "fork-context-ref",
])
def test_the_2_1_302_record_types_are_known_on_the_subagent_lane(kind: str):
    """Agent files have a list of their own; the same CLI writes the api-request
    trio into them too."""
    from tallyhouse.coverage import SIDE_RECORD_TYPES

    assert kind in SIDE_RECORD_TYPES


# ── five record types that transcript 09 does not hold ───────────────────────

_TYPES_2_1_350 = ("api-request-route", "call-started", "session-owner", "relocated",
                  "tools-used")


@pytest.mark.parametrize("kind", _TYPES_2_1_350)
def test_the_2_1_350_record_types_are_known_on_the_main_lane(kind: str):
    """Mutation: any one of them dropped from KNOWN_RECORD_TYPES."""
    from tallyhouse.records import KNOWN_RECORD_TYPES

    assert KNOWN_RECORD_TYPES.get(kind, 0) > 0


@pytest.mark.parametrize("kind", _TYPES_2_1_350)
def test_the_2_1_350_record_types_stay_unvoiced(kind: str):
    """`call-started` copies a tool call's input, which the assistant record
    with the same tool id already holds.

    Mutation caught: a voice for any of the five, which would count that call
    twice, or give bookkeeping an author."""
    from tallyhouse.voice import Lane, classify

    rec = {"type": kind, "sessionId": "s", "toolUseId": "toolu_x", "name": "Bash",
           "input": {"command": "ls notes"}, "tools": ["Bash"],
           "relocatedCwd": "/work/sample"}
    for lane in Lane:
        for trust in (True, False):
            assert classify(rec, lane=lane, trust_prompt_source=trust) is None


def test_the_ceiling_is_raised_to_2_1_354():
    """Mutation caught: a ceiling left at 2.1.302 (every current transcript
    warns), or one raised past the newest fixture."""
    assert VALIDATED_VERSION_CEILING == "2.1.354"
    assert not version_exceeds_ceiling("2.1.354")
    assert version_exceeds_ceiling("2.1.355")
