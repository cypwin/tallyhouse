"""The names the package exports. Seven of them are also file names, and the function
must win.

``tallyhouse/__init__.py`` shares ``records``, ``coverage``, ``sessions``,
``subagents``, ``config``, ``condense`` and ``census`` with the modules that implement
them. The last import wins the package attribute, so the order in ``__init__.py`` is
deliberate; if an edit lets a module win, these tests fail instead of a caller's script.
"""
from __future__ import annotations

import inspect

import tallyhouse

CALLS = ("projects", "sessions", "records", "pauses", "subagents", "canonical", "coverage",
         "condense", "census")
COLLIDING = ("records", "coverage", "sessions", "subagents", "config", "condense", "census")


def test_calls_are_importable_from_the_top_level_package():
    for name in CALLS:
        assert hasattr(tallyhouse, name), f"tallyhouse.{name} is not exported"


def test_calls_are_callable():
    for name in CALLS:
        assert callable(getattr(tallyhouse, name)), f"tallyhouse.{name} is not callable"


def test_colliding_names_resolve_to_the_function_not_the_module():
    """The names that are BOTH a public call and a module filename must
    resolve, at the package attribute, to the callable — never the module."""
    for name in COLLIDING:
        attr = getattr(tallyhouse, name)
        assert inspect.isfunction(attr) or inspect.isbuiltin(attr), (
            f"tallyhouse.{name} resolved to {attr!r} ({type(attr)!r}), "
            "expected the public function, not the submodule"
        )
        assert not inspect.ismodule(attr), f"tallyhouse.{name} shadowed by its own submodule"


def test_colliding_modules_are_still_reachable_via_explicit_submodule_import():
    """The only reliable way to reach the real module (never the shadowed
    callable) is `from tallyhouse.<module> import <name>` — see README's
    'Import rule' section. This pins that escape hatch stays open."""
    from tallyhouse.condense import Condensed as CondensedFromModule
    from tallyhouse.config import Config as ConfigCls
    from tallyhouse.coverage import LaneCoverage
    from tallyhouse.records import Transcript
    from tallyhouse.sessions import SessionRef as SessionRefFromModule
    from tallyhouse.subagents import AgentReport

    assert ConfigCls is tallyhouse.Config
    assert CondensedFromModule is tallyhouse.Condensed
    assert SessionRefFromModule is tallyhouse.SessionRef
    assert LaneCoverage is tallyhouse.LaneCoverage
    assert Transcript is not None
    assert AgentReport is not None


def test_dataclasses_and_enums_are_exported():
    for name in (
        "Config", "Canonical", "SessionRef", "Record", "Pause", "AgentRun",
        "WorkflowRun", "ParseFailure", "SlugCoverage", "LaneCoverage", "Coverage",
        "StrandedSlug", "Voice", "VoiceLane", "ScanLane", "Condensed", "Tally", "ToolResult",
    ):
        assert hasattr(tallyhouse, name), f"tallyhouse.{name} is not exported"


def test_all_matches_the_actual_module_attributes():
    """``__all__`` is the documented surface — every name in it must actually
    resolve, and every non-dunder name bound at module level must be in it.
    A name that is exported-in-name-only (or silently exported without being
    declared) is exactly the kind of gap that reads as a working API right up
    until a caller uses it."""
    for name in tallyhouse.__all__:
        assert hasattr(tallyhouse, name), f"__all__ lists {name!r}, which does not exist"
    bound = {
        n for n in vars(tallyhouse)
        if not n.startswith("_")
        and n != "annotations"  # the `from __future__ import annotations` feature flag
        and not inspect.ismodule(getattr(tallyhouse, n))
    }
    assert bound == set(tallyhouse.__all__), (
        "module-level public names and __all__ disagree; "
        f"bound-not-declared={sorted(bound - set(tallyhouse.__all__))}, "
        f"declared-not-bound={sorted(set(tallyhouse.__all__) - bound)}"
    )


# --- the two lane enums stay two --------------------------------------------
#
# `voice.Lane` (MAIN/SIDECHAIN) says which FILE a record came from.
# `coverage.ScanLane` (MAIN/SUBAGENT) says which SCAN PARTITION a file was
# counted in. They are different concepts. These tests go red if a future
# edit merges them back into one enum, or re-introduces the ambiguous bare
# name `Lane` on the package.


def test_both_lane_enums_are_exported_under_distinct_names():
    from tallyhouse.coverage import ScanLane
    from tallyhouse.voice import Lane as VoiceLaneCls

    assert tallyhouse.VoiceLane is VoiceLaneCls
    assert tallyhouse.ScanLane is ScanLane
    assert tallyhouse.VoiceLane is not tallyhouse.ScanLane


def test_the_ambiguous_bare_name_lane_is_not_exported():
    """`from tallyhouse import Lane` must fail loudly rather than hand back
    whichever of the two enums happened to be bound last."""
    assert not hasattr(tallyhouse, "Lane"), (
        "tallyhouse.Lane is back — it reads as if it meant either lane concept "
        "and resolves to only one of them"
    )
    assert "Lane" not in tallyhouse.__all__


def test_the_two_lane_enums_have_disjoint_members():
    """Merged enums would share members. SIDECHAIN belongs only to the voice
    lane; SUBAGENT only to the scan lane."""
    voice_members = set(tallyhouse.VoiceLane.__members__)
    scan_members = set(tallyhouse.ScanLane.__members__)
    assert voice_members == {"MAIN", "SIDECHAIN"}
    assert scan_members == {"MAIN", "SUBAGENT"}
    assert voice_members != scan_members
    assert tallyhouse.VoiceLane.MAIN is not tallyhouse.ScanLane.MAIN
    assert not isinstance(tallyhouse.ScanLane.MAIN, tallyhouse.VoiceLane)
    assert not isinstance(tallyhouse.VoiceLane.MAIN, tallyhouse.ScanLane)


def test_cross_enum_equality_collides_so_only_is_may_be_trusted():
    """The hazard, pinned deliberately.

    Both enums are ``str`` mixins and both have a ``MAIN`` member valued
    ``"main"``, so ``==`` between them is True and they hash-collide — a
    ScanLane-keyed dict answers to a VoiceLane key. That is precisely why
    every lane comparison in this package uses ``is``.

    If someone later removes the collision (dropping the ``str`` mixin, or
    renaming a member value), this test goes red — which is the point: the
    module docstring, README and ``coverage.ScanLane``'s docstring all state
    the collision as fact and would have to be corrected in the same change.
    """
    v, s = tallyhouse.VoiceLane.MAIN, tallyhouse.ScanLane.MAIN

    assert v is not s                      # identity: correctly disagrees
    assert v == s                          # equality: silently AGREES
    assert hash(v) == hash(s)              # ...and so do hashes
    assert v in {s}                        # ...so set membership lies too
    assert {s: "scan"}.get(v) == "scan"    # ...and dict lookup lies too

    # The SIDECHAIN/SUBAGENT members have no counterpart, so nothing collides
    # there in either direction.
    assert tallyhouse.VoiceLane.SIDECHAIN not in set(tallyhouse.ScanLane)
    assert tallyhouse.ScanLane.SUBAGENT not in set(tallyhouse.VoiceLane)


def test_errors_and_exit_codes_are_exported():
    for name in (
        "TallyhouseError", "SlugMiss", "NoCorpus", "ClassifierFailure", "BudgetTooSmall",
        "EXIT_OK", "EXIT_ARGV", "EXIT_NO_PAUSES", "EXIT_SLUG_MISS", "EXIT_NO_CORPUS",
    ):
        assert hasattr(tallyhouse, name), f"tallyhouse.{name} is not exported"
