"""Names outside ``__all__`` that other programs may use through ``importlib``.

``tallyhouse/__init__.py`` gives several names (``records``, ``coverage``,
``sessions``, ``subagents``, ``config``, ``condense``, ``census``) to the public
FUNCTION, not to the submodule of the same name (``test_public_api.py``). A program
that needs something from ``tallyhouse.records``, ``.boundary``, ``.errors`` or
``.selftest`` takes the module from ``importlib``. A rename must fail here, not there.

1. The identity calls (``accepted_names`` / ``canonical_name`` / ``known_projects`` /
   ``portfolio_projects`` / ``project_for``) are importable and callable, and the three
   whose parameters can be swapped keep ``projects_yaml`` keyword-only.
2. The names inside ``records`` / ``boundary`` / ``errors`` / ``selftest`` exist with
   the expected kind (``str``, ``int``, callable).
3. Every name in ``__all__`` resolves, and none of them is a module.

Every pin goes through ``_pin_failures``, so that the tests which break something on
purpose can show that the checker names it.
"""
from __future__ import annotations

import importlib
import inspect
import types
from collections.abc import Callable, Iterable
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import boundary, errors, selftest

# NOT `from tallyhouse import records` or `import tallyhouse.records as records`: both
# read the attribute of the package, which is the public function of that name.
# `importlib.import_module` returns the module.
records = importlib.import_module("tallyhouse.records")

# ── the checker ──────────────────────────────────────────────────────────────

Pin = tuple[object, str, Callable[[object], bool], str]


def _owner_name(owner: object) -> str:
    return owner.__name__ if isinstance(owner, types.ModuleType) else repr(owner)


def _pin_failures(pins: Iterable[Pin]) -> list[str]:
    """One failure string per pin whose name is missing or the wrong shape.

    ``pins`` is ``(owner, attr_name, predicate, predicate_label)``. Empty
    return means every pinned name still resolves with its pinned shape.
    """
    failures: list[str] = []
    for owner, name, predicate, label in pins:
        if not hasattr(owner, name):
            failures.append(f"{_owner_name(owner)}.{name}: missing")
            continue
        value = getattr(owner, name)
        if not predicate(value):
            failures.append(f"{_owner_name(owner)}.{name}: not {label} (got {value!r})")
    return failures


def _is_str(v: object) -> bool:
    return isinstance(v, str)


def _is_int(v: object) -> bool:
    return isinstance(v, int)


def _shadowed_by_module(pkg: object, names: Iterable[str]) -> list[str]:
    """Names that resolve to a MODULE rather than the intended attribute: in
    ``__init__.py`` the last import wins."""
    return [n for n in names if type(getattr(pkg, n)) is types.ModuleType]


def _duplicate_ints(pins: Iterable[tuple[object, str]]) -> list[tuple[str, str]]:
    """Pairs of int-attribute names sharing a value. [] means every value in
    ``pins`` is pairwise distinct."""
    seen: dict[int, str] = {}
    dupes: list[tuple[str, str]] = []
    for owner, name in pins:
        value = getattr(owner, name)
        if value in seen:
            dupes.append((seen[value], name))
        else:
            seen[value] = name
    return dupes


# ── 1. the identity calls ────────────────────────────────────────────────────

IDENTITY_PINS: list[Pin] = [
    (tallyhouse, "accepted_names", callable, "callable"),
    (tallyhouse, "canonical_name", callable, "callable"),
    (tallyhouse, "known_projects", callable, "callable"),
    (tallyhouse, "portfolio_projects", callable, "callable"),
    (tallyhouse, "project_for", callable, "callable"),
]

KEYWORD_ONLY_IDENTITY = ("project_for", "accepted_names", "canonical_name")


def test_identity_names_are_importable_from_top_level_package():
    """Mutation: any of the five dropped from ``__init__.py``'s import block
    or its ``__all__`` list."""
    from tallyhouse import (  # noqa: F401
        accepted_names,
        canonical_name,
        known_projects,
        portfolio_projects,
        project_for,
    )


def test_identity_names_are_in_dunder_all():
    """Mutation: bound at top level but left out of ``__all__``."""
    for name in ("accepted_names", "canonical_name", "known_projects",
                 "portfolio_projects", "project_for"):
        assert name in tallyhouse.__all__, f"{name} missing from tallyhouse.__all__"


def test_identity_names_are_callable():
    """Mutation: one of the five rebound to a non-callable (e.g. a stale
    module-level constant left behind by a half-finished rename)."""
    assert _pin_failures(IDENTITY_PINS) == []


@pytest.mark.parametrize("name", KEYWORD_ONLY_IDENTITY)
def test_identity_projects_yaml_is_keyword_only_on_the_public_name(name):
    """Mutation: ``projects_yaml`` reverts to positional-or-keyword on any of
    the three. ``project_for``'s two parameters are BOTH ``Path``, so a swapped
    positional call has no type mismatch to catch it, and is silent when the
    ``cwd`` no longer exists on disk — the common case for a caller
    reading ``cwd`` out of old transcripts. Pinned on the TOP-LEVEL export, the
    name a program calls."""
    func = getattr(tallyhouse, name)
    param = inspect.signature(func).parameters["projects_yaml"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY


def test_reverting_a_deleted_identity_name_trips_the_checker(monkeypatch):
    """Unbind ``project_for`` from the top-level package: ``_pin_failures`` must
    name it."""
    monkeypatch.delattr(tallyhouse, "project_for")
    failures = _pin_failures(IDENTITY_PINS)
    assert any("project_for" in f and "missing" in f for f in failures), failures


# ── 2. the names inside the modules ──────────────────────────────────────────

RECORDS_PINS: list[Pin] = [
    # The file name of the raised ceiling, and what reads and writes it.
    (records, "CEILING_STATE_FILE", _is_str, "a str"),
    (records, "blessed_ceiling", callable, "callable"),
    (records, "write_blessed_ceiling", callable, "callable"),
    # Is a transcript newer than the ceiling? Versions are compared part by part.
    (records, "version_exceeds_ceiling", callable, "callable"),
    (records, "version_parts", callable, "callable"),
    (records, "observed_version", callable, "callable"),
    # A folder's name under ``~/.claude/projects``.
    (records, "slug_for", callable, "callable"),
]

BOUNDARY_PINS: list[Pin] = [
    (boundary, "is_envelope_text", callable, "callable"),
    # Which kind of user record this is, and whether that kind opens a pause.
    (boundary, "classify_user_record", callable, "callable"),
    (boundary, "starts_pause", callable, "callable"),
]

ERRORS_PINS: list[Pin] = [
    (errors, "EXIT_OK", _is_int, "an int"),
    (errors, "EXIT_ARGV", _is_int, "an int"),
    (errors, "EXIT_NO_PAUSES", _is_int, "an int"),
    (errors, "EXIT_SLUG_MISS", _is_int, "an int"),
    (errors, "EXIT_NO_CORPUS", _is_int, "an int"),
    (errors, "EXIT_DRIFT", _is_int, "an int"),
]
EXIT_NAMES = ("EXIT_OK", "EXIT_ARGV", "EXIT_NO_PAUSES", "EXIT_SLUG_MISS",
              "EXIT_NO_CORPUS", "EXIT_DRIFT")

SELFTEST_PINS: list[Pin] = [
    (selftest, "check", callable, "callable"),
    (selftest, "facts", callable, "callable"),
    (selftest, "fixtures_dir", callable, "callable"),
    (selftest, "accessor_parity", callable, "callable"),
]


def test_records_internals_are_pinned():
    """Mutation: any of ``CEILING_STATE_FILE`` / ``blessed_ceiling`` /
    ``version_exceeds_ceiling`` / ``slug_for`` / ``write_blessed_ceiling`` /
    ``version_parts`` / ``observed_version`` renamed or removed from
    ``records.py``."""
    assert _pin_failures(RECORDS_PINS) == []


def test_boundary_internals_are_pinned():
    """Mutation: any of ``is_envelope_text`` / ``classify_user_record`` /
    ``starts_pause`` renamed or removed from ``boundary.py``."""
    assert _pin_failures(BOUNDARY_PINS) == []


def test_errors_exit_codes_are_pinned_ints():
    """Mutation: an ``EXIT_*`` name removed, or rebound to something that is
    not an int (e.g. an ``IntEnum`` member with a non-equal repr that a
    caller's ``== 4`` check would silently fail against)."""
    assert _pin_failures(ERRORS_PINS) == []


def test_exit_codes_are_pairwise_distinct():
    """Mutation: two codes collapsed onto the same int, so a caller can no longer
    tell the failure modes apart."""
    dupes = _duplicate_ints([(errors, n) for n in EXIT_NAMES])
    assert dupes == [], f"exit codes collided: {dupes}"


def test_selftest_internals_are_pinned():
    """Mutation: any of ``check`` / ``facts`` / ``fixtures_dir`` /
    ``accessor_parity`` renamed or removed from ``selftest.py``."""
    assert _pin_failures(SELFTEST_PINS) == []


def test_reverting_a_deleted_records_name_trips_the_checker(monkeypatch):
    """Delete ``CEILING_STATE_FILE`` from ``records.py``: the checker must report
    it by name."""
    monkeypatch.delattr(records, "CEILING_STATE_FILE")
    failures = _pin_failures(RECORDS_PINS)
    assert any("CEILING_STATE_FILE" in f and "missing" in f for f in failures), failures


def test_reverting_a_wrong_shaped_pin_trips_the_checker_too(monkeypatch):
    """The other way to break: ``CEILING_STATE_FILE`` still exists but is a
    ``Path`` instead of a ``str``. The kind is part of what a caller relies on."""
    monkeypatch.setattr(records, "CEILING_STATE_FILE", Path("turns_ceiling.json"))
    failures = _pin_failures(RECORDS_PINS)
    assert any("CEILING_STATE_FILE" in f and "not a str" in f for f in failures), failures


def test_reverting_a_deleted_boundary_name_trips_the_checker(monkeypatch):
    """Delete ``is_envelope_text`` from ``boundary.py``."""
    monkeypatch.delattr(boundary, "is_envelope_text")
    failures = _pin_failures(BOUNDARY_PINS)
    assert any("is_envelope_text" in f and "missing" in f for f in failures), failures


def test_reverting_exit_code_distinctness_trips_the_duplicate_checker(monkeypatch):
    """Give ``EXIT_DRIFT`` the value of ``EXIT_OK``: ``tallyhouse census || notify``
    could no longer tell "clean" from "drift found"."""
    monkeypatch.setattr(errors, "EXIT_DRIFT", errors.EXIT_OK)
    dupes = _duplicate_ints([(errors, n) for n in EXIT_NAMES])
    assert ("EXIT_OK", "EXIT_DRIFT") in dupes


def test_reverting_a_deleted_selftest_name_trips_the_checker(monkeypatch):
    """Delete ``accessor_parity`` from ``selftest.py``."""
    monkeypatch.delattr(selftest, "accessor_parity")
    failures = _pin_failures(SELFTEST_PINS)
    assert any("accessor_parity" in f and "missing" in f for f in failures), failures


# ── 3. __all__ ───────────────────────────────────────────────────────────────


def test_all_names_resolve_and_none_is_a_shadowing_module():
    """Every name ``tallyhouse.__all__`` declares must resolve, and NONE of them
    to a module object: in ``__init__.py`` the last import wins, and a reorder that
    lets a submodule win is silent everywhere except here."""
    missing = [n for n in tallyhouse.__all__ if not hasattr(tallyhouse, n)]
    assert missing == [], f"__all__ lists names that do not resolve: {missing}"
    assert _shadowed_by_module(tallyhouse, tallyhouse.__all__) == []


def test_reverting_the_import_order_is_caught_by_the_shadow_checker(monkeypatch):
    """Rebind ``tallyhouse.records`` to its OWN submodule, as "last import wins"
    would do if the module import in ``__init__.py`` moved below the callable
    import. The checker must name it."""
    records_module = importlib.import_module("tallyhouse.records")

    monkeypatch.setattr(tallyhouse, "records", records_module)
    shadowed = _shadowed_by_module(tallyhouse, tallyhouse.__all__)
    assert shadowed == ["records"]


# ── all of them ──────────────────────────────────────────────────────────────

ALL_PINS: list[Pin] = IDENTITY_PINS + RECORDS_PINS + BOUNDARY_PINS + ERRORS_PINS + SELFTEST_PINS


def test_every_pinned_name_resolves():
    """All groups in one assertion; the tests above name the group."""
    assert _pin_failures(ALL_PINS) == []
