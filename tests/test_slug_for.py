"""``slug_for`` turns a folder into the name Claude Code gives its transcripts.

``PAPER_LANTERN/.claude/x`` in alice's home becomes
``-home-alice-PAPER-LANTERN--claude-x``.

A wrong name raises nothing: it finds an empty folder. Each test names the wrong rule
it catches.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tallyhouse.records import slug_for

# Every non-alphanumeric character becomes '-', so '/', '_' and '.'
# all collapse — and the '/.' pair becomes the doubled '--'.
PROOF_PATH = os.path.join("/home", "alice", "PAPER_LANTERN", ".claude", "x")  # made-up user
PROOF_SLUG = "-home-alice-PAPER-LANTERN--claude-x"


def test_slug_for_matches_the_documented_proof_case_exactly() -> None:
    """The documented pair, letter by letter."""
    assert slug_for(PROOF_PATH) == PROOF_SLUG


def test_underscore_and_dot_collapse_not_only_the_separator() -> None:
    """Rejects the naive ``.replace("/", "-")``.

    That implementation is the documented trap: it leaves ``_`` and ``.``
    intact and yields a slug that does not exist on disk.
    """
    naive = PROOF_PATH.replace("/", "-")

    assert slug_for(PROOF_PATH) != naive
    assert "_" not in slug_for(PROOF_PATH)
    assert "." not in slug_for(PROOF_PATH)


@pytest.mark.parametrize(
    ("char", "path"),
    [
        ("/", "/a/b"),
        ("_", "/a_b"),
        (".", "/a.b"),
        ("-", "/a-b"),
        (" ", "/a b"),
        ("+", "/a+b"),
    ],
)
def test_every_non_alphanumeric_character_becomes_a_dash(char: str, path: str) -> None:
    """The rule is a character CLASS, not an enumerated set of separators."""
    slug = slug_for(path)

    assert slug == "-a-b"
    assert char not in slug or char == "-"


def test_alphanumerics_and_case_survive_untouched() -> None:
    """The complement of the rule: nothing else is rewritten, and case is kept.

    Rejects a ``.lower()`` variant: folder names keep their case
    (``PAPER-LANTERN``), so case-folding finds an absent directory.
    """
    assert slug_for("/Abc123/DEF") == "-Abc123-DEF"


def test_the_literal_path_is_used_and_never_symlink_resolved(tmp_path: Path) -> None:
    """Rejects a ``Path.resolve()`` variant.

    A cwd reached through a symlink keeps its sessions under the *link's*
    slug. Resolving here silently sends the caller into the other namespace —
    which ``_nearest_slugs`` calls "the single most common way a user lands
    here with an empty result and no idea why".
    """
    real = tmp_path / "real_project"
    real.mkdir()
    link = tmp_path / "linked_project"
    link.symlink_to(real)

    slug = slug_for(link / "sub")

    assert "linked-project" in slug
    assert "real-project" not in slug
    assert slug != slug_for(real / "sub")


def test_a_relative_path_is_made_absolute(tmp_path: Path, monkeypatch) -> None:
    """Documented as "Absolute, never resolved" — the absolute half.

    Rejects an implementation that substitutes on the raw argument, which
    would make the slug depend on the caller's cwd.
    """
    monkeypatch.chdir(tmp_path)

    assert slug_for("sub/dir") == slug_for(tmp_path / "sub" / "dir")
    assert slug_for("sub/dir").startswith("-")


def test_str_and_path_arguments_agree() -> None:
    """The signature is ``str | Path``; both must produce the same slug."""
    assert slug_for(PROOF_PATH) == slug_for(Path(PROOF_PATH))
