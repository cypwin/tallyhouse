"""The package ships invented transcripts only, and names no real home folder.

Each docstring names the mutation its test catches.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import boundary, selftest, voice
from tallyhouse.records import KNOWN_RECORD_TYPES

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(tallyhouse.__file__).parent
SHIPPED = selftest.fixtures_dir()

#: Every file under ``_fixtures/``. The package ships whatever lies there, so a new
#: file has to be named here on purpose.
SHIPPED_FILES = {
    "transcripts/README.md",
    "transcripts/expectations.json",
    "transcripts/09-cli-2-1-302-mid-turn.jsonl",
    "transcripts/10-cli-2-1-350-relocated.jsonl",
    "transcripts/11-cli-2-1-354-wire-inputs.jsonl",
    "transcripts/12-cli-2-1-354-progress-notes.jsonl",
    "transcripts/13-cli-2-1-354-declined-call.jsonl",
    "transcripts/14-cli-2-1-119-older-shapes.jsonl",
    "transcripts/14-cli-2-1-119-older-shapes/subagents/agent-a14000000000000ab.jsonl",
    "transcripts/14-cli-2-1-119-older-shapes/subagents/agent-a14000000000000ab.meta.json",
}

#: The user name every example in the package is written with.
PLACEHOLDER = "user"
_HOME = re.compile(r"(?:/(?:home|Users)/|-(?:home|Users)-)([A-Za-z0-9._]+)")


def _manifest(directory: Path) -> list[dict]:
    return json.loads((directory / selftest.MANIFEST_NAME).read_text("utf-8"))["fixtures"]


def _homes(text: str) -> set[str]:
    return set(_HOME.findall(text)) - {PLACEHOLDER}


def test_every_shipped_transcript_is_declared_invented():
    """Mutation: a recording of a real session listed in the package's manifest."""
    entries = _manifest(SHIPPED)
    assert entries, "an empty manifest would pass every check below"
    assert [e["file"] for e in entries if e.get("synthetic") is not True] == []


def test_the_package_holds_exactly_the_files_named_here():
    """Mutation: a recording of a real session, its folder of agent files, or any other
    file dropped into ``_fixtures/``, also into the folder of a fixture that belongs there.
    ``_fixtures/**/*`` would ship it."""
    top = SHIPPED.parent
    present = {p.relative_to(top).as_posix() for p in top.rglob("*") if p.is_file()}
    assert present == SHIPPED_FILES
    listed = {f"transcripts/{e['file']}" for e in _manifest(SHIPPED)}
    assert listed == {f for f in SHIPPED_FILES if f.count("/") == 1 and f.endswith(".jsonl")}


def test_nothing_that_ships_names_a_real_home_folder():
    """Mutation: a path or a slug with a real user name in a shipped file: code,
    docstrings, the README (it is the PyPI page) or ``pyproject.toml``."""
    files = [p for p in PACKAGE.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    assert len(files) > 20, "the package was not found, so nothing was checked"
    files += [ROOT / "README.md", ROOT / "pyproject.toml"]
    named = {p.name: sorted(found) for p in files if (found := _homes(p.read_text("utf-8")))}
    assert named == {}


def test_the_sdist_holds_no_tests_and_names_no_owner():
    """Mutation: ``prune tests`` dropped, which ships every ``tests/test*.py``, or a
    line after it that takes some back in; or the owner lines dropped, which writes the
    login of whoever builds it into every tar entry."""
    assert (ROOT / "MANIFEST.in").read_text("utf-8").splitlines()[-1] == "prune tests"
    project = (ROOT / "pyproject.toml").read_text("utf-8")
    section = project.split("[tool.distutils.sdist]", 1)[1].split("\n[", 1)[0]
    assert re.findall(r'^(owner|group) = "root"$', section, re.MULTILINE) == ["owner", "group"]


def test_the_home_folder_check_sees_a_home_folder():
    """Mutation: a pattern that matches nothing, which would pass the test above
    on any package."""
    assert _homes("a slug such as -home-somebody-project")
    assert _homes("a path such as " + "/home" + "/somebody/project")
    assert not _homes("a slug such as -home-user-project")


_NEVER = re.compile(r"^\x00never")


@pytest.mark.parametrize("revert", [
    pytest.param([(boundary, "_TEAMMATE_PLAIN", "\x00 never matches")], id="teammate"),
    pytest.param([(boundary, "_ENVELOPE", _NEVER), (boundary, "_ENVELOPE_SHAPED", _NEVER)], id="envelope"),
    pytest.param([(boundary, "_HUMAN_SOURCES", frozenset()),
                  (boundary, "_PAUSE_SOURCES", frozenset({"sdk"}))], id="promptSource"),
    pytest.param([(voice, "_QUEUED_COMMAND", "\x00 never matches")], id="mid-turn"),
])
def test_the_shipped_set_alone_catches_a_broken_rule(monkeypatch, revert):
    """Mutation: a rule that no shipped transcript pins. ``tallyhouse selftest`` on an
    installed copy would pass on a broken classifier."""
    assert all(r.ok for r in selftest.check()[0]), "red before anything was reverted"
    for module, name, value in revert:
        monkeypatch.setattr(module, name, value)
    assert not all(r.ok for r in selftest.check()[0])


@pytest.mark.parametrize("kind", ["file-history-snapshot", "file-history-delta"])
def test_the_shipped_set_alone_catches_a_forgotten_type(monkeypatch, kind):
    """Mutation: a record type that only transcript 14 holds, dropped from
    ``KNOWN_RECORD_TYPES``."""
    monkeypatch.delitem(KNOWN_RECORD_TYPES, kind)
    assert not all(r.ok for r in selftest.check()[0])


def test_the_shipped_set_covers_both_rules_and_a_subagent():
    """Mutation: the older shapes dropped from the package. Without them an
    installed copy never runs the shape heuristic nor reads an agent file."""
    facts = [selftest.facts(SHIPPED / e["file"]) for e in _manifest(SHIPPED)]
    assert {f["boundary_rule"] for f in facts} == {"heuristic", "promptSource"}
    assert any(f["subagent_reports"] for f in facts)
