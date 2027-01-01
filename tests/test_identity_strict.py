"""``project_for()`` raises on a broken projects.yaml.

Its fallback is the folder's name, which looks like a real answer, so a broken file
must not pass for an empty one: ``fold._build_index`` and
``sessions._resolve_project_name`` would file history under wrong names.
"""

from __future__ import annotations

import pytest
import yaml

from tallyhouse.identity import (
    accepted_names,
    canonical_name,
    known_projects,
    project_for,
)


@pytest.fixture()
def cwd(tmp_path):
    d = tmp_path / "alpha"
    d.mkdir()
    return d


def _yaml(tmp_path, text):
    p = tmp_path / "projects.yaml"
    p.write_text(text, encoding="utf-8")
    return p


# ------------------------------------------------------- a broken file raises

def test_syntax_error_raises(tmp_path, cwd):
    """An unclosed bracket."""
    y = _yaml(tmp_path, "projects:\n  alpha:\n    cwd_patterns: [unclosed\n")
    with pytest.raises(yaml.YAMLError):
        project_for(cwd, projects_yaml=y)


def test_unquoted_colon_raises(tmp_path, cwd):
    """`notes:` holding an unquoted `portfolio: true`."""
    y = _yaml(tmp_path, (
        "projects:\n"
        "  alpha:\n"
        "    cwd_patterns: [/somewhere]\n"
        "    notes: Opt into `portfolio: true` when it carries real work.\n"
    ))
    with pytest.raises(yaml.YAMLError):
        project_for(cwd, projects_yaml=y)


@pytest.mark.parametrize("text", ["- a\n- b\n", "just a string\n"])
def test_non_mapping_top_level_raises(tmp_path, cwd, text):
    with pytest.raises(TypeError):
        project_for(cwd, projects_yaml=_yaml(tmp_path, text))


def test_non_mapping_projects_key_raises(tmp_path, cwd):
    with pytest.raises(TypeError):
        project_for(cwd, projects_yaml=_yaml(tmp_path, "projects:\n  - alpha\n  - beta\n"))


# --------------------------------------------- absent is NOT broken

def test_missing_file_still_degrades_to_basename(tmp_path, cwd):
    """Truthful absence: nothing declared is not the same as declared-corrupt."""
    assert project_for(cwd, projects_yaml=tmp_path / "nope.yaml") == "alpha"


def test_empty_and_null_projects_degrade_to_basename(tmp_path, cwd):
    assert project_for(cwd, projects_yaml=_yaml(tmp_path, "projects:\n")) == "alpha"
    assert project_for(cwd, projects_yaml=_yaml(tmp_path, "")) == "alpha"


def test_valid_file_still_resolves(tmp_path, cwd):
    y = _yaml(tmp_path, f"projects:\n  alpha:\n    cwd_patterns: [{cwd}]\n")
    assert project_for(cwd, projects_yaml=y) == "alpha"


def test_aggregate_under_still_wins(tmp_path, cwd):
    y = _yaml(tmp_path, (
        f"projects:\n  alpha:\n    cwd_patterns: [{cwd}]\n"
        "    aggregate_under: parent\n"
    ))
    assert project_for(cwd, projects_yaml=y) == "parent"


# ------------------------------- the list readers do not raise

@pytest.mark.parametrize("text", [
    "projects:\n  alpha:\n    cwd_patterns: [unclosed\n",
    "- a\n- b\n",
])
def test_the_other_readers_do_not_raise(tmp_path, text):
    """The list readers answer with nothing declared."""
    y = _yaml(tmp_path, text)
    assert known_projects(y) == ()
    assert accepted_names("alpha", projects_yaml=y) == frozenset({"alpha"})
    assert canonical_name("alpha", projects_yaml=y) == "alpha"
