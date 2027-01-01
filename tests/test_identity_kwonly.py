"""``projects_yaml`` is keyword-only where it is not the only parameter.

``project_for`` takes two paths; swapped, they would give ``'projects.yaml'`` as the
project name whenever the folder is gone, and raise nothing. So the file must be given
by name, there and in the two calls beside it.

``known_projects`` / ``portfolio_projects`` are deliberately NOT keyword-only:
``projects_yaml`` is their only parameter, so there is nothing to swap it with. That
exception is pinned below too.
"""

from __future__ import annotations

import inspect

import pytest

from tallyhouse.identity import (
    accepted_names,
    canonical_name,
    known_projects,
    portfolio_projects,
    project_for,
)

KEYWORD_ONLY = (accepted_names, canonical_name, project_for)
POSITIONAL_OK = (known_projects, portfolio_projects)


@pytest.mark.parametrize("func", KEYWORD_ONLY, ids=lambda f: f.__name__)
def test_projects_yaml_is_declared_keyword_only(func) -> None:
    """The signature itself, so the pin does not depend on a call raising."""
    param = inspect.signature(func).parameters["projects_yaml"]

    assert param.kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("func", KEYWORD_ONLY, ids=lambda f: f.__name__)
def test_exactly_one_positional_parameter_remains(func) -> None:
    """With one positional slot, a two-argument swap cannot be written."""
    positional = [
        p for p in inspect.signature(func).parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]

    assert len(positional) == 1


def test_a_positional_project_for_call_raises_typeerror(tmp_path) -> None:
    """The swapped call raises: a folder that is gone and a real projects.yaml, in the
    wrong order.
    """
    pyaml = tmp_path / "projects.yaml"
    pyaml.write_text("projects:\n  alpha:\n    cwd_patterns: ['/gone/*']\n")
    dead_cwd = tmp_path / "gone" / "pondweed"

    with pytest.raises(TypeError):
        project_for(pyaml, dead_cwd)  # type: ignore[misc]

    with pytest.raises(TypeError):
        project_for(dead_cwd, pyaml)  # type: ignore[misc]


def test_positional_calls_raise_for_the_other_two(tmp_path) -> None:
    """``accepted_names`` / ``canonical_name`` follow the same rule."""
    pyaml = tmp_path / "projects.yaml"
    pyaml.write_text("projects:\n  alpha: {}\n")

    with pytest.raises(TypeError):
        accepted_names("alpha", pyaml)  # type: ignore[misc]

    with pytest.raises(TypeError):
        canonical_name("alpha", pyaml)  # type: ignore[misc]


def test_the_keyword_form_still_works(tmp_path) -> None:
    """The rule constrains spelling only — behaviour is unchanged."""
    pyaml = tmp_path / "projects.yaml"
    pyaml.write_text(
        "projects:\n"
        "  rain-notes:\n"
        "    aliases: [pondweed]\n"
        "    cwd_patterns: ['/work/*/rain-notes']\n"
    )

    assert project_for(
        tmp_path / "nowhere", projects_yaml=pyaml) == "nowhere"
    assert canonical_name("pondweed", projects_yaml=pyaml) == "rain-notes"
    assert accepted_names(
        "rain-notes", projects_yaml=pyaml) == frozenset({"rain-notes", "pondweed"})


@pytest.mark.parametrize("func", POSITIONAL_OK, ids=lambda f: f.__name__)
def test_single_parameter_readers_stay_positional(func, tmp_path) -> None:
    """The documented exception to the rule, pinned as a decision.

    A lone parameter cannot be swapped, so keyword-only here would break
    callers and buy nothing.
    """
    param = inspect.signature(func).parameters["projects_yaml"]
    assert param.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD

    pyaml = tmp_path / "projects.yaml"
    pyaml.write_text("projects:\n  alpha: {}\n")

    assert func(pyaml) == ("alpha",) or func(pyaml) == ()
