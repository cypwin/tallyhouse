"""``project_for()`` and the calls beside it: from a working directory, or an old name,
to the project that projects.yaml declares.
"""

from pathlib import Path

from tallyhouse.identity import (
    accepted_names,
    canonical_name,
    known_projects,
    portfolio_projects,
    project_for,
)


def test_project_for_resolves_main_path(fixtures_dir: Path) -> None:
    """An exact-match cwd resolves to its canonical name."""
    name = project_for(Path("/fake-home/alice/DUCKWEED"), projects_yaml=fixtures_dir / "projects.yaml")
    assert name == "DUCKWEED"


def test_project_for_resolves_clone_path_to_canonical_name(fixtures_dir: Path) -> None:
    """A clone of a known project (different cwd, same canonical name) aggregates."""
    name = project_for(
        Path("/tmp/claude/marble_sorter"),
        projects_yaml=fixtures_dir / "projects.yaml",
    )
    assert name == "marble_sorter"


def test_project_for_resolves_glob_worktree_pattern(fixtures_dir: Path) -> None:
    """A cwd inside .claude/worktrees/<agent-id>/ matches a glob pattern."""
    name = project_for(
        Path("/fake-home/alice/PAPER_LANTERN/.claude/worktrees/agent-a0000001"),
        projects_yaml=fixtures_dir / "projects.yaml",
    )
    assert name == "PAPER_LANTERN"


def test_project_for_falls_back_to_basename_for_unknown_cwd(fixtures_dir: Path) -> None:
    """An unknown cwd resolves to its directory basename."""
    name = project_for(
        Path("/fake-home/alice/never-seen-before"),
        projects_yaml=fixtures_dir / "projects.yaml",
    )
    assert name == "never-seen-before"


def test_project_for_falls_back_to_basename_when_yaml_missing(tmp_path: Path) -> None:
    """A missing projects.yaml degrades to basename resolution, not FileNotFoundError."""
    name = project_for(
        Path("/fake-home/alice/DUCKWEED"),
        projects_yaml=tmp_path / "does-not-exist" / "projects.yaml",
    )
    assert name == "DUCKWEED"


# ---------------------------------------------------------------------------
# portfolio_projects()
# ---------------------------------------------------------------------------

def test_portfolio_projects_returns_only_opted_in(fixtures_dir: Path) -> None:
    """Only entries with `portfolio: true`, name-sorted."""
    assert portfolio_projects(fixtures_dir / "projects.yaml") == (
        "PAPER_LANTERN",
        "allotment",
        "marble_sorter",
    )


def test_portfolio_projects_empty_when_yaml_missing(tmp_path: Path) -> None:
    """Truthful absence — missing file yields (), no raise."""
    assert portfolio_projects(tmp_path / "nope" / "projects.yaml") == ()


def test_portfolio_projects_malformed_yaml_returns_empty(tmp_path: Path) -> None:
    """A non-mapping top level must not raise — truthful absence."""
    p = tmp_path / "projects.yaml"
    p.write_text("- pondweed\n- stone\n")
    assert portfolio_projects(p) == ()
    p.write_text("projects:\n")  # projects: null
    assert portfolio_projects(p) == ()


# ---------------------------------------------------------------------------
# aggregate_under
# ---------------------------------------------------------------------------

def test_project_for_aggregates_under_parent(fixtures_dir: Path) -> None:
    """A matched entry with aggregate_under returns the parent, not the entry key."""
    name = project_for(
        Path("/fake-home/alice/allotment/beds/NW"),
        projects_yaml=fixtures_dir / "projects.yaml",
    )
    assert name == "allotment"


def test_project_for_aggregate_under_applies_to_subpaths(fixtures_dir: Path) -> None:
    """A glob sub-path under the aggregate entry also collapses to the parent."""
    name = project_for(
        Path("/fake-home/alice/allotment/beds/NW/row-2"),
        projects_yaml=fixtures_dir / "projects.yaml",
    )
    assert name == "allotment"


# ---------------------------------------------------------------------------
# Aliases: a project keeps its old names, so that older transcripts still belong to it.
# ---------------------------------------------------------------------------


def _aliased_yaml(tmp_path: Path) -> Path:
    p = tmp_path / "projects.yaml"
    p.write_text(
        "projects:\n"
        "  rain-notes:\n"
        "    cwd_patterns: []\n"
        "    aliases: [pondweed, DUCKWEED]\n"
        "  fogbank:\n"
        "    cwd_patterns: []\n"
        "    aliases: [brass-teapot]\n"
        "  plain:\n"
        "    cwd_patterns: []\n"
    )
    return p


def test_accepted_names_includes_declared_aliases(tmp_path: Path) -> None:
    """The canonical name plus every declared alias."""
    assert accepted_names("rain-notes", projects_yaml=_aliased_yaml(tmp_path)) == frozenset(
        {"rain-notes", "pondweed", "DUCKWEED"}
    )


def test_accepted_names_without_aliases_key_is_just_the_name(tmp_path: Path) -> None:
    """An entry with no `aliases:` accepts only its own name."""
    assert accepted_names("plain", projects_yaml=_aliased_yaml(tmp_path)) == frozenset({"plain"})


def test_accepted_names_unknown_entry_is_just_the_name(tmp_path: Path) -> None:
    """An undeclared project is still readable under its own name."""
    assert accepted_names("ghost", projects_yaml=_aliased_yaml(tmp_path)) == frozenset({"ghost"})


def test_accepted_names_missing_file_is_just_the_name(tmp_path: Path) -> None:
    """Truthful absence — a missing file yields {name}, never raises."""
    missing = tmp_path / "nope" / "projects.yaml"
    assert accepted_names("rain-notes", projects_yaml=missing) == frozenset({"rain-notes"})


def test_accepted_names_malformed_yaml_is_just_the_name(tmp_path: Path) -> None:
    """A non-mapping top level / null projects must not raise."""
    p = tmp_path / "projects.yaml"
    p.write_text("- pondweed\n- stone\n")
    assert accepted_names("rain-notes", projects_yaml=p) == frozenset({"rain-notes"})
    p.write_text("projects:\n")  # projects: null
    assert accepted_names("rain-notes", projects_yaml=p) == frozenset({"rain-notes"})


def test_yaml_syntax_error_reads_as_nothing_declared(
    tmp_path: Path,
) -> None:
    """A file that is not YAML counts as nothing declared, for the list readers."""
    p = tmp_path / "projects.yaml"
    p.write_text("projects: [unclosed\n")
    assert accepted_names("rain-notes", projects_yaml=p) == frozenset({"rain-notes"})
    assert canonical_name("pondweed", projects_yaml=p) == "pondweed"
    assert known_projects(p) == ()
    assert portfolio_projects(p) == ()


def test_accepted_names_scalar_aliases_value_is_just_the_name(tmp_path: Path) -> None:
    """A typing error `aliases: pondweed` (scalar, not list)
    degrades to {project} — field-level malformation must not raise."""
    p = tmp_path / "projects.yaml"
    p.write_text(
        "projects:\n"
        "  rain-notes:\n"
        "    aliases: pondweed\n"
    )
    assert accepted_names("rain-notes", projects_yaml=p) == frozenset({"rain-notes"})


def test_accepted_names_mapping_aliases_value_is_just_the_name(tmp_path: Path) -> None:
    """`aliases: {pondweed: true}` (mapping, not list) likewise degrades to
    {project} without raising."""
    p = tmp_path / "projects.yaml"
    p.write_text(
        "projects:\n"
        "  rain-notes:\n"
        "    aliases: {pondweed: true}\n"
    )
    assert accepted_names("rain-notes", projects_yaml=p) == frozenset({"rain-notes"})


def test_accepted_names_drops_non_str_list_members(tmp_path: Path) -> None:
    """A non-string member inside a valid list is filtered, not raised on."""
    p = tmp_path / "projects.yaml"
    p.write_text(
        "projects:\n"
        "  rain-notes:\n"
        "    aliases: [pondweed, 3]\n"
    )
    assert accepted_names("rain-notes", projects_yaml=p) == frozenset(
        {"rain-notes", "pondweed"}
    )


def test_canonical_name_maps_alias_to_canonical(tmp_path: Path) -> None:
    """A legacy name resolves to the project that declares it."""
    p = _aliased_yaml(tmp_path)
    assert canonical_name("pondweed", projects_yaml=p) == "rain-notes"
    assert canonical_name("brass-teapot", projects_yaml=p) == "fogbank"


def test_canonical_name_returns_canonical_and_unknown_names_unchanged(
    tmp_path: Path,
) -> None:
    """Not-an-alias → itself. Unknown projects stay addressable by their own name."""
    p = _aliased_yaml(tmp_path)
    assert canonical_name("rain-notes", projects_yaml=p) == "rain-notes"
    assert canonical_name("never-seen-before", projects_yaml=p) == "never-seen-before"


def test_canonical_name_missing_or_malformed_yaml_returns_name(tmp_path: Path) -> None:
    """Truthful absence — never raises, degrades to identity."""
    assert canonical_name("pondweed", projects_yaml=tmp_path / "nope" / "projects.yaml") == "pondweed"
    p = tmp_path / "projects.yaml"
    p.write_text("- pondweed\n")
    assert canonical_name("pondweed", projects_yaml=p) == "pondweed"


def test_aliases_are_not_listed_as_projects(tmp_path: Path) -> None:
    """Aliases are other names of a project, not projects: they must not leak into
    the lists of declared projects."""
    p = _aliased_yaml(tmp_path)
    assert known_projects(p) == ("fogbank", "plain", "rain-notes")
    assert "pondweed" not in known_projects(p)
    assert "pondweed" not in portfolio_projects(p)


# ---------------------------------------------------------------------------
# ``projects_yaml`` is optional in accepted_names() and canonical_name(), as in the
# calls beside them: without it the default location is read.
# ---------------------------------------------------------------------------


def test_accepted_names_projects_yaml_is_genuinely_optional(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAUDE_PROJECTS_YAML", str(tmp_path / "nope" / "projects.yaml"))
    # No TypeError for a missing second argument — projects_yaml defaults.
    assert accepted_names("ghost") == frozenset({"ghost"})


def test_canonical_name_projects_yaml_is_genuinely_optional(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAUDE_PROJECTS_YAML", str(tmp_path / "nope" / "projects.yaml"))
    assert canonical_name("ghost") == "ghost"
