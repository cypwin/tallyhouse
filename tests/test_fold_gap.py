"""A project that was renamed and is not in projects.yaml.

Its old folder is gone, so its sessions belong to no declared project and a query by
the new name gives a short answer, not an error; ``stranded_slugs`` finds them.
Comparing names can't: the old and the new name may share nothing
(:func:`test_string_similarity_cannot_see_the_rename`).
"""

from __future__ import annotations

from tallyhouse.config import Config
from tallyhouse.coverage import coverage
from tallyhouse.fold import stranded_slugs

_REC = '{{"type":"user","cwd":"{cwd}","timestamp":"2026-01-01T00:00:00Z"}}\n'


def _corpus(tmp_path, slug_cwds, projects_yaml_text="projects: {}\n"):
    """Synthetic projects dir. ``slug_cwds`` maps slug -> recorded cwd."""
    projects = tmp_path / "projects"
    for slug, cwd in slug_cwds.items():
        d = projects / slug
        d.mkdir(parents=True)
        (d / "11111111-2222-3333-4444-555555555555.jsonl").write_text(
            _REC.format(cwd=cwd), encoding="utf-8")
    state = tmp_path / "state"
    state.mkdir()
    yml = state / "projects.yaml"
    yml.write_text(projects_yaml_text, encoding="utf-8")
    return Config(projects_dir=projects, state_dir=state, projects_yaml=yml)


def test_flags_a_slug_whose_cwd_is_gone_and_nothing_claims_it(tmp_path):
    """Renamed away, not registered, history stranded."""
    gone = str(tmp_path / "does-not-exist" / "blue-heron")
    cfg = _corpus(tmp_path, {"-home-alice-projects-blue-heron": gone})

    found = stranded_slugs(config=cfg)

    assert [s.slug for s in found] == ["-home-alice-projects-blue-heron"]
    assert found[0].recorded_cwds == (gone,)
    assert gone in found[0].line()


def test_silent_once_a_declared_project_claims_it(tmp_path):
    """Registering workshop must SILENCE the warning, not leave it firing forever."""
    gone = str(tmp_path / "does-not-exist" / "blue-heron")
    cfg = _corpus(
        tmp_path,
        {"-home-alice-projects-blue-heron": gone},
        projects_yaml_text=(
            "projects:\n"
            "  workshop:\n"
            "    cwd_patterns:\n"
            f"      - {gone}\n"
            "    aliases: [blue-heron]\n"
        ),
    )
    assert stranded_slugs(config=cfg) == ()


def test_a_live_dual_path_is_not_stranded(tmp_path):
    """Both paths still exist on disk — two slugs, no rename. Without the gone-cwd
    condition every unregistered live project would be reported.
    """
    live = tmp_path / "live-project"
    live.mkdir()
    cfg = _corpus(tmp_path, {
        "-home-alice-PAPER-LANTERN": str(live),
        "-home-alice-projects-PAPER-LANTERN": str(live),
    })
    assert stranded_slugs(config=cfg) == ()


def test_no_recorded_cwd_is_never_guessed(tmp_path):
    """Absent evidence yields no verdict — truthful absence, not a hunch."""
    projects = tmp_path / "projects"
    d = projects / "-home-alice-mystery"
    d.mkdir(parents=True)
    (d / "11111111-2222-3333-4444-555555555555.jsonl").write_text(
        '{"type":"user","timestamp":"2026-01-01T00:00:00Z"}\n', encoding="utf-8")
    state = tmp_path / "state"
    state.mkdir()
    yml = state / "projects.yaml"
    yml.write_text("projects: {}\n", encoding="utf-8")
    cfg = Config(projects_dir=projects, state_dir=state, projects_yaml=yml)

    assert stranded_slugs(config=cfg) == ()


def test_string_similarity_cannot_see_the_rename(tmp_path):
    """Why the detector goes by cwd, not by the text of a slug.

    ``blue-heron`` and ``workshop`` share no substring. The two ``blue-heron``
    slugs, which a comparison of the last part DOES relate, already fold together.
    """
    gone = str(tmp_path / "gone" / "blue-heron")
    live = tmp_path / "workshop"
    live.mkdir()
    cfg = _corpus(tmp_path, {
        "-home-alice-blue-heron": gone,
        "-home-alice-projects-blue-heron": gone,
        "-home-alice-projects-workshop": str(live),
    })

    # The two blue-heron slugs fold together on their own: one Canonical.
    stranded = stranded_slugs(config=cfg)
    assert {s.folds_to for s in stranded} == {"blue-heron"}, (
        "the pair folds to a single name — a pair-matcher would find nothing wrong"
    )
    # And the detector still reports both slugs as stranded, because the name
    # they fold to is undeclared and its cwd is gone. That is the real signal.
    assert len(stranded) == 2
    assert "-home-alice-projects-workshop" not in {s.slug for s in stranded}


def test_coverage_surfaces_stranded_slugs(tmp_path):
    """The detector must reach the Coverage record, not just the fold module."""
    gone = str(tmp_path / "gone" / "blue-heron")
    cfg = _corpus(tmp_path, {"-home-alice-projects-blue-heron": gone})

    cov = coverage(config=cfg, lanes=("main",))

    assert [s.slug for s in cov.stranded_slugs] == [
        "-home-alice-projects-blue-heron"]
