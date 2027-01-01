"""Where your transcripts are. No path is ever hardcoded.

Resolution order, first match wins: explicit argument > environment variable
> default relative to ``Path.home()``.

===============  ====================  ===========================
field             env var                default
===============  ====================  ===========================
``projects_dir``  ``CLAUDE_PROJECTS_DIR``  ``~/.claude/projects``
``state_dir``     ``TALLYHOUSE_STATE_DIR``   ``~/.claude/state``
``projects_yaml`` ``CLAUDE_PROJECTS_YAML`` ``<state_dir>/projects.yaml``
===============  ====================  ===========================
"""
from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Where the transcripts and the project names are read from. Build one with
    :func:`config`, which fills what is not given from the environment or the
    defaults."""

    projects_dir: Path
    state_dir: Path
    projects_yaml: Path
    #: Older copies of the transcripts to look in before a session is called an
    #: ORPHAN: dated backups, a copy from another machine, an archive
    #: (:mod:`tallyhouse.preserve`). Empty by default. A session id is unique, so
    #: a backup copy is found by it.
    preserve_roots: tuple[Path, ...] = ()


def default_projects_dir() -> Path:
    env = os.environ.get("CLAUDE_PROJECTS_DIR")
    return Path(env) if env else Path.home() / ".claude" / "projects"


def default_state_dir() -> Path:
    """``$TALLYHOUSE_STATE_DIR`` or ``~/.claude/state``.

    This is tallyhouse's own variable. If your program keeps its state elsewhere,
    pass ``state_dir`` to ``records.blessed_ceiling()`` and
    ``records.write_blessed_ceiling()`` each time.
    """
    env = os.environ.get("TALLYHOUSE_STATE_DIR")
    return Path(env) if env else Path.home() / ".claude" / "state"


def default_projects_yaml(state_dir: Path | None = None) -> Path:
    env = os.environ.get("CLAUDE_PROJECTS_YAML")
    if env:
        return Path(env)
    return (state_dir or default_state_dir()) / "projects.yaml"


def config(
    *,
    projects_dir: str | Path | None = None,
    state_dir: str | Path | None = None,
    projects_yaml: str | Path | None = None,
    preserve_roots: Iterable[str | Path] | None = None,
) -> Config:
    """Build a :class:`Config`. ``None`` fields resolve from env/defaults. A path
    is taken as given: ``~`` is not expanded.

    ``preserve_roots`` is optional: older copies of the transcripts to look in
    before a session is called an orphan. ``None``/omitted means none.
    """
    sd = Path(state_dir) if state_dir is not None else default_state_dir()
    pd = Path(projects_dir) if projects_dir is not None else default_projects_dir()
    py = Path(projects_yaml) if projects_yaml is not None else default_projects_yaml(sd)
    pr = tuple(Path(r) for r in preserve_roots) if preserve_roots is not None else ()
    return Config(projects_dir=pd, state_dir=sd, projects_yaml=py, preserve_roots=pr)


def resolve(cfg: Config | None) -> Config:
    """A ``Config`` is always returned; ``None`` means "use defaults"."""
    return cfg if cfg is not None else config()
