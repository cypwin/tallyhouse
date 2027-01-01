"""Canonical-name resolution for cwd → project name.

The alias fold: ``accepted_names`` / ``canonical_name`` collapse pre- and
post-rename history onto one canonical project row; ``project_for`` maps a
cwd to a project name via ``projects.yaml``'s ``cwd_patterns``.

**Calling convention: ``projects_yaml`` is keyword-only wherever it is not the
only parameter.** So ``accepted_names``, ``canonical_name`` and ``project_for``
require ``projects_yaml=``; ``known_projects`` and ``portfolio_projects`` take
it positionally, because a lone parameter cannot be swapped with anything.

The rule exists because of :func:`project_for`, which takes two paths. Swapped,
they would raise nothing and give ``'projects.yaml'`` as the project name
whenever the folder is gone. So ``projects_yaml`` is keyword-only, here and in
the two calls beside it.
"""

from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import Path

import yaml

from .config import default_projects_yaml


def _declared_projects_strict(projects_yaml: Path) -> dict:
    """The ``projects:`` mapping, or ``{}``; a CORRUPT file raises.

    The distinction that matters: **absent is not the same as broken.** A
    missing file means nothing was declared — truthful absence, return ``{}``.
    A file that exists but does not parse, or whose ``projects:`` key is not a
    mapping, is a corrupt declaration, and answering from it produces confident
    wrong names rather than an obvious blank. Only :func:`project_for` uses
    this; see its docstring for why it alone needs the loud contract.
    """
    # Read, not ``exists()`` first: some Python versions answer False there
    # for a file behind a folder that refuses entry, which is not absence.
    try:
        text = projects_yaml.read_text()
    except (FileNotFoundError, NotADirectoryError):
        return {}
    data = yaml.safe_load(text)  # YAMLError propagates
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(
            f"{projects_yaml}: top level must be a mapping, got {type(data).__name__}")
    projects = data.get("projects")
    if projects is None:
        return {}
    if not isinstance(projects, dict):
        raise TypeError(
            f"{projects_yaml}: `projects:` must be a mapping, got {type(projects).__name__}")
    return projects


class Roster:
    """``projects.yaml`` read and parsed ONCE, answering every reader below.

    For a caller that resolves many names in one pass: the fold index build
    and one session listing each make one ``Roster`` and ask it everything.
    Calling the per-call readers instead reads the file again for each name,
    which is slow. The per-call readers below are each one ``Roster`` and one
    question, so the two paths share one implementation and cannot disagree.

    The lenient readers keep the module's shared truthful-absence contract: a
    missing file, a malformed top level (bare list/scalar), ``projects:
    null``, or a YAML **syntax** error (e.g. an unclosed bracket) all answer
    as "nothing declared" rather than raising — a hand-edit typo must not
    blank a caller's whole view of the roster.

    Both contracts are kept. ``error`` holds what the strict parse raised (a
    YAML syntax error, or a ``TypeError`` for a top level or ``projects:``
    that is not a mapping); :meth:`project_for` re-raises it, as the strict
    reader always has, while the lenient readers answer from ``{}``. A
    missing file is ``{}`` with no error: nothing was declared. An
    unreadable file (``OSError``) raises from the constructor.
    """

    __slots__ = ("error", "projects", "projects_yaml")

    def __init__(self, projects_yaml: Path) -> None:
        self.projects_yaml = projects_yaml
        self.error: Exception | None
        try:
            self.projects: dict = _declared_projects_strict(projects_yaml)
            self.error = None
        except (yaml.YAMLError, TypeError) as exc:
            self.projects = {}
            self.error = exc

    @classmethod
    def or_error(cls, projects_yaml: Path) -> Roster:
        """A ``Roster`` for a caller that must not raise and reports
        :attr:`error` itself (the fold). A file that cannot be read, is not
        UTF-8, or holds a value YAML cannot build (``2026-13-45``) lands in
        ``error`` too, where the constructor raises."""
        try:
            return cls(projects_yaml)
        except (OSError, ValueError) as exc:
            broken = cls.__new__(cls)
            broken.projects_yaml = projects_yaml
            broken.projects = {}
            broken.error = exc
            return broken

    def known_projects(self) -> tuple[str, ...]:
        return tuple(sorted(self.projects))

    def portfolio_projects(self) -> tuple[str, ...]:
        return tuple(sorted(
            name for name, entry in self.projects.items()
            if isinstance(entry, dict) and entry.get("portfolio") is True
        ))

    def accepted_names(self, project: str) -> frozenset[str]:
        entry = self.projects.get(project)
        aliases = entry.get("aliases") if isinstance(entry, dict) else None
        if not isinstance(aliases, list):
            return frozenset({project})
        return frozenset({project, *(a for a in aliases if isinstance(a, str))})

    def canonical_name(self, name: str) -> str:
        for canonical, entry in self.projects.items():
            if not isinstance(entry, dict):
                continue
            aliases = entry.get("aliases")
            if isinstance(aliases, list) and name in aliases:
                return str(canonical)
        return name

    def project_for(self, cwd: Path) -> str:
        """See the module-level :func:`project_for`: raises :attr:`error`
        when the file is corrupt."""
        if self.error is not None:
            raise self.error
        cwd_str = str(cwd)
        for name, entry in self.projects.items():
            if not isinstance(entry, dict):
                continue
            patterns = entry.get("cwd_patterns")
            if not isinstance(patterns, list):
                continue
            for pattern in patterns:
                if isinstance(pattern, str) and fnmatchcase(cwd_str, pattern):
                    # `aggregate_under` files a sub-folder's sessions under the
                    # parent project. A non-string value is malformed and must not
                    # leak out as a "project name".
                    agg = entry.get("aggregate_under")
                    return agg if isinstance(agg, str) and agg else str(name)
        return cwd.name


def known_projects(projects_yaml: Path | None = None) -> tuple[str, ...]:
    """Return the canonical project names declared in projects.yaml (name-sorted).

    Aliases are not listed. A missing file, or one whose YAML is malformed, counts
    as empty. One that cannot be read, is not UTF-8 or holds a date that does not
    exist raises.
    """
    return Roster(projects_yaml or default_projects_yaml()).known_projects()


def portfolio_projects(projects_yaml: Path | None = None) -> tuple[str, ...]:
    """Names of the projects marked ``portfolio: true`` in projects.yaml, sorted.

    The mark is for your own use: tallyhouse only passes it on. A missing or broken
    file is treated as in :func:`known_projects`.
    """
    return Roster(projects_yaml or default_projects_yaml()).portfolio_projects()


def accepted_names(project: str, *, projects_yaml: Path | None = None) -> frozenset[str]:
    """Return ``{project}`` plus every name it was historically recorded under.

    Readers widen their project filter through this set instead of rewriting
    append-only history. An undeclared project, or an entry without ``aliases:``,
    yields ``frozenset({project})``. A missing or broken file is treated as in
    :func:`known_projects`.

    ``projects_yaml`` is optional (defaults via :func:`default_projects_yaml`)
    and **keyword-only** — see the module docstring.
    """
    return Roster(projects_yaml or default_projects_yaml()).accepted_names(project)


def canonical_name(name: str, *, projects_yaml: Path | None = None) -> str:
    """Return the project declaring ``name`` among its ``aliases:``, else ``name``.

    The fold key that collapses pre- and post-rename rows onto one row.
    First declaration wins: the schema forbids an alias colliding with another
    project's name or aliases, so document order only decides malformed files.
    A missing or broken file is treated as in :func:`known_projects`.
    ``projects_yaml`` is optional and **keyword-only**, same convention note as
    :func:`accepted_names`.
    """
    return Roster(projects_yaml or default_projects_yaml()).canonical_name(name)


def project_for(cwd: Path, *, projects_yaml: Path | None = None) -> str:
    """Return the declared project name whose ``cwd_patterns`` match ``cwd``.

    **A MALFORMED FILE RAISES. This is deliberate and it is not the contract
    the sibling readers use.** ``known_projects`` / ``accepted_names`` /
    ``canonical_name`` degrade a broken ``projects.yaml`` to "nothing declared"
    because a hand-edit typo must not blank a caller's whole list. This
    function is different in kind: it is the cwd→project MAPPING, and its
    fallback is ``cwd.name`` — a plausible-looking project name. Degrading here
    does not produce an obvious empty, it produces *confident wrong keys*, and
    ``fold._build_index`` and ``sessions._resolve_project_name`` then file
    history under them.

    An unquoted value that holds a colon, such as ``notes: portfolio: true``, is
    enough to make the whole file unparseable.

    A genuinely absent file still degrades to the basename: that is truthful
    absence (nothing was declared), not a corrupt declaration.

    ``projects_yaml`` is **keyword-only**, and this function is the reason the
    whole module adopts that rule: both its parameters are ``Path``, so a
    swapped positional call is silent whenever ``cwd`` no longer exists on
    disk — the common case for callers reading a cwd out of old transcripts.
    See the module docstring.
    """
    return Roster(projects_yaml or default_projects_yaml()).project_for(cwd)
