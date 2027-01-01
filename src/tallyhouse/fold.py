"""The three-way alias fold: slug / cwd / projects.yaml-alias -> one Canonical.

A slug is a LOSSY encoding of an absolute path (:func:`tallyhouse.records.slug_for`)
and is not invertible. So the fold ENCODES candidates and compares, using
three sources of truth in precedence order:

  S1  projects.yaml ``cwd_patterns`` (fnmatchcase, first match wins)  -> identity.project_for
  S2  projects.yaml ``aliases:``                                       -> identity.canonical_name
  S3  the ``cwd`` field recorded IN the transcripts                    -> the decoder of last resort

Both S1 and S2 are needed: a project can have moved and have been renamed.

Where a slug records no ``cwd`` at all, the fold falls back to reconstructing
the slug against every base directory your transcripts show a
project living under (plus ``$HOME``) — see ``_guess_name_from_slug`` — and
marks the Canonical's ``resolution`` as ``"slug_basename_guess"``: visibly
weak evidence, never silently promoted to fact.
"""
from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import identity
from .config import Config, resolve
from .errors import NoCorpus
from .records import (
    OnError,
    Unlisted,
    broken_links_hint,
    orphan_roots,
    parse_object,
    roots_by_id,
    session_files,
    slug_for,
    text_or_none,
    unlisted_hint,
)


@dataclass(frozen=True)
class Canonical:
    """One project: its name, the project folders (``slugs``) and working
    directories (``cwds``) that belong to it, and whether ``projects.yaml`` declares
    it. ``resolution`` says how the name was found."""

    name: str
    slugs: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    cwds: tuple[str, ...] = ()
    declared: bool = False
    portfolio: bool = False
    session_count: int = 0
    accepted_names: frozenset[str] = field(default_factory=frozenset)
    resolution: str = "cwd_pattern_or_alias"


_CONFIG_ERRORS: dict[str, str] = {}
_UNREADABLE_HEADERS: dict[str, tuple[Path, ...]] = {}
_UNLISTED_FOLDERS: dict[str, tuple[Path, ...]] = {}
_BROKEN_LINKS: dict[str, tuple[Path, ...]] = {}


def config_error(*, config: Config | None = None) -> str | None:
    """The corrupt-``projects.yaml`` message, if one was hit — else ``None``.
    A file that exists but cannot be read counts as one.

    ``canonical()`` and ``projects()`` do not raise on a broken file (a missing
    ``projects_dir`` does raise ``NoCorpus``), but it makes every project
    resolve to a slug guess, which reads exactly like a healthy answer. So the
    failure is recorded when it happens and surfaced here, and by
    ``coverage()`` / the CLI. Populated as a side effect of building the index,
    so call it after a fold call, not before.
    """
    cfg = resolve(config)
    return _CONFIG_ERRORS.get(str(cfg.projects_yaml))


def header_read_failures(*, config: Config | None = None) -> int:
    """Count of transcript files whose header read hit ``OSError`` (permission
    error, vanished file) while building the last index for this config.

    A slug whose transcripts genuinely carry no ``cwd`` field
    and a slug whose transcripts could not be READ AT ALL both degrade to the
    same ``resolution="slug_basename_guess"`` — visibly weak evidence, but
    not visibly *why* it is weak. This count is what tells the two apart:
    zero means every guess in the last-built index really had no recorded
    cwd; non-zero means some of that index's guesses are unreadable files
    masquerading as "no cwd", which is a portability/permissions problem
    worth investigating. Populated as a side effect of
    building the index, like :func:`config_error`; call it after a fold call.
    """
    return len(unreadable_headers(config=config))


def unreadable_headers(*, config: Config | None = None) -> tuple[Path, ...]:
    """The files :func:`header_read_failures` counts, sorted."""
    cfg = resolve(config)
    return _UNREADABLE_HEADERS.get(str(cfg.projects_dir), ())


def unlisted_folders(*, config: Config | None = None) -> tuple[Path, ...]:
    """Folders under ``projects_dir`` the last index build for this config
    could not list (a permission error), sorted; else ``()``.

    A project whose folder cannot be listed is missing from
    :func:`projects` and :func:`canonical`, and a session in an unlisted
    ``<x>/`` folder is missing from its project's ``session_count``.
    Populated as a side effect of building the index, like
    :func:`header_read_failures`; call it after a fold call.
    """
    cfg = resolve(config)
    return _UNLISTED_FOLDERS.get(str(cfg.projects_dir), ())


def broken_links(*, config: Config | None = None) -> tuple[Path, ...]:
    """Transcripts the last index build skipped because they are symlinks
    leading to no readable file, sorted; :func:`unlisted_folders` otherwise."""
    cfg = resolve(config)
    return _BROKEN_LINKS.get(str(cfg.projects_dir), ())


def _first_cwd(jsonl_path: Path, *, max_lines: int = 60) -> str | None:
    """Cheap header read: the first ``cwd``-carrying line of a transcript.

    Raises ``OSError`` unchanged (permission error, vanished file) instead of
    swallowing it. A bare ``None`` here would be
    indistinguishable from a file that opened fine and genuinely carried no
    ``cwd`` field in its sampled lines; the caller (``_build_index``) is what
    decides how to count and degrade an unreadable file, via
    :func:`header_read_failures`.
    """
    with jsonl_path.open(encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if i >= max_lines:
                break
            line = line.strip()
            if not line:
                continue
            rec = parse_object(line)
            if rec is None:
                continue
            cwd = text_or_none(rec.get("cwd"))
            if cwd:
                return cwd
    return None


def _enumerate_slug_dirs(projects_dir: Path, *, onerror: OnError | None = None) -> list[Path]:
    """Directories directly under ``projects_dir`` holding >=1 main-lane
    transcript in either layout (:func:`tallyhouse.records.session_files`).

    Uses ``iterdir()`` + an explicit per-directory enumeration rather than
    ``glob("*/*.jsonl")`` or ``glob("**/*.jsonl")`` — the two disagree on a
    symlinked slug directory, and neither is the right primitive for "which
    directories are projects" on its own. A folder it cannot list goes to
    ``onerror`` (:func:`tallyhouse.records.session_files`).
    """
    if not projects_dir.is_dir():
        return []
    out = []
    for p in sorted(projects_dir.iterdir()):
        if not p.is_dir():
            continue
        if session_files(p, onerror=onerror):
            out.append(p)
    return out


def _guess_name_from_slug(slug: str, known_bases: Iterable[str]) -> str:
    """Reconstruct a project directory name from a slug that carries no
    recorded ``cwd`` anywhere in its transcripts.

    A slug is ``re.sub(r"[^A-Za-z0-9]", "-", abspath)`` — every path
    separator AND every literal dash inside a directory name collapses to
    the same character, so ``-home-user-blue-heron`` is ambiguous
    between the project ``blue-heron`` directly under ``~`` (``$HOME``)
    and a project literally named ``heron`` under
    ``~/blue``. Taking the LAST dash-separated segment (the
    naive guess) silently picks the second reading and mis-splits every
    multi-word dashed project name — e.g. it turned
    ``-home-user-blue-heron`` into ``'heron'`` instead of
    ``'blue-heron'``.

    No invention: encode every base directory the transcripts
    have ACTUALLY recorded a ``cwd`` under elsewhere (plus ``$HOME`` itself,
    which needs no corroboration) into its own slug prefix, and match the
    LONGEST one that is a genuine prefix of this slug. Everything after
    that prefix — dashes and all — is the project directory's basename,
    preserved whole rather than re-split. This is still only ever a guess
    (``resolution="slug_basename_guess"`` downstream), but it is the
    correct guess given what the transcripts show,
    instead of a guess that is wrong by construction for any name
    containing a dash.
    """
    stripped = slug.strip("-")
    if not stripped:
        return slug
    candidates = sorted({b for b in known_bases if b}, key=len, reverse=True)
    for base in candidates:
        prefix = slug_for(base)
        if slug == prefix:
            continue
        if slug.startswith(prefix + "-"):
            remainder = slug[len(prefix) + 1:]
            if remainder:
                return remainder
    # No known base matches: take the last dash-separated part.
    return stripped.rsplit("-", 1)[-1] if "-" in stripped else stripped


def _build_index(cfg: Config) -> dict[str, Canonical]:
    """name -> Canonical, built once per Config (callers should cache)."""
    unlisted = Unlisted()
    slug_dirs = _enumerate_slug_dirs(cfg.projects_dir, onerror=unlisted)
    unreadable: set[Path] = set()     # a set: a file is sampled twice below

    # Pass 1: per-slug recorded cwd(s), where any exist.
    per_dir_cwds: dict[Path, set[str]] = {}
    for d in slug_dirs:
        files = session_files(d, onerror=unlisted)
        cwds: set[str] = set()
        for f in files[:5]:  # a handful of samples is enough to find the recorded cwd(s)
            try:
                cwd = _first_cwd(f)
            except OSError:
                unreadable.add(f)
                continue
            if cwd:
                cwds.add(cwd)
        # If no sampled file carried a cwd, widen the sample before giving up.
        if not cwds:
            for f in files:
                try:
                    cwd = _first_cwd(f)
                except OSError:
                    unreadable.add(f)
                    continue
                if cwd:
                    cwds.add(cwd)
                if len(cwds) >= 3:
                    break
        per_dir_cwds[d] = cwds

    _UNREADABLE_HEADERS[str(cfg.projects_dir)] = tuple(sorted(unreadable))

    # One parse of projects.yaml for the whole build: the per-call identity
    # readers re-parse it on every call. ``project_for`` raises on a broken
    # file; ``canonical()`` and ``projects()`` do not, and ``config_error()``
    # reports it. Recorded once per build, whether or not any transcript carries
    # a cwd to resolve.
    roster = identity.Roster.or_error(cfg.projects_yaml)
    if roster.error is not None:
        _CONFIG_ERRORS[str(cfg.projects_yaml)] = f"{type(roster.error).__name__}: {roster.error}"

    # Every parent directory the transcripts show as holding a
    # project, plus $HOME itself — the known bases a cwd-less slug can be
    # reconstructed against (see _guess_name_from_slug).
    known_bases: set[str] = {str(Path.home())}
    for cwds in per_dir_cwds.values():
        for cwd in cwds:
            known_bases.add(str(Path(cwd).parent))

    groups: dict[str, dict] = {}   # name -> {"slugs": set, "cwds": set, "session_count": int}
    for d in slug_dirs:
        cwds = per_dir_cwds[d]

        if cwds:
            names = set()
            for cwd in cwds:
                if roster.error is not None:
                    continue
                names.add(roster.canonical_name(roster.project_for(Path(cwd))))
            if names:
                # Multiple distinct names from multiple cwds under one slug:
                # prefer the first alphabetically for determinism, they will
                # still all be attached to their own groups via their own cwds.
                name = min(names)
                resolution = "cwd_pattern_or_alias"
            else:
                # Every cwd failed S1 because the config is corrupt (recorded in
                # _CONFIG_ERRORS above). Same weak evidence as a folder without a
                # cwd, and `resolution` says that it is a guess.
                name = _guess_name_from_slug(d.name, known_bases)
                resolution = "slug_basename_guess"
        else:
            # No recorded cwd anywhere: slug basename is the only evidence.
            name = _guess_name_from_slug(d.name, known_bases)
            name = roster.canonical_name(name)
            resolution = "slug_basename_guess"

        g = groups.setdefault(name, {"slugs": set(), "cwds": set(), "resolution": resolution})
        g["slugs"].add(d.name)
        g["cwds"] |= cwds
        if resolution == "cwd_pattern_or_alias":
            g["resolution"] = "cwd_pattern_or_alias"

    known = set(roster.known_projects())
    portfolio = set(roster.portfolio_projects())

    out: dict[str, Canonical] = {}
    for name, g in groups.items():
        accepted = roster.accepted_names(name)
        aliases = tuple(sorted(a for a in accepted if a != name))
        session_count = _dedup_session_count(
            cfg.projects_dir, tuple(sorted(g["slugs"])), onerror=unlisted)
        out[name] = Canonical(
            name=name,
            slugs=tuple(sorted(g["slugs"])),
            aliases=aliases,
            cwds=tuple(sorted(g["cwds"])),
            declared=name in known,
            portfolio=name in portfolio,
            session_count=session_count,
            accepted_names=accepted,
            resolution=g["resolution"],
        )
    # A ``<x>/`` folder beside its own ``<x>.jsonl`` can hold only a second
    # copy of that session and its agent output: it cannot change which
    # projects exist or how many sessions each holds, so the fold does not
    # report it (the listing does; see ``sessions.unlisted_folders``).
    _UNLISTED_FOLDERS[str(cfg.projects_dir)] = tuple(
        p for p in unlisted.paths if not os.path.lexists(p.parent / f"{p.name}.jsonl"))
    _BROKEN_LINKS[str(cfg.projects_dir)] = unlisted.broken_links
    return out


def _dedup_session_count(
    projects_dir: Path, slugs: Iterable[str], *, onerror: OnError | None = None,
) -> int:
    """Distinct session ids across ``slugs``, deduping hardlinks and copies.

    Dedup key is ``(st_dev, st_ino)`` first (catches hardlinks exactly), then
    the session id itself (catches genuine copies under >1 slug). The folder
    of a transcript that cannot be looked at goes to ``onerror``.
    """
    seen_inodes: set[tuple[int, int]] = set()
    seen_ids: set[str] = set()
    for slug in slugs:
        d = projects_dir / slug
        if not d.is_dir():
            continue
        for f in session_files(d, onerror=onerror):
            try:
                st = f.stat()
            except (FileNotFoundError, NotADirectoryError):
                continue                      # gone since the listing
            except OSError as err:
                # Mode r--: the folder lists its transcripts but lets nobody
                # at them. Not counted, so the folder is named.
                err.filename = str(f.parent)
                if onerror is not None:
                    onerror(err)
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen_inodes:
                continue
            seen_inodes.add(key)
            seen_ids.add(f.stem)
    return len(seen_ids)


@dataclass(frozen=True)
class _Watch:
    """What one fold-index cache entry re-checks on every fold call, so that a
    long-running process does not answer ``projects()``/``canonical()``/
    ``sessions(project=…)`` from an old index.

    ``paths`` are the folders whose mtime moves when the index's inputs
    change; ``stamp`` holds their ``(mtime, ctime)`` when the index was built
    (``-1.0`` where a stat failed). ``chmod`` moves only the ctime, so a
    folder turning readable is seen too. They are:

    * ``projects.yaml`` and ``projects_dir``: a project folder added, renamed
      or removed moves ``projects_dir``'s mtime;
    * every project folder: a transcript or a nested folder added to it, or
      removed from it, moves its mtime;
    * every nested ``<slug>/<x>/`` folder with no ``<x>.jsonl`` beside it.
      These are the only nested folders whose content can change the index:
      ``<x>/<x>.jsonl`` landing in one is a new session in the second layout
      (see :func:`tallyhouse.records.session_files`), and it moves only that
      folder's mtime. A nested copy of a session whose main file sits beside
      it adds no session id and no cwd, so its folder is not watched.

    Checking is one ``stat`` per path and no listing.

    ``listed`` is False when a listing failed while the watch was built;
    every check then rebuilds the watch instead of trusting the stamp, so a
    project folder turning listable is seen even where ctime is a creation
    time (Windows). A nested folder is stat'ed, never listed, so on such a
    filesystem one turning readable stays unseen until something else moves.

    Not a content hash: a same-second edit under a coarse filesystem clock can
    still race, and a file appended to in place moves no folder mtime. See
    :func:`clear_cache` for the escape hatch tests use instead of relying on
    a real mtime tick.
    """

    paths: tuple[str, ...]
    stamp: tuple[tuple[float, float], ...]
    listed: bool


_INDEX_CACHE: dict[tuple, tuple[_Watch, dict[str, Canonical]]] = {}


def _stamps(paths: Iterable[str]) -> tuple[tuple[float, float], ...]:
    out: list[tuple[float, float]] = []
    for p in paths:
        try:
            st = os.stat(p)
        except OSError:
            out.append((-1.0, -1.0))
        else:
            out.append((st.st_mtime, st.st_ctime))
    return tuple(out)


def _subdirs(path: str) -> tuple[list[os.DirEntry], set[str]] | None:
    """``(subfolders, file names)`` directly under ``path``, or ``None`` when
    it cannot be listed."""
    dirs: list[os.DirEntry] = []
    files: set[str] = set()
    try:
        with os.scandir(path) as it:
            for e in it:
                if e.is_dir():
                    dirs.append(e)
                elif e.is_file():
                    files.add(e.name)
    except OSError:
        return None
    return dirs, files


def _watch(cfg: Config) -> _Watch:
    """Build a :class:`_Watch`: one listing of ``projects_dir`` and one per
    project folder."""
    paths = [str(cfg.projects_yaml), str(cfg.projects_dir)]
    nested: list[str] = []
    listed = True
    top = _subdirs(str(cfg.projects_dir))
    if top is None:
        listed = False
    for slug in sorted(e.path for e in (top[0] if top else ())):
        paths.append(slug)
        inner = _subdirs(slug)
        if inner is None:
            listed = False
            continue
        dirs, files = inner
        nested.extend(sorted(e.path for e in dirs if f"{e.name}.jsonl" not in files))
    paths.extend(nested)
    return _Watch(paths=tuple(paths), stamp=_stamps(paths), listed=listed)


def _index_for(cfg: Config) -> dict[str, Canonical]:
    key = (str(cfg.projects_dir), str(cfg.projects_yaml))
    cached = _INDEX_CACHE.get(key)
    if cached is not None:
        watch, index = cached
        if (_stamps(watch.paths) == watch.stamp) if watch.listed else (_watch(cfg) == watch):
            return index
    # The watch is taken BEFORE the build: a change landing mid-build moves a
    # stamp the next call sees, rather than one this build already folded in.
    watch = _watch(cfg)
    # A stale corrupt-config / header-read-failure record must not survive a
    # rebuild that the mtime signal says is fresh.
    _CONFIG_ERRORS.pop(str(cfg.projects_yaml), None)
    _UNREADABLE_HEADERS.pop(str(cfg.projects_dir), None)
    _UNLISTED_FOLDERS.pop(str(cfg.projects_dir), None)
    _BROKEN_LINKS.pop(str(cfg.projects_dir), None)
    index = _build_index(cfg)
    # A dead link's target coming back moves no folder's mtime, so the links
    # are watched too, stamped as they were found: unreachable.
    links = _BROKEN_LINKS[str(cfg.projects_dir)]
    watch = replace(watch, paths=watch.paths + tuple(str(p) for p in links),
                    stamp=watch.stamp + ((-1.0, -1.0),) * len(links))
    _INDEX_CACHE[key] = (watch, index)
    return index


_SIDECAR_CACHE: dict[tuple, tuple[_Watch, dict[str, list[Path]], tuple[Path, ...]]] = {}


def sidecar_index(cfg: Config) -> tuple[dict[str, list[Path]], tuple[Path, ...]]:
    """Session id -> every folder under ``projects_dir`` that may hold its
    agent output (:func:`tallyhouse.records.roots_by_id`), and the folders
    the build could not list.

    Built from every project folder, because a worktree's folder holds no
    main transcript and so belongs to no project. Cached under the fold index's
    :class:`_Watch` plus every session folder (:func:`_session_folders`), stamped
    before the build; the watch's blind spots (a coarse clock, a file appended in
    place) apply.
    """
    key = (str(cfg.projects_dir), str(cfg.projects_yaml))
    cached = _SIDECAR_CACHE.get(key)
    if cached is not None:
        watch, index, unlisted_paths = cached
        if watch.listed and _stamps(watch.paths) == watch.stamp:
            return index, unlisted_paths
    # Stamped BEFORE the build, as for the fold index, so a change landing
    # mid-build is seen by the next call rather than folded in unseen.
    fold_watch = _watch(cfg)      # first: a project folder created after it moves a stamp
    dirs = (sorted(p for p in cfg.projects_dir.iterdir() if p.is_dir())
            if cfg.projects_dir.is_dir() else [])
    folders = _session_folders(dirs)
    folder_stamps = _stamps(folders)
    unlisted = Unlisted()
    files = [f for d in dirs for f in session_files(d, onerror=unlisted)]
    orphans = [r for d in dirs for r in orphan_roots(d, onerror=unlisted)]
    index = roots_by_id(files, orphans, onerror=unlisted)
    # A folder that could not be listed may turn readable with no mtime
    # moving (``chmod``), so an index built while one could not be listed is
    # never trusted: the next call rebuilds it.
    watch = _Watch(paths=fold_watch.paths + folders,
                   stamp=fold_watch.stamp + folder_stamps,
                   listed=fold_watch.listed and not unlisted.paths)
    _SIDECAR_CACHE[key] = (watch, index, unlisted.paths)
    return index, unlisted.paths


def _session_folders(dirs: Iterable[Path]) -> tuple[str, ...]:
    """What :func:`sidecar_index` stamps beyond the fold's watch: every
    ``<slug>/<x>/`` and every ``<slug>/<x>/<x>/`` that exists. The listing
    looks inside every ``<x>/`` for a nested copy ``<x>/<x>.jsonl``, a
    ``subagents/`` appearing in ``<x>/<x>/`` makes an orphan root, and a
    folder turning unreadable moves only its own ctime, so each of them is
    stamped, a ``<sid>/`` beside its own transcript included. Stamping only
    some of them would serve a stale index."""
    out: list[str] = []
    for d in dirs:
        inner = _subdirs(str(d))
        if inner is None:
            continue
        for e in inner[0]:
            out.append(e.path)
            nested = os.path.join(e.path, e.name)
            if os.path.isdir(nested):
                out.append(nested)
    return tuple(sorted(out))


def clear_cache() -> None:
    """Drop the fold index cache and its associated error/failure records.

    ``_index_for`` self-invalidates on a ``projects.yaml`` / ``projects_dir`` /
    project-folder / nested-folder mtime change, but that
    signal has known blind spots (see :class:`_Watch`) and filesystem mtime
    resolution can be coarser than a fast test run. Tests that change the
    transcripts in place and expect the next fold call to see it should call this
    in between.
    """
    _INDEX_CACHE.clear()
    _SIDECAR_CACHE.clear()
    _CONFIG_ERRORS.clear()
    _UNREADABLE_HEADERS.clear()
    _UNLISTED_FOLDERS.clear()
    _BROKEN_LINKS.clear()


def _reverse_maps(index: dict[str, Canonical]) -> tuple[dict, dict, dict]:
    by_alias: dict[str, Canonical] = {}
    by_slug: dict[str, Canonical] = {}
    by_cwd: dict[str, Canonical] = {}
    for c in index.values():
        for a in c.accepted_names:
            by_alias[a] = c
        for s in c.slugs:
            by_slug[s] = c
        for cwd in c.cwds:
            by_cwd[cwd] = c
    return by_alias, by_slug, by_cwd


def projects(*, config: Config | None = None) -> list[Canonical]:
    """Every project with >=1 top-level transcript, folded. Sorted by name.

    Projects that are not in ``projects.yaml`` are listed too, with
    ``declared=False``.

    Raises :class:`~tallyhouse.errors.NoCorpus` when ``projects_dir`` is
    missing or holds no project with even one transcript, as
    :func:`tallyhouse.coverage` does: "I could not look" must not read as "I
    looked and there is nothing". Unlike ``sessions(project=…)``, this call has
    no per-project filter that could legitimately come back empty.
    """
    cfg = resolve(config)
    index = _index_for(cfg)
    if not index:
        raise NoCorpus(
            f"no .jsonl transcripts found under {cfg.projects_dir}",
            hint="check --projects-dir / $CLAUDE_PROJECTS_DIR"
                 + unlisted_hint(unlisted_folders(config=cfg))
                 + broken_links_hint(broken_links(config=cfg)),
        )
    return sorted(index.values(), key=lambda c: c.name)


@dataclass(frozen=True)
class StrandedSlug:
    """A slug whose history no live, declared project claims."""

    slug: str
    folds_to: str
    recorded_cwds: tuple[str, ...]
    session_count: int = 0

    def line(self) -> str:
        cwds = ", ".join(self.recorded_cwds) or "<no recorded cwd>"
        return (f"{self.slug} -> '{self.folds_to}' ({self.session_count} sessions); "
                f"recorded cwd gone from disk: {cwds}")


def stranded_slugs(*, config: Config | None = None) -> tuple[StrandedSlug, ...]:
    """Slugs whose recorded cwd no longer exists AND which no declared project claims.

    Say ``blue-heron`` was renamed to ``workshop`` and ``projects.yaml`` holds no
    ``aliases: [blue-heron]``. A query for ``workshop`` then returns a *short
    answer, not an error*. **A rename to an unrelated name is not detectable from
    slug text**, so string similarity is no help.

    The signal that does work is the recorded ``cwd``. A renamed project's old
    working directory stops existing:

        ~/projects/blue-heron               GONE    <- renamed to workshop
        ~/notes                             EXISTS  <- genuine dual path
        ~/projects/notes                    EXISTS

    So: a slug whose every recorded cwd is gone from disk, folding to a name
    that ``projects.yaml`` does not declare, was probably renamed without a line in
    that file. Without a ``projects.yaml`` nothing is declared, so
    every project whose directory is gone is listed. Both conditions are needed — a gone cwd alone
    fires on deleted scratch repos, and undeclared alone fires on every
    unregistered live project.

    This reports; it never repairs. The fix is a ``projects.yaml`` entry, which
    is a human's call. An empty result is only meaningful next to a non-zero
    slug count, so callers must surface the denominator too.
    """
    cfg = resolve(config)
    index = _index_for(cfg)

    out: list[StrandedSlug] = []
    for canon in index.values():
        if canon.declared:
            continue  # the alias table claims it; nothing stranded
        cwds = tuple(canon.cwds)
        if not cwds:
            continue  # no evidence either way — never guess
        if any(Path(c).exists() for c in cwds):
            continue  # still live on disk: a dual path, not a rename
        for slug in canon.slugs:
            out.append(StrandedSlug(
                slug=slug, folds_to=canon.name, recorded_cwds=cwds,
                session_count=canon.session_count,
            ))
    return tuple(sorted(out, key=lambda s: s.slug))


def canonical(name_or_slug: str, *, config: Config | None = None) -> Canonical | None:
    """The three-way fold. ``None`` when nothing resolves — never a guess.

    Raises :class:`~tallyhouse.errors.NoCorpus` when ``projects_dir`` is
    missing, as :func:`projects` does: nothing was looked at, so ``None``
    would blame the name. A folder that exists and holds no
    transcript still answers ``None``.
    """
    cfg = resolve(config)
    if not cfg.projects_dir.is_dir():
        raise NoCorpus(f"no projects folder at {cfg.projects_dir}",
                       hint="check --projects-dir / $CLAUDE_PROJECTS_DIR")
    index = _index_for(cfg)
    if name_or_slug in index:
        return index[name_or_slug]
    by_alias, by_slug, by_cwd = _reverse_maps(index)
    if name_or_slug in by_alias:
        return by_alias[name_or_slug]
    if name_or_slug in by_slug:
        return by_slug[name_or_slug]
    if name_or_slug in by_cwd:
        return by_cwd[name_or_slug]
    return None
