"""Session enumeration, deduplication, and cheap header facts."""
from __future__ import annotations

import os
import stat
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from . import fold, identity
from .config import Config, resolve
from .errors import NoCorpus, SlugMiss
from .preserve import recover_parent
from .records import (
    OnError,
    Unlisted,
    _nearest_slugs,
    broken_links_hint,
    orphan_roots,
    other_roots,
    parse_object,
    project_dir_of,
    session_files,
    slug_for,
    text_or_none,
    unlisted_hint,
)
from .subagents import session_root


@dataclass(frozen=True)
class SessionRef:
    """One enumerated session.

    ``path`` is the main-lane transcript file — except on an ORPHAN
    (``orphan=True``, only yielded by ``sessions(include_orphans=True)``),
    where Claude Code deleted the file and ``path`` is the session ROOT
    directory that still holds ``subagents/``. An orphan carries
    ``size_bytes=0`` (no main-lane bytes) and the root directory's own mtime;
    ``cwd`` / ``version`` / ``title`` / ``started_at`` stay ``None`` because
    there is no header to read. Every session-taking call accepts either
    kind; ``records()`` / ``pauses()`` on an orphan yield an empty main lane
    (:func:`tallyhouse.is_orphan` answers for a session named any other way).
    """

    session_id: str
    path: Path
    slug: str
    project: str
    duplicate_paths: tuple[Path, ...] = ()
    size_bytes: int = 0
    mtime: float = 0.0
    cwd: str | None = None
    version: str | None = None
    title: str | None = None
    started_at: str | None = None
    orphan: bool = False
    #: For a session recovered from a preserve root, the live orphan
    #: root under ``projects_dir`` it was recovered for: ``path`` is the
    #: backup's transcript, and agent output that survived only here is read
    #: alongside the backup's. ``None`` for every other session.
    live_root: Path | None = None
    #: Every OTHER folder under ``projects_dir`` holding agent output for this
    #: session id, sorted: an orphan root of the same id under another
    #: project folder (a session that moved into a worktree writes its later
    #: agent output under the worktree's folder), and the folder beside each
    #: duplicate copy. Every sidecar reader reads them with the session's own
    #: folder, all sorted by path.
    #: ``()`` for most.
    sidecar_roots: tuple[Path, ...] = ()


_HEADER_READ_FAILURES: dict[str, int] = {}
#: Transcripts whose LATEST header read here failed; see :func:`unreadable_headers`.
_UNREADABLE_HEADERS: set[Path] = set()
_UNLISTED_FOLDERS: dict[str, tuple[Path, ...]] = {}
_BROKEN_LINKS: dict[str, tuple[Path, ...]] = {}


def record_unlisted(cfg: Config, paths: Iterable[Path], links: Iterable[Path] = ()) -> None:
    """Set what :func:`unlisted_folders` and :func:`broken_links` answer for
    ``cfg``: the lookup by id in :mod:`tallyhouse.accessors` is a listing too."""
    _UNLISTED_FOLDERS[str(cfg.projects_dir)] = tuple(sorted(set(paths)))
    _BROKEN_LINKS[str(cfg.projects_dir)] = tuple(sorted(set(links)))


def broken_links(*, config: Config | None = None) -> tuple[Path, ...]:
    """Transcripts the last :func:`sessions` call for this config's
    ``projects_dir`` skipped because they are symlinks leading to no readable
    file, sorted; else ``()``. After a lookup by id: the ones that carry the
    id found. Call it after iterating, like :func:`unlisted_folders`."""
    cfg = resolve(config)
    return _BROKEN_LINKS.get(str(cfg.projects_dir), ())


def unlisted_folders(*, config: Config | None = None) -> tuple[Path, ...]:
    """Folders the last :func:`sessions` call for this config's
    ``projects_dir`` could not list (a permission error), sorted; else ``()``.
    A folder that lists but refuses a ``stat()`` of a transcript in it (mode
    ``r--``) counts too, and a lookup by id answers here like a listing.

    Any session inside one is missing from that call's answer, so a caller
    that prints a listing prints these beside it (the CLI's WARN does).
    Populated on first iteration, like :func:`header_read_failures`; call it
    after iterating. A folder that cannot be listed is named, not read as empty,
    and not raised either, which would kill the whole listing over one folder.
    """
    cfg = resolve(config)
    return _UNLISTED_FOLDERS.get(str(cfg.projects_dir), ())


def header_read_failures(*, config: Config | None = None) -> int:
    """Count of header reads that hit ``OSError`` during the last :func:`sessions`
    call for this config's ``projects_dir`` — else 0. A copy that was chosen
    and did not open counts too, and a later lookup by id adds its own.

    A file that cannot be read must not look like a file without a cwd. This
    tells the two apart; call it after
    iterating a :func:`sessions` call, not before (it is populated on first
    iteration, mirroring :func:`tallyhouse.fold.header_read_failures`).
    """
    cfg = resolve(config)
    return _HEADER_READ_FAILURES.get(str(cfg.projects_dir), 0)


def unreadable_headers() -> tuple[Path, ...]:
    """The files behind :func:`header_read_failures`, sorted, each once: every
    transcript whose latest header read, or open as a chosen copy, failed since
    :func:`forget_unreadable_headers`. For the whole process, not one config,
    because a copy is picked before any config is known."""
    return tuple(sorted(_UNREADABLE_HEADERS))


def forget_unreadable_headers() -> None:
    """Start :func:`unreadable_headers` afresh, as the CLI does per command."""
    _UNREADABLE_HEADERS.clear()


def _header_facts(path: Path) -> dict:
    """Raises ``OSError`` unchanged (permission error, vanished file) instead
    of swallowing it. The caller (:func:`sessions`) decides how
    to count and degrade it, via :func:`header_read_failures`.
    """
    try:
        facts = _read_header(path)
    except OSError:
        _UNREADABLE_HEADERS.add(path)
        raise
    _UNREADABLE_HEADERS.discard(path)
    return facts


def _read_header(path: Path, *, max_lines: int = 60) -> dict:
    cwd = version = title = started_at = None
    with path.open(encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if i >= max_lines:
                break
            line = line.strip()
            if not line:
                continue
            rec = parse_object(line)
            if rec is None:
                continue
            cwd = cwd or text_or_none(rec.get("cwd"))
            version = version or text_or_none(rec.get("version"))
            started_at = started_at or text_or_none(rec.get("timestamp"))
            kind = rec.get("type")
            if kind == "custom-title" and text_or_none(rec.get("customTitle")):
                title = rec["customTitle"]
            elif title is None and kind == "ai-title" and text_or_none(rec.get("aiTitle")):
                title = rec["aiTitle"]
    return {"cwd": cwd, "version": version, "title": title, "started_at": started_at}


def _check_opens(path: Path) -> None:
    """Raise the ``OSError`` a load of ``path`` would meet at its first byte:
    a ``stat()`` works on a file whose mode refuses the read. Recorded like a
    failed header read, unless the file is gone."""
    try:
        with path.open("rb") as fh:
            fh.read(1)
    except (FileNotFoundError, NotADirectoryError):
        raise
    except OSError:
        _UNREADABLE_HEADERS.add(path)
        raise
    _UNREADABLE_HEADERS.discard(path)


def count_header_failures(cfg: Config, n: int) -> None:
    """Add ``n`` to what :func:`header_read_failures` answers for ``cfg``: the
    lookup by id in :mod:`tallyhouse.accessors` picks a copy by a header too."""
    key = str(cfg.projects_dir)
    _HEADER_READ_FAILURES[key] = _HEADER_READ_FAILURES.get(key, 0) + n


@dataclass(frozen=True)
class Survivor:
    """The one main transcript read for a session: :func:`pick_survivor`."""

    path: Path
    stat: os.stat_result
    #: The other copies, hardlinks of a kept one left out, in folder order.
    others: tuple[Path, ...] = ()
    #: Header facts of the FIRST copy, read only when there are several.
    header: dict = field(default_factory=dict)
    #: Copies that are there and could not be read: the first one, whose
    #: header is wanted, and any the rule chose before ``path``. When no copy
    #: opens, ``path`` itself is among them.
    failed: tuple[Path, ...] = ()


def pick_survivor(paths: Iterable[Path], *, onerror: OnError | None = None) -> Survivor | None:
    """Which of one session's main transcripts is read; ``None`` when every one
    has vanished or cannot be reached.

    The copy under the project folder that its recorded cwd names, else the
    largest. The cwd is the first copy's; a tie on size goes to the first
    copy. "First" is by project folder, then depth 1 before nested, whatever
    order the caller found them in. :func:`sessions` and the lookup by id
    both call this, so a ``SessionRef`` and an id read the same file. Within
    one folder it is the rule :func:`tallyhouse.records.list_transcripts`
    applies, except that that one does not open the file.

    With several copies, the chosen one must also open: a file of mode 000
    passes ``stat()`` and would end every reader in a traceback while another
    copy reads. One that does not open is put on ``failed`` and in
    :func:`unreadable_headers`, and the next copy by the same rule is taken.
    When none opens the answer is the rule's first choice, whose load raises.

    One ``stat()`` per path, kept on the answer: a second, unguarded one
    could race a file vanishing in between. A session with one
    copy costs that ``stat()`` and no read.

    A vanished copy is skipped. One whose ``stat()`` fails any other way (a
    folder that lists but cannot be entered) is skipped too, but is passed to
    ``onerror`` with ``filename`` set to its folder, as
    :func:`tallyhouse.records.session_files` does: it may be the copy the
    rule would have read.
    """
    seen_inodes: set[tuple[int, int]] = set()
    stat_of: dict[Path, os.stat_result] = {}
    for p in sorted(paths, key=_copy_order):
        try:
            st = p.stat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as err:
            if onerror is not None:
                err.filename = str(p.parent)
                onerror(err)
            continue
        key = (st.st_dev, st.st_ino)
        if key in seen_inodes:          # a hardlink of one already kept
            continue
        seen_inodes.add(key)
        stat_of[p] = st
    unique = list(stat_of)
    if not unique:
        return None
    if len(unique) == 1:
        return Survivor(path=unique[0], stat=stat_of[unique[0]])

    header: dict = {}
    failed: list[Path] = []
    try:
        header = _header_facts(unique[0])
    except OSError:
        failed.append(unique[0])
    cwd = header.get("cwd")
    home = slug_for(cwd) if cwd else None
    # The rule as an order; the sort is stable, so the first of equals leads.
    ranked = sorted(unique, key=lambda p: (project_dir_of(p).name != home, -stat_of[p].st_size))
    gone: set[Path] = set()
    path: Path | None = None
    for p in ranked:
        try:
            _check_opens(p)
        except (FileNotFoundError, NotADirectoryError):
            gone.add(p)
        except OSError:
            if p not in failed:
                failed.append(p)
        else:
            path = p
            break
    if path is None:                    # none opens: the load of this one says so
        path = next((p for p in ranked if p not in gone), None)
        if path is None:
            return None
    return Survivor(path=path, stat=stat_of[path], header=header, failed=tuple(failed),
                    others=tuple(p for p in unique if p != path and p not in gone))


def _copy_order(path: Path) -> tuple[Path, bool, Path]:
    project = project_dir_of(path)
    return project, path.parent != project, path


_Namer = Callable[[str, str | None], str]


def _namer(cfg: Config, *, strict: bool = True) -> _Namer:
    """A project-name resolver for ONE enumeration, keyed on ``(slug, cwd)``,
    reading projects.yaml at most once. It remembers each answer, because every
    fold lookup checks all watched folders again.

    ``strict`` raises on a corrupt projects.yaml. Without it the
    name is the fold's slug guess, which is what a session with one copy gets
    in the same listing; the fold records the corruption for
    :func:`tallyhouse.fold.config_error`."""
    names: dict[tuple[str, str | None], str] = {}
    roster: list[identity.Roster] = []   # parsed on the first cwd, once

    def name_of(slug: str, cwd: str | None) -> str:
        if (slug, cwd) not in names:
            if cwd and not roster:
                roster.append(identity.Roster(cfg.projects_yaml) if strict
                              else identity.Roster.or_error(cfg.projects_yaml))
            usable = strict or not roster or roster[0].error is None
            names[(slug, cwd)] = _resolve_project_name(
                cfg, slug, cwd if usable else None, roster[0] if roster else None)
        return names[(slug, cwd)]

    return name_of


def _resolve_project_name(
    cfg: Config, slug: str, cwd: str | None, roster: identity.Roster | None = None,
) -> str:
    if cwd:
        r = roster or identity.Roster(cfg.projects_yaml)
        return r.canonical_name(r.project_for(Path(cwd)))
    c = fold.canonical(slug, config=cfg)
    if c is not None:
        return c.name
    return slug.rsplit("-", 1)[-1] if "-" in slug.strip("-") else slug.strip("-")


def sessions(
    project: str | None = None,
    *,
    slug: str | None = None,
    config: Config | None = None,
    eager: bool = False,
    include_orphans: bool = False,
) -> Iterator[SessionRef]:
    """Every session, deduped by session id, newest-mtime first (then path).

    ``project`` is a canonical name, an alias, or a bare name (fold applied).
    ``slug`` pins one directory and disables the fold.

    Both on-disk layouts are enumerated at once — the live
    ``<slug>/<sid>.jsonl`` and an archive's nested
    ``<slug>/<uuid>/<uuid>.jsonl`` (see the layout note in
    :mod:`tallyhouse.records`) — so ``sessions(config=config(projects_dir=
    <archive>))`` lists archived sessions directly. A mixed dir
    holding both copies of one id yields one ref: :func:`pick_survivor` picks
    the file, the others land in ``duplicate_paths``. A listing scoped by
    ``project`` or ``slug`` picks among that scope's copies only.

    ``include_orphans=True`` ALSO yields the trees whose main-lane file is
    gone but whose ``subagents/`` survived, as refs with ``orphan=True`` and
    ``path`` = the session root directory (see :class:`SessionRef`). They
    sort into the same mtime order. An id that has a file anywhere in the
    enumerated dirs is never an orphan; among orphan roots sharing an id the
    first by slug order survives and the rest are ``duplicate_paths``. Off
    by default: existing callers load ``ref.path`` as a file.

    Raises :class:`~tallyhouse.errors.NoCorpus` when called with neither
    ``project`` nor ``slug`` (every project) against a
    ``projects_dir`` that is missing or holds no project with even one
    transcript, as :func:`tallyhouse.coverage` does: "I could not look" must not
    read as "I looked and there was nothing".

    This does NOT extend to a narrower, genuinely empty answer:
    ``sessions(project="X")`` against a healthy folder where ``X`` resolves
    to a real project with no live sessions, or ``sessions(slug="empty-dir")``
    naming a real but empty directory, both still return ``[]`` — that is a
    real answer about ``X``/that slug, not a "could not look" gap about the
    transcripts as a whole. An unresolvable ``project`` name still raises
    ``SlugMiss`` (exit 4), distinct from ``NoCorpus`` (exit 5), and
    so does a ``slug`` that names no folder. Both raise ``NoCorpus``
    when ``projects_dir`` itself is missing.

    A corrupt ``projects.yaml`` raises only under ``eager=True``. Otherwise
    ``project`` is a guess from the slug and
    :func:`tallyhouse.fold.config_error` says why.
    """
    cfg = resolve(config)
    unlisted = Unlisted()

    if slug is not None:
        target_dirs = [_slug_dir(cfg, slug)]
    elif project is not None:
        c = fold.canonical(project, config=cfg)
        if c is None:
            # A project folder the fold could not list may be this project.
            raise SlugMiss(f"no project matching {project!r}",
                           hint=(unlisted_hint(fold.unlisted_folders(config=cfg))
                                 + broken_links_hint(fold.broken_links(config=cfg))
                                 ).removeprefix("; "))
        target_dirs = [cfg.projects_dir / s for s in c.slugs]
    else:
        # Sorted: the orphan survivor rule below is "first by slug order", and
        # ``iterdir()`` order is whatever the filesystem feels like.
        target_dirs = (
            sorted(cfg.projects_dir / p.name for p in cfg.projects_dir.iterdir() if p.is_dir())
            if cfg.projects_dir.is_dir() else []
        )
        if not fold._enumerate_slug_dirs(cfg.projects_dir, onerror=unlisted) and not (
            include_orphans and any(orphan_roots(d, onerror=unlisted) for d in target_dirs)
        ):
            record_unlisted(cfg, unlisted.paths, unlisted.broken_links)
            raise NoCorpus(
                f"no .jsonl transcripts found under {cfg.projects_dir}",
                hint="check --projects-dir / $CLAUDE_PROJECTS_DIR" + unlisted_hint(unlisted.paths)
                     + broken_links_hint(unlisted.broken_links),
            )

    # Gather every candidate file, grouped by session id.
    by_id: dict[str, list[Path]] = {}
    slug_of: dict[Path, str] = {}
    for d in target_dirs:
        for f in session_files(d, onerror=unlisted):
            by_id.setdefault(f.stem, []).append(f)
            slug_of[f] = d.name

    # Every folder that may hold a session's agent output, from EVERY project
    # folder: a worktree's folder holds no main transcript, so it is in no
    # project's fold. Cached under the fold's
    # watch. A folder it could not list is reported by every listing, scoped
    # or not: it may hold one of this listing's sessions or its agent output.
    index, index_unlisted = fold.sidecar_index(cfg)

    header_failures = 0
    refs: list[SessionRef] = []
    name_of = _namer(cfg, strict=eager)
    for sid, paths in by_id.items():
        pick = pick_survivor(paths, onerror=unlisted)
        if pick is None:
            continue
        header_failures += len(pick.failed)
        survivor, st, h = pick.path, pick.stat, pick.header
        if eager:
            try:
                h = _header_facts(survivor)
            except OSError:
                header_failures += 1
                h = {}
        refs.append(SessionRef(
            session_id=sid,
            path=survivor,
            slug=slug_of.get(survivor, survivor.parent.name),
            project=name_of(slug_of.get(survivor, survivor.parent.name), h.get("cwd")),
            duplicate_paths=pick.others,
            size_bytes=st.st_size,
            mtime=st.st_mtime,
            cwd=h.get("cwd"),
            version=h.get("version") if eager else None,
            title=h.get("title") if eager else None,
            started_at=h.get("started_at") if eager else None,
            sidecar_roots=other_roots(index, sid, session_root(survivor)),
        ))

    if include_orphans:
        orphan_refs, orphan_failures = _orphan_refs(
            cfg, target_dirs, exclude=set(by_id), index=index, eager=eager,
            name_of=name_of, onerror=unlisted,
        )
        refs.extend(orphan_refs)
        header_failures += orphan_failures

    _HEADER_READ_FAILURES[str(cfg.projects_dir)] = header_failures
    record_unlisted(cfg, (*unlisted.paths, *index_unlisted), unlisted.broken_links)
    refs.sort(key=lambda r: (-r.mtime, str(r.path)))
    yield from refs


def _slug_dir(cfg: Config, slug: str) -> Path:
    """The folder ``slug`` names, or a raise: an empty listing would read as
    "this project has no sessions". A folder that exists but refuses a
    ``stat()`` is not a miss; the listing reports it as unlisted."""
    if not cfg.projects_dir.is_dir():
        raise NoCorpus(f"no projects folder at {cfg.projects_dir}",
                       hint="check --projects-dir / $CLAUDE_PROJECTS_DIR")
    d = cfg.projects_dir / slug
    try:
        found = (d != cfg.projects_dir and d.name != ".."
                 and stat.S_ISDIR(os.stat(d).st_mode))
    except (FileNotFoundError, NotADirectoryError):
        found = False
    except OSError:
        found = True
    if not found:
        near = _nearest_slugs(cfg.projects_dir, slug) if d != cfg.projects_dir else []
        raise SlugMiss(f"no project folder {slug!r} under {cfg.projects_dir}",
                       hint="did you mean: " + ", ".join(near) if near else "")
    return d


def _orphan_refs(
    cfg: Config, target_dirs: list[Path], *, exclude: set[str],
    index: dict[str, list[Path]], eager: bool = False, name_of: _Namer | None = None,
    onerror: Unlisted | None = None,
) -> tuple[list[SessionRef], int]:
    """Orphan-root ids across ``target_dirs`` as refs, plus a header-read-failure
    count contributed by any recovered ref whose header was read.

    ``exclude`` is every id that has a main-lane FILE somewhere in the same
    enumeration — such an id is a session with a parent, whatever one of its
    slug dirs looks like, and is never reported as an orphan. A root that
    vanishes between listing and ``stat()`` is skipped, same as a file.

    Before an id is reported as an orphan, its transcript is looked for in the
    preserve roots. A hit yields a NORMAL ``orphan=False`` ref pointing at that
    recovered transcript — real ``size_bytes``/``mtime``, and header facts when
    ``eager``.
    """
    name_of = name_of or _namer(cfg)
    roots_of: dict[str, list[tuple[Path, str]]] = {}
    for d in target_dirs:
        if not d.is_dir():
            continue
        for root in orphan_roots(d, onerror=onerror):
            if root.name in exclude:
                continue
            roots_of.setdefault(root.name, []).append((root, d.name))

    out: list[SessionRef] = []
    failures = 0
    for sid, roots in roots_of.items():
        survivor: tuple[Path, str, os.stat_result] | None = None
        others: list[Path] = []
        for root, slug in roots:
            try:
                st = root.stat()
            except OSError:
                continue
            if survivor is None:
                survivor = (root, slug, st)
            else:
                others.append(root)
        if survivor is None:
            continue
        root, slug, st = survivor

        sidecars = other_roots(index, sid, root)
        recovered = recover_parent(sid, cfg.preserve_roots)
        if recovered is not None:
            ref, failed = _recovered_ref(cfg, sid, recovered, slug, tuple(others), eager=eager,
                                         name_of=name_of, live_root=root, sidecar_roots=sidecars)
            if ref is not None:
                out.append(ref)
                failures += failed
                continue
            # the recovered path vanished between lookup and stat — fall through
            # to the orphan ref rather than drop the session entirely

        out.append(SessionRef(
            session_id=sid,
            path=root,
            slug=slug,
            project=name_of(slug, None),
            duplicate_paths=tuple(others),
            size_bytes=0,
            mtime=st.st_mtime,
            orphan=True,
            sidecar_roots=sidecars,
        ))
    return out, failures


def _recovered_ref(
    cfg: Config, sid: str, recovered: Path, slug: str, others: tuple[Path, ...], *, eager: bool,
    name_of: _Namer | None = None, live_root: Path | None = None,
    sidecar_roots: tuple[Path, ...] = (),
) -> tuple[SessionRef | None, int]:
    """A NON-orphan ref for a parent recovered from a preserve root, plus 1 if a
    header read was attempted and failed. ``slug`` stays the live orphan's
    slug — where the session was observed — so project attribution is unchanged;
    ``eager`` additionally reads the recovered file's header (cwd/version/…)."""
    try:
        st = recovered.stat()
    except OSError:
        return None, 0
    failed = 0
    header: dict = {}
    if eager:
        try:
            header = _header_facts(recovered)
        except OSError:
            failed = 1
    cwd = header.get("cwd")
    return SessionRef(
        session_id=sid,
        path=recovered,
        slug=slug,
        project=(name_of or _namer(cfg))(slug, cwd),
        duplicate_paths=others,
        size_bytes=st.st_size,
        mtime=st.st_mtime,
        cwd=cwd,
        version=header.get("version"),
        title=header.get("title"),
        started_at=header.get("started_at"),
        orphan=False,
        live_root=live_root,
        sidecar_roots=sidecar_roots,
    ), failed
