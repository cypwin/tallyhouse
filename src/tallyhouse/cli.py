"""The command `tallyhouse`: each subcommand prints what one Python call returns.

Every --json output carries a version tag, "schema": "tallyhouse-<subcommand>/v1".
Within a version keys may be added; removing or renaming one, or changing its
type, raises the version. A list comes as {"schema": ..., "rows": [...]}. The text
output is for reading and may change at any time; the Python calls are the API.

What a command could not use is named in a WARN on stderr: a projects.yaml that
could not be parsed, one that was named and is missing, a --preserved-root that
cannot be searched, the first lines of a transcript that could not be read. With
--json the same facts are under "warnings".

Newer versions of Claude Code: coverage, records, pauses, answers and condense
print a WARN above their output when a transcript was written by a version newer
than the ceiling, the newest one the parser was checked with. With --json and with
`pauses --commands` that WARN goes to stderr, so stdout holds only the JSON or the
commands; `coverage --json` prints none and sets "ceiling_exceeded" instead.

`selftest --bless` raises the ceiling to the newest version among the transcripts
it checked, and refuses when one of them fails. Those in the package end at the
ceiling already in force, so on an installed copy it raises nothing: a newer
Claude Code needs a newer tallyhouse, or a --fixtures-dir of your own.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import shlex
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TextIO

from . import __version__, fold, identity, selftest
from .boundary import Pause
from .config import Config
from .config import config as make_config
from .coverage import ParseFailure
from .coverage import coverage as run_coverage
from .errors import (
    EXIT_ARGV,
    EXIT_NO_PAUSES,
    EXIT_NOTHING_READ,
    EXIT_OK,
    EXIT_ORPHAN,
    TallyhouseError,
)
from .preserve import preserve_roots_from_corpus_map, unusable_roots
from .records import (
    VALIDATED_VERSION_CEILING,
    blessed_ceiling,
    broken_links_note,
    unlisted_note,
    version_exceeds_ceiling,
)
from .search import DEFAULT_CONTEXT
from .sessions import broken_links as sessions_broken_links
from .sessions import forget_unreadable_headers, record_unlisted
from .sessions import sessions as run_sessions
from .sessions import unlisted_folders as sessions_unlisted
from .sessions import unreadable_headers as sessions_unreadable
from .subagents import SidecarDamage
from .voice import Voice


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--projects-dir", type=Path, default=None, metavar="DIR",
                   help="where the transcripts are (default: $CLAUDE_PROJECTS_DIR or ~/.claude/projects)")
    p.add_argument("--state-dir", type=Path, default=None, metavar="DIR",
                   help="where projects.yaml and the --bless file are "
                        "(default: $TALLYHOUSE_STATE_DIR or ~/.claude/state)")
    p.add_argument("--projects-yaml", type=Path, default=None, metavar="FILE",
                   help="your list of project names "
                        "(default: $CLAUDE_PROJECTS_YAML or projects.yaml in the state folder)")
    # Older copies of the transcripts, searched before a session is called an orphan.
    p.add_argument(
        "--preserved-root", type=Path, action="append", default=None, metavar="DIR",
        help="a backup of your `projects` folder (a preserve root); searched when a session's "
             "main transcript is gone. Repeatable.",
    )
    p.add_argument(
        "--corpus-map", type=Path, default=None, metavar="FILE",
        help="a JSON file that lists such backups by project (session_corpus_map/v1, see the "
             "README); each is searched after the --preserved-root ones.",
    )


def _cfg_from(args: argparse.Namespace) -> Config:
    roots: list[Path] = list(args.preserved_root or [])
    if args.corpus_map is not None:
        # The missing ones too: :func:`_warnings` names them.
        roots.extend(preserve_roots_from_corpus_map(args.corpus_map, existing_only=False))
    deduped: list[Path] = []
    for r in roots:
        if r not in deduped:
            deduped.append(r)
    return make_config(
        projects_dir=args.projects_dir,
        state_dir=args.state_dir,
        projects_yaml=args.projects_yaml,
        preserve_roots=deduped or None,
    )


def build_parser() -> argparse.ArgumentParser:
    # Short description so the subcommand table lands on the first --help
    # screen; the longer text follows it as the epilog.
    p = argparse.ArgumentParser(
        prog="tallyhouse",
        description=(
            "Read Claude Code session transcripts: pointers and verbatim spans only.\n"
            "Each subcommand prints what one Python call returns. `selftest` checks the\n"
            "parser. For a start, `pauses --commands <session>` prints the commands it\n"
            "recognises in what Claude wrote, one per line."
        ),
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--version", action="version", version=f"tallyhouse {__version__}",
        # tallyhouse.__version__, not importlib.metadata: in an editable install
        # the metadata can be older than the code.
    )
    sub = p.add_subparsers(dest="command", required=True)

    cov = sub.add_parser("coverage", help="how much of your transcripts could be read, and what could not")
    _add_common(cov)
    cov.add_argument("--json", action="store_true", help="print JSON")
    cov.add_argument("--sample", type=int, default=None, metavar="N", help="read only N transcripts, with the files of their agents")
    cov.add_argument("--worst", type=int, default=None, metavar="N",
                     help="also list the N project folders with the lowest share of parsed files")

    ses = sub.add_parser("sessions", help="list your sessions, newest first")
    _add_common(ses)
    ses.add_argument("--project", default=None, help="one project, by name or old name")
    ses.add_argument("--slug", default=None, help="one project folder, by its exact name")
    ses.add_argument("--json", action="store_true", help="print JSON")
    ses.add_argument("--orphans", action="store_true",
                     help="also list sessions whose main transcript is gone while the output of "
                          "their agents is left; marked ORPHAN, the path is the session's folder")

    proj = sub.add_parser("projects", help="list your projects; a renamed one counts as one when projects.yaml "
                                           "declares its old name")
    _add_common(proj)
    proj.add_argument("--json", action="store_true", help="print JSON")

    canon = sub.add_parser("canonical", help="find the project behind a name, an old name or a folder name")
    _add_common(canon)
    canon.add_argument("name", help="a project name, an old name declared in projects.yaml, or the "
                                    "name of a folder under ~/.claude/projects")
    canon.add_argument("--json", action="store_true", help="print JSON")

    rec = sub.add_parser("records", help="every record of one session, with who wrote it")
    _add_common(rec)
    rec.add_argument("session",
                     help="session id prefix, a transcript path, or a session directory")
    rec.add_argument("--subagent-lanes", action="store_true",
                     help="add the records of the session's agents")
    rec.add_argument("--json", action="store_true", help="print JSON")

    pau = sub.add_parser("pauses", help="every pause of one session, and the work before the first: state, headline, commands")
    _add_common(pau)
    pau.add_argument("session",
                     help="session id prefix, a transcript path, or a session directory")
    pau.add_argument("--commands", action="store_true",
                     help="print only the commands it recognises in what Claude wrote, one per line")
    pau.add_argument("--json", action="store_true", help="print JSON")

    sa = sub.add_parser("subagents", help="what the subagents of one session did and reported")
    _add_common(sa)
    sa.add_argument("session",
                    help="session id prefix, a transcript path, or a session directory")
    sa.add_argument("--json", action="store_true", help="print JSON")

    ans = sub.add_parser(
        "answers", help="what you chose on each question page (AskUserQuestion) of one session")
    _add_common(ans)
    ans.add_argument("session",
                     help="session id prefix, a transcript path, or a session directory")
    ans.add_argument("--json", action="store_true", help="print JSON")

    con = sub.add_parser(
        "condense",
        help="one session as text, cut to a number of characters")
    _add_common(con)
    con.add_argument("session",
                     help="session id prefix, a transcript path, or a session/orphan directory")
    con.add_argument("--budget-chars", type=int, default=None, metavar="N",
                     help="hard cap on the rendered text; what was dropped is reported, never silent")
    con.add_argument("--injected", choices=("pointer", "omit", "verbatim"), default="pointer",
                     help="how text that Claude Code added renders; default: a one-line pointer")
    con.add_argument("--assistant", choices=("closing", "all"), default="closing",
                     help="closing prose only (default), or everything Claude said between "
                          "tool calls too, reworded progress notes labelled as such")
    con.add_argument("--assistant-trunc", type=int, default=600, metavar="N",
                     help="per-span clip for assistant prose (default 600 chars)")
    con.add_argument("--subagents", choices=("headline", "omit"), default="headline",
                     help="show the start of each agent's report (default), or leave agents out")
    con.add_argument("--window", type=int, nargs=2, metavar=("A", "B"), default=None,
                     help="render pauses A..B only (inclusive)")
    con.add_argument("--json", action="store_true", help="print JSON")

    gr = sub.add_parser(
        "grep",
        help="have we discussed X? search past sessions — your prompts by default")
    _add_common(gr)
    gr.add_argument("pattern",
                    help="a Python regex, applied verbatim to each record's own text")
    gr.add_argument("-i", "--ignore-case", action="store_true",
                    help="match case-insensitively (off by default, as in grep)")
    gr.add_argument("--voice", action="append", default=None,
                    choices=[*(v.value for v in Voice), "all"], metavar="VOICE",
                    help="whose records to search; repeatable. human (default), injected, "
                         "tool, pasted, assistant, subagent, teammate, or all")
    gr.add_argument("--since", default=None, metavar="WHEN",
                    help="only records from WHEN on: 30d, 12h, 2w, or an ISO date "
                         "(UTC); files untouched since are skipped unopened")
    gr.add_argument("--project", default=None,
                    help="one project, by name or old name")
    gr.add_argument("-C", "--context", type=int, default=DEFAULT_CONTEXT, metavar="N",
                    help=f"chars of the record shown either side of the match "
                         f"(default {DEFAULT_CONTEXT})")
    gr.add_argument("--limit", type=int, default=None, metavar="N",
                    help="stop after N hits (newest session first, file order within); "
                         "says so when it stops")
    gr.add_argument("--json", action="store_true", help="print JSON")

    cen = sub.add_parser(
        "census",
        help="has the transcript format changed since this release?")
    _add_common(cen)
    cen.add_argument("--json", action="store_true", help="print JSON")
    cen.add_argument("--sample", type=int, default=None, metavar="N",
                     help="look for unknown record types in N transcripts only; the version is "
                          "still read from every one")

    st = sub.add_parser("selftest", help="check the parser on the invented transcripts that ship with it")
    st.add_argument("--fixtures-dir", type=Path, default=None, metavar="DIR",
                    help="check the transcripts and expectations.json in this folder instead")
    st.add_argument("--state-dir", type=Path, default=None, metavar="DIR",
                    help="where --bless records the raised ceiling "
                         "(default: $TALLYHOUSE_STATE_DIR or ~/.claude/state)")
    st.add_argument("--bless", action="store_true",
                    help="when every transcript passes, record the newest version among them as the "
                         "ceiling (turns_ceiling.json), so that the WARN about newer versions stops there")
    st.add_argument("--json", action="store_true",
                    help="print JSON: the verdict on each transcript with the keys that differ, the "
                         "highest passing version, and what --bless recorded")

    return p


def _ceiling_band(observed: str | None, ceiling: str, *, scope: str) -> str:
    """The WARN about a version newer than the ceiling, or ``""`` when
    ``observed`` is within it. It sits ABOVE the content it qualifies.

    ``scope`` names what was too new — ``"this session"`` for a single-session
    view, ``"a transcript"`` for the coverage tally — the only wording that
    differs between the call sites.
    """
    if not version_exceeds_ceiling(observed, ceiling):
        return ""
    return (
        f"WARN parser validated only to CLI {ceiling}; {scope} was written by "
        f"{observed}.\n"
        f"     Some records may be misread, so check what matters in the transcript itself. "
        f"A newer\n     tallyhouse may know this version: `pip install --upgrade tallyhouse`.\n"
        f"     (`tallyhouse selftest --bless` raises the ceiling only with a `--fixtures-dir` "
        f"of your own.)\n"
    )


def _session_ceiling_band(
    session, cfg: Config, *, machine: bool, stdout: TextIO, stderr: TextIO,
) -> None:
    """Print the ceiling WARN of one session above the content (text mode) or to
    stderr (``--json`` / ``--commands``: on stdout it would corrupt the JSON
    document or the bare command list a shell is about to read)."""
    from .accessors import session_version
    band = _ceiling_band(
        session_version(session, config=cfg),
        blessed_ceiling(cfg.state_dir), scope="this session",
    )
    if band:
        (stderr if machine else stdout).write(band)


def _json_ratio(ratio: float) -> float | None:
    """``null`` for a NaN ratio, never the literal token ``NaN``.

    ``LaneCoverage.ratio`` is NaN when the lane saw nothing, and
    ``json.dumps`` renders NaN as a bare ``NaN`` — which is not valid JSON,
    so a strict reader (``jq``, any non-Python program) either rejects the
    whole document or, worse, is fed a number-shaped token it may coerce.
    ``null`` says "no ratio" in a form every parser agrees on; the ``seen``
    count in the same object says why.
    """
    return None if math.isnan(ratio) else ratio


def _worst_rows(lane, n: int) -> list[dict]:
    return [
        {"slug": sc.slug, "seen": sc.seen, "parsed": sc.parsed, "ratio": _json_ratio(sc.ratio)}
        for sc in lane.worst_slugs(n)
    ]


def _print_coverage(
    cov, out: TextIO, as_json: bool, *, worst: int | None = None,
    ceiling: str | None = None, warnings: dict | None = None,
) -> None:
    eff_ceiling = ceiling or cov.validated_ceiling
    if as_json:
        payload = {
            "schema": "tallyhouse-coverage/v1",
            "main": {
                "seen": cov.main.seen, "parsed": cov.main.parsed,
                "unknown_schema": cov.main.unknown_schema,
                "ratio": _json_ratio(cov.main.ratio),
                "unknown_types": cov.main.unknown_types,
                # queued_command attachments whose origin.kind is outside the
                # known set: possibly messages of the user, not counted as such.
                "unknown_origin_kinds": cov.main.unknown_origin_kinds,
                # Progress notes, those stored without text, and thinking text
                # no known sign places.
                "notes": cov.main.notes,
                "notes_without_text": cov.main.notes_without_text,
                "unplaced_thinking": cov.main.unplaced_thinking,
                "oldest_failure": cov.main.oldest_failure,
                # Transcripts counted in `seen` that would not open, a dead
                # symlink included.
                "unreadable_files": [str(p) for p in cov.main.unreadable_files],
                # Which files `parsed` leaves out, and why: the oldest 1,000.
                "failures_total": cov.main.failures_total,
                "failures": _failures_json(cov.main.failures),
            },
            "subagent": {
                "seen": cov.subagent.seen, "parsed": cov.subagent.parsed,
                "unknown_schema": cov.subagent.unknown_schema,
                "ratio": _json_ratio(cov.subagent.ratio),
                "unknown_origin_kinds": cov.subagent.unknown_origin_kinds,
                "notes": cov.subagent.notes,
                "notes_without_text": cov.subagent.notes_without_text,
                "unplaced_thinking": cov.subagent.unplaced_thinking,
                "oldest_failure": cov.subagent.oldest_failure,
                # Folders the scan could not list: their agent files are in no
                # count, so the lane is short.
                "unlisted_dirs": cov.subagent.unlisted_dirs,
                "unreadable_files": [str(p) for p in cov.subagent.unreadable_files],
                # Agent files, journals and .meta.json that did not parse
                # whole; an absent .meta.json is normal and not here.
                "damaged_files": _damage_json(cov.subagent.damaged_files),
                "failures_total": cov.subagent.failures_total,
                "failures": _failures_json(cov.subagent.failures),
            },
            "scanned_at": cov.scanned_at, "elapsed_s": cov.elapsed_s,
            "projects_dir": str(cov.projects_dir),
            "slugs_seen": cov.slugs_seen,
            "slugs_with_transcripts": cov.slugs_with_transcripts,
            # Orphan trees (subagents/ survived, main .jsonl gone) whose agent
            # files the subagent lane scanned; 0 under `sample` is "not
            # looked", not "none".
            "orphan_roots": cov.orphan_roots,
            "census_date": cov.census_date, "validated_ceiling": cov.validated_ceiling,
            # The newest CLI version observed (max-over-records), the ceiling in
            # force (a `--bless` override or the pinned constant), and whether it
            # is exceeded, so a program can tell that the parser is outside its
            # validated range without reading the WARN.
            "observed_version": cov.observed_version,
            "ceiling_in_force": eff_ceiling,
            "ceiling_exceeded": version_exceeds_ceiling(cov.observed_version, eff_ceiling),
            # A sampled run is NOT a full run, and its empty
            # `files_beyond_depth` means "not checked", not "nothing found".
            # Both facts ship in the payload so a program never has to infer
            # which kind of scan it is reading.
            "sample": cov.sample,
            "depth_tripwire_scope": cov.depth_tripwire_scope,
            "files_beyond_depth": [str(p) for p in cov.files_beyond_depth],
            # Folders the depth check could not look under: a file below one
            # is NOT in `files_beyond_depth`.
            "depth_unlisted": [str(p) for p in cov.depth_unlisted],
            # Folders under projects_dir the enumeration could not list: both
            # lanes are short by what they hold.
            "unlisted_folders": [str(p) for p in cov.unlisted_folders],
            # An empty `stranded_slugs` with this set is "detection failed",
            # never "none found".
            "stranded_slugs_error": cov.stranded_slugs_error,
            "stranded_slugs": [
                {"slug": s.slug, "folds_to": s.folds_to,
                 "recorded_cwds": list(s.recorded_cwds),
                 "session_count": s.session_count}
                for s in cov.stranded_slugs
            ],
            # Always present so a program can rely on the key; `--worst N` sets
            # the depth, default 5.
            "worst_slugs": {
                "main": _worst_rows(cov.main, worst or 5),
                "subagent": _worst_rows(cov.subagent, worst or 5),
            },
            "warnings": warnings,
        }
        out.write(json.dumps(payload, indent=2) + "\n")
        return
    # The ceiling WARN sits ABOVE the tally it qualifies.
    out.write(_ceiling_band(cov.observed_version, eff_ceiling, scope="a transcript"))
    out.write(cov.main.line() + "\n")
    out.write(cov.subagent.line() + "\n")
    out.write(_unlisted_warn(cov.unlisted_folders, cov.projects_dir))
    if cov.subagent.unlisted_dirs:
        out.write(
            f"WARN subagent: {_plural(cov.subagent.unlisted_dirs, 'folder')} could not be "
            f"listed or entered — the agent files inside are in no count above\n")
    for lane in (cov.main, cov.subagent):
        if lane.failures:
            why = Counter(f.reason for f in lane.failures)
            out.write(f"{lane.lane.value}: {lane.failures_total:,} not parsed: "
                      + "  ".join(f"{k}×{n}" for k, n in why.most_common())
                      + (f" among the oldest {len(lane.failures):,}"
                         if lane.failures_total > len(lane.failures) else "")
                      + " (--json names each)\n")
    for lane in (cov.main, cov.subagent):
        if lane.unreadable_files:
            out.write(f"WARN {lane.lane.value}: {_plural(len(lane.unreadable_files), 'file')} "
                      f"could not be read:\n")
            out.write(_capped(str(p) for p in lane.unreadable_files))
    if cov.subagent.damaged_files:
        out.write(f"WARN subagent: {_plural(len(cov.subagent.damaged_files), 'damaged sidecar file')}:\n")
        out.write(_capped(_damage_line(d) for d in cov.subagent.damaged_files))
    for lane in (cov.main, cov.subagent):
        if lane.unknown_origin_kinds:
            kinds = "  ".join(f"{k}×{v}" for k, v in lane.unknown_origin_kinds.items())
            out.write(
                f"WARN {lane.lane.value}: {lane.unknown_origin_prompts} queued_command "
                f"attachment(s) with an unknown origin.kind — possibly a message of yours "
                f"that is not counted as yours: {kinds}\n")
        if lane.unplaced_thinking:
            out.write(
                f"WARN {lane.lane.value}: {_plural(lane.unplaced_thinking, 'thinking block')} "
                f"with text that the known signs do not mark as a progress note or as "
                f"reasoning — possibly words Claude wrote to you, which no output here shows\n")
        if lane.notes or lane.notes_without_text:
            out.write(
                f"NOTE {lane.lane.value}: {_plural(lane.notes, 'progress note')}, reworded"
                + (f" · {lane.notes_without_text:,} more stored without text"
                   if lane.notes_without_text else "") + "\n")
    if any(lane.unknown_types or lane.unknown_origin_kinds or lane.unplaced_thinking
           for lane in (cov.main, cov.subagent)):
        out.write(_PLEASE_REPORT)
    if worst is not None:
        for lane in (cov.main, cov.subagent):
            rows = lane.worst_slugs(worst)
            out.write(f"{lane.lane.value}: {len(rows)} blindest slug(s) — the lowest share of parsed files\n")
            out.writelines(
                f"  {sc.slug:<48s} {sc.parsed:>6,}/{sc.seen:<6,} "
                f"{'n/a' if math.isnan(sc.ratio) else f'{sc.ratio * 100:.2f}%'}\n"
                for sc in rows
            )
    if cov.orphan_roots:
        out.write(f"NOTE {cov.orphan_roots} orphan tree(s) (subagents/ without a main .jsonl) in the subagent lane\n")
    if cov.sample is not None:
        out.write(f"NOTE sampled run (sample={cov.sample}) — not a tally of all your transcripts\n")
    if cov.files_beyond_depth:
        out.write(f"WARN {len(cov.files_beyond_depth)} .jsonl beyond the enumerated depth\n")
    if cov.depth_unlisted:
        out.write(f"WARN depth check could not look under {_plural(len(cov.depth_unlisted), 'folder')}: "
                  f"any .jsonl beyond the enumerated depth there is NOT checked\n")
        out.write(_capped(str(p) for p in cov.depth_unlisted))
    elif not cov.files_beyond_depth and cov.depth_tripwire_scope != "full":
        # Silence here would read as "no files beyond the enumerated depth".
        # It means that nobody looked.
        out.write(f"NOTE depth check {cov.depth_tripwire_scope} — .jsonl files deeper than any "
                  f"folder tallyhouse reads were NOT checked for\n")
    if cov.stranded_slugs_error is not None:
        out.write(
            f"WARN stranded-slug detection FAILED: {cov.stranded_slugs_error} — "
            f"project folders that are gone were not looked for, so no warning about "
            f"them below means 'not detected', not 'none present'.\n"
        )
    out.writelines(
        f"WARN project folder gone: {s.line()}. If you renamed or moved it, declare it in "
        f"projects.yaml with the old name under `aliases:` (README, \"Naming your projects\"), "
        f"and its history is found under the new name. If you deleted it, nothing is wrong.\n"
        for s in cov.stranded_slugs
    )


def _questions_posed(session: str, cfg: Config) -> int:
    """Questions posed by every ``AskUserQuestion`` call in one session's main
    lane, read from the raw records with no voice pass (so a record the voice
    ladder would trip on cannot turn ``answers`` into a traceback). It tells
    "no question pages" apart from "pages whose answer carries no quoted
    selection", both of which leave ``rows`` empty."""
    from .accessors import _load_transcript, _resolve_session, _tool_use_blocks

    res = _resolve_session(session, cfg)
    if res.orphan:
        return 0
    posed = 0
    for rec in _load_transcript(res.path).records:
        for blk in _tool_use_blocks(rec, ("AskUserQuestion",)):
            inp = blk.get("input")
            qs = inp.get("questions") if isinstance(inp, dict) else None
            # Same rule as Record.ask_user_questions — a question with no text
            # was not asked — but type-guarded: a malformed payload counts 0.
            posed += sum(
                1 for q in (qs if isinstance(qs, list) else [])
                if isinstance(q, dict) and isinstance(q.get("question"), str)
                and q["question"].strip())
    return posed


def _pause_json(p: Pause) -> dict:
    return {
        "index": p.index, "state": p.state, "origin": p.origin,
        "trigger_kind": p.trigger_kind,
        "started_at": p.started_at, "ended_at": p.ended_at,
        "first_record_index": p.first_record_index,
        "end_record_index": p.end_record_index,
        # Cut to 200 characters here; `prompt_chars` is the full length.
        "prompt": p.prompt[:200],
        "prompt_chars": len(p.prompt),
        "prompt_truncated": len(p.prompt) > 200,
        "headline": p.headline,
        "commands": p.commands, "paths": p.paths, "refs": p.refs,
        "next_steps": p.next_steps,
        "tool_calls": len(p.tool_calls),
        "interrupted": p.interrupted,
        # An error is a stored field; a denial can only be read from the
        # result's text.
        "tool_errors": p.tool_errors,
        # Commands in a reworded note are counted, never listed.
        "notes_with_commands": p.notes_with_commands,
    }


def _failures_json(failures: Sequence[ParseFailure]) -> list[dict]:
    return [{"path": str(f.path), "reason": f.reason, "detail": f.detail, "when": f.when,
             "when_source": f.when_source} for f in failures]


def _damage_json(damaged: Sequence[SidecarDamage]) -> list[dict]:
    return [{"path": str(d.path), "reason": d.reason, "lines": d.lines, "detail": d.detail}
            for d in damaged]


def _damage_line(d: SidecarDamage) -> str:
    what = _plural(d.lines, "unparsable line") if d.lines else d.reason.replace("_", " ")
    return f"{d.path}  ({what}{f'; {d.detail}' if d.detail else ''})"


#: Printed after anything this version does not know.
_PLEASE_REPORT = ("The transcript format has something new. `tallyhouse coverage --json` counts what is new, by "
                  "name where it has one. Please report that, never the transcript, at "
                  "https://github.com/cypwin/tallyhouse/issues\n")

#: Paths one text WARN prints before it says how many more there are.
_WARN_PATHS = 20


def _damage_warn(damaged: Sequence[SidecarDamage]) -> str:
    """The WARN of a command that reads a session's agent output."""
    if not damaged:
        return ""
    return (f"WARN {_plural(len(damaged), 'damaged sidecar file')}: what could not be read or "
            f"did not parse is missing from this answer\n"
            + "".join(f"  {_damage_line(d)}\n" for d in damaged))


def _capped(lines: Iterable[str]) -> str:
    """One indented line per entry; past ``_WARN_PATHS`` a count that points
    at ``--json``, which carries them all."""
    rows = list(lines)
    more = len(rows) - _WARN_PATHS
    return "".join(f"  {row}\n" for row in rows[:_WARN_PATHS]) + (
        f"  … and {more:,} more (--json lists every one)\n" if more > 0 else "")


def _orphan_note(session: str, cfg: Config, stderr: TextIO) -> bool:
    """Whether ``session`` is an orphan, saying so on stderr when it is: an
    empty main lane must not read as a session with nothing in it."""
    from .accessors import _resolve_session

    res = _resolve_session(session, cfg)
    if res.orphan:
        stderr.write(f"WARN {res.root.name} is an orphan: its main transcript is gone, so it has "
                     f"no main lane to read.\n     Its agent output survives under {res.root}: "
                     f"`tallyhouse subagents` reads it.\n")
    return res.orphan


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _condense_line(args: argparse.Namespace, *extra: str) -> str:
    """A ``condense`` command for the same session, to be run as printed: with
    every folder flag this call was given, or the session may not be found."""
    given: list[str] = []
    for flag in ("projects_dir", "state_dir", "projects_yaml", "preserved_root", "corpus_map"):
        value = getattr(args, flag)
        for v in value if isinstance(value, list) else [value] if value is not None else []:
            given.append(f"--{flag.replace('_', '-')}={v}")
    # ``=`` and ``--``: a path or a session may start with a dash.
    return shlex.join(["tallyhouse", "condense", *extra, "--assistant", "all", *given,
                       "--", args.session])


def _notes_hold(n: int) -> str:
    return (f"{_plural(n, 'progress note')} {'holds' if n == 1 else 'hold'} a command, "
            f"reworded and not listed")


def _skipped_json(cfg: Config) -> dict[str, list[str]]:
    """What the last listing or lookup by id for ``cfg`` could not look into:
    folders, and transcripts that are links leading to no readable file."""
    return {"unlisted_folders": [str(p) for p in sessions_unlisted(config=cfg)],
            "broken_links": [str(p) for p in sessions_broken_links(config=cfg)]}


def _session_warn(cfg: Config, stdout: TextIO, stderr: TextIO) -> None:
    """A single-session command's WARN, after its output (stdout flushed
    first, so ``2>&1`` keeps the order)."""
    stdout.flush()
    stderr.write(_unlisted_warn(sessions_unlisted(config=cfg), cfg.projects_dir))
    stderr.write(_links_warn(sessions_broken_links(config=cfg), cfg.projects_dir))


def _links_warn(paths: Sequence[Path], where: Path) -> str:
    """:func:`_unlisted_warn` for transcripts that are dead links."""
    if not paths:
        return ""
    return (f"WARN {broken_links_note(paths, where)}: skipped, not in this answer\n"
            + "".join(f"  {p}\n" for p in paths))


def _unlisted_warn(paths: Sequence[Path], where: Path) -> str:
    """The WARN every listing command prints when folders under
    ``projects_dir`` could not be listed, one path per line; ``""`` when every
    folder was listed."""
    if not paths:
        return ""
    return (f"WARN {unlisted_note(paths, where)}: anything in them is missing "
            f"from this answer\n" + "".join(f"  {p}\n" for p in paths))


def _warnings(args: argparse.Namespace, cfg: Config) -> dict:
    """What this command could not use, as every ``--json`` carries it under
    ``warnings``; :func:`_warnings_text` is the same facts as WARN lines. Read
    it after the answer is built: the fold and the header reads fill it."""
    broken = fold.config_error(config=cfg)
    if broken is None and (exc := identity.Roster.or_error(cfg.projects_yaml).error):
        # Not every command folds; ``null`` must mean "read, and fine" on all.
        broken = f"{type(exc).__name__}: {exc}"
    # Only a path somebody typed: a missing default is truthful absence.
    typed = args.projects_yaml is not None or bool(os.environ.get("CLAUDE_PROJECTS_YAML"))
    missing = False
    if typed:
        try:
            os.stat(cfg.projects_yaml)
        except (FileNotFoundError, NotADirectoryError):
            missing = True
        except OSError:
            pass        # it is there: config_error's to report
    headers = {*fold.unreadable_headers(config=cfg), *sessions_unreadable()}
    return {
        "projects_yaml_error": broken,
        "projects_yaml_missing": str(cfg.projects_yaml) if missing else None,
        "unusable_preserve_roots": [
            {"path": str(p), "reason": why} for p, why in unusable_roots(cfg.preserve_roots)],
        "unreadable_headers": [str(p) for p in sorted(headers)],
    }


def _warnings_text(w: dict, cfg: Config) -> str:
    out = ""
    if w["projects_yaml_error"] is not None:
        out += (f"WARN {cfg.projects_yaml} could not be used "
                f"({' '.join(w['projects_yaml_error'].split())}): no project counts as "
                f"declared, no alias is folded, and project names are guesses\n")
    if w["projects_yaml_missing"] is not None:
        out += (f"WARN no projects.yaml at {w['projects_yaml_missing']}: "
                f"no project counts as declared\n")
    given = {str(p) for p in cfg.preserve_roots}
    for inside, what in ((False, "preserve root"), (True, "folder")):
        if rows := [r for r in w["unusable_preserve_roots"] if (r["path"] not in given) is inside]:
            out += (f"WARN {_plural(len(rows), what)}{' in a preserve root' if inside else ''} "
                    f"could not be searched:\n")
            out += "".join(f"  {r['path']}  ({r['reason']})\n" for r in rows)
    if headers := w["unreadable_headers"]:
        out += (f"WARN {_plural(len(headers), 'transcript header')} could not be read, so a "
                f"project name or the choice between two copies may be a guess:\n")
        out += "".join(f"  {p}\n" for p in headers)
    return out


def _hit_line(h) -> str:
    """One hit on one line: pointers, then the span with its whitespace
    flattened and an ellipsis where it was clipped — the only place where a hit
    is not exact; ``--json`` keeps it exact."""
    ts = f"{h.timestamp[:16]}Z" if h.timestamp and len(h.timestamp) >= 16 else "?"
    span = " ".join(h.span.split())
    who = f"{h.voice.value} (note, reworded)" if h.field == "note" else h.voice.value
    if h.span_start > 0:
        span = "…" + span
    if h.span_end < h.text_chars:
        span += "…"
    return (f"{ts:<17s}  {h.project:<16s} {h.session_id[:8]}  #{h.record_index:<5d} "
            f"{who:<9s} {span}\n")


def _grep(args: argparse.Namespace, cfg: Config, *, stdout: TextIO, stderr: TextIO) -> int:
    import re

    from .search import grep as grep_call
    from .search import parse_since

    if args.voice is None:
        voices: tuple[Voice, ...] = (Voice.HUMAN,)
    elif "all" in args.voice:
        voices = tuple(Voice)
    else:
        voices = tuple(dict.fromkeys(Voice(v) for v in args.voice))
    try:
        since = parse_since(args.since) if args.since is not None else None
        res = grep_call(
            args.pattern, voices=voices, since=since, project=args.project,
            ignore_case=args.ignore_case, context=args.context, limit=args.limit,
            config=cfg,
        )
    except re.error as exc:
        stderr.write(f"bad pattern {args.pattern!r}: {exc}\n")
        return EXIT_ARGV
    except ValueError as exc:
        stderr.write(f"{exc}\n")
        return EXIT_ARGV

    if args.json:
        stdout.write(json.dumps({
            "schema": "tallyhouse-grep/v1",
            "pattern": res.pattern, "ignore_case": res.ignore_case,
            "voices": [v.value for v in res.voices],
            "since": res.since.isoformat() if res.since else None,
            "project": res.project, "context": args.context, "limit": args.limit,
            "sessions_scanned": res.sessions_scanned,
            "sessions_skipped": res.sessions_skipped,
            "sessions_orphaned": res.sessions_orphaned,
            "unreadable": [{"session_id": sid, "error": err} for sid, err in res.unreadable],
            "unlisted_folders": [str(p) for p in res.unlisted_folders],
            "broken_links": [str(p) for p in sessions_broken_links(config=cfg)],
            "notes_without_text": res.notes_without_text,
            "truncated": res.truncated,
            "warnings": _warnings(args, cfg),
            "rows": [
                {"session_id": h.session_id, "project": h.project, "slug": h.slug,
                 "path": str(h.path), "timestamp": h.timestamp,
                 "record_index": h.record_index, "voice": h.voice.value,
                 "lane": h.lane.value, "is_mid_turn": h.is_mid_turn, "field": h.field,
                 "match": h.match, "match_start": h.match_start, "match_end": h.match_end,
                 "match_count": h.match_count, "span": h.span,
                 "span_start": h.span_start, "span_end": h.span_end,
                 "text_chars": h.text_chars}
                for h in res.hits
            ],
        }, indent=2) + "\n")
        return EXIT_OK

    stdout.writelines(_hit_line(h) for h in res.hits)
    stdout.flush()      # hits first, tally after, even when both reach one pipe
    # The tally goes to stderr so stdout stays one hit per line; it is what
    # makes an empty stdout a real "no" rather than a scan that never ran.
    sessions_hit = len({h.session_id for h in res.hits})
    tally = (f"# {_plural(len(res.hits), 'hit')} in {_plural(sessions_hit, 'session')}"
             f" · {_plural(res.sessions_scanned, 'session')} scanned")
    if res.since is not None:
        tally += (f" · {res.sessions_skipped:,} skipped (untouched since "
                  f"{res.since.isoformat(timespec='minutes')})")
    if res.sessions_orphaned:
        tally += (f" · {_plural(res.sessions_orphaned, 'orphan tree')} not searched "
                  f"(no main transcript; --voice subagent opens them)")
    tally += f" · voice={','.join(v.value for v in res.voices)}"
    if res.project:
        tally += f" · project={res.project}"
    stderr.write(tally + "\n")
    if n := res.notes_without_text:
        stderr.write(f"NOTE {_plural(n, 'progress note')} "
                     + ("was stored without its text, so a \"no\" does not cover it\n" if n == 1
                        else "were stored without their text, so a \"no\" does not cover them\n"))
    if res.truncated:
        stderr.write(f"NOTE stopped at --limit {args.limit}: any further hits in the last "
                     f"session searched, and every session after it (newest first), "
                     f"are not shown\n")
    if res.unreadable:
        stderr.write(f"WARN {_plural(len(res.unreadable), 'session')} could not be read "
                     f"and {'was' if len(res.unreadable) == 1 else 'were'} not searched:\n")
        stderr.writelines(f"  {sid}  {err}\n" for sid, err in res.unreadable)
    stderr.write(_unlisted_warn(res.unlisted_folders, cfg.projects_dir))
    stderr.write(_links_warn(sessions_broken_links(config=cfg), cfg.projects_dir))
    return EXIT_OK


def _selftest(args: argparse.Namespace, *, stdout: TextIO, stderr: TextIO) -> int:
    directory = args.fixtures_dir or selftest.fixtures_dir()
    results: list[selftest.FixtureResult] = []
    highest: str | None = None
    error: str | None = None        # the run never judged a fixture
    try:
        results, highest = selftest.check(directory)
    except FileNotFoundError as exc:
        error = f"no fixture manifest: {exc}"
    except ValueError as exc:
        error = f"unusable fixture manifest: {exc}"
    ok = error is None and all(res.ok for res in results)
    if error is not None:
        stderr.write(f"{error}\n")
    elif not args.json:
        for res in results:
            status = "ok  " if res.ok else "FAIL"
            stdout.write(f"  {status} {res.name:<34s} {res.summary}\n")
            if not res.ok:
                stdout.writelines(f"        {key}: pinned {expected!r}, got {actual!r}\n"
                                  for key, expected, actual in res.diffs)
                if res.error:
                    stdout.write(f"        {res.error}\n")
        stdout.write(f"# {sum(r.ok for r in results)}/{len(results)} fixtures ok"
                     f" · newest passing transcript CLI {highest or '?'}\n")
    code = EXIT_OK if ok else EXIT_NO_PAUSES
    blessed: str | None = None
    bless_refused: str | None = None
    if args.bless:
        # Bless only what the fixtures PROVE: refuse on any failure, or
        # when no passing fixture carries a version.
        if not ok:
            bless_refused = ("not all fixtures pass — a blessed ceiling "
                             "must be evidence, not judgement")
        elif not highest:
            bless_refused = "no passing fixture carries a version"
        else:
            from .records import write_blessed_ceiling
            try:
                path = write_blessed_ceiling(
                    highest, state_dir=args.state_dir,
                    evidence={"fixtures": len(results), "source": "selftest --bless"},
                )
            except (TallyhouseError, OSError) as exc:
                # Kept, not raised: --json still owes its document.
                bless_refused = str(exc)
                if hint := getattr(exc, "hint", ""):
                    bless_refused += f" ({hint})"
                code = EXIT_ARGV
            else:
                blessed = highest
                if not args.json:
                    stdout.write(f"blessed ceiling -> {highest}  ({path})\n")
        if bless_refused is not None:
            stderr.write(f"refusing to bless: {bless_refused}\n")
            code = code or EXIT_NO_PAUSES
    if args.json:
        # One JSON document, also when --bless is refused; the refusal goes to
        # stderr.
        stdout.write(json.dumps({
            "schema": "tallyhouse-selftest/v1",
            "ok": ok,
            "error": error,
            "fixtures": [
                {"name": res.name, "ok": res.ok, "missing": res.missing,
                 "error": res.error, "summary": res.summary,
                 "diffs": [
                     {"key": key, "pinned": expected, "got": actual}
                     for key, expected, actual in res.diffs
                 ]}
                for res in results
            ],
            "highest_passing_version": highest,
            "pinned_ceiling": VALIDATED_VERSION_CEILING,
            "blessed": blessed,
            "bless_refused": bless_refused,
        }, indent=2) + "\n")
    return code


def main(argv: Sequence[str] | None = None, *, stdout: TextIO = sys.stdout,
          stderr: TextIO = sys.stderr) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_ARGV

    if isinstance(stdout, io.TextIOWrapper) and stdout.errors == "strict":
        # A path that is not UTF-8 is printed as the bytes it is, not raised.
        stdout.reconfigure(errors="surrogateescape")
    if args.command == "selftest":
        return _selftest(args, stdout=stdout, stderr=stderr)
    try:
        cfg = _cfg_from(args)
    except (OSError, ValueError) as exc:        # the one file it reads
        stderr.write(f"cannot use --corpus-map {args.corpus_map}: {exc}\n")
        return EXIT_ARGV
    forget_unreadable_headers()
    code = _run(args, cfg, stdout=stdout, stderr=stderr)
    # Here and not in each subcommand, so that a new one cannot forget it, and
    # a miss gets it too: a broken projects.yaml is why an alias stops resolving.
    if warn := _warnings_text(_warnings(args, cfg), cfg):
        stdout.flush()
        stderr.write(warn)
    return code


def _run(args: argparse.Namespace, cfg: Config, *, stdout: TextIO, stderr: TextIO) -> int:
    """One subcommand that reads transcripts. Each ``--json`` payload carries ``_warnings``."""
    try:
        if args.command == "coverage":
            cov = run_coverage(config=cfg, lanes=("main", "subagent"), sample=args.sample)
            _print_coverage(cov, stdout, args.json, worst=args.worst,
                            ceiling=blessed_ceiling(cfg.state_dir),
                            warnings=_warnings(args, cfg))
            if cov.main.parsed == 0:
                # The main sessions only: agent files beside transcripts nobody
                # can read are no pass.
                stdout.flush()
                stderr.write(f"WARN no main-lane transcript parsed: "
                             f"0 of {cov.main.seen:,} seen\n")
                return EXIT_NOTHING_READ
            return EXIT_OK

        if args.command == "sessions":
            session_rows = list(run_sessions(
                args.project, slug=args.slug, config=cfg, include_orphans=args.orphans,
            ))
            if args.json:
                stdout.write(json.dumps({"schema": "tallyhouse-sessions/v1", "rows": [
                    {"session_id": s.session_id, "path": str(s.path), "slug": s.slug,
                     "project": s.project, "size_bytes": s.size_bytes, "mtime": s.mtime,
                     "orphan": s.orphan}
                    for s in session_rows
                ], **_skipped_json(cfg),
                    "warnings": _warnings(args, cfg)}, indent=2) + "\n")
            else:
                stdout.writelines(
                    f"{s.session_id[:8]}  {s.project:<24s} {s.slug}{'  ORPHAN' if s.orphan else ''}\n"
                    for s in session_rows
                )
                _session_warn(cfg, stdout, stderr)
            return EXIT_OK

        if args.command == "projects":
            project_rows = fold.projects(config=cfg)
            unlisted = fold.unlisted_folders(config=cfg)
            links = fold.broken_links(config=cfg)
            if args.json:
                stdout.write(json.dumps({"schema": "tallyhouse-projects/v1", "rows": [
                    {"name": p.name, "slugs": list(p.slugs), "aliases": list(p.aliases),
                     "declared": p.declared, "portfolio": p.portfolio,
                     "session_count": p.session_count}
                    for p in project_rows
                ], "unlisted_folders": [str(p) for p in unlisted],
                    "broken_links": [str(p) for p in links],
                    "warnings": _warnings(args, cfg)}, indent=2) + "\n")
            else:
                for p in project_rows:
                    flag = "declared" if p.declared else "undeclared"
                    stdout.write(f"{p.name:<28s} {p.session_count:5d} sessions  ({flag})\n")
                stdout.flush()
                stderr.write(_unlisted_warn(unlisted, cfg.projects_dir))
                stderr.write(_links_warn(links, cfg.projects_dir))
            return EXIT_OK

        if args.command == "canonical":
            can = fold.canonical(args.name, config=cfg)
            if can is None:
                fold.projects(config=cfg)       # NoCorpus when nothing was there to resolve
            # Either may belong to this project: then the slugs and the count
            # are short, or it is why the name did not resolve.
            unlisted = fold.unlisted_folders(config=cfg)
            links = fold.broken_links(config=cfg)
            if can is None:
                stderr.write(f"no project resolves from {args.name!r}\n")
                stderr.write(_unlisted_warn(unlisted, cfg.projects_dir))
                stderr.write(_links_warn(links, cfg.projects_dir))
                return EXIT_ARGV
            if args.json:
                stdout.write(json.dumps({
                    "schema": "tallyhouse-canonical/v1",
                    "name": can.name, "slugs": list(can.slugs), "aliases": list(can.aliases),
                    "cwds": list(can.cwds), "declared": can.declared, "portfolio": can.portfolio,
                    "session_count": can.session_count, "resolution": can.resolution,
                    "unlisted_folders": [str(p) for p in unlisted],
                    "broken_links": [str(p) for p in links],
                    "warnings": _warnings(args, cfg),
                }, indent=2) + "\n")
            else:
                stdout.write(f"{can.name}\n  slugs: {', '.join(can.slugs)}\n"
                              f"  sessions: {can.session_count}\n")
                stdout.flush()
                stderr.write(_unlisted_warn(unlisted, cfg.projects_dir))
                stderr.write(_links_warn(links, cfg.projects_dir))
            return EXIT_OK

        if args.command == "records":
            from .accessors import records as records_call
            record_unlisted(cfg, ())   # a path names one file: no listing, no WARN
            _session_ceiling_band(args.session, cfg, machine=args.json,
                                  stdout=stdout, stderr=stderr)
            orphan = _orphan_note(args.session, cfg, stderr)
            record_rows = records_call(
                args.session, config=cfg, subagent_lanes=args.subagent_lanes)
            if args.json:
                stdout.write(json.dumps({"schema": "tallyhouse-records/v1", "rows": [
                    {"index": rec.index, "type": rec.type,
                     "voice": rec.voice.value if rec.voice else None,
                     "lane": rec.lane.value, "text": rec.text[:200],
                     # The text is cut to 200 characters here; `text_chars` is
                     # its real length.
                     "text_chars": len(rec.text),
                     "text_truncated": len(rec.text) > 200,
                     # The API's rewording of what Claude said, not exact
                     # words: never merged into `text`.
                     "note": rec.note[:200],
                     "note_chars": len(rec.note),
                     "note_truncated": len(rec.note) > 200,
                     "tool_names": list(rec.tool_names),
                     # Prompts are not cut.
                     "ask_user_questions": [
                         {"text": q.text, "header": q.header, "options": list(q.options)}
                         for q in rec.ask_user_questions],
                     "spawn_prompts": [
                         {"tool_name": sp.tool_name, "prompt": sp.prompt}
                         for sp in rec.spawn_prompts]}
                    for rec in record_rows
                ], "orphan": orphan, **_skipped_json(cfg),
                    "warnings": _warnings(args, cfg)}, indent=2) + "\n")
            else:
                for rec in record_rows:
                    v = rec.voice.value if rec.voice else "-"
                    tags = ""
                    nq, ns, nn = (
                        len(rec.ask_user_questions), len(rec.spawn_prompts), len(rec.note))
                    if nq or ns or nn:
                        tags = " [" + " ".join(
                            t for t in (f"ask:{nq}" if nq else "", f"spawn:{ns}" if ns else "",
                                        f"note:{nn}" if nn else "")
                            if t) + "]"
                    stdout.write(
                        f"{rec.index:4d}  {v:<10s} {rec.type:<10s} {rec.text[:80]!r}{tags}\n")
            _session_warn(cfg, stdout, stderr)
            return EXIT_OK       # an orphan's records can still be its agent lane

        if args.command == "pauses":
            from .accessors import _stretches
            record_unlisted(cfg, ())   # a path names one file: no listing, no WARN
            _session_ceiling_band(args.session, cfg, machine=args.json or args.commands,
                                  stdout=stdout, stderr=stderr)
            orphan = _orphan_note(args.session, cfg, stderr)
            before, pause_rows = _stretches(args.session, cfg)
            shown = [*([before] if before else []), *pause_rows]
            unlisted_cmds = sum(p.notes_with_commands for p in shown)
            if args.commands:
                stdout.writelines(f"{cmd}\n" for p in shown for cmd in p.commands)
                if unlisted_cmds:       # a short list must say it is short
                    stdout.flush()
                    stderr.write(f"NOTE {_notes_hold(unlisted_cmds)}. To read "
                                 f"{'it' if unlisted_cmds == 1 else 'them'}: "
                                 f"{_condense_line(args)}\n")
                _session_warn(cfg, stdout, stderr)
                return EXIT_ORPHAN if orphan else EXIT_OK
            if args.json:
                stdout.write(json.dumps({"schema": "tallyhouse-pauses/v1", "rows": [
                    _pause_json(p) for p in pause_rows
                ], "preamble": _pause_json(before) if before else None,   # not one of `rows`
                    "orphan": orphan, **_skipped_json(cfg),
                    "warnings": _warnings(args, cfg)}, indent=2) + "\n")
            else:
                for pr in shown:
                    what = f"{pr.state:<11s} {pr.origin:<5s}" if pr.index else \
                        "before the first prompt "
                    stdout.write(
                        f"{pr.index:3d}  {what} "
                        f"cmds={len(pr.commands)} next={len(pr.next_steps)}  "
                        f"{pr.headline[:70]!r}\n")
                    stdout.writelines(f"       $ {cmd}\n" for cmd in pr.commands)
                    if pr.notes_with_commands:
                        at = str(pr.index or 1)     # condense shows it with pause 1
                        stdout.write(f"       ~ {_notes_hold(pr.notes_with_commands)}: "
                                     f"{_condense_line(args, '--window', at, at)}\n")
                    stdout.writelines(f"       > {step}\n" for step in pr.next_steps)
            _session_warn(cfg, stdout, stderr)
            return EXIT_ORPHAN if orphan else EXIT_OK

        if args.command == "subagents":
            from .accessors import subagents as subagents_call
            record_unlisted(cfg, ())   # a path names one file: no listing, no WARN
            damaged: list[SidecarDamage] = []
            agent_rows = list(subagents_call(args.session, config=cfg, ondamage=damaged.append))
            if args.json:
                stdout.write(json.dumps({"schema": "tallyhouse-subagents/v1", "rows": [
                    {"agent_id": a.agent_id, "name": a.name, "description": a.description,
                     "agent_type": a.agent_type, "model": a.model, "branch": a.branch,
                     "workflow": a.workflow, "lane": a.lane,
                     "status": a.status, "incomplete": a.incomplete, "records": a.records,
                     "unparsable_lines": a.unparsable_lines, "meta_corrupt": a.meta_corrupt,
                     "headline": a.headline, "commands": a.commands, "paths": a.paths,
                     "refs": a.refs, "next_steps": a.next_steps,
                     "run": None if a.run is None else {
                         "run_id": a.run.run_id, "workflow_name": a.run.workflow_name,
                         "status": a.run.status, "agent_count": a.run.agent_count,
                         "duration_ms": a.run.duration_ms,
                         "total_tokens": a.run.total_tokens,
                         "total_tool_calls": a.run.total_tool_calls}}
                    for a in agent_rows
                ], "damaged_files": _damage_json(damaged), **_skipped_json(cfg),
                    "warnings": _warnings(args, cfg)}, indent=2) + "\n")
            else:
                for a in agent_rows:
                    label = a.name or a.agent_id[:12]
                    flags = (("  [corrupt .meta.json]" if a.meta_corrupt else "")
                             + (f"  [{_plural(a.unparsable_lines, 'unparsable line')}]"
                                if a.unparsable_lines else ""))
                    stdout.write(
                        f"{a.status:<18s} {a.lane:<10s} {label:<28s} "
                        f"cmds={len(a.commands)}  {a.headline[:60]!r}{flags}\n")
            stdout.flush()
            stderr.write(_damage_warn(damaged))
            _session_warn(cfg, stdout, stderr)
            return EXIT_OK

        if args.command == "answers":
            from .accessors import answered_questions
            record_unlisted(cfg, ())   # a path names one file: no listing, no WARN
            _session_ceiling_band(args.session, cfg, machine=args.json,
                                  stdout=stdout, stderr=stderr)
            orphan = _orphan_note(args.session, cfg, stderr)
            answer_rows = list(answered_questions(args.session, config=cfg, notes_only=True))
            posed = _questions_posed(args.session, cfg)
            if args.json:
                stdout.write(json.dumps({"schema": "tallyhouse-answers/v1",
                                         "questions_posed": posed, "rows": [
                    {"record_index": aq.record_index, "question": aq.question,
                     "answer": aq.answer, "tool_use_id": aq.tool_use_id,
                     # True: the call's input already carried the answers, so
                     # this may not be the user's own choice.
                     "prefilled": aq.prefilled,
                     # What the user typed beside the options; alone when
                     # `answer` is empty.
                     "notes": aq.notes}
                    for aq in answer_rows
                ], "orphan": orphan, **_skipped_json(cfg),
                    "warnings": _warnings(args, cfg)}, indent=2) + "\n")
            elif not orphan:      # "0 answers" would say the session was read
                stdout.writelines(
                    f"#{aq.record_index:<5d} {'[prefilled] ' if aq.prefilled else ''}"
                    f"{aq.question}\n       = {aq.answer or '(no option selected)'}\n"
                    + (f"       + note: {aq.notes}\n" if aq.notes.strip() else "")
                    for aq in answer_rows)
                prefilled = sum(aq.prefilled for aq in answer_rows)
                unselected = sum(not aq.answer for aq in answer_rows)
                stdout.flush()
                stderr.write(f"# {_plural(len(answer_rows), 'answer')} · "
                             f"{_plural(posed, 'question')} posed"
                             + (f" · {prefilled} prefilled (the call already carried an answer)"
                                if prefilled else "")
                             + (f" · {unselected} with a note only" if unselected else "") + "\n")
            _session_warn(cfg, stdout, stderr)
            return EXIT_ORPHAN if orphan else EXIT_OK

        if args.command == "grep":
            return _grep(args, cfg, stdout=stdout, stderr=stderr)

        if args.command == "condense":
            from dataclasses import asdict

            from .condense import condense as condense_call
            record_unlisted(cfg, ())   # a path names one file: no listing, no WARN
            _session_ceiling_band(args.session, cfg, machine=args.json,
                                  stdout=stdout, stderr=stderr)
            damaged = []
            con_res = condense_call(
                args.session, config=cfg, budget_chars=args.budget_chars,
                window=tuple(args.window) if args.window else None,
                assistant_trunc=args.assistant_trunc, assistant=args.assistant,
                injected=args.injected, subagents=args.subagents,
                ondamage=damaged.append,
            )
            if args.json:
                stdout.write(json.dumps({
                    "schema": "tallyhouse-condense/v1",
                    "session_id": con_res.session_id, "orphan": con_res.orphan,
                    "title": con_res.title,
                    "started_at": con_res.started_at, "ended_at": con_res.ended_at,
                    "chars": con_res.chars, "natural_chars": con_res.natural_chars,
                    "est_tokens": con_res.est_tokens, "human_chars": con_res.human_chars,
                    "pauses": con_res.pauses, "agents": con_res.agents,
                    "tool_errors": con_res.tool_errors,
                    "truncated": con_res.truncated, "drop_stage": con_res.drop_stage,
                    "census": {k: asdict(v) for k, v in con_res.census.items()},
                    "runs": asdict(con_res.runs),
                    "notes": asdict(con_res.notes),
                    "notes_without_text": con_res.notes_without_text,
                    "text": con_res.text,
                    "damaged_files": _damage_json(damaged),
                    **_skipped_json(cfg),
                    "warnings": _warnings(args, cfg),
                }, indent=2) + "\n")
            else:
                stdout.write(con_res.text + "\n")
            stdout.flush()
            stderr.write(_damage_warn(damaged))
            _session_warn(cfg, stdout, stderr)
            return EXIT_OK

        if args.command == "census":
            from .census import census as census_call
            from .errors import EXIT_DRIFT
            cen_res = census_call(config=cfg, sample=args.sample)
            if args.json:
                stdout.write(json.dumps({
                    "schema": "tallyhouse-census/v1",
                    "scanned": cen_res.scanned,
                    "unknown_types": cen_res.unknown_types,
                    "above_ceiling": cen_res.above_ceiling,
                    "observed_version": cen_res.observed_version,
                    "ceiling_in_force": cen_res.ceiling_in_force,
                    "sample": cen_res.sample,
                    "unknown_origin_kinds": cen_res.unknown_origin_kinds,
                    "unplaced_thinking": cen_res.unplaced_thinking,
                    "drift": cen_res.drift,
                    # `drift: false` is a verdict only while `nothing_parsed`
                    # is false.
                    "seen": cen_res.seen,
                    "parsed": cen_res.parsed,
                    "nothing_parsed": cen_res.nothing_parsed,
                    "unreadable": [
                        {"path": str(p), "error": why} for p, why in cen_res.unreadable],
                    "unlisted_folders": [str(p) for p in cen_res.unlisted_folders],
                    "warnings": _warnings(args, cfg),
                }, indent=2) + "\n")
            else:
                stdout.write(
                    f"census: {cen_res.scanned} transcripts · ceiling {cen_res.ceiling_in_force}"
                    f" · observed {cen_res.observed_version or '?'}"
                    f" · {cen_res.parsed:,} of {cen_res.seen:,} parsed"
                    + (f" · sampled parse ({cen_res.sample})" if cen_res.sample else "")
                    + "\n")
                stdout.writelines(
                    f"DRIFT unknown record type {t!r} ×{n}\n"
                    for t, n in sorted(cen_res.unknown_types.items()))
                stdout.writelines(
                    f"DRIFT unknown queued_command origin.kind {k!r} ×{n} (possibly a message of "
                    f"yours that is not counted as yours)\n"
                    for k, n in sorted(cen_res.unknown_origin_kinds.items()))
                if cen_res.unplaced_thinking:
                    stdout.write(
                        f"DRIFT {_plural(cen_res.unplaced_thinking, 'thinking block')} with "
                        f"text of no known kind (progress notes may go unseen)\n")
                if cen_res.unknown_types or cen_res.unknown_origin_kinds or cen_res.unplaced_thinking:
                    stdout.write(_PLEASE_REPORT)
                if cen_res.above_ceiling:
                    grouped = "  ".join(
                        f"{v}×{n}" for v, n in cen_res.above_ceiling.items())
                    stdout.write(f"DRIFT above ceiling: {grouped}\n")
                if not cen_res.drift:       # drift is a verdict, whatever parsed
                    stdout.write(
                        "NOTHING PARSED: no transcript could be read and parsed, so "
                        "your transcripts were not judged\n" if cen_res.nothing_parsed else
                        "no drift: the shipped constants still describe your transcripts\n")
                stdout.write(_unlisted_warn(cen_res.unlisted_folders, cfg.projects_dir))
            if cen_res.unreadable:
                stdout.flush()
                stderr.write(f"WARN {_plural(len(cen_res.unreadable), 'transcript')} could not "
                             f"be read, so the verdict does not cover "
                             f"{'it' if len(cen_res.unreadable) == 1 else 'them'}:\n")
                stderr.writelines(f"  {p}  {why}\n" for p, why in cen_res.unreadable)
            if cen_res.drift:
                return EXIT_DRIFT
            return EXIT_NOTHING_READ if cen_res.nothing_parsed else EXIT_OK

    except TallyhouseError as exc:
        stderr.write(f"{exc}\n")
        if getattr(exc, "hint", ""):
            stderr.write(f"{exc.hint}\n")
        return exc.exit_code
    except OSError as exc:
        if exc.filename is None:        # not a file: a closed stdout, a full disk
            raise
        stderr.write(f"cannot read {os.fsdecode(exc.filename)}: {exc.strerror}\n")
        return EXIT_NOTHING_READ

    return EXIT_ARGV


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
