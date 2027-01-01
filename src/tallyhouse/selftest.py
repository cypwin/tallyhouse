"""The self-test: invented transcripts with known answers.

``_fixtures/transcripts/`` (shipped as package data) holds invented transcripts
with the record shapes of real ones, and ``expectations.json`` pins what the
classifier must say about each one. A rule that changes behaviour changes a
pinned number, and the selftest names the exact key that moved.
``check(directory)`` does the same for transcripts of your own.

One function computes both the pinned and the actual facts.

The transcripts:

* ``09`` CLI 2.1.302: the api-request trio, agent-color, continued-in, and a
  message typed while Claude works, with its queue/blob copies and an interrupt
  re-delivery. Pins ``voice_census``, so the rule for such messages cannot be
  reverted silently.
* ``10`` CLI 2.1.350: five record types that ``09`` does not hold, a session that
  moves into a worktree, and a subagent report handed back as a peer message
  (never human).
* ``11`` CLI 2.1.354: the same types at the version the ceiling
  rests on, plus the shapes 2.1.350 does not write (``wireToolInputs``, a Stop
  hook's ``hookFeedback``).
* ``12`` CLI 2.1.354 with Opus 5.6: what Claude says between tool
  calls, stored as reworded progress notes in ``thinking`` blocks beside empty
  reasoning. Two of the notes mention a command and a ``»next:`` marker, which must
  not be lifted as real. Pins ``notes``, so hiding them again fails here.
* ``13`` CLI 2.1.354: a tool call the user refused, kept in
  ``declined-call`` records and repeated in an ``api-request-blob`` copy, then a
  prompt that opens with a paste. Pins ``tool_errors``: the copy is no second
  error, and the paste is no unknown envelope.
* ``14`` the older shapes in one file: no ``promptSource``, command envelopes and
  a teammate's message as plain user records, one agent file. Without it an
  installed copy would not notice the teammate or the envelope rule breaking.
"""
from __future__ import annotations

import binascii
import collections
import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from . import boundary
from . import voice as _voice
from .config import Config
from .records import load as _load_transcript
from .records import version_parts as _version_parts
from .subagents import collect as _collect_agents
from .subagents import read_runs as _read_runs

MANIFEST_NAME = "expectations.json"
MANIFEST_SCHEMA = "tallyhouse-fixtures/v1"


def fixtures_dir() -> Path:
    """The shipped ``_fixtures/transcripts`` directory, found the same way in a
    checkout and in an installed copy (:mod:`importlib.resources`, else beside
    this file). A missing or corrupt manifest inside it is reported by
    :func:`check` (``FileNotFoundError`` / schema mismatch), not here.
    """
    try:
        anchor = resources.files("tallyhouse") / "_fixtures" / "transcripts"
        if anchor.is_dir():
            return Path(str(anchor))
    except (ModuleNotFoundError, FileNotFoundError, TypeError):
        pass
    return Path(__file__).resolve().parent / "_fixtures" / "transcripts"


def facts(path: Path) -> dict[str, Any]:
    """Everything a fixture pins: counts and classifications, never prose.

    Deliberately excludes verbatim text. A fixture that pinned prose would
    fail on every wording change in a renderer and still miss a change in the
    classifier, which it exists to catch.
    """
    t = _load_transcript(path)
    trust = t.boundary_rule == "promptSource"
    pauses = boundary.segment(t.records, trust_prompt_source=trust)
    agents = _collect_agents(path)
    thinking = [part for r in t.records for part in boundary.thinking_parts(r)]
    return {
        "records": len(t.records),
        "unparsable_lines": t.unparsable_lines,
        "version": t.version,
        "boundary_rule": t.boundary_rule,
        "session_origin": t.session_origin,
        "has_assistant_records": t.has_assistant_records,
        "unknown_types": sorted(t.unknown_types or []),
        "pauses": len(pauses),
        "pause_states": [p.state for p in pauses],
        "pause_origins": [p.origin for p in pauses],
        "trigger_kinds": [p.trigger_kind for p in pauses],
        "trigger_census": dict(sorted(
            boundary.trigger_census(t.records, trust_prompt_source=trust).items())),
        "tag_shaped_human_prompts": boundary.tag_shaped_human_prompts(
            t.records, trust_prompt_source=trust),
        "commands": sum(len(p.commands) for p in pauses),
        "record_types": dict(sorted(
            collections.Counter(r.get("type") for r in t.records).items())),
        "subagent_reports": len(agents),
        "workflow_runs": len(_read_runs(path)),
        # Main-lane voice counts, the same numbers ``voice_census()`` returns.
        # A transcript pins only the keys it lists.
        "voice_census": _voice.voice_census(t.records, trust_prompt_source=trust),
        # Main-lane progress notes.
        "notes": sum(k == boundary.NOTE and bool(x.strip()) for k, x in thinking),
        "notes_without_text": sum(k == boundary.NOTE and not x.strip() for k, x in thinking),
        "unplaced_thinking": sum(k == boundary.UNPLACED for k, _ in thinking),
        # Failed tool results, copies left out.
        "tool_errors": sum(p.tool_errors for p in pauses),
    }


@dataclass
class FixtureResult:
    """One fixture's verdict, with the exact keys that moved."""

    name: str
    ok: bool = True
    missing: bool = False
    error: str = ""
    diffs: list[tuple[str, Any, Any]] = field(default_factory=list)
    summary: str = ""


def check(directory: Path | None = None) -> tuple[list[FixtureResult], str | None]:
    """Run every fixture in the manifest. Returns (results, highest_version).

    ``highest_version`` is the newest CLI version among fixtures that PASSED —
    the only version the parser can honestly claim to be validated against.

    Raises ``ValueError`` for a manifest of another schema or one that lists
    no fixtures: a run over nothing proves nothing. An entry that pins
    nothing fails for the same reason.
    """
    directory = directory or fixtures_dir()
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(
            f"{manifest_path}: schema {manifest.get('schema')!r}, "
            f"expected {MANIFEST_SCHEMA!r}")

    entries = manifest.get("fixtures")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{manifest_path}: lists no fixtures, so nothing was checked")

    results: list[FixtureResult] = []
    passing_versions: list[str] = []

    for entry in entries:
        name = entry["file"]
        path = directory / name
        result = FixtureResult(name=name)

        if not path.is_file():
            result.ok, result.missing = False, True
            result.summary = "fixture file is missing"
            results.append(result)
            continue

        try:
            actual = facts(path)
        except Exception as exc:  # noqa: BLE001 — a parse crash IS the finding
            result.ok = False
            result.error = f"{type(exc).__name__}: {exc}"
            result.summary = "raised while parsing"
            results.append(result)
            continue

        expected = entry.get("expect")
        if not isinstance(expected, dict) or not expected:
            result.ok = False
            result.error = "the manifest entry has no `expect` facts, so nothing was compared"
            expected = {}
        for key in sorted(expected):
            if key not in actual or actual[key] != expected[key]:
                result.ok = False
                result.diffs.append((key, expected[key], actual.get(key)))

        result.summary = (
            f"{actual['pauses']:2d} pauses  rule={actual['boundary_rule']:<12s} "
            f"v{actual['version'] or '?'}  cmds={actual['commands']}  "
            f"agents={actual['subagent_reports']}")
        if result.ok and actual.get("version"):
            passing_versions.append(actual["version"])
        results.append(result)

    highest = max(passing_versions, key=_version_parts, default=None)
    return results, highest


# ── a second reader for the accessors ────────────────────────────────────────
#
# :func:`accessor_parity` compares the public accessors
# (``Record.ask_user_questions`` / ``Record.spawn_prompts`` /
# ``answered_questions``) with a plain walk over the raw records, written on
# purpose without their helpers, so that one bug can't hide in both. For answers
# it also reads another source: the display text of the result instead of the
# stored ``toolUseResult.answers``.

# What the CLI writes straight after an answer's closing quote, besides the next
# question: a preview, a note (``user notes:`` in CLI 2.1.87), or the sentence
# that ends the page.
_ORACLE_AFTER_ANSWER = (
    '" selected preview:', '" notes: ', '" user notes: ', '". You can now continue', '". Read the answers')


def _oracle_blocks(rec: dict) -> list[dict]:
    """The content blocks of a record, minus calls that are a copy: only an
    ``assistant`` record makes one, an ``api-request-blob`` record repeats it."""
    content = rec.get("message", {}).get("content")
    if not isinstance(content, list):
        return []
    speaks = rec.get("type") == "assistant"
    return [b for b in content
            if isinstance(b, dict) and (speaks or b.get("type") != "tool_use")]


def _oracle_questions(rec: dict) -> list[tuple[str, str, tuple[str, ...], bool]]:
    out: list[tuple[str, str, tuple[str, ...], bool]] = []
    for b in _oracle_blocks(rec):
        if b.get("type") != "tool_use" or b.get("name") != "AskUserQuestion":
            continue
        for q in (b.get("input") or {}).get("questions") or []:
            if not isinstance(q, dict):
                continue
            text = q.get("question") or ""
            if not text.strip():
                continue
            labels = tuple(
                o.get("label", "") for o in (q.get("options") or []) if isinstance(o, dict))
            out.append((text, q.get("header") or "", labels, bool(q.get("multiSelect"))))
    return out


def _oracle_spawns(rec: dict) -> list[tuple[str, str, str, str]]:
    out: list[tuple[str, str, str, str]] = []
    for b in _oracle_blocks(rec):
        if b.get("type") != "tool_use" or b.get("name") not in ("Agent", "Task"):
            continue
        data = b.get("input") or {}
        prompt = data.get("prompt") or ""
        if not prompt.strip():
            continue
        out.append((b.get("name", ""), prompt,
                    data.get("subagent_type") or "", data.get("description") or ""))
    return out


def _oracle_result_text(block: dict) -> str:
    content = block.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content
                       if isinstance(c, dict) and c.get("type") == "text")
    return ""


def _oracle_page(text: str, asked: list[str]) -> list[tuple[str, str, str | None]]:
    """(question, answer, note) for each question of one page, cut out of the
    display text at the fixed strings around them. ``str.find`` only: a quote is
    never a boundary. ``answer`` is empty where no option was selected, ``note``
    is ``None`` where the text cannot tell: a preview stands before it, and a
    preview may hold the words `` notes: `` itself."""
    starts = sorted((at, q) for q in asked if (at := text.find(f'"{q}"=')) >= 0)
    stops = [*_ORACLE_AFTER_ANSWER, *(f'{gap}"{q}"=' for q in asked for gap in ('", ', '" '))]
    out: list[tuple[str, str, str | None]] = []
    for n, (at, q) in enumerate(starts):
        begin = at + len(q) + 3
        answer = ""
        if text[begin:begin + 1] == '"':
            ends = [end for stop in stops if (end := text.find(stop, begin + 1)) >= 0]
            answer = text[begin + 1:min(ends, default=text.rfind('"'))]
        # The question's own stretch: to the next one, or to the closing sentence.
        close = max(text.rfind(". You can now continue"), text.rfind(". Read the answers"))
        end = starts[n + 1][0] - 2 if n + 1 < len(starts) else close if close >= 0 else len(text)
        after = text[begin + len(answer):end]
        note = None if " selected preview:" in after else after.partition(" notes: ")[2]
        out.append((q, answer, note))
    return out


def _oracle_answers(raw_records: list[dict]) -> list[tuple[str, str, str | None, int]]:
    """(question, answer, note, 1-based asking-record index), file order; a
    question answered with a note alone included. ``note`` is ``None`` where it
    is not to be compared: see :func:`_oracle_page`, and a record without
    ``toolUseResult`` stores none."""
    out: list[tuple[str, str, str | None, int]] = []
    for i, rec in enumerate(raw_records):
        for b in _oracle_blocks(rec):
            if b.get("type") != "tool_use" or b.get("name") != "AskUserQuestion":
                continue
            tool_use_id = b.get("id")
            if tool_use_id is None:
                continue
            results = [
                (later.get("type") == "api-request-blob", rb,
                 isinstance(later.get("toolUseResult"), dict))
                for later in raw_records[i + 1:] for rb in _oracle_blocks(later)
                if rb.get("type") == "tool_result" and rb.get("tool_use_id") == tool_use_id]
            if not results:
                continue
            _, result, stored = min(results, key=lambda row: row[0])     # a copy comes last
            if result.get("is_error"):
                continue
            asked = [text for text, *_ in _oracle_questions(
                {"type": "assistant", "message": {"content": [b]}})]
            out.extend((q, a, note if stored else None, i + 1)
                       for q, a, note in _oracle_page(_oracle_result_text(result), asked)
                       if a.strip() or (stored and note and note.strip()))
    return out


def _oracle_notes(rec: dict) -> list[str]:
    """The progress notes of one raw record, found the long way round: the
    whole signature is decoded and searched, where ``boundary`` reads only its
    first bytes, and nothing is asked about reasoning or CLI versions."""
    if rec.get("type") != "assistant":
        return []
    out: list[str] = []
    for b in _oracle_blocks(rec):
        text = b.get("thinking")
        if b.get("type") != "thinking" or not isinstance(text, str) or not text.strip():
            continue
        sig = b.get("signature")
        try:
            raw = binascii.a2b_base64(sig + "==") if isinstance(sig, str) else b""
        except ValueError:
            raw = b""
        if rec.get("thinkingDisplay") == "updates" or b"\tnarration" in raw:
            out.append(text.rstrip())
    return out


@dataclass
class ParityReport:
    """One transcript's accessor-vs-oracle diff, with the totals compared.
    ``mismatches`` entries are ``(kind, detail)`` — empty means the
    accessors and the naive raw walk told the same story."""

    path: Path
    questions: int = 0
    answers: int = 0
    spawn_prompts: int = 0
    mismatches: list[tuple[str, str]] = field(default_factory=list)
    notes: int = 0

    @property
    def ok(self) -> bool:
        return not self.mismatches


def accessor_parity(path: Path, *, config: Config | None = None) -> ParityReport:
    """Diff the public tool-payload accessors against the naive raw walk.

    ``path`` is a main-lane transcript ``.jsonl``. Returns a
    :class:`ParityReport`; ``report.ok`` is the verdict. ``config`` is threaded to
    the session-level accessors (default config when ``None``).
    """
    from .accessors import answered_questions as _aq
    from .accessors import records as _records

    report = ParityReport(path=path)
    raw = _load_transcript(path).records

    # One pass: records() is a generator that re-parses per iteration, so
    # collecting questions and spawns in the same loop halves the parse cost.
    acc_q: list[tuple[str, str, tuple[str, ...], bool]] = []
    acc_s: list[tuple[str, str, str, str]] = []
    acc_n: list[str] = []
    for rec in _records(path, config=config):
        if rec.note:
            acc_n.append(rec.note)
        acc_q.extend(
            (q.text, q.header, q.options, q.multi_select) for q in rec.ask_user_questions)
        acc_s.extend(
            (sp.tool_name, sp.prompt, sp.subagent_type, sp.description)
            for sp in rec.spawn_prompts)
    acc_a = [(a.question, a.answer, a.notes, a.record_index)
             for a in _aq(path, config=config, notes_only=True)]

    ora_q = [q for rec in raw for q in _oracle_questions(rec)]
    ora_s = [s for rec in raw for s in _oracle_spawns(rec)]
    ora_a = _oracle_answers(raw)
    # Where the text cannot tell the note, the accessor's is not questioned.
    if len(acc_a) == len(ora_a):
        ora_a = [(q, a, acc[2] if note is None else note, i)
                 for acc, (q, a, note, i) in zip(acc_a, ora_a)]
    ora_n = ["\n".join(notes) for rec in raw if (notes := _oracle_notes(rec))]

    for kind, acc, ora in (
        ("questions", acc_q, ora_q),
        ("spawn_prompts", acc_s, ora_s),
        ("answers", acc_a, ora_a),
        ("notes", acc_n, ora_n),
    ):
        if acc != ora:
            first = next(
                (f"index {i}: accessor {a!r} vs oracle {o!r}"
                 for i, (a, o) in enumerate(zip(acc, ora)) if a != o),
                f"length {len(acc)} vs {len(ora)}",
            )
            report.mismatches.append((kind, first))

    report.questions = len(ora_q)
    report.answers = sum(bool(answer.strip()) for _q, answer, _note, _i in ora_a)
    report.spawn_prompts = len(ora_s)
    report.notes = len(ora_n)
    return report
