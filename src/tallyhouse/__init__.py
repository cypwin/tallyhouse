"""tallyhouse — read Claude Code session transcripts: pointers and verbatim
spans only.

**It returns pointers and exact text only.** No summaries, no model calls. Voice
classification is STRUCTURAL — it reads record fields.

This module is THE PUBLIC SURFACE. It exports the public calls, every
dataclass, the two lane enums, :class:`Voice`, and the error/exit-code
names. Nothing else is API — reach into ``tallyhouse.records`` /
``tallyhouse.boundary`` / etc. directly only if you accept that those modules
can change shape in any release.

Alongside the calls, the **tool-payload accessors** surface the facts that
live in a record's raw content blocks rather than its ``text``, so your code
never parses ``Record.raw`` for a payload the package already understands:
:attr:`Record.ask_user_questions`, :attr:`Record.spawn_prompts`,
:attr:`Record.tool_results`, :attr:`Record.tool_calls` (each tool call), and the
session-level :func:`answered_questions`
(question paired with the user's verbatim answer). :func:`preamble` sits beside
:func:`pauses`: what Claude did before the first of them.

:func:`tool_trace` gives every tool call with its result, across every lane, and
:attr:`Record.thinking` holds the model's reasoning, never shown by
``condense()`` or ``grep()``. Together they show what each agent was asked, did
and got back. :attr:`Record.note` is what Claude told the user between tool
calls when the API stored a rewrite of it: shown by ``grep()`` and
``condense()``, always labelled as reworded.

:func:`condense` renders one session as verbatim spans and
structural pointers under an optional char budget. Like :func:`subagents`, it also reads an ORPHAN
directory (``subagents/`` with no parent ``.jsonl``).

:func:`grep` answers "have we discussed X?": the caller's
regex over every session's records, ``Voice.HUMAN`` by default, each hit a
verbatim span plus pointers, and a tally of what was searched so an empty
answer can be judged.

The **identity resolvers** are public too: :func:`project_for` (cwd → declared
project name), :func:`known_projects` / :func:`portfolio_projects` (the roster),
and :func:`accepted_names` / :func:`canonical_name` (the alias fold across
renames).

Three **structural signals** sit beside the calls, so your code can scope
its own text patterns to ``Voice.HUMAN`` instead of everything the CLI wrote:
:func:`tool_errors` (``is_error`` tool results, both lanes),
:func:`trigger_census` (main-lane records per ``trigger_kind``; ``interrupted``
is how often the user interrupted) and :func:`voice_census` (records per
:class:`Voice`; the main lane, unless ``subagent_lanes=True``).
Each is a field read; none reads text for meaning.

**The order of the imports matters (last import wins).** Five public calls —
``records``, ``coverage``, ``sessions``, ``subagents``, ``config`` — share
their name with the submodule that implements them; ``condense`` is a sixth
and ``census`` a seventh. Importing a submodule binds its name on the package;
the ``from``-import of the callable below must therefore come AFTER any import
of the module of the same name, so the callable wins the package attribute.
``condense`` and ``census`` are imported from their modules directly, which
binds the callables last. ``tests/test_public_api.py`` pins this for every
colliding name.

**Two lane enums, deliberately.** They are
different concepts and are exported under different names so a caller has
to say which one it means:

* :class:`VoiceLane` (``tallyhouse.voice.Lane``) — MAIN / SIDECHAIN — says
  whether a record belongs to the session itself or to an agent: it was read
  from an agent's file, or the main transcript marks it as an agent's.
* :class:`ScanLane` (``tallyhouse.coverage.ScanLane``) — MAIN / SUBAGENT —
  says which SCAN PARTITION a file was counted in.

The bare name ``Lane`` is deliberately NOT exported: it would resolve to one
of the two while reading as if it meant either. Both are ``str`` enums whose
``MAIN`` members share the value ``"main"``, so ``==`` between them is True
and they hash-collide — **compare lanes with ``is``, never ``==``**.
``tests/test_public_api.py`` checks all of this.
"""
from __future__ import annotations

from .accessors import (
    AgentRun,
    AnsweredQuestion,
    Question,
    Record,
    SpawnPrompt,
    ToolCall,
    ToolEvent,
    ToolResult,
    answered_questions,
    is_orphan,
    pauses,
    preamble,
    records,
    subagents,
    tool_errors,
    tool_trace,
    trigger_census,
    voice_census,
)
from .boundary import Pause
from .census import Census
from .census import census as census
from .condense import Condensed, Tally
from .condense import condense as condense
from .config import Config, config
from .coverage import Coverage, LaneCoverage, ParseFailure, ScanLane, SlugCoverage
from .coverage import coverage as coverage
from .errors import (
    EXIT_ARGV,
    EXIT_DRIFT,
    EXIT_NO_CORPUS,
    EXIT_NO_PAUSES,
    EXIT_NOTHING_READ,
    EXIT_OK,
    EXIT_ORPHAN,
    EXIT_SLUG_MISS,
    BudgetTooSmall,
    ClassifierFailure,
    NoCorpus,
    SlugMiss,
    TallyhouseError,
)
from .fold import Canonical, StrandedSlug
from .fold import canonical as canonical
from .fold import projects as projects
from .fold import stranded_slugs as stranded_slugs
from .identity import (
    accepted_names,
    canonical_name,
    known_projects,
    portfolio_projects,
    project_for,
)
from .preserve import preserve_roots_from_corpus_map as preserve_roots_from_corpus_map
from .search import GrepHit, GrepResult
from .search import grep as grep
from .sessions import SessionRef
from .sessions import sessions as sessions
from .subagents import SidecarDamage, WorkflowRun
from .voice import Lane as VoiceLane
from .voice import Voice

# Sorted by ruff (RUF022). The groups are described in the docstring and in the
# README.
__all__ = [
    "EXIT_ARGV",
    "EXIT_DRIFT",
    "EXIT_NOTHING_READ",
    "EXIT_NO_CORPUS",
    "EXIT_NO_PAUSES",
    "EXIT_OK",
    "EXIT_ORPHAN",
    "EXIT_SLUG_MISS",
    "AgentRun",
    "AnsweredQuestion",
    "BudgetTooSmall",
    "Canonical",
    "Census",
    "ClassifierFailure",
    "Condensed",
    "Config",
    "Coverage",
    "GrepHit",
    "GrepResult",
    "LaneCoverage",
    "NoCorpus",
    "ParseFailure",
    "Pause",
    "Question",
    "Record",
    "ScanLane",
    "SessionRef",
    "SidecarDamage",
    "SlugCoverage",
    "SlugMiss",
    "SpawnPrompt",
    "StrandedSlug",
    "Tally",
    "TallyhouseError",
    "ToolCall",
    "ToolEvent",
    "ToolResult",
    "Voice",
    "VoiceLane",
    "WorkflowRun",
    "accepted_names",
    "answered_questions",
    "canonical",
    "canonical_name",
    "census",
    "condense",
    "config",
    "coverage",
    "grep",
    "is_orphan",
    "known_projects",
    "pauses",
    "portfolio_projects",
    "preamble",
    "preserve_roots_from_corpus_map",
    "project_for",
    "projects",
    "records",
    "sessions",
    "stranded_slugs",
    "subagents",
    "tool_errors",
    "tool_trace",
    "trigger_census",
    "voice_census",
]

__version__ = "0.2.23"
