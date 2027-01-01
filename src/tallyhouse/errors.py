"""Exceptions and exit codes.

A wrong path must raise, not give an empty answer that looks like "nothing
there". Nothing in this package returns empty where it means "I could not look".
Exit codes, all distinct:

====  =========================================================================
 0    ok
 2    bad argv, a name ``canonical`` cannot resolve, or a ``--bless`` that could
      not be written
 3    ``selftest``: a fixture failed or there was nothing to check. The code of
      :class:`ClassifierFailure` too, which nothing raises today
 4    slug resolved to a nonexistent directory — prints a did-you-mean list
 5    no transcript was found: the projects dir is missing or holds none, or the
      folders in it cannot be listed — a first-run/portability problem,
      deliberately distinct from 3 so "the tool is broken" and "the machine has
      no transcripts" can never be confused
 6    the census found drift: an unknown record type, a queued message with an
      ``origin.kind`` this version does not know, thinking text of no known kind,
      or a transcript above the validated ceiling. Not an error in the tool: the
      transcripts hold something this version does not know. The code exists so
      that a cron line can test it (``tallyhouse census || notify``)
 7    looked, but nothing could be read or parsed: ``census`` or ``coverage``
      found transcripts and not one of them parsed, so there is no verdict.
      Drift seen in transcripts that did not parse is one, so ``census`` then
      exits 6. Also a command for one session that is there and cannot be
      opened. Distinct from 5 (there was nothing to look at)
 8    the session is an orphan: its main transcript is gone, so there was no
      main lane to read (``pauses``, ``answers``)
====  =========================================================================
"""
from __future__ import annotations

EXIT_OK = 0
EXIT_ARGV = 2
EXIT_NO_PAUSES = 3
EXIT_SLUG_MISS = 4
EXIT_NO_CORPUS = 5
EXIT_DRIFT = 6
EXIT_NOTHING_READ = 7
EXIT_ORPHAN = 8


class TallyhouseError(Exception):
    """Base for fail-loud conditions that carry an intended exit code."""

    exit_code = EXIT_ARGV

    def __init__(self, message: str, *, hint: str = "") -> None:
        super().__init__(message)
        self.hint = hint


class SlugMiss(TallyhouseError):
    exit_code = EXIT_SLUG_MISS


class NoCorpus(TallyhouseError):
    exit_code = EXIT_NO_CORPUS


class ClassifierFailure(TallyhouseError):
    exit_code = EXIT_NO_PAUSES


class BudgetTooSmall(TallyhouseError):
    """``condense(budget_chars=...)`` could not fit even the header plus the
    first and last pause at all-zero caps. Loud, never an empty string — an
    empty rendering would read as "nothing here".
    The budget is a caller-chosen argument, so this is an argv-class error."""

    exit_code = EXIT_ARGV
