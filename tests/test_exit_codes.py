"""The exit codes are documented in the README, and scripts branch on them. Each
value is pinned here: a number that moves gives a caller a wrong branch, and nothing
raises.
"""

from __future__ import annotations

import io

import pytest

import tallyhouse
from tallyhouse import errors
from tallyhouse.cli import main
from tallyhouse.errors import (
    EXIT_ARGV,
    EXIT_NO_CORPUS,
    EXIT_NO_PAUSES,
    EXIT_OK,
    EXIT_SLUG_MISS,
    ClassifierFailure,
    NoCorpus,
    SlugMiss,
    TallyhouseError,
)

# Transcribed from the table in ``errors.py``'s module docstring. If a change
# to that table is intended, this literal is the thing that must be edited
# deliberately — that is the point.
DOCUMENTED_TABLE = {
    "EXIT_OK": 0,
    "EXIT_ARGV": 2,
    "EXIT_NO_PAUSES": 3,
    "EXIT_SLUG_MISS": 4,
    "EXIT_NO_CORPUS": 5,
    "EXIT_DRIFT": 6,
    "EXIT_NOTHING_READ": 7,
    "EXIT_ORPHAN": 8,
}


@pytest.mark.parametrize(("name", "value"), sorted(DOCUMENTED_TABLE.items()))
def test_each_exit_code_holds_its_documented_value(name: str, value: int) -> None:
    """The published table, constant by constant."""
    assert getattr(errors, name) == value


def test_every_code_is_in_the_table_and_on_the_public_surface() -> None:
    """Mutation caught: a new ``errors.EXIT_*`` left out of
    ``tallyhouse.__all__``, so a caller can read about the code in the README
    and not import it; or left out of the table pinned here."""
    codes = {name: value for name, value in vars(errors).items() if name.startswith("EXIT_")}
    assert codes == DOCUMENTED_TABLE
    assert codes.keys() - set(tallyhouse.__all__) == set()
    assert {name: getattr(tallyhouse, name) for name in codes} == codes


def test_one_is_deliberately_unused() -> None:
    """1 is absent from the table, and must stay absent.

    A bare ``sys.exit(1)`` anywhere would be indistinguishable from a Python
    traceback's own exit status, collapsing "the tool decided" into "the tool
    crashed".
    """
    assert 1 not in DOCUMENTED_TABLE.values()


def test_the_codes_are_all_distinct() -> None:
    """Two codes with one value could not be told apart."""
    values = list(DOCUMENTED_TABLE.values())

    assert len(values) == len(set(values))


def test_no_corpus_is_distinct_from_no_pauses() -> None:
    """3 and 5 must not be mixed up: "a transcript failed the self-test" and "there
    are no transcripts here"."""
    assert EXIT_NO_CORPUS != EXIT_NO_PAUSES


@pytest.mark.parametrize(
    ("exc_type", "expected"),
    [
        (TallyhouseError, EXIT_ARGV),
        (SlugMiss, EXIT_SLUG_MISS),
        (NoCorpus, EXIT_NO_CORPUS),
        (ClassifierFailure, EXIT_NO_PAUSES),
    ],
)
def test_each_exception_carries_its_intended_code(exc_type, expected: int) -> None:
    """The exceptions carry the codes too, so the constants alone are not enough."""
    assert exc_type.exit_code == expected
    assert exc_type("boom").exit_code == expected


def test_the_base_class_default_is_argv_not_ok() -> None:
    """A new subclass that forgets to set a code must not report success."""
    class Invented(TallyhouseError):
        pass

    assert Invented("boom").exit_code == EXIT_ARGV
    assert Invented("boom").exit_code != EXIT_OK


def test_bad_argv_reaches_the_caller_as_the_documented_code() -> None:
    """End-to-end through ``main()`` — the constants must actually be returned."""
    out, err = io.StringIO(), io.StringIO()

    rc = main(["--no-such-flag"], stdout=out, stderr=err)

    assert rc == EXIT_ARGV


def test_a_missing_corpus_reaches_the_caller_as_exit_no_corpus(tmp_path) -> None:
    """The portability code, end-to-end.

    This is the first-run experience on a machine with no transcripts, and the
    one a packaging script is most likely to branch on.
    """
    out, err = io.StringIO(), io.StringIO()

    # ``--projects-dir`` is a per-subcommand flag (``_add_common``), so the
    # subcommand comes first.
    rc = main(
        ["sessions", "--projects-dir", str(tmp_path / "absent")],
        stdout=out,
        stderr=err,
    )

    assert rc == EXIT_NO_CORPUS
