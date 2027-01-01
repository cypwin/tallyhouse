"""tests/test_ceiling_file.py — the ceiling file, the package's only write.

``records.blessed_ceiling`` is called from hooks, so whatever sits at the
ceiling file's name it must come back quickly, never raise, and fall back to
the pinned constant aloud. ``records.write_blessed_ceiling`` must never write
through a planted link and never show a reader half a file.
"""
from __future__ import annotations

import io
import json
import os
import stat
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from tallyhouse import cli, errors
from tallyhouse.records import (
    CEILING_STATE_FILE,
    VALIDATED_VERSION_CEILING,
    blessed_ceiling,
    write_blessed_ceiling,
)

ABOVE = "9.9.9"
GOOD = json.dumps({"ceiling": ABOVE})

needs_fifo = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
needs_modes = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="modes do not bind here")


def _names(folder: Path) -> list[str]:
    return sorted(e.name for e in os.scandir(folder))


def _promptly(call: Callable[[], object], pipe: Path) -> object:
    """Run ``call``, failing (not hanging) if it blocks on ``pipe``."""
    out: list[object] = []

    def run() -> None:
        try:
            out.append(call())
        except BaseException as exc:  # noqa: BLE001 — handed to the caller, which asserts on it
            out.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(1.0)
    if worker.is_alive():
        os.close(os.open(pipe, os.O_RDWR | os.O_NONBLOCK))  # release the blocked open
        worker.join(5.0)
        pytest.fail("blocked on the named pipe")
    return out[0]


# ── reading ──────────────────────────────────────────────────────────────────

@needs_fifo
def test_named_pipe_returns_at_once_with_a_warning(tmp_path: Path, capsys):
    """Mutations: ``O_NONBLOCK`` dropped from the open (hangs until a writer
    appears); the regular-file check dropped (the pipe reads as an empty file
    and the warning no longer says what is wrong)."""
    pipe = tmp_path / CEILING_STATE_FILE
    os.mkfifo(pipe)
    assert _promptly(lambda: blessed_ceiling(tmp_path), pipe) == VALIDATED_VERSION_CEILING
    err = capsys.readouterr().err
    assert "not a regular file" in err and CEILING_STATE_FILE in err


def test_folder_at_the_name_warns(tmp_path: Path, capsys):
    """Mutation: a folder at the name treated like a missing file (silent)."""
    (tmp_path / CEILING_STATE_FILE).mkdir()
    assert blessed_ceiling(tmp_path) == VALIDATED_VERSION_CEILING
    assert CEILING_STATE_FILE in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["with O_NOFOLLOW", "without O_NOFOLLOW"])
@pytest.mark.parametrize("dangling", [False, True])
def test_link_at_the_name_is_not_followed(tmp_path: Path, capsys, monkeypatch,
                                          flag: str, dangling: bool):
    """Mutations: the link check dropped (the link's target sets the ceiling);
    a dangling link taken for a missing file (silent)."""
    if flag == "without O_NOFOLLOW":
        monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    elsewhere = tmp_path / "elsewhere.json"
    if not dangling:
        elsewhere.write_text(GOOD)
    state = tmp_path / "state"
    state.mkdir()
    (state / CEILING_STATE_FILE).symlink_to(elsewhere)
    assert blessed_ceiling(state) == VALIDATED_VERSION_CEILING
    assert "symbolic link" in capsys.readouterr().err


def test_open_flags_the_os_lacks_are_skipped(tmp_path: Path, capsys, monkeypatch):
    """Mutation: any optional open flag read without ``getattr``, so on an OS
    that lacks it every good override is refused."""
    for flag in ("O_NOFOLLOW", "O_NONBLOCK", "O_NOCTTY"):
        monkeypatch.delattr(os, flag, raising=False)
    write_blessed_ceiling(ABOVE, state_dir=tmp_path)
    assert blessed_ceiling(tmp_path) == ABOVE
    assert capsys.readouterr().err == ""


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="no O_NOFOLLOW here")
def test_link_planted_after_the_check_is_not_followed(tmp_path: Path, capsys, monkeypatch):
    """Mutation: ``O_NOFOLLOW`` dropped from the open, leaving only a check
    that a link planted a moment later slips past."""
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text(GOOD)
    (tmp_path / CEILING_STATE_FILE).symlink_to(elsewhere)
    monkeypatch.setattr(os.path, "islink", lambda _p: False)
    assert blessed_ceiling(tmp_path) == VALIDATED_VERSION_CEILING
    assert CEILING_STATE_FILE in capsys.readouterr().err


def test_oversized_file_is_refused(tmp_path: Path, capsys):
    """Mutation: the byte cap dropped, or the file cut at the cap and parsed
    anyway. The padding is whitespace, so an uncapped read would accept it."""
    (tmp_path / CEILING_STATE_FILE).write_text(GOOD + " " * (1024 * 1024))
    assert blessed_ceiling(tmp_path) == VALIDATED_VERSION_CEILING
    assert "larger than" in capsys.readouterr().err


@pytest.mark.parametrize("body", [
    pytest.param(b"", id="empty"),
    pytest.param(b"{not json", id="not-json"),
    pytest.param(b'{"ceiling": "\xff"}', id="not-utf8"),
    pytest.param(b'["9.9.9"]', id="not-an-object"),
    pytest.param(b"{}", id="no-ceiling"),
    pytest.param(b'{"ceiling": 9}', id="ceiling-not-text"),
    pytest.param(b'{"ceiling": "latest"}', id="no-version-in-it"),
    pytest.param(b'{"ceiling": "\\u00b2.1"}', id="digit-int-refuses"),
    pytest.param(b'{"ceiling": "' + b"9" * 5000 + b'"}', id="too-many-digits"),
    pytest.param(b"[" * 60_000, id="nested-too-deep"),
])
def test_corrupt_file_warns_and_never_raises(tmp_path: Path, capsys, body: bytes):
    """Mutations: the warning dropped for any one kind of corruption; an
    exception type (``RecursionError``, ``int()``'s ``ValueError``) let out."""
    (tmp_path / CEILING_STATE_FILE).write_bytes(body)
    assert blessed_ceiling(tmp_path) == VALIDATED_VERSION_CEILING
    err = capsys.readouterr().err
    assert CEILING_STATE_FILE in err and VALIDATED_VERSION_CEILING in err
    assert err.count("\n") == 1


@needs_modes
def test_unreadable_file_warns(tmp_path: Path, capsys):
    """Mutation: every ``OSError`` treated as "no file" (silent)."""
    path = tmp_path / CEILING_STATE_FILE
    path.write_text(GOOD)
    path.chmod(0)
    assert blessed_ceiling(tmp_path) == VALIDATED_VERSION_CEILING
    assert CEILING_STATE_FILE in capsys.readouterr().err


def test_the_normal_cases_stay_silent(tmp_path: Path, capsys):
    """Mutation: a warning for a missing file, a missing state folder, a good
    override, or an older override that the pin has since overtaken."""
    assert blessed_ceiling(tmp_path) == VALIDATED_VERSION_CEILING
    assert blessed_ceiling(tmp_path / "absent") == VALIDATED_VERSION_CEILING
    write_blessed_ceiling(ABOVE, state_dir=tmp_path)
    assert blessed_ceiling(tmp_path) == ABOVE
    write_blessed_ceiling("1.0.0", state_dir=tmp_path)
    assert blessed_ceiling(tmp_path) == VALIDATED_VERSION_CEILING
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


class _BrokenStream(io.StringIO):
    def write(self, _s: str) -> int:
        raise BrokenPipeError


@pytest.mark.parametrize("stream", ["none", "closed", "broken"])
def test_a_dead_stderr_never_raises_or_reaches_stdout(tmp_path: Path, capsys,
                                                      monkeypatch, stream: str):
    """Mutations: the guard around the warning's own write dropped;
    ``print(file=None)``, which writes to stdout and would corrupt ``--json``."""
    (tmp_path / CEILING_STATE_FILE).write_text("{not json")
    dead: io.StringIO | None = None
    if stream != "none":
        dead = _BrokenStream()
        if stream == "closed":
            dead = io.StringIO()
            dead.close()
    with monkeypatch.context() as m:
        m.setattr(sys, "stderr", dead)
        assert blessed_ceiling(tmp_path) == VALIDATED_VERSION_CEILING
    assert capsys.readouterr().out == ""


def test_an_unusable_state_folder_never_raises(tmp_path: Path, capsys, monkeypatch):
    """Mutation: the path built, or opened, outside the ``try`` (a NUL in the
    folder name is a ``ValueError``; no home folder is a ``RuntimeError``)."""
    assert blessed_ceiling(Path("a\0b")) == VALIDATED_VERSION_CEILING
    assert "WARN" in capsys.readouterr().err

    def no_home() -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.delenv("TALLYHOUSE_STATE_DIR", raising=False)
    monkeypatch.setattr(Path, "home", no_home)
    assert blessed_ceiling() == VALIDATED_VERSION_CEILING
    assert "WARN" in capsys.readouterr().err


def test_no_descriptor_is_leaked(tmp_path: Path, monkeypatch):
    """Mutation: a refusal that returns without closing the opened file, which
    would run a long-lived caller out of descriptors."""
    (tmp_path / CEILING_STATE_FILE).mkdir()
    opened: list[int] = []
    closed: list[int] = []
    real_open, real_close = os.open, os.close

    def spy_open(*a, **k) -> int:
        opened.append(real_open(*a, **k))
        return opened[-1]

    def spy_close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "close", spy_close)
    blessed_ceiling(tmp_path)
    assert opened == closed


# ── writing ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dangling", [False, True])
def test_bless_leaves_a_planted_links_target_untouched(tmp_path: Path, dangling: bool):
    """Mutations: the link check dropped (the link is replaced without a word),
    or a plain write through the link (its target is overwritten, or created)."""
    victim = tmp_path / "victim.txt"
    if not dangling:
        victim.write_text("keep me")
    state = tmp_path / "state"
    state.mkdir()
    link = state / CEILING_STATE_FILE
    link.symlink_to(victim)
    with pytest.raises(errors.TallyhouseError, match="symbolic link"):
        write_blessed_ceiling(ABOVE, state_dir=state)
    assert link.is_symlink()
    assert victim.exists() is not dangling
    assert dangling or victim.read_text() == "keep me"
    assert _names(state) == [CEILING_STATE_FILE]


@needs_fifo
@pytest.mark.parametrize("kind", ["pipe", "folder"])
def test_bless_refuses_a_non_regular_target(tmp_path: Path, kind: str):
    """Mutation: the regular-file check dropped (a pipe would be replaced in
    silence; a folder would surface as a bare ``OSError``)."""
    path = tmp_path / CEILING_STATE_FILE
    if kind == "pipe":
        os.mkfifo(path)
    else:
        path.mkdir()
    before = os.lstat(path).st_ino
    result = _promptly(lambda: _refusal(tmp_path), path) if kind == "pipe" else _refusal(tmp_path)
    assert "not a regular file" in str(result)
    assert os.lstat(path).st_ino == before
    assert _names(tmp_path) == [CEILING_STATE_FILE]


def _refusal(state: Path) -> str:
    with pytest.raises(errors.TallyhouseError) as info:
        write_blessed_ceiling(ABOVE, state_dir=state)
    return str(info.value)


def test_bless_cli_reports_the_refusal(tmp_path: Path):
    """Mutation: the refusal raised as something ``cli.main`` does not catch,
    so ``--bless`` ends in a traceback."""
    (tmp_path / CEILING_STATE_FILE).symlink_to(tmp_path / "elsewhere")
    out, err = io.StringIO(), io.StringIO()
    rc = cli.main(["selftest", "--bless", "--state-dir", str(tmp_path)],
                  stdout=out, stderr=err)
    assert rc != errors.EXIT_OK
    assert "symbolic link" in err.getvalue()
    assert "blessed ceiling ->" not in out.getvalue()


def test_a_state_folder_reached_through_a_link_keeps_working(tmp_path: Path, capsys):
    """Mutation: the link refusal applied to the whole path (``resolve()`` and
    compare) instead of its last part only."""
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)
    assert write_blessed_ceiling(ABOVE, state_dir=linked) == linked / CEILING_STATE_FILE
    assert blessed_ceiling(linked) == ABOVE == blessed_ceiling(real)
    assert _names(real) == [CEILING_STATE_FILE]
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("boom", [OSError("disk full"), KeyboardInterrupt()],
                         ids=["oserror", "interrupt"])
@pytest.mark.parametrize("step", ["fsync", "replace"])
def test_a_failed_write_keeps_the_old_file_and_leaves_no_temp(
        tmp_path: Path, monkeypatch, step: str, boom: BaseException):
    """Mutations: the clean-up dropped, or narrowed to ``Exception`` (Ctrl-C
    leaves the temp file); a write in place (the old override is lost);
    ``fsync`` or ``replace`` not called at all."""
    write_blessed_ceiling("9.0.0", state_dir=tmp_path)

    def fail(*_a, **_k):
        raise boom

    with monkeypatch.context() as m:
        m.setattr(os, step, fail)
        with pytest.raises(type(boom)):
            write_blessed_ceiling(ABOVE, state_dir=tmp_path)
    assert blessed_ceiling(tmp_path) == "9.0.0"
    assert _names(tmp_path) == [CEILING_STATE_FILE]


def test_the_temp_file_is_synced_whole_in_the_same_folder(tmp_path: Path, monkeypatch):
    """Mutations: ``fsync`` before the flush or after the replace; a temp file
    in the system temp folder (``os.replace`` fails across file systems)."""
    steps: list[tuple[str, int]] = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd: int) -> None:
        steps.append(("fsync", os.fstat(fd).st_size))
        real_fsync(fd)

    def replace(src, dst) -> None:
        assert Path(src).parent == tmp_path
        steps.append(("replace", os.stat(src).st_size))
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    size = write_blessed_ceiling(ABOVE, state_dir=tmp_path).stat().st_size
    assert steps == [("fsync", size), ("replace", size)]


def test_bless_refuses_to_write_what_the_reader_would_refuse(tmp_path: Path):
    """Mutation: the size check dropped from the writer, so a bless reports
    success and every later read falls back to the pin."""
    write_blessed_ceiling("9.0.0", state_dir=tmp_path)
    with pytest.raises(errors.TallyhouseError, match="larger than"):
        write_blessed_ceiling(ABOVE, state_dir=tmp_path, evidence={"x": "y" * 1024 * 1024})
    assert blessed_ceiling(tmp_path) == "9.0.0"
    assert _names(tmp_path) == [CEILING_STATE_FILE]


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
def test_file_modes_survive_a_bless(tmp_path: Path):
    """Mutations: ``mkstemp``'s private 0600 left on a new file (another user's
    reader starts warning); an existing file's mode not carried over."""
    plain = tmp_path / "plain"
    plain.write_text("")
    path = write_blessed_ceiling(ABOVE, state_dir=tmp_path)
    assert stat.S_IMODE(path.stat().st_mode) == stat.S_IMODE(plain.stat().st_mode)
    path.chmod(0o640)
    write_blessed_ceiling(ABOVE, state_dir=tmp_path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


def test_a_reader_racing_two_writers_never_falls_back(tmp_path: Path, capsys):
    """Mutations: a write in place (the reader meets an empty or cut file); one
    shared temp name (the writers trip over each other's file). Bounded by a
    count of reads, not by the clock, so a slow machine cannot make it flaky."""
    versions = ("9.9.1", "9.9.2")
    write_blessed_ceiling(versions[0], state_dir=tmp_path)
    done = threading.Event()
    failures: list[BaseException] = []

    def writer(version: str) -> None:
        try:
            while not done.is_set():
                write_blessed_ceiling(version, state_dir=tmp_path)
        except BaseException as exc:  # noqa: BLE001 — asserted on below
            failures.append(exc)

    writers = [threading.Thread(target=writer, args=(v,), daemon=True) for v in versions]
    for w in writers:
        w.start()
    try:
        seen = {blessed_ceiling(tmp_path) for _ in range(3000)}
    finally:
        done.set()
        for w in writers:
            w.join(10.0)
    assert failures == []
    assert seen <= set(versions)
    assert capsys.readouterr().err == ""
    assert _names(tmp_path) == [CEILING_STATE_FILE]
