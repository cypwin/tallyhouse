"""tallyhouse only reads your transcripts: no call and no command changes a file.

A child process runs every subcommand and every public function on a copy of the
invented transcripts, with a Python audit hook that notes each attempt to write, move
or delete a file, to start a program or to open a connection. The one thing the
package ever writes is the ceiling file in the state folder, and only for
``selftest --bless``. Each docstring names the mutation its test catches.
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import tallyhouse
from tallyhouse import selftest

#: Runs in the child. ``noted`` holds what the hook saw while a call ran.
CHILD = r"""
import inspect, io, json, os, sys
from collections.abc import Iterator
from pathlib import Path
import tallyhouse
from tallyhouse.cli import build_parser, main

WRITES = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
CHANGES = {"os." + n for n in ("remove", "rename", "rmdir", "mkdir", "link", "symlink", "truncate",
    "chmod", "chown", "utime", "setxattr", "removexattr", "system", "exec", "posix_spawn", "fork", "forkpty")}
CHANGES |= {"subprocess.Popen", "socket.connect", "socket.getaddrinfo", "socket.bind"}
noted, now = [], ["(start)"]

def hook(event, args):
    if event == "open":
        path, mode, flags = args
        # A number is a file that os.open, noted before, has opened already.
        if not isinstance(path, int) and (isinstance(mode, str) and set(mode) & set("wax+") or isinstance(flags, int) and flags & WRITES):
            noted.append([now[0], event, str(path)])
    elif event in CHANGES or event.startswith(("shutil.", "tempfile.")):
        noted.append([now[0], event, str(args[0]) if args else ""])

projects, state, job = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
where = ["--projects-dir", str(projects), "--state-dir", str(state)]
sid, orphan, codes = "14-cli", "0rphan00", {}

def command(*argv):
    now[0] = " ".join(argv)
    codes[now[0]] = main([*argv, *where] if argv[0] != "selftest" else list(argv), stdout=io.StringIO(), stderr=io.StringIO())

def call(name, *args, **kw):
    now[0] = name + "()"
    value = getattr(tallyhouse, name)(*args, **kw)
    if isinstance(value, Iterator):
        list(value)

COMMANDS = {
    "coverage": [["--json"], ["--worst", "3"]], "sessions": [[], ["--json"]], "projects": [[], ["--json"]],
    "canonical": [["sample-project"]], "records": [[sid], [sid, "--json", "--subagent-lanes"]],
    "pauses": [[sid], ["--commands", sid], [sid, "--json"]], "subagents": [[sid], [orphan]], "answers": [[sid]],
    "condense": [[sid], [orphan], [sid, "--budget-chars", "9000", "--json"]],
    "grep": [["notes", "--voice", "all"], ["-i", "NOTES", "--json"]], "census": [[], ["--json"]],
    "selftest": [[], ["--json"]],
}
c = tallyhouse.config(projects_dir=projects, state_dir=state, preserve_roots=[projects.parent / "backup"])
yaml = state / "projects.yaml"
CALLS = {
    "accepted_names": [["sample-project"], {"projects_yaml": yaml}], "known_projects": [[yaml], {}],
    "canonical_name": [["sample-project"], {"projects_yaml": yaml}], "portfolio_projects": [[yaml], {}],
    "project_for": [[Path("/work/sample-project")], {"projects_yaml": yaml}],
    "config": [[], {"projects_dir": projects}], "canonical": [["sample-project"], {"config": c}],
    "preserve_roots_from_corpus_map": [[state / "map.json"], {}], "grep": [["notes"], {"voices": "human", "config": c}],
    "sessions": [[], {"config": c, "include_orphans": True}],
    **{n: [[], {"config": c}] for n in ("projects", "census", "stranded_slugs")},
    "coverage": [[], {"config": c, "lanes": ("main", "subagent")}],
    **{n: [[s], {"config": c}] for s in (sid,) for n in ("answered_questions", "condense", "is_orphan", "pauses",
       "preamble", "records", "subagents", "tool_errors", "tool_trace", "trigger_census", "voice_census")},
}
sys.addaudithook(hook)
if job == "read":
    for name, runs in COMMANDS.items():
        for argv in runs:
            command(name, *argv)
    for name, (args, kw) in CALLS.items():
        call(name, *args, **kw)
elif job == "bless":
    command("selftest", "--bless", "--state-dir", str(state))
elif job == "plant":
    now[0] = "planted"
    transcript = next(projects.rglob("14-cli*.jsonl"))
    os.close(os.open(transcript, os.O_RDWR))
    open(transcript, "a").close()
    os.utime(transcript)
    os.rename(transcript, transcript.with_suffix(".moved"))
subs = next(a for a in build_parser()._actions if getattr(a, "choices", None) and a.dest == "command")
print(json.dumps({"noted": noted, "codes": codes,
    "commands_missed": sorted(set(subs.choices) - set(COMMANDS)),
    "calls_missed": sorted(n for n in tallyhouse.__all__ if inspect.isfunction(getattr(tallyhouse, n)) and n not in CALLS)}))
"""


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """The invented transcripts in a project folder, an orphan, a backup and a state folder."""
    slug = tmp_path / "projects" / "-work-sample-project"
    shutil.copytree(selftest.fixtures_dir(), slug)
    agents = next(slug.glob("14-cli*/subagents"))
    shutil.copytree(agents, slug / "0rphan00-0000-4000-8000-000000000000" / "subagents")
    shutil.copytree(slug, tmp_path / "backup" / slug.name)
    state = tmp_path / "state"
    state.mkdir()
    (state / "projects.yaml").write_text("projects:\n  sample-project:\n    cwd_patterns: [/work/sample-project]\n", "utf-8")
    (state / "map.json").write_text('{"schema": "session_corpus_map/v1", "projects": {}}', "utf-8")
    return tmp_path


def _run(home: Path, job: str) -> dict:
    env = {**os.environ, "HOME": str(home), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": os.pathsep.join(filter(None, sys.path))}
    done = subprocess.run([sys.executable, "-c", CHILD, str(home / "projects"), str(home / "state"), job],
                          env=env, cwd=home, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.splitlines()[-1])


def _picture(root: Path) -> dict[str, tuple]:
    """Every file and folder below ``root``: size, times of change, and the bytes."""
    return {p.relative_to(root).as_posix(): (s.st_mode, s.st_mtime_ns, s.st_ctime_ns, p.read_bytes() if p.is_file() else None)
            for p in sorted([root, *root.rglob("*")]) for s in [p.lstat()]}


def test_nothing_is_written_while_every_command_and_call_runs(home: Path):
    """Mutation: a cache file, a lock, a touched time or a repaired transcript in any
    reader. Also a new subcommand or public function that this test does not run."""
    before = _picture(home)
    seen = _run(home, "read")
    assert seen["noted"] == []
    assert _picture(home) == before
    assert (seen["commands_missed"], seen["calls_missed"]) == ([], []), "add it to the table in CHILD"
    # 4 and 5 would mean that the command found nothing to read, which proves nothing.
    assert {c for c, code in seen["codes"].items() if code in (4, 5)} == set()


def test_blessing_writes_one_file_in_the_state_folder(home: Path):
    """Mutation: ``--bless`` that writes beside the transcripts, or a second file."""
    before = _picture(home / "projects")
    seen = _run(home, "bless")
    assert seen["codes"] and set(seen["codes"].values()) == {0}
    assert {Path(path).parent for _, event, path in seen["noted"] if event == "open"} == {home / "state"}
    assert _picture(home / "projects") == before
    assert sorted(p.name for p in (home / "state").iterdir()) == ["map.json", "projects.yaml", "turns_ceiling.json"]


def test_the_check_sees_a_write(home: Path):
    """Mutation: a hook that notes nothing, which would pass the first test on any code."""
    seen = _run(home, "plant")
    assert [event for _, event, _ in seen["noted"]] == ["open", "open", "os.utime", "os.rename"]


#: Calls that change something on disk, start a program or reach the network. ``.replace`` is
#: left to the run above when it is not ``os.replace``: strings have a method of that name.
_CHANGING = {"write_text", "write_bytes", "touch", "unlink", "rmdir", "mkdir", "makedirs", "rename", "renames", "remove",
             "removedirs", "symlink", "symlink_to", "link", "hardlink_to", "chmod", "lchmod", "chown", "utime", "truncate",
             "mkfifo", "mknod", "setxattr", "removexattr", "system", "popen"}
_MODULES = {"shutil", "tempfile", "subprocess", "socket", "urllib", "http", "ftplib", "sqlite3", "shelve", "dbm", "mmap"}


def _changing_calls(source: str) -> set[tuple[str, str]]:
    """``(function, call)`` for each call in ``source`` that could change a file."""
    found = set()

    def visit(node: ast.AST, inside: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inside = node.name
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            found.update((inside, f"import {n}") for n in names if n.split(".")[0] in _MODULES)
        if isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            text = ast.unparse(node)
            mode = [a.value for a in [*node.args, *(k.value for k in node.keywords if k.arg == "mode")]
                    if isinstance(a, ast.Constant) and isinstance(a.value, str) and re.fullmatch(r"[rwaxbt+]{1,3}", a.value)]
            opens = name in ("open", "fdopen") and (any(set(m) & set("wax+") for m in mode)
                                                    or re.search(r"O_(WRONLY|RDWR|CREAT|TRUNC|APPEND)", text))
            if name in _CHANGING or opens or text.startswith("os.replace("):
                found.add((inside, name))
        for child in ast.iter_child_nodes(node):
            visit(child, inside)

    visit(ast.parse(source), "")
    return found


def test_only_the_ceiling_file_is_ever_written_by_the_code():
    """Mutation: a write in a branch that the run above does not reach, as a
    ``path.touch()`` in ``sessions._check_opens``."""
    package = Path(tallyhouse.__file__).parent
    found = {(p.name, inside) for p in sorted(package.rglob("*.py")) for inside, _ in _changing_calls(p.read_text("utf-8"))}
    assert found == {("records.py", "write_blessed_ceiling")}


@pytest.mark.parametrize("line", ["path.touch()", "open(p, 'a')", "path.open('r+b')", "open(p, mode='w')", "os.open(p, os.O_RDWR)",
                                  "os.replace(a, b)", "import shutil", "from urllib.request import urlopen"])
def test_the_code_check_sees_each_kind_of_write(line):
    """Mutation: the check no longer sees one of these kinds of write."""
    assert _changing_calls(f"def f():\n    {line}\n")
    assert not _changing_calls("def f():\n    open(p, 'rb').read()\n    os.open(p, os.O_RDONLY)\n    text.replace('a', 'b')\n")
