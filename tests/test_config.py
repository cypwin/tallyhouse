"""Where the settings come from: argument, environment variable, default."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tallyhouse import config as build_config
from tallyhouse.config import default_state_dir


def test_default_state_dir_falls_back_to_dot_claude_state(monkeypatch, tmp_path):
    monkeypatch.delenv("TALLYHOUSE_STATE_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert default_state_dir() == tmp_path / ".claude" / "state"


def test_default_state_dir_honours_its_own_env_var(monkeypatch, tmp_path):
    custom = tmp_path / "custom-state"
    monkeypatch.setenv("TALLYHOUSE_STATE_DIR", str(custom))
    assert default_state_dir() == custom



# ── preserve_roots ───────────────────────────────────────────────────────────


def test_preserve_roots_default_empty_so_orphans_stay_orphans():
    """Mutation: the field defaults to something non-empty."""
    assert build_config().preserve_roots == ()


def test_preserve_roots_are_coerced_to_paths_in_order(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    cfg = build_config(preserve_roots=[str(a), b])
    assert cfg.preserve_roots == (a, b)
    assert all(isinstance(p, Path) for p in cfg.preserve_roots)


def test_config_is_frozen_including_the_new_field(tmp_path):
    cfg = build_config(preserve_roots=[tmp_path])
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.preserve_roots = ()  # type: ignore[misc]
