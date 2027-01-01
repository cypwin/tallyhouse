from pathlib import Path
from types import SimpleNamespace

import pytest
from invented_sessions import abandoned_session, headless_session, long_session

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture(scope="session")
def invented(tmp_path_factory) -> SimpleNamespace:
    """The three sessions of ``invented_sessions.py``: ``long``, ``headless`` and
    ``abandoned``, each the path of its main transcript."""
    root = tmp_path_factory.mktemp("invented") / "projects" / "-work-sample-project"
    return SimpleNamespace(long=long_session(root), headless=headless_session(root),
                           abandoned=abandoned_session(root))
