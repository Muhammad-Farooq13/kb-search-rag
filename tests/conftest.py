import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.index import build_index  # noqa: E402


@pytest.fixture(scope="session")
def index():
    return build_index()
