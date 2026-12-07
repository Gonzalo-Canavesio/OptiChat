from pathlib import Path
from typing import NamedTuple

import pytest

from optichat.llm import credentials, profiles


class LLMFiles(NamedTuple):
    credentials: Path
    profiles: Path


@pytest.fixture
def llm_files(tmp_path: Path, monkeypatch) -> LLMFiles:
    """Saved credentials and profiles go to files in tmp_path, which start empty."""
    files = LLMFiles(tmp_path / "credentials.yaml", tmp_path / "profiles.yaml")
    monkeypatch.setattr(credentials, "CREDENTIALS_FILE", files.credentials)
    monkeypatch.setattr(profiles, "PROFILES_FILE", files.profiles)
    return files
