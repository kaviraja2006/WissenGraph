import pytest

from app.config import Settings


@pytest.fixture
def blank_settings(tmp_path, monkeypatch) -> Settings:
    """Settings that ignore the developer's real .env and environment."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    return Settings(_env_file=None, chroma_path=tmp_path / "chroma")
