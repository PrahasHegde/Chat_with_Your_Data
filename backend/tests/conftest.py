import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.fakes import FakeLLM, HashEmbedder, wait_for


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Keep the developer's own settings out of the tests."""
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        frontend_dist=tmp_path / "dist",
        allowed_hosts=["testserver"],
        llm_models=["big", "small"],
        max_upload_mb=1,
    )


@pytest.fixture
def client(settings, llm):
    with TestClient(create_app(settings, HashEmbedder(), llm)) as client:
        yield client


@pytest.fixture
def upload(client):
    def _upload(name="notes.txt", content=b"The launch code is 42."):
        response = client.post("/api/documents", files={"file": (name, content)})
        assert response.status_code in (200, 201), response.text
        return wait_for(client, response.json()["id"])

    return _upload
