import os

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.config import Settings
from app.main import create_app
from tests.fakes import FakeLLM, HashEmbedder, wait_for

# Set this to run the tests the way the app runs on Vercel. The database is emptied!
POSTGRES = os.environ.get("TEST_DATABASE_URL")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Keep the developer's own settings out of the tests."""
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    monkeypatch.delenv("POSTGRES_URL", raising=False)


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def settings(tmp_path):
    if POSTGRES:
        engine = create_engine("postgresql+psycopg://" + POSTGRES.split("://", 1)[1])
        with engine.begin() as connection:
            connection.execute(text("DROP SCHEMA public CASCADE"))
            connection.execute(text("CREATE SCHEMA public"))
        engine.dispose()
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        database_url=POSTGRES,
        serverless=bool(POSTGRES),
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
