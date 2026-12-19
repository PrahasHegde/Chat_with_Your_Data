import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import select

import vercel_app
from app import __main__ as launcher
from app.auth import Auth, WrongPassword
from app.config import Settings
from app.db import SignInFailure, create_session_factory, create_tables
from app.main import create_app
from tests.fakes import HashEmbedder

PASSWORD = "correct horse"


@pytest.fixture
def locked(settings, llm):
    settings.app_password = PASSWORD
    with TestClient(create_app(settings, HashEmbedder(), llm)) as client:
        yield client


@pytest.fixture
def sessions(tmp_path):
    sessions = create_session_factory(f"sqlite:///{tmp_path / 'auth.db'}")
    create_tables(sessions)
    yield sessions
    sessions.kw["bind"].dispose()


def sign_in(client, password=PASSWORD):
    return client.post("/api/session", json={"password": password})


def test_everything_but_health_and_sign_in_is_locked(locked):
    assert locked.get("/api/health").status_code == 200
    assert locked.get("/api/session").json() == {"required": True, "signed_in": False}
    for path in ("info", "documents", "documents/x/file", "conversations", "docs", "openapi.json"):
        assert locked.get(f"/api/{path}").status_code == 401, path
    assert locked.post("/api/documents", files={"file": ("a.txt", b"x")}).status_code == 401


def test_sign_in_and_out(locked):
    assert sign_in(locked, "nope").status_code == 401
    response = sign_in(locked)
    assert response.json()["signed_in"]
    assert "HttpOnly" in response.headers["set-cookie"]
    assert "SameSite=strict" in response.headers["set-cookie"]
    assert locked.get("/api/documents").status_code == 200
    locked.delete("/api/session")
    assert locked.get("/api/documents").status_code == 401


def test_cookie_is_secure_over_https(locked):
    response = locked.post("https://testserver/api/session", json={"password": PASSWORD})
    assert "Secure" in response.headers["set-cookie"]


def test_tokens_expire_and_cannot_be_forged_or_outlive_the_password(sessions, monkeypatch):
    auth = Auth(PASSWORD, sessions)
    token = auth.sign_in(PASSWORD, "a")
    assert auth.accepts(token)
    assert Auth(PASSWORD, sessions).accepts(token)  # survives a restart
    assert not Auth("another one", sessions).accepts(token)
    expires, signature = token.split(".")
    for forged in (None, "", ".", "x.y", f"{int(expires) + 1}.{signature}", f"{expires}.é"):
        assert not auth.accepts(forged)
    monkeypatch.setattr("time.time", lambda: int(expires) + 1)
    assert not auth.accepts(token)


def test_guessing_is_limited_per_client(sessions):
    auth = Auth(PASSWORD, sessions)
    for _ in range(10):
        with pytest.raises(WrongPassword):
            auth.sign_in("guess", "attacker")
    with pytest.raises(Exception, match="Too many"):
        auth.sign_in(PASSWORD, "attacker")
    assert auth.sign_in(PASSWORD, "owner")


def test_other_sites_cannot_act_for_the_user(client):
    for origin, status in (("cross-site", 403), ("same-site", 403), ("same-origin", 201)):
        headers = {"sec-fetch-site": origin}
        assert client.post("/api/conversations", json={}, headers=headers).status_code == status


def test_oversized_bodies_are_refused_before_being_read(client):
    response = client.post("/api/documents", content=b"", headers={"content-length": "9" * 10})
    assert response.status_code == 413


def test_frontend_headers_and_paths(settings, llm):
    dist = settings.frontend_dist
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<p>app")
    (dist / "assets" / "a-123.js").write_text("1")
    (dist.parent / "secret.txt").write_text("secret")
    with TestClient(create_app(settings, HashEmbedder(), llm)) as client:
        page = client.get("/c/some-chat")
        assert page.text == "<p>app"
        assert "default-src 'self'" in page.headers["content-security-policy"]
        assert page.headers["cache-control"] == "no-cache"
        assert "immutable" in client.get("/assets/a-123.js").headers["cache-control"]
        script = client.get("/assets/a-123.js")
        assert (script.text, script.headers["content-encoding"]) == ("1", "gzip")
        assert "javascript" in script.headers["content-type"]
        assert "secret" not in client.get("/..%2fsecret.txt").text
        assert client.get("/api/nope").status_code == 404


def test_settings_from_the_environment(monkeypatch):
    monkeypatch.setenv("ALLOWED_HOSTS", "a.example, b.example")
    monkeypatch.setenv("APP_PASSWORD", "")
    settings = Settings(_env_file=None)
    assert settings.allowed_hosts == ["a.example", "b.example"]
    assert settings.app_password is None
    monkeypatch.setenv("APP_PASSWORD", "short")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_refuses_to_be_public_without_a_password(monkeypatch):
    started = []
    monkeypatch.setattr(launcher.uvicorn, "run", lambda *a, **k: started.append(k["host"]))
    for host, password in (("127.0.0.1", None), ("0.0.0.0", PASSWORD)):
        settings = Settings(_env_file=None, host=host, app_password=password)
        monkeypatch.setattr(launcher, "get_settings", lambda settings=settings: settings)
        launcher.main()
    assert started == ["127.0.0.1", "0.0.0.0"]
    settings = Settings(_env_file=None, host="0.0.0.0")
    monkeypatch.setattr(launcher, "get_settings", lambda: settings)
    with pytest.raises(SystemExit, match="APP_PASSWORD"):
        launcher.main()


def test_vercel_explains_missing_settings():
    with TestClient(vercel_app.build({"APP_PASSWORD": "short"})) as client:
        page = client.get("/")
        assert page.status_code == 503
        assert all(n in page.text for n in ("DATABASE_URL", "APP_PASSWORD", "GROQ_API_KEY"))


def test_vercel_app_trusts_the_proxy(monkeypatch, tmp_path):
    env = {
        "DATABASE_URL": f"sqlite:///{tmp_path / 'app.db'}",
        "APP_PASSWORD": PASSWORD,
        "GROQ_API_KEY": "test",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    headers = {"x-forwarded-proto": "https", "x-forwarded-for": "203.0.113.9"}
    with TestClient(vercel_app.build(env), headers=headers) as client:
        assert client.app.state.settings.serverless
        assert "Secure" in sign_in(client).headers["set-cookie"]
        assert sign_in(client, "nope").status_code == 401
        with client.app.state.auth.sessions() as session:
            assert session.scalars(select(SignInFailure.client)).all() == ["203.0.113.9"]
