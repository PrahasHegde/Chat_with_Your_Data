"""Entry point for Vercel, imported by `index.py` at the top of the repository.

There is no lasting disk and no process that keeps running here, so everything is stored in
Postgres and documents are indexed by the request that uploads them.
"""

import html
import os
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

from fastapi import FastAPI  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware  # noqa: E402

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

MIN_PASSWORD = 10


def missing_settings(env: dict[str, str]) -> list[str]:
    problems = []
    if not (env.get("DATABASE_URL") or env.get("POSTGRES_URL")):
        problems.append("DATABASE_URL: connect a Postgres database under Storage, such as Neon")
    if len(env.get("APP_PASSWORD", "")) < MIN_PASSWORD:
        problems.append(f"APP_PASSWORD: the sign-in password, {MIN_PASSWORD} characters or more")
    if env.get("LLM_PROVIDER", "groq") == "groq" and not env.get("GROQ_API_KEY"):
        problems.append("GROQ_API_KEY: a key from console.groq.com/keys")
    return problems


def setup_page(problems: list[str]) -> FastAPI:
    """Say what is missing instead of failing with an unexplained error."""
    items = "".join(f"<li>{html.escape(problem)}</li>" for problem in problems)
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Set up Quillo</title>'
        '<meta name="viewport" content="width=device-width">'
        '<body style="font:16px/1.6 system-ui;max-width:38rem;margin:4rem auto;padding:0 1rem">'
        "<h1>Quillo needs a few settings</h1>"
        f"<p>Add these in the Vercel project, then redeploy:</p><ul>{items}</ul>"
    )
    setup = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @setup.get("/{path:path}")
    def show(path: str):
        return HTMLResponse(page, status_code=503)

    return setup


def build(env: dict[str, str]) -> FastAPI:
    if problems := missing_settings(env):
        return setup_page(problems)
    application = create_app(
        Settings(
            serverless=True,
            data_dir=Path("/tmp/quillo"),
            models_dir=BACKEND / "models",
            # Vercel only passes on requests for the project's own domains.
            allowed_hosts=["*"],
            max_upload_mb=int(env.get("MAX_UPLOAD_MB") or 25),
        )
    )
    # Vercel sets these headers itself, replacing anything a visitor sends.
    application.add_middleware(ProxyHeadersMiddleware, trusted_hosts="*")
    return application


app = build(dict(os.environ))
