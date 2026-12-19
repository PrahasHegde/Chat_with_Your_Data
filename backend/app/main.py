"""Application factory. Run with `uvicorn app.main:create_app --factory`."""

import gzip
import logging
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api import analytics, conversations, documents, session
from app.api.deps import DocumentsDep, SettingsDep
from app.auth import Auth
from app.config import Settings, get_settings
from app.db import create_session_factory, create_tables
from app.errors import AppError
from app.middleware import Guard
from app.schemas import AppInfo
from app.services.analytics import Analyst
from app.services.chat import ChatService
from app.services.documents import DocumentService
from app.services.embeddings import Embedder, OnnxEmbedder
from app.services.llm import LLM, LangChainLLM
from app.services.retrieval import Retriever
from app.services.storage import DatabaseFiles, LocalFiles
from app.services.tables import TableStore
from app.services.vector_index import VectorIndex

# What the UI sends at once where requests are limited (4.5 MB on Vercel).
PART_BYTES = 4 * 1024 * 1024

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

meta = APIRouter(tags=["meta"])


@meta.get("/health")
def health(documents: DocumentsDep):
    documents.check()
    return {"status": "ok"}


@meta.get("/info", response_model=AppInfo)
def info(settings: SettingsDep, service: DocumentsDep):
    """What the UI needs to know about how this server is configured."""
    return AppInfo(
        models=settings.llm_models,
        extensions=service.extensions,
        max_upload_mb=settings.max_upload_mb,
        upload_part_bytes=PART_BYTES if settings.serverless else None,
        ocr_available=service.tesseract is not None,
    )


def create_app(
    settings: Settings | None = None, embedder: Embedder | None = None, llm: LLM | None = None
) -> FastAPI:
    settings = settings or get_settings()
    if settings.database_url is None:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
    sessions = create_session_factory(
        settings.database_url or f"sqlite:///{settings.data_dir / 'app.db'}"
    )
    auth = Auth(settings.app_password, sessions)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        create_tables(sessions)
        files = (
            DatabaseFiles(sessions, settings.data_dir / "cache")
            if settings.database_url
            else LocalFiles(settings.data_dir)
        )
        # A serverless function gets about one CPU, though it may see all of the machine's.
        embeddings = embedder or OnnxEmbedder(
            settings.embedding_model, settings.models_path, threads=1 if settings.serverless else 0
        )
        index = VectorIndex()
        retriever = Retriever(settings, sessions, embeddings, index)
        tables = TableStore(files)
        models = llm or LangChainLLM(settings)
        app.state.settings = settings
        app.state.documents = DocumentService(settings, sessions, embeddings, index, tables, files)
        app.state.chat = ChatService(settings, sessions, retriever, tables, models)
        app.state.analyst = Analyst(files, models)
        app.state.documents.start()
        yield
        app.state.documents.stop()
        sessions.kw["bind"].dispose()

    app = FastAPI(
        title="Quillo",
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
    )
    app.state.auth = auth
    app.add_middleware(Guard, auth=auth, max_upload_bytes=settings.max_upload_mb * 1024 * 1024)
    # Stops other sites from reaching a local copy by pointing their own host name at it.
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", *settings.allowed_hosts]
    )

    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, error: AppError):
        return JSONResponse({"detail": error.message}, status_code=error.status_code)

    for router in (meta, session.router, documents.router, analytics.router, conversations.router):
        app.include_router(router, prefix="/api")
    if (settings.frontend_dist / "index.html").exists():
        _serve_frontend(app, settings.frontend_dist.resolve())
    return app


@lru_cache(maxsize=16)
def compressed(file: Path) -> bytes:
    return gzip.compress(file.read_bytes())


def _serve_frontend(app: FastAPI, dist: Path) -> None:
    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str, request: Request):
        if path == "api" or path.startswith("api/"):
            return JSONResponse({"detail": "Not found"}, status_code=404)
        file = (dist / path).resolve()
        if file.is_file() and file.is_relative_to(dist):
            # Vite puts a content hash in these names, so they can be kept forever.
            hashed = path.startswith("assets/")
            cache = "public, max-age=31536000, immutable" if hashed else "no-cache"
            headers = {"Cache-Control": cache}
            if hashed and file.suffix in (".js", ".css"):
                # A quarter of the size, which counts on a phone.
                headers["Vary"] = "Accept-Encoding"
                if "gzip" in request.headers.get("accept-encoding", ""):
                    headers["Content-Encoding"] = "gzip"
                    media_type = "text/css" if file.suffix == ".css" else "text/javascript"
                    return Response(compressed(file), headers=headers, media_type=media_type)
            return FileResponse(file, headers=headers)
        # Unknown paths belong to the client-side router. index.html must always be fresh
        # because it names the current hashed assets.
        return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})
