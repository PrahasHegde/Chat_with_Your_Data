"""Run the app with `python -m app`.

Always a single process: the vector index and the indexing queue live in memory.
"""

import sys

import uvicorn

from app.config import get_settings

LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def main() -> None:
    settings = get_settings()
    if settings.host not in LOOPBACK and settings.app_password is None:
        sys.exit(
            f"Refusing to listen on {settings.host} without a password, because anyone who can "
            "reach it could read your documents. Set APP_PASSWORD."
        )
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        # Do not let an open answer stream hold up a restart.
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()
