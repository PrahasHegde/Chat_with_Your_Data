"""Request checks and response headers that apply to the whole app.

Written as plain ASGI rather than `BaseHTTPMiddleware` so streamed answers pass straight through
and a client disconnecting still cancels them.
"""

from starlette.datastructures import MutableHeaders
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.auth import COOKIE, Auth

OPEN_PATHS = {"/api/health", "/api/session"}
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
# Room for multipart headers around an uploaded file.
BODY_ALLOWANCE = 1024 * 1024

CONTENT_SECURITY_POLICY = "; ".join(
    [
        "default-src 'self'",
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data:",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'self'",
        "frame-ancestors 'self'",
    ]
)


class Guard:
    def __init__(self, app: ASGIApp, auth: Auth, max_upload_bytes: int):
        self.app = app
        self.auth = auth
        self.max_body = max_upload_bytes + BODY_ALLOWANCE

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        path = scope["path"]
        is_api = path.startswith("/api/")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "SAMEORIGIN"
                headers["Referrer-Policy"] = "same-origin"
                if is_api:
                    headers.setdefault("Cache-Control", "private, no-cache")
                else:
                    headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
            await send(message)

        refusal = self._refuse(HTTPConnection(scope), scope["method"], path) if is_api else None
        await (refusal or self.app)(scope, receive, send_with_headers)

    def _refuse(self, request: HTTPConnection, method: str, path: str) -> JSONResponse | None:
        def refuse(status: int, message: str) -> JSONResponse:
            return JSONResponse({"detail": message}, status)

        # Browsers say where a request comes from; other sites must not act on a user's behalf.
        origin = request.headers.get("sec-fetch-site", "same-origin")
        if method not in SAFE_METHODS and origin not in ("same-origin", "none"):
            return refuse(403, "Requests from other sites are not allowed.")
        if path not in OPEN_PATHS and not self.auth.accepts(request.cookies.get(COOKIE)):
            return refuse(401, "Sign in to continue.")
        length = request.headers.get("content-length", "0")
        if length.isdigit() and int(length) > self.max_body:
            return refuse(413, "This file is too large.")
        return None
