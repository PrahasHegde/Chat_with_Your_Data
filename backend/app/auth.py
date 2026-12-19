"""Optional sign-in with one shared password.

Sessions are signed, expiring cookies, so nothing has to be stored per session. Changing the
password signs everyone out.
"""

import hashlib
import hmac
import secrets
import time
from pathlib import Path

from app.errors import AppError

COOKIE = "session"
SESSION_SECONDS = 30 * 24 * 3600
MAX_FAILURES = 10
FAILURE_WINDOW = 15 * 60


class WrongPassword(AppError):
    status_code = 401


class TooManyAttempts(AppError):
    status_code = 429


class Auth:
    def __init__(self, password: str | None, data_dir: Path):
        self.required = password is not None
        self._password = (password or "").encode()
        self._failures: dict[str, list[float]] = {}
        self._key = b""
        if self.required:
            self._key = hmac.digest(_load_secret(data_dir), self._password, "sha256")

    def sign_in(self, password: str, client: str) -> str:
        """Check a password and return a session token. Limits guesses per client address."""
        oldest = time.time() - FAILURE_WINDOW
        recent = {
            c: kept for c, f in self._failures.items() if (kept := [t for t in f if t > oldest])
        }
        self._failures = recent
        if len(recent.get(client, [])) >= MAX_FAILURES:
            raise TooManyAttempts("Too many attempts. Wait 15 minutes and try again.")
        if not hmac.compare_digest(password.encode(), self._password):
            recent.setdefault(client, []).append(time.time())
            raise WrongPassword("That password is not correct.")
        recent.pop(client, None)
        expires = str(int(time.time()) + SESSION_SECONDS)
        return f"{expires}.{self._sign(expires)}"

    def accepts(self, token: str | None) -> bool:
        if not self.required:
            return True
        expires, _, signature = (token or "").partition(".")
        valid = hmac.compare_digest(signature.encode(), self._sign(expires).encode())
        return valid and int(expires) > time.time()

    def _sign(self, text: str) -> str:
        return hmac.new(self._key, text.encode(), hashlib.sha256).hexdigest()


def _load_secret(data_dir: Path) -> bytes:
    path = data_dir / "session.key"
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(secrets.token_bytes(32))
        path.chmod(0o600)
    return path.read_bytes()
