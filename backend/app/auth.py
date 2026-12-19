"""Optional sign-in with one shared password.

Sessions are signed, expiring cookies, so nothing has to be stored per session. Changing the
password signs everyone out. The signing secret and failed attempts are in the database, so that
several servers agree on them.
"""

import hashlib
import hmac
import secrets
import time
from functools import cached_property

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.db import Secret, SignInFailure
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
    def __init__(self, password: str | None, sessions: sessionmaker):
        self.required = password is not None
        self.sessions = sessions
        self._password = (password or "").encode()

    @cached_property
    def _key(self) -> bytes:
        return hmac.digest(_load_secret(self.sessions), self._password, "sha256")

    def sign_in(self, password: str, client: str) -> str:
        """Check a password and return a session token. Limits guesses per client address."""
        client = client[:64]
        mine = SignInFailure.client == client
        correct = hmac.compare_digest(password.encode(), self._password)
        with self.sessions() as session:
            session.execute(
                delete(SignInFailure).where(SignInFailure.at <= time.time() - FAILURE_WINDOW)
            )
            failures = session.scalar(select(func.count()).select_from(SignInFailure).where(mine))
            blocked = failures >= MAX_FAILURES
            if not blocked and correct:
                session.execute(delete(SignInFailure).where(mine))
            elif not blocked:
                session.add(SignInFailure(client=client, at=time.time()))
            session.commit()
        if blocked:
            raise TooManyAttempts("Too many attempts. Wait 15 minutes and try again.")
        if not correct:
            raise WrongPassword("That password is not correct.")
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


def _load_secret(sessions: sessionmaker) -> bytes:
    stored = select(Secret.value).where(Secret.name == "session")
    with sessions() as session:
        if (value := session.scalar(stored)) is not None:
            return value
        session.add(Secret(name="session", value=secrets.token_bytes(32)))
        try:
            session.commit()
        except IntegrityError:  # another server was first
            session.rollback()
        return session.scalar(stored)
