"""One password protects everything. The API takes it as a bearer token, the dashboard as a login.

Dashboard sessions live in memory, so a restart signs everyone out.
"""

import secrets
import time
from dataclasses import dataclass, field
from typing import Annotated

from fastapi import Depends, Form, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

COOKIE = "pr_review_session"
SESSION_SECONDS = 12 * 60 * 60


class LoginRequired(Exception):
    pass


@dataclass(slots=True)
class Session:
    expires_at: float
    csrf_token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    # A message to show once on the next page: (kind, text).
    flash: tuple[str, str] | None = None

    def take_flash(self) -> tuple[str, str] | None:
        message, self.flash = self.flash, None
        return message


class Auth:
    def __init__(self, password: str) -> None:
        self._password = password.encode()
        self._sessions: dict[str, Session] = {}

    def is_password(self, candidate: str) -> bool:
        return secrets.compare_digest(candidate.encode(), self._password)

    def start_session(self) -> str:
        now = time.monotonic()
        self._sessions = {t: s for t, s in self._sessions.items() if s.expires_at > now}
        token = secrets.token_urlsafe(32)
        self._sessions[token] = Session(expires_at=now + SESSION_SECONDS)
        return token

    def session(self, token: str | None) -> Session | None:
        session = self._sessions.get(token or "")
        return session if session and session.expires_at > time.monotonic() else None

    def end_session(self, token: str | None) -> None:
        self._sessions.pop(token or "", None)


def require_token(
    request: Request,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(HTTPBearer(auto_error=False, description="The value of APP_PASSWORD.")),
    ],
) -> None:
    if credentials is None or not request.app.state.auth.is_password(credentials.credentials):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Send APP_PASSWORD as a bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def require_login(request: Request) -> Session:
    session = request.app.state.auth.session(request.cookies.get(COOKIE))
    if session is None:
        raise LoginRequired
    return session


LoginDep = Annotated[Session, Depends(require_login)]


def require_form(session: LoginDep, csrf_token: Annotated[str, Form()] = "") -> Session:
    """For form posts: also proves that the form came from our own page."""
    if not secrets.compare_digest(csrf_token.encode(), session.csrf_token.encode()):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "The form has expired. Reload the page.")
    return session


FormDep = Annotated[Session, Depends(require_form)]
