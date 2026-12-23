"""FastAPI dependencies for database sessions and bearer authentication."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from twiggy_genie.application.auth import AuthenticatedPrincipal, BearerTokenAuthenticator
from twiggy_genie.db.session import get_db_session

_bearer_scheme = HTTPBearer(auto_error=False)


def get_authenticated_principal(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    session: Annotated[Session, Depends(get_db_session)],
) -> AuthenticatedPrincipal:
    """Validate the bearer token and derive user identity from its database row."""
    if credentials is None or credentials.scheme.casefold() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A valid bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    principal = BearerTokenAuthenticator().authenticate(session, credentials.credentials)
    if principal is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A valid bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return principal
