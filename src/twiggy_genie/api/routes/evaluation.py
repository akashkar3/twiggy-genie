"""Competition evaluation-token route."""

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from twiggy_genie.application.auth import EvaluationTokenService
from twiggy_genie.db.config import get_auth_token_ttl_minutes
from twiggy_genie.db.session import get_db_session
from twiggy_genie.schemas.evaluation import EvaluationTokenRequest, EvaluationTokenResponse

router = APIRouter(prefix="/api/eval", tags=["evaluation"])


@router.post("/token", response_model=EvaluationTokenResponse)
def create_evaluation_token(
    request: EvaluationTokenRequest,
    session: Annotated[Session, Depends(get_db_session)],
) -> EvaluationTokenResponse:
    """Create a fresh evaluation user/profile and return a usable bearer token."""
    token = EvaluationTokenService(session, get_auth_token_ttl_minutes()).create_token(
        request.profile
    )
    return EvaluationTokenResponse(token=token)
