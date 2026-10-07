from fastapi import APIRouter, Depends, HTTPException, status

from backend.api.dependencies import get_current_user
from backend.models.user import User
from backend.schemas.study_observability import LLMGuidanceStudyObservabilityResponse
from backend.services.study_observability import (
    StudyObservabilityInvalid,
    StudyObservabilityUnavailable,
    get_llm_guidance_study_observability,
)


router = APIRouter(prefix="/research", tags=["Research"])


@router.get(
    "/llm-guidance-study/observability",
    response_model=LLMGuidanceStudyObservabilityResponse,
)
def get_llm_guidance_study_observability_route(
    current_user: User = Depends(get_current_user),
):
    del current_user
    try:
        return get_llm_guidance_study_observability()
    except StudyObservabilityUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except StudyObservabilityInvalid as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Stored LLM guidance study evidence is invalid or inconsistent.") from exc
