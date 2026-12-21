from fastapi import APIRouter, Depends, HTTPException, status

from app import services
from app.api.deps import SessionDep
from app.auth import require_token
from app.schemas import FindingOut, FindingUpdate

router = APIRouter(prefix="/api/findings", tags=["findings"], dependencies=[Depends(require_token)])


@router.patch("/{finding_id}")
async def update_finding(finding_id: int, body: FindingUpdate, session: SessionDep) -> FindingOut:
    """Approve, reject, reopen or edit a finding."""
    try:
        return FindingOut.model_validate(await services.decide(session, finding_id, body))
    except services.NotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(error)) from error
    except services.LockedError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from error
