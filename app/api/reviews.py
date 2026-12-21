from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import select

from app import services
from app.api.deps import NotWhileLabelling, PublisherDep, SessionDep, WorkerDep
from app.auth import require_token
from app.github.publisher import PublishError
from app.models import Review
from app.schemas import CreateReviewRequest, PublishOut, ReviewOut, ReviewSummaryOut

router = APIRouter(prefix="/api/reviews", tags=["reviews"], dependencies=[Depends(require_token)])


@router.post("", status_code=status.HTTP_202_ACCEPTED, dependencies=[NotWhileLabelling])
async def create_review(
    body: CreateReviewRequest, session: SessionDep, worker: WorkerDep, response: Response
) -> ReviewSummaryOut:
    """Queue a review. Returns the existing one if this PR is already queued or running."""
    try:
        review, created = await services.submit_review(session, worker, body.pr_url)
    except ValueError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from error
    if not created:
        response.status_code = status.HTTP_200_OK
    return ReviewSummaryOut.model_validate(review)


@router.get("")
async def list_reviews(
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[ReviewSummaryOut]:
    reviews = await session.scalars(
        select(Review).order_by(Review.id.desc()).limit(limit).offset(offset)
    )
    return [ReviewSummaryOut.model_validate(review) for review in reviews]


@router.get("/{review_id}")
async def get_review(review_id: int, session: SessionDep) -> ReviewOut:
    try:
        return ReviewOut.model_validate(await services.get_review(session, review_id))
    except services.NotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(error)) from error


@router.post("/{review_id}/publish", dependencies=[NotWhileLabelling])
async def publish_review(review_id: int, publisher: PublisherDep) -> PublishOut:
    """Post the approved findings to the pull request. This works once and cannot be undone."""
    try:
        return PublishOut(github_review_url=await publisher.publish(review_id))
    except PublishError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from error
