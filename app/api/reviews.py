from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response, status
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.api.deps import SessionDep, WorkerDep
from app.github.client import PullRequestRef
from app.models import Review
from app.schemas import CreateReviewRequest, ReviewOut, ReviewStatus, ReviewSummaryOut

router = APIRouter(prefix="/api/reviews", tags=["reviews"])


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def create_review(
    body: CreateReviewRequest, session: SessionDep, worker: WorkerDep, response: Response
) -> ReviewSummaryOut:
    """Queue a review. Returns the existing one if this PR is already queued or running."""
    try:
        ref = PullRequestRef.from_url(body.pr_url)
    except ValueError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from error
    active = await session.scalar(
        select(Review).where(
            Review.owner == ref.owner,
            Review.repo == ref.repo,
            Review.pr_number == ref.number,
            Review.status.in_([ReviewStatus.QUEUED, ReviewStatus.RUNNING]),
        )
    )
    if active is not None:
        response.status_code = status.HTTP_200_OK
        return ReviewSummaryOut.model_validate(active)
    review = Review(owner=ref.owner, repo=ref.repo, pr_number=ref.number)
    session.add(review)
    await session.commit()
    worker.wake()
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
    review = await session.scalar(
        select(Review)
        .where(Review.id == review_id)
        .options(selectinload(Review.findings), selectinload(Review.agent_runs))
    )
    if review is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "There is no review with this id.")
    return ReviewOut.model_validate(review)
