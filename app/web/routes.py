"""The dashboard: plain HTML forms, no JavaScript. Every form post ends in a redirect."""

import asyncio
from collections import Counter
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Form, Request, Response, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError
from sqlalchemy import func, select

from app import services
from app.agents.team import ROLE_LABELS
from app.api.deps import NotWhileLabelling, PublisherDep, SessionDep, WorkerDep
from app.auth import COOKIE, SESSION_SECONDS, FormDep, LoginDep, Session
from app.github.markdown import build_post
from app.github.publisher import PublishError, check_ready, check_size
from app.models import Finding, Review
from app.schemas import (
    Category,
    Confidence,
    FindingStatus,
    FindingUpdate,
    PublishStatus,
    RejectReason,
    ReviewStatus,
    Severity,
)

router = APIRouter(include_in_schema=False)
_PAGE_SIZE = 30

REJECT_LABELS = {
    RejectReason.FALSE_POSITIVE: "Not a real problem",
    RejectReason.NOT_FROM_THIS_PR: "Was there before this PR",
    RejectReason.INTENDED: "Intended behaviour",
    RejectReason.TOO_MINOR: "Too minor to raise",
    RejectReason.DUPLICATE: "Duplicate of another finding",
    RejectReason.OTHER: "Other",
}


def _snippet_lines(finding: Finding) -> list[tuple[str, str, bool]]:
    """(line number, code, whether the finding is about this line)"""
    rows = []
    for row in finding.snippet.split("\n"):
        number, _, code = row.lstrip().partition(" ")
        affected = number.isdigit() and finding.start_line <= int(number) <= finding.end_line
        rows.append((number, code, affected))
    return rows


templates = Jinja2Templates(Path(__file__).parent / "templates")
templates.env.filters["snippet_lines"] = _snippet_lines
templates.env.globals |= {
    "reject_labels": REJECT_LABELS,
    "severities": list(Severity),
    "categories": list(Category),
}


def _page(request: Request, session: Session, name: str, **context: object) -> HTMLResponse:
    values = {
        "session": session,
        "flash": session.take_flash(),
        "labelling": request.app.state.labelling,
        **context,
    }
    return templates.TemplateResponse(request, name, values)


def _go(path: str) -> RedirectResponse:
    return RedirectResponse(path, status.HTTP_303_SEE_OTHER)


@router.get("/login")
async def login_page(request: Request) -> Response:
    if request.app.state.auth.session(request.cookies.get(COOKIE)):
        return _go("/")
    return templates.TemplateResponse(request, "login.html", {"wrong": False})


@router.post("/login")
async def log_in(request: Request, password: Annotated[str, Form()] = "") -> Response:
    auth = request.app.state.auth
    if not auth.is_password(password):
        await asyncio.sleep(1)  # slows down guessing
        return templates.TemplateResponse(
            request, "login.html", {"wrong": True}, status_code=status.HTTP_401_UNAUTHORIZED
        )
    response = _go("/")
    response.set_cookie(
        COOKIE,
        auth.start_session(),
        max_age=SESSION_SECONDS,
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
    )
    return response


@router.post("/logout")
async def log_out(request: Request, _: FormDep) -> Response:
    request.app.state.auth.end_session(request.cookies.get(COOKIE))
    response = _go("/login")
    response.delete_cookie(COOKIE)
    return response


@router.get("/")
async def review_list(
    request: Request, login: LoginDep, db: SessionDep, before: int | None = None
) -> Response:
    query = select(Review).order_by(Review.id.desc()).limit(_PAGE_SIZE + 1)
    if before is not None:
        query = query.where(Review.id < before)
    reviews = list(await db.scalars(query))
    older = reviews[_PAGE_SIZE - 1].id if len(reviews) > _PAGE_SIZE else None
    reviews = reviews[:_PAGE_SIZE]
    rows = await db.execute(
        select(Finding.review_id, Finding.status, func.count())
        .where(Finding.review_id.in_([review.id for review in reviews]))
        .group_by(Finding.review_id, Finding.status)
    )
    counts: dict[int, Counter[str]] = {review.id: Counter() for review in reviews}
    for review_id, finding_status, count in rows:
        counts[review_id][finding_status] = count
    return _page(
        request,
        login,
        "reviews.html",
        reviews=reviews,
        counts=counts,
        older=older,
        # In an evaluation, several reviews of one PR are all wanted.
        replaced={} if request.app.state.labelling else await services.replaced_by(db, reviews),
    )


@router.post("/reviews", dependencies=[NotWhileLabelling])
async def submit(
    login: FormDep, db: SessionDep, worker: WorkerDep, pr_url: Annotated[str, Form()] = ""
) -> Response:
    try:
        review, created = await services.submit_review(db, worker, pr_url)
    except ValueError as error:
        login.flash = ("error", f"{error}.")
        return _go("/")
    if not created:
        login.flash = ("info", "This PR is already being reviewed.")
    return _go(f"/reviews/{review.id}")


@router.get("/reviews/{review_id}")
async def review_page(
    request: Request, review_id: int, login: LoginDep, db: SessionDep
) -> Response:
    review = await services.get_review(db, review_id)
    if login.flash == ("error", review.publish_message):
        login.flash = None  # the page shows this message anyway
    active = review.status in {ReviewStatus.QUEUED, ReviewStatus.RUNNING}
    findings = sorted(review.findings, key=_by_importance)
    labelling = request.app.state.labelling
    replaced = {} if labelling else await services.replaced_by(db, [review])
    return _page(
        request,
        login,
        "review.html",
        review=review,
        findings=findings,
        counts=Counter(finding.status for finding in findings),
        agents={run.id: ROLE_LABELS.get(run.role, run.role) for run in review.agent_runs},
        not_ready=_not_ready(review),
        newer=replaced.get(review.id),
        active=active,
        refresh=active or review.publish_status == PublishStatus.POSTING,
    )


@router.post("/findings/{finding_id}/decision")
async def decide(
    finding_id: int,
    login: FormDep,
    db: SessionDep,
    decision: Annotated[str, Form()],
    reject_reason: Annotated[str, Form()] = "",
    note: Annotated[str, Form()] = "",
) -> Response:
    values: dict[str, object] = {"status": decision, "note": note.strip() or None}
    if decision == FindingStatus.REJECTED:
        values["reject_reason"] = reject_reason or None
    return await _apply(db, login, finding_id, values)


@router.post("/findings/{finding_id}/edit")
async def edit(
    finding_id: int,
    login: FormDep,
    db: SessionDep,
    title: Annotated[str, Form()],
    category: Annotated[str, Form()],
    severity: Annotated[str, Form()],
    explanation: Annotated[str, Form()],
    evidence: Annotated[str, Form()] = "",
    suggested_fix: Annotated[str, Form()] = "",
    replacement_code: Annotated[str, Form()] = "",
    delete_if_empty: Annotated[bool, Form()] = False,
) -> Response:
    values = {
        "status": FindingStatus.APPROVED,
        "title": " ".join(title.split()),
        "category": category,
        "severity": severity,
        # Browsers send every line break in a text box as CRLF.
        "explanation": _unix(explanation).strip(),
        "evidence": _unix(evidence),
        "suggested_fix": _unix(suggested_fix),
        # An empty replacement means deleting the lines. None means no replacement is offered.
        "replacement_code": _unix(replacement_code) or ("" if delete_if_empty else None),
    }
    return await _apply(db, login, finding_id, values)


async def _apply(
    db: SessionDep, login: Session, finding_id: int, values: dict[str, object]
) -> Response:
    finding = await db.get(Finding, finding_id)
    if finding is None:
        raise services.NotFoundError("There is no finding with this id.")
    back = _go(f"/reviews/{finding.review_id}#finding-{finding_id}")
    await db.rollback()  # end the read, so the decision starts with a fresh transaction
    try:
        await services.decide(db, finding_id, FindingUpdate.model_validate(values))
    except ValidationError as error:
        problem = error.errors()[0]
        field = ".".join(map(str, problem["loc"]))
        login.flash = ("error", f"Not saved. {field or 'Decision'}: {problem['msg']}")
    except services.LockedError as error:
        login.flash = ("error", str(error))
    return back


@router.get("/reviews/{review_id}/publish", dependencies=[NotWhileLabelling])
async def publish_page(
    request: Request, review_id: int, login: LoginDep, db: SessionDep
) -> Response:
    """Shows exactly what will be posted, before anything is."""
    review = await services.get_review(db, review_id)
    if problem := _not_ready(review):
        login.flash = ("error", problem)
        return _go(f"/reviews/{review_id}")
    approved = [f for f in review.findings if f.status == FindingStatus.APPROVED]
    post = build_post(review, approved)
    try:
        check_size(post)
    except PublishError as error:
        login.flash = ("error", str(error))
        return _go(f"/reviews/{review_id}")
    return _page(
        request,
        login,
        "publish.html",
        review=review,
        post=post,
        has_app=request.app.state.has_github_app,
    )


@router.post("/reviews/{review_id}/publish", dependencies=[NotWhileLabelling])
async def publish(review_id: int, login: FormDep, publisher: PublisherDep) -> Response:
    try:
        await publisher.publish(review_id)
    except PublishError as error:
        login.flash = ("error", str(error))
    return _go(f"/reviews/{review_id}")


def _not_ready(review: Review) -> str | None:
    """Why this review cannot be posted now, or None if it can."""
    if review.publish_status == PublishStatus.POSTED:
        return "This review has already been posted."
    if review.publish_status == PublishStatus.POSTING:
        return "This review is being posted right now."
    try:
        check_ready(review.findings)
    except PublishError as error:
        return str(error)
    return None


def _by_importance(finding: Finding) -> tuple[int, int, int]:
    return (
        list(Severity).index(Severity(finding.severity)),
        list(Confidence).index(Confidence(finding.confidence)),
        finding.id,
    )


def _unix(text: str) -> str:
    return text.replace("\r\n", "\n")
