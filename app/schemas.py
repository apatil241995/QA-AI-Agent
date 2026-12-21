"""Types shared by the agents, the database and the API."""

from datetime import datetime
from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Category(StrEnum):
    BUG = "bug"
    LOGIC = "logic"
    SECURITY = "security"
    PERFORMANCE = "performance"
    QUALITY = "quality"


class Severity(StrEnum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Confidence(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ReviewStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    # Findings are usable, but part of the review did not happen. See `coverage`.
    PARTIAL = "partial"
    FAILED = "failed"
    # An automatic review that was not started. `error` says why.
    HELD = "held"


class RunStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    LIMITED = "limited"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class FindingStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    PUBLISHED = "published"


class PublishStatus(StrEnum):
    """How far posting to GitHub got. A review that was never posted has none of these."""

    POSTING = "posting"
    # A request was sent, but it is not known whether GitHub accepted it.
    UNCONFIRMED = "unconfirmed"
    POSTED = "posted"


class RejectReason(StrEnum):
    FALSE_POSITIVE = "false_positive"
    NOT_FROM_THIS_PR = "not_from_this_pr"
    INTENDED = "intended"
    TOO_MINOR = "too_minor"
    DUPLICATE = "duplicate"
    OTHER = "other"


class FindingDraft(BaseModel):
    """One problem, as reported by a reviewer agent."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(description="One line that names the problem, not the fix.")
    category: Category
    severity: Severity
    confidence: Confidence = Field(
        description="How sure you are that this is a real problem after checking the code."
    )
    path: str = Field(description="Path in the PR head, relative to the repository root.")
    start_line: int = Field(description="First affected line in the PR head version of the file.")
    end_line: int = Field(description="Last affected line. Equal to start_line for one line.")
    explanation: str = Field(
        description="What goes wrong, for which input or state, and what the consequence is."
    )
    evidence: str = Field(
        description="The code you checked that proves it, with path:line references."
    )
    suggested_fix: str = Field(description="How to fix it, in prose.")
    replacement_code: str | None = Field(
        description=(
            "Exact text to put in place of lines start_line to end_line, with indentation and "
            "without line numbers or code fences. Null when the fix is not a drop-in replacement."
        )
    )


class ReviewOutput(BaseModel):
    """The final answer of a reviewer agent."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(description="Two or three sentences: what the PR does and its main risk.")
    findings: list[FindingDraft]


class CreateReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pr_url: str = Field(examples=["https://github.com/owner/repo/pull/123"])


class FindingUpdate(BaseModel):
    """A person's decision on a finding. Fields that are left out stay as they are."""

    model_config = ConfigDict(extra="forbid")

    status: (
        Literal[FindingStatus.PENDING, FindingStatus.APPROVED, FindingStatus.REJECTED] | None
    ) = None
    reject_reason: RejectReason | None = None
    note: str | None = Field(None, max_length=2_000)

    title: str | None = Field(None, min_length=1, max_length=300)
    category: Category | None = None
    severity: Severity | None = None
    explanation: str | None = Field(None, min_length=1, max_length=10_000)
    evidence: str | None = Field(None, max_length=10_000)
    suggested_fix: str | None = Field(None, max_length=10_000)
    replacement_code: str | None = Field(
        None, max_length=20_000, description="Send null to remove it."
    )

    @model_validator(mode="after")
    def _reason_belongs_to_a_rejection(self) -> Self:
        if (self.status is FindingStatus.REJECTED) != (self.reject_reason is not None):
            raise ValueError("Give reject_reason when the status is rejected, and only then.")
        return self

    def edits(self) -> dict[str, str | None]:
        """The content fields to change, with their new values."""
        sent = self.model_dump(
            mode="json", exclude_unset=True, exclude={"status", "reject_reason", "note"}
        )
        return {
            name: value
            for name, value in sent.items()
            if value is not None or name == "replacement_code"
        }


class FindingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    agent_run_id: int
    category: Category
    severity: Severity
    confidence: Confidence
    status: FindingStatus
    title: str
    path: str
    start_line: int
    end_line: int
    in_diff: bool
    explanation: str
    evidence: str
    suggested_fix: str
    replacement_code: str | None
    snippet: str
    verification: str | None


class AgentRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: str
    status: RunStatus
    model: str
    turns: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float
    stop_reason: str | None
    error: str | None


class ReviewSummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    pr_url: str
    title: str | None
    status: ReviewStatus
    automatic: bool
    stage: str | None
    error: str | None
    created_at: datetime
    finished_at: datetime | None


class ReviewOut(ReviewSummaryOut):
    head_sha: str | None
    merge_base_sha: str | None
    summary: str | None
    coverage: dict | None
    cost_usd: float
    publish_status: PublishStatus | None
    publish_message: str | None
    github_review_url: str | None
    findings: list[FindingOut]
    agent_runs: list[AgentRunOut]


class PublishOut(BaseModel):
    github_review_url: str
