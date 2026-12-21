"""Types shared by the agents, the database and the API."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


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


class FindingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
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
    findings: list[FindingOut]
    agent_runs: list[AgentRunOut]
