import re
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

type Effort = Literal["low", "medium", "high", "xhigh", "max"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_REPOSITORY = re.compile(r"[a-z0-9-]+/[a-z0-9._-]+")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_ignore_empty=True, extra="ignore"
    )

    github_token: SecretStr | None = None
    # A GitHub App, used instead of the token wherever it is installed. Its App ID or client ID.
    github_app_id: str | None = None
    github_app_private_key_path: Path | None = None
    # GitHub signs its events with this, which is how we know that they are real.
    github_webhook_secret: SecretStr | None = Field(default=None, min_length=16)

    # Pull requests in these repositories are reviewed without anyone asking: "owner/a, owner/b".
    auto_review_repos: Annotated[frozenset[str], NoDecode] = frozenset()
    # An automatic review starts only if its own cost limit still fits in this, over 24 hours.
    auto_review_daily_cost_usd: float = 20.0
    # How long to wait for more commits before an automatic review starts.
    auto_review_wait_seconds: float = 120

    # Leave unset to use the `ant auth login` sign-in or the process environment.
    anthropic_api_key: SecretStr | None = None

    # Protects the dashboard and the API. A random one is made at each start if this is unset.
    app_password: SecretStr | None = Field(default=None, min_length=8)

    data_dir: Path = PROJECT_ROOT / "data"
    database_url: str | None = None
    allowed_hosts: list[str] = ["127.0.0.1", "localhost"]

    model: str = "claude-opus-5-5"
    # "single": one agent looks at everything. "team": several reviewers and a verifier.
    review_mode: Literal["single", "team"] = "single"
    reviewer_effort: Effort = "high"
    verifier_effort: Effort = "high"
    max_output_tokens: int = 64_000
    max_turns: int = 40
    max_cost_usd: float = 5.0

    max_diff_lines: int = 12_000
    max_file_diff_lines: int = 3_000
    max_indexed_files: int = 10_000
    git_timeout_seconds: float = 300
    linter_timeout_seconds: float = 120

    @field_validator("auto_review_repos", mode="before")
    @classmethod
    def _split_repositories(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        names = value.replace(",", " ").lower().split()
        for name in names:
            if not _REPOSITORY.fullmatch(name):
                raise ValueError(f"'{name}' is not a repository. Write it as owner/repo.")
        return frozenset(names)

    @field_validator("github_app_private_key_path")
    @classmethod
    def _from_project_root(cls, value: Path | None) -> Path | None:
        return PROJECT_ROOT / value.expanduser() if value else None

    @model_validator(mode="after")
    def _settings_that_belong_together(self) -> Self:
        if (self.github_app_id is None) != (self.github_app_private_key_path is None):
            raise ValueError("Set GITHUB_APP_ID and GITHUB_APP_PRIVATE_KEY_PATH together.")
        if self.auto_review_repos and self.github_webhook_secret is None:
            raise ValueError("AUTO_REVIEW_REPOS needs GITHUB_WEBHOOK_SECRET.")
        return self

    @property
    def resolved_database_url(self) -> str:
        return self.database_url or f"sqlite+aiosqlite:///{self.data_dir / 'reviews.db'}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
