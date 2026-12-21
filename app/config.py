from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

type Effort = Literal["low", "medium", "high", "xhigh", "max"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_ignore_empty=True, extra="ignore"
    )

    github_token: SecretStr | None = None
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

    @property
    def resolved_database_url(self) -> str:
        return self.database_url or f"sqlite+aiosqlite:///{self.data_dir / 'reviews.db'}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
