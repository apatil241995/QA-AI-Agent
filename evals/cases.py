"""Evaluation cases: real pull requests, pinned to exact commits, with what is known about them."""

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.github.client import PullRequest, PullRequestRef

CASES_DIR = Path(__file__).parent / "cases"


class Location(BaseModel):
    """Lines in the PR head version of a file."""

    model_config = ConfigDict(extra="forbid")

    path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)

    def is_near(self, path: str, start: int, end: int, *, margin: int = 10) -> bool:
        return (
            path == self.path
            and start <= self.end_line + margin
            and end >= self.start_line - margin
        )


class Known(BaseModel):
    """A problem, or a false alarm, that a person has confirmed."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1, description="What goes wrong and why, not how to fix it.")
    locations: list[Location] = []
    source: str = Field(description="How we know: usually the PR that fixed it.")


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    language: Literal["python", "typescript"]
    owner: str
    repo: str
    number: int
    merged: str | None = None
    base_branch: str
    head_sha: str
    merge_base_sha: str
    title: str
    body: str
    # Why this PR is in the set. For a PR without known bugs: why we think it is sound.
    why: str = ""
    # Introduced by this PR. The agent is expected to find each one.
    bugs: list[Known] = []
    # Other problems a person agreed with. Finding them is good, missing them costs nothing.
    real: list[Known] = []
    false_alarms: list[Known] = []
    # Set once a person has checked the labels above.
    confirmed: bool = False

    @property
    def ref(self) -> PullRequestRef:
        return PullRequestRef(self.owner, self.repo, self.number)

    @property
    def url(self) -> str:
        return f"https://github.com/{self.owner}/{self.repo}/pull/{self.number}"

    @property
    def labels_version(self) -> str:
        text = self.model_dump_json(include={"bugs", "real", "false_alarms"})
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def to_pull(self) -> PullRequest:
        return PullRequest(
            ref=self.ref,
            title=self.title,
            body=self.body,
            author="",
            base_branch=self.base_branch,
            head_sha=self.head_sha,
            merge_base_sha=self.merge_base_sha,
        )


def case_id(ref: PullRequestRef) -> str:
    return f"{ref.repo}-{ref.number}".lower()


def load_cases(folder: Path = CASES_DIR) -> dict[str, Case]:
    """All cases by id, including the ones kept out of git because they are private."""
    cases: dict[str, Case] = {}
    for path in sorted([*folder.glob("*.json"), *folder.glob("private/*.json")]):
        case = Case.model_validate_json(path.read_text())
        if case.id != path.stem or case.id in cases:
            raise ValueError(f"{path} needs a unique id that equals its file name.")
        cases[case.id] = case
    return cases


def save_case(case: Case, folder: Path = CASES_DIR, *, private: bool = False) -> Path:
    current = folder / "private" / f"{case.id}.json"
    path = current if private or current.exists() else folder / f"{case.id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(case.model_dump_json(indent=2) + "\n")
    return path


def describe(cases: list[Case]) -> str:
    """Everything a person needs to check the labels, as Markdown."""
    lines = [
        "# Evaluation cases",
        "",
        "Generated from `evals/cases` by `python -m evals cases`. Edit the JSON files, not this.",
        "",
    ]
    for language in ("python", "typescript"):
        group = [case for case in cases if case.language == language]
        with_bugs = [case for case in group if case.bugs]
        lines += [
            f"## {language.capitalize()}: {len(with_bugs)} with a known bug, "
            f"{len(group) - len(with_bugs)} without",
            "",
        ]
        for case in sorted(group, key=lambda case: (not case.bugs, case.id)):
            state = "" if case.confirmed else " (not confirmed)"
            lines += [
                f"### [{case.owner}/{case.repo}#{case.number}]({case.url}){state}",
                "",
                f"{_one_line(case.title)}. Merged {(case.merged or 'never')[:10]}. {case.why}",
                "",
            ]
            for kind, items in (
                ("Bug", case.bugs),
                ("Also real", case.real),
                ("False alarm", case.false_alarms),
            ):
                for item in items:
                    places = ", ".join(_place(case, place) for place in item.locations)
                    lines.append(f"- **{kind}:** {item.summary} {places} ({item.source})")
            lines.append("")
    return "\n".join(lines)


def _place(case: Case, place: Location) -> str:
    span = f"{place.path}:{place.start_line}-{place.end_line}"
    return (
        f"[`{span}`](https://github.com/{case.owner}/{case.repo}/blob/{case.head_sha}/"
        f"{place.path}#L{place.start_line}-L{place.end_line})"
    )


def _one_line(text: str) -> str:
    return " ".join(text.replace("[", "\\[").split())
