"""Turn approved findings into GitHub comments."""

import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from app.models import Finding, Review
from app.schemas import Severity

# GitHub's limit for one comment is 65,536 characters.
MAX_BODY = 65_000
_MAX_INCOMPLETE_SHOWN = 10
_CODE = re.compile(r"(?<!`)(`+)(?!`)[\s\S]*?(?<!`)\1(?!`)")
_MENTION = re.compile(r"(?<![\w/])@(?=[A-Za-z0-9])")
_ISSUE = re.compile(r"(?<![\w/&])#(?=\d)")


@dataclass(frozen=True, slots=True)
class InlineComment:
    path: str
    start_line: int
    end_line: int
    body: str

    def to_request(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "path": self.path,
            "line": self.end_line,
            "side": "RIGHT",
            "body": self.body,
        }
        if self.start_line < self.end_line:
            data |= {"start_line": self.start_line, "start_side": "RIGHT"}
        return data


@dataclass(frozen=True, slots=True)
class ReviewPost:
    """Exactly what will be sent to GitHub."""

    body: str
    comments: list[InlineComment]


def build_post(
    review: Review, findings: list[Finding], *, marker: str = "", inline: bool = True
) -> ReviewPost:
    """With `inline` off, every finding goes in the main text."""
    ordered = sorted(findings, key=lambda f: (list(Severity).index(Severity(f.severity)), f.id))
    on_lines = [finding for finding in ordered if inline and finding.in_diff]
    elsewhere = [finding for finding in ordered if finding not in on_lines]

    count = f"{len(ordered)} finding{'' if len(ordered) == 1 else 's'}"
    parts = [
        f"**AI-assisted review: {count}**\n\n"
        f"For commit {(review.head_sha or '')[:10]}. A person checked each finding before it was "
        "posted."
    ]
    if elsewhere:
        if on_lines:
            parts.append("These findings are about code outside the changed lines:")
        parts.extend(_section(review, finding) for finding in elsewhere)
    incomplete = (review.coverage or {}).get("incomplete") or []
    if incomplete:
        shown = [f"- {plain(reason)}" for reason in incomplete[:_MAX_INCOMPLETE_SHOWN]]
        if len(incomplete) > len(shown):
            shown.append(f"- and {len(incomplete) - len(shown)} more")
        parts.append("**Not fully reviewed**\n\n" + "\n".join(shown))
    if marker:
        parts.append(marker)
    return ReviewPost(
        body="\n\n".join(parts),
        comments=[
            InlineComment(f.path, f.start_line, f.end_line, _comment(f, suggestion=True))
            for f in on_lines
        ],
    )


def _section(review: Review, finding: Finding) -> str:
    lines = f"{finding.start_line}"
    anchor = f"L{finding.start_line}"
    if finding.end_line > finding.start_line:
        lines += f"-{finding.end_line}"
        anchor += f"-L{finding.end_line}"
    url = (
        f"https://github.com/{review.owner}/{review.repo}/blob/{review.head_sha}/"
        f"{quote(finding.path)}#{anchor}"
    )
    place = f"{code_span(f'{finding.path}:{lines}')} ([view]({url}))"
    return f"---\n\n{place}\n\n{_comment(finding, suggestion=False)}"


def _comment(finding: Finding, *, suggestion: bool) -> str:
    heading = f"**{finding.severity.capitalize()} ({finding.category}): {plain(finding.title)}**"
    parts = [heading, plain(finding.explanation)]
    if finding.suggested_fix.strip():
        parts.append(f"**Suggested fix:** {plain(finding.suggested_fix)}")
    if finding.replacement_code is not None:
        # GitHub shows a button to apply a "suggestion" block to the commented lines.
        parts.append(fenced(finding.replacement_code, "suggestion" if suggestion else ""))
    if finding.evidence.strip():
        parts.append(
            f"<details><summary>Evidence</summary>\n\n{plain(finding.evidence)}\n\n</details>"
        )
    return "\n\n".join(parts)


def plain(text: str) -> str:
    """Keep GitHub from reading prose as something else. Code in backticks is left alone.

    Without this, "@property" notifies the user called property, "#1" links to an issue, and
    "<Button>" vanishes because it looks like HTML.
    """

    def escape(prose: str) -> str:
        prose = prose.replace("<", "&lt;")
        return _ISSUE.sub("#<!-- -->", _MENTION.sub("@<!-- -->", prose))

    out, position = [], 0
    for match in _CODE.finditer(text):
        out += [escape(text[position : match.start()]), match[0]]
        position = match.end()
    return "".join([*out, escape(text[position:])])


def fenced(code: str, language: str) -> str:
    """A code block whose fence is longer than any run of backticks inside it."""
    fence = "`" * max(3, _longest_run(code) + 1)
    body = f"{code.removesuffix(chr(10))}\n" if code else ""
    return f"{fence}{language}\n{body}{fence}"


def code_span(text: str) -> str:
    ticks = "`" * (_longest_run(text) + 1)
    space = " " if "`" in text else ""
    return f"{ticks}{space}{text}{space}{ticks}"


def _longest_run(text: str) -> int:
    return max((len(run) for run in re.findall(r"`+", text)), default=0)
