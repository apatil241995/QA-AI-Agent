"""Turn graded reviews into numbers, and say how far to trust them."""

import math
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from statistics import mean, median

from app.agents.team import ROLE_LABELS
from app.models import Finding, Review
from app.schemas import FindingStatus, ReviewStatus
from evals.cases import Case
from evals.grade import ReviewGrade, grade_version
from evals.runner import Run

_MODES = {"single": "one agent", "team": "a team of reviewers with a checker"}


class Verdict(StrEnum):
    CAUGHT = "caught"  # a known bug that the PR introduced
    REAL = "real"  # another problem a person agreed with
    WRONG = "wrong"
    DUPLICATE = "duplicate"  # says the same as an earlier finding in the review
    UNJUDGED = "unjudged"  # new, so a person has to look at it

    @property
    def useful(self) -> bool:
        return self in {Verdict.CAUGHT, Verdict.REAL}


@dataclass(slots=True)
class ReviewScore:
    case: Case
    repeat: int
    review: Review
    verdicts: dict[int, Verdict] = field(default_factory=dict)
    # Positions in case.bugs of the bugs that were found.
    caught: set[int] = field(default_factory=set)
    # Why this review has no score. It is never counted as "found nothing".
    problem: str | None = None
    # Judge decisions that disagree with the line numbers, for a person to check.
    doubts: list[str] = field(default_factory=list)


def score_run(
    run: Run,
    reviews: dict[int, Review],
    cases: dict[str, Case],
    grades: dict[int, ReviewGrade],
    judge_model: str,
) -> list[ReviewScore]:
    return [
        _score(
            cases[item.case_id],
            item.repeat,
            reviews[item.review_id],
            grades.get(item.review_id),
            judge_model,
        )
        for item in run.info.items
        if item.case_id in cases
    ]


def _score(
    case: Case, repeat: int, review: Review, grade: ReviewGrade | None, judge_model: str
) -> ReviewScore:
    score = ReviewScore(case, repeat, review)
    if review.status == ReviewStatus.FAILED:
        score.problem = f"review failed: {review.error}"
    elif review.status not in {ReviewStatus.COMPLETED, ReviewStatus.PARTIAL}:
        score.problem = "not reviewed yet"
    elif review.findings and (
        grade is None or grade.version != grade_version(review, case, judge_model)
    ):
        score.problem = "not graded yet"
    elif review.findings and grade and grade.error:
        score.problem = f"grading failed: {grade.error}"
    if score.problem:
        return score

    seen: set[tuple[str, int]] = set()
    for finding in review.findings:
        match = grade.findings[finding.id] if grade else None
        known = (match.kind, match.index) if match and match.kind else None
        verdict = _verdict(finding, known, seen)
        score.verdicts[finding.id] = verdict
        if known and verdict.useful:
            seen.add(known)
        if known and verdict is Verdict.CAUGHT:
            score.caught.add(known[1])
        score.doubts += _doubts(case, finding, known, match.reason if match else "")
    score.doubts += _thrown_out(case, review, score.caught)
    return score


def _thrown_out(case: Case, review: Review, caught: set[int]) -> list[str]:
    """Known bugs that a reviewer may have found, but that the checker then ruled out."""
    return [
        f"{case.id}: the known bug was missed, but the checker ruled out “{item['title']}” next "
        f"to it, at {item['path']}:{item['start_line']}. {item['reason']}"
        for item in (review.coverage or {}).get("ruled_out", [])
        if item["duplicate_of"] is None
        and any(
            place.is_near(item["path"], item["start_line"], item["start_line"])
            for index, bug in enumerate(case.bugs)
            if index not in caught
            for place in bug.locations
        )
    ]


def _verdict(
    finding: Finding, known: tuple[str, int] | None, seen: set[tuple[str, int]]
) -> Verdict:
    # What a person decided about this very finding comes before any comparison.
    if finding.decisions and finding.status == FindingStatus.REJECTED:
        duplicate = finding.decisions[-1].reject_reason == "duplicate"
        return Verdict.DUPLICATE if duplicate else Verdict.WRONG
    if known in seen:
        return Verdict.DUPLICATE
    if known and known[0] == "bugs":
        return Verdict.CAUGHT
    if known and known[0] == "real":
        return Verdict.REAL
    if finding.decisions and finding.status == FindingStatus.APPROVED:
        return Verdict.REAL
    return Verdict.WRONG if known else Verdict.UNJUDGED


def _doubts(case: Case, finding: Finding, known: tuple[str, int] | None, reason: str) -> list[str]:
    def near(index: int) -> bool:
        return any(
            place.is_near(finding.path, finding.start_line, finding.end_line)
            for place in case.bugs[index].locations
        )

    where = f"{case.id}: “{finding.title}” at {finding.path}:{finding.start_line}"
    if known and known[0] == "bugs":
        if near(known[1]):
            return []
        return [f"{where} counts as the known bug, but points somewhere else. {reason}"]
    if any(near(index) for index in range(len(case.bugs))):
        return [f"{where} is next to the known bug, but counts as something else. {reason}"]
    return []


def report(run: Run, scores: list[ReviewScore], grades: dict[int, ReviewGrade]) -> str:
    groups = {
        "All": scores,
        "Python": [s for s in scores if s.case.language == "python"],
        "TypeScript": [s for s in scores if s.case.language == "typescript"],
    }
    groups = {name: group for name, group in groups.items() if group}
    columns = [summarise(group) for group in groups.values()]
    config = run.info.config
    reviews_cost = sum(s.review.cost_usd for s in scores)
    judge_cost = sum(grade.cost_usd for grade in grades.values())
    lines = [
        f"# Evaluation run: {run.info.name}",
        "",
        f"Started {run.info.created_at[:16].replace('T', ' ')} UTC. "
        f"{config.get('provider', 'anthropic')} {config['model']} at "
        f"{config['effort']} effort, {_MODES[config['review_mode']]}, {config['repeats']} "
        f"{'pass' if config['repeats'] == 1 else 'passes'} over "
        f"{len({s.case.id for s in scores})} PRs, code {config['code']}. "
        f"Total cost ${reviews_cost + judge_cost:.2f}, of which ${judge_cost:.2f} for grading.",
        "",
        *(f"> **{warning}**\n" for warning in _warnings(run, scores)),
        "| | " + " | ".join(groups) + " |",
        "|---|" + "---|" * len(groups),
        *(
            f"| {label} | " + " | ".join(column[label] for column in columns) + " |"
            for label in columns[0]
        ),
        "",
        "Ranges after “likely” are 95% intervals. With this few PRs they are wide, so compare two "
        "versions on the same PRs and do not read much into small differences.",
        "",
    ]
    lines += _agent_table(scores)
    lines += _bug_table(scores)
    for title, items in (
        ("Not scored", [f"{s.case.id}, pass {s.repeat}: {s.problem}" for s in scores if s.problem]),
        ("Check these grades by hand", [doubt for s in scores for doubt in s.doubts]),
    ):
        if items:
            lines += [f"## {title}", "", *(f"- {' '.join(item.split())}" for item in items), ""]
    return "\n".join(lines)


def summarise(scores: list[ReviewScore]) -> dict[str, str]:
    done = [s for s in scores if s.problem is None]
    sound = [s for s in done if not s.case.bugs]
    verdicts = Counter(verdict for s in done for verdict in s.verdicts.values())
    chances = sum(len(s.case.bugs) for s in done)
    caught = sum(len(s.caught) for s in done)
    # Passes over the same PR are not independent, so only distinct bugs count for the range.
    bugs = sum(len(case.bugs) for case in {s.case.id: s.case for s in done}.values())
    minutes = [
        (s.review.finished_at - s.review.started_at).total_seconds() / 60
        for s in done
        if s.review.finished_at and s.review.started_at
    ]
    costs = [s.review.cost_usd for s in done]
    return {
        "Reviews scored": f"{len(done)} of {len(scores)}",
        "**Known bugs caught**": _rate(caught, chances, bugs),
        "**Findings that are useful**": _useful(verdicts),
        "Wrong or repeated findings per PR": _per_pr(done),
        "The same, on PRs without a known bug": _per_pr(sound),
        "New findings nobody has judged": str(verdicts[Verdict.UNJUDGED]),
        "Cost per review": _spread(costs, "${:.2f}"),
        "Minutes per review": _spread(minutes, "{:.1f}"),
    }


def _rate(hits: int, chances: int, independent: int) -> str:
    if not chances:
        return "no data"
    low, high = wilson(hits / chances, independent)
    return f"{hits} of {chances} ({hits / chances:.0%}, likely {low:.0%} to {high:.0%})"


def _useful(verdicts: Counter[Verdict]) -> str:
    useful = verdicts[Verdict.CAUGHT] + verdicts[Verdict.REAL]
    total = verdicts.total()
    if not total:
        return "no findings"
    open_ = verdicts[Verdict.UNJUDGED]
    if not open_:
        return f"{useful} of {total} ({useful / total:.0%})"
    return f"{useful / total:.0%} to {(useful + open_) / total:.0%}, {open_} of {total} not judged"


def _per_pr(scores: list[ReviewScore]) -> str:
    if not scores:
        return "no data"
    verdicts = Counter(verdict for s in scores for verdict in s.verdicts.values())
    wrong = (verdicts[Verdict.WRONG] + verdicts[Verdict.DUPLICATE]) / len(scores)
    most = wrong + verdicts[Verdict.UNJUDGED] / len(scores)
    return f"{wrong:.1f}" if most == wrong else f"{wrong:.1f} to {most:.1f}"


def _spread(values: list[float], form: str) -> str:
    if not values:
        return "no data"
    middle, average, most = (form.format(v) for v in (median(values), mean(values), max(values)))
    return f"median {middle}, mean {average}, highest {most}"


def wilson(share: float, count: int) -> tuple[float, float]:
    """95% interval for a share. Unlike the simplest formula, it also works for 0% and 100%."""
    z = 1.96
    centre = share + z * z / (2 * count)
    margin = z * math.sqrt(share * (1 - share) / count + z * z / (4 * count * count))
    scale = 1 + z * z / count
    return max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale)


def _agent_table(scores: list[ReviewScore]) -> list[str]:
    """For a team: what each agent contributes, and what it costs."""
    done = [score for score in scores if score.problem is None]
    agents = [(score, agent) for score in done for agent in score.review.agent_runs]
    roles = [role for role in ROLE_LABELS if any(agent.role == role for _, agent in agents)]
    if len(roles) < 2:
        return []
    found: dict[str, Counter[Verdict]] = {role: Counter() for role in roles}
    for score in done:
        role_of = {agent.id: agent.role for agent in score.review.agent_runs}
        for finding in score.review.findings:
            found[role_of[finding.agent_run_id]][score.verdicts[finding.id]] += 1
    rows = []
    for role in roles:
        cost = sum(agent.cost_usd for _, agent in agents if agent.role == role) / len(done)
        counts = found[role]
        wrong = counts[Verdict.WRONG] + counts[Verdict.DUPLICATE]
        numbers = (
            ["", "", "", ""]
            if role == "verifier"
            else [
                str(counts[Verdict.CAUGHT]),
                str(counts[Verdict.REAL]),
                str(wrong),
                str(counts[Verdict.UNJUDGED]),
            ]
        )
        label = ROLE_LABELS[role].capitalize()
        rows.append(f"| {label} | {' | '.join(numbers)} | ${cost:.2f} |")
    ruled_out = [
        item for score in done for item in (score.review.coverage or {}).get("ruled_out", [])
    ]
    repeated = sum(item["duplicate_of"] is not None for item in ruled_out)
    return [
        "## Agents",
        "",
        "| | Known bugs | Also real | Wrong or repeated | Not judged | Cost per review |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        f"The checker also ruled out {len(ruled_out) - repeated} findings as not real and "
        f"{repeated} as duplicates. A duplicate counts only for the agent whose finding was kept.",
        "",
    ]


def _bug_table(scores: list[ReviewScore]) -> list[str]:
    rows = []
    for case in {s.case.id: s.case for s in scores}.values():
        done = [s for s in scores if s.case.id == case.id and s.problem is None]
        for index, bug in enumerate(case.bugs):
            found = sum(index in s.caught for s in done)
            summary = " ".join(bug.summary.split()).replace("|", "\\|")
            rows.append(f"| [{case.id}]({case.url}) | {summary} | {found} of {len(done)} |")
    return (
        ["## Known bugs", "", "| PR | Bug | Caught |", "|---|---|---|", *rows, ""] if rows else []
    )


def _warnings(run: Run, scores: list[ReviewScore]) -> list[str]:
    cases = {s.case.id: s.case for s in scores}.values()
    unconfirmed = sum(not case.confirmed for case in cases)
    expected = run.info.config["model"]
    other = {
        agent.model
        for s in scores
        for agent in s.review.agent_runs
        if agent.turns and not agent.model.startswith(str(expected))
    }
    partial = sum(s.review.status == ReviewStatus.PARTIAL for s in scores)
    missing = sum(s.problem is not None for s in scores)
    return [
        text
        for text, applies in (
            (f"Draft: the labels of {unconfirmed} PRs are not confirmed.", unconfirmed),
            (f"{missing} reviews have no score. They are listed below and left out.", missing),
            (f"Some answers came from another model: {', '.join(sorted(other))}.", other),
            (f"{partial} reviews are incomplete: a file was skipped or an agent failed.", partial),
        )
        if applies
    ]
