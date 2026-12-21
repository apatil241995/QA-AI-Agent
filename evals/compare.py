"""Decide whether one version of the agent is better than another, on the same pull requests."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction

from evals.runner import Run
from evals.score import ReviewScore, Verdict, summarise

# How often luck alone may produce a difference that we still call an improvement.
_MAX_CHANCE = 0.05
RULE = (
    "Rule, fixed before any run: a version is better if it catches more known bugs or reports "
    "fewer wrong findings, by more than luck explains (at most 5%), and is not worse at the other."
)


@dataclass(frozen=True, slots=True)
class Difference:
    """Per pull request, how much better the second version did. Negative means worse."""

    by_case: dict[str, Fraction]

    @property
    def total(self) -> Fraction:
        return sum(self.by_case.values(), Fraction(0))

    @property
    def chance(self) -> float:
        """How often equally good versions would differ at least this much in this direction.

        If they are equally good, each PR could just as well have gone the other way round. This
        counts all combinations of that (a sign-flip test), which is exact for few PRs too.
        """
        sums = Counter({Fraction(0): 1})
        for value in self.by_case.values():
            if value:
                flipped: Counter[Fraction] = Counter()
                for total, count in sums.items():
                    flipped[total + value] += count
                    flipped[total - value] += count
                sums = flipped
        return sum(n for total, n in sums.items() if total >= self.total) / sums.total()

    @property
    def is_better(self) -> bool:
        return self.total > 0 and self.chance <= _MAX_CHANCE


def compare(
    first: Run, first_scores: list[ReviewScore], second: Run, second_scores: list[ReviewScore]
) -> str:
    names = (first.info.name, second.info.name)
    scored = [_by_case(first_scores), _by_case(second_scores)]
    shared = sorted(scored[0].keys() & scored[1].keys())
    left_out = sorted({s.case.id for s in [*first_scores, *second_scores]} - set(shared))
    lines = [f"# {names[1]} compared with {names[0]}", "", _settings(first, second), ""]
    if left_out:
        lines += [f"Left out, because one side has no score: {', '.join(left_out)}.", ""]
    if not shared:
        return "\n".join(
            [*lines, "No PR has a score in both runs, so there is nothing to compare."]
        )

    sides = [[s for id in shared for s in side[id]] for side in scored]
    bugs = Difference({id: _caught(scored[1][id]) - _caught(scored[0][id]) for id in shared})
    wrong = Difference({id: _wrong(scored[0][id]) - _wrong(scored[1][id]) for id in shared})
    lines += [f"**{_verdict(names, sides, bugs, wrong)}**", "", RULE, ""]
    lines += _table(names, sides)
    lines += [
        "",
        f"If both were equally good, {names[1]} would do at least this well on known bugs "
        f"{bugs.chance:.0%} of the time, and on wrong findings {wrong.chance:.0%} of the time.",
        "",
        *_changed_bugs(names, shared, scored),
    ]
    return "\n".join(lines)


def _by_case(scores: list[ReviewScore]) -> dict[str, list[ReviewScore]]:
    found: dict[str, list[ReviewScore]] = defaultdict(list)
    for score in scores:
        if score.problem is None:
            found[score.case.id].append(score)
    return dict(found)


def _caught(scores: list[ReviewScore]) -> Fraction:
    """Known bugs found per pass."""
    return Fraction(sum(len(score.caught) for score in scores), len(scores))


def _wrong(scores: list[ReviewScore]) -> Fraction:
    bad = {Verdict.WRONG, Verdict.DUPLICATE}
    return Fraction(sum(v in bad for s in scores for v in s.verdicts.values()), len(scores))


def _verdict(
    names: tuple[str, str], sides: list[list[ReviewScore]], bugs: Difference, wrong: Difference
) -> str:
    unjudged = [
        sum(v is Verdict.UNJUDGED for s in side for v in s.verdicts.values()) for side in sides
    ]
    if any(unjudged):
        return (
            f"No verdict yet: {unjudged[0]} new findings of {names[0]} and {unjudged[1]} of "
            f"{names[1]} have not been judged."
        )
    if (bugs.is_better and wrong.total >= 0) or (wrong.is_better and bugs.total >= 0):
        return f"{names[1]} is better."
    return f"{names[1]} is not shown to be better, so {names[0]} stays."


def _settings(first: Run, second: Run) -> str:
    one, two = first.info.config, second.info.config
    changed = [
        f"{name} ({one.get(name, 'not set')} → {two.get(name, 'not set')})"
        for name in sorted(one.keys() | two.keys())
        if one.get(name) != two.get(name)
    ]
    return f"What differs: {', '.join(changed) or 'nothing'}."


def _table(names: tuple[str, str], sides: list[list[ReviewScore]]) -> list[str]:
    columns = [summarise(side) for side in sides]
    for language, label in (("python", "Python"), ("typescript", "TypeScript")):
        for column, side in zip(columns, sides, strict=True):
            group = [score for score in side if score.case.language == language]
            if group:
                column[f"Known bugs caught, {label} only"] = summarise(group)[
                    "**Known bugs caught**"
                ]
    return [
        f"| | {names[0]} | {names[1]} |",
        "|---|---|---|",
        *(f"| {label} | {columns[0][label]} | {columns[1][label]} |" for label in columns[0]),
    ]


def _changed_bugs(
    names: tuple[str, str], shared: list[str], scored: list[dict[str, list[ReviewScore]]]
) -> list[str]:
    rows = []
    for id in shared:
        sides = [side[id] for side in scored]
        case = sides[0][0].case
        for index, bug in enumerate(case.bugs):
            found = [sum(index in score.caught for score in side) for side in sides]
            if found[0] * len(sides[1]) != found[1] * len(sides[0]):
                summary = " ".join(bug.summary.split()).replace("|", "\\|")
                cells = [f"{n} of {len(side)}" for n, side in zip(found, sides, strict=True)]
                rows.append(f"| [{case.id}]({case.url}) | {summary} | {cells[0]} | {cells[1]} |")
    if not rows:
        return ["Both caught the same known bugs."]
    return [
        "## Known bugs that only one of them caught, or caught more often",
        "",
        f"| PR | Bug | {names[0]} | {names[1]} |",
        "|---|---|---|---|",
        *rows,
    ]
