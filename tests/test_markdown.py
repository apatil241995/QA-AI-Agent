import pytest

from app.github.markdown import build_post, code_span, fenced, plain
from app.models import Finding, Review


def make_review(**values) -> Review:
    return Review(owner="octo", repo="app", pr_number=7, head_sha="a" * 40, **values)


def make_finding(**values) -> Finding:
    return Finding(
        **{
            "id": 1,
            "title": "SQL injection",
            "category": "security",
            "severity": "high",
            "path": "app/users.py",
            "start_line": 2,
            "end_line": 2,
            "in_diff": True,
            "explanation": "User input reaches the query.",
            "evidence": "",
            "suggested_fix": "Use parameters.",
            "replacement_code": None,
            **values,
        }
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("the @property decorator", "the @<!-- -->property decorator"),
        ("`@property` and ``a ` @b``", "`@property` and ``a ` @b``"),
        ("```\n@app.get <b>\n``` then @x", "```\n@app.get <b>\n``` then @<!-- -->x"),
        ("renders <Button> twice", "renders &lt;Button> twice"),
        ("<!-- hidden", "&lt;!-- hidden"),
        ("see #12", "see #<!-- -->12"),
        ("mail a@b.com, https://x.dev/@me#1", "mail a@b.com, https://x.dev/@me#1"),
        ("an unclosed ` tick @me", "an unclosed ` tick @<!-- -->me"),
    ],
)
def test_prose_cannot_ping_people_or_lose_text(text: str, expected: str):
    assert plain(text) == expected


def test_code_cannot_break_out_of_its_block():
    assert fenced("x = 1\n", "python") == "```python\nx = 1\n```"
    assert fenced("a\n```\n@everyone", "") == "````\na\n```\n@everyone\n````"
    assert fenced("", "suggestion") == "```suggestion\n```"
    assert code_span("a`b") == "`` a`b ``"


def test_inline_comment_with_suggestion():
    finding = make_finding(start_line=2, end_line=4, replacement_code="fixed()\n")
    [comment] = build_post(make_review(), [finding]).comments
    assert comment.to_request() == {
        "path": "app/users.py",
        "start_line": 2,
        "start_side": "RIGHT",
        "line": 4,
        "side": "RIGHT",
        "body": (
            "**High (security): SQL injection**\n\nUser input reaches the query.\n\n"
            "**Suggested fix:** Use parameters.\n\n```suggestion\nfixed()\n```"
        ),
    }
    assert "start_line" not in build_post(make_review(), [make_finding()]).comments[0].to_request()


def test_findings_outside_the_diff_go_in_the_summary():
    outside = make_finding(
        id=2, title="Broken caller", path="app/my views.py", in_diff=False, replacement_code="x"
    )
    post = build_post(make_review(), [make_finding(), outside], marker="<!-- key -->")
    assert len(post.comments) == 1
    assert "2 findings" in post.body
    assert f"/blob/{'a' * 40}/app/my%20views.py#L2)" in post.body
    assert "Broken caller" in post.body
    assert "```suggestion" not in post.body  # only works on a diff line
    assert post.body.endswith("<!-- key -->")


def test_most_serious_first_and_gaps_are_mentioned():
    review = make_review(coverage={"incomplete": ["big.py: too long"]})
    findings = [make_finding(id=1, severity="low"), make_finding(id=2, severity="critical")]
    post = build_post(review, findings, inline=False)
    assert post.comments == []
    assert post.body.index("**Critical") < post.body.index("**Low")
    assert "Not fully reviewed" in post.body
    assert "- big.py: too long" in post.body
