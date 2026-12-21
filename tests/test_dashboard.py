import re

import httpx2
import pytest

from app.auth import COOKIE
from app.config import Settings
from app.models import AgentRun, Finding, Review
from tests.conftest import PASSWORD, PY_HEAD
from tests.fakes import FakeClaude, FakeGitHub, FakeTeam, GitRepo, answer, finding, rulings
from tests.test_app import TOKEN, URL, finished, github, serve

__all__ = ["github"]

HOSTILE = '<script>alert(1)</script>"><img src=x onerror=alert(2)>'


async def sign_in(client: httpx2.AsyncClient) -> str:
    """Returns the CSRF token."""
    del client.headers["authorization"]
    response = await client.post("/login", data={"password": PASSWORD})
    assert response.status_code == 303
    page = (await client.get("/")).text
    return re.search(r'name="csrf_token" value="([^"]+)"', page)[1]


async def test_everything_needs_a_password(settings: Settings, github: FakeGitHub):
    async with serve(settings, github, FakeClaude()) as client:
        del client.headers["authorization"]
        for method, path in [
            ("GET", "/api/reviews"),
            ("GET", "/api/reviews/1"),
            ("POST", "/api/reviews"),
            ("POST", "/api/reviews/1/publish"),
            ("PATCH", "/api/findings/1"),
        ]:
            assert (await client.request(method, path)).status_code == 401, path
        wrong = await client.get("/api/reviews", headers={"authorization": "Bearer nope"})
        assert wrong.status_code == 401
        for method, path in [
            ("GET", "/"),
            ("GET", "/reviews/1"),
            ("GET", "/reviews/1/publish"),
            ("POST", "/reviews"),
            ("POST", "/reviews/1/publish"),
            ("POST", "/findings/1/decision"),
            ("POST", "/findings/1/edit"),
            ("POST", "/logout"),
        ]:
            response = await client.request(method, path)
            assert (response.status_code, response.headers["location"]) == (303, "/login"), path


async def test_login_and_logout(settings: Settings, github: FakeGitHub):
    async with serve(settings, github, FakeClaude()) as client:
        wrong = await client.post("/login", data={"password": "nope"})
        assert wrong.status_code == 401
        assert COOKIE not in wrong.cookies
        csrf = await sign_in(client)
        cookie = client.cookies[COOKIE]
        assert (await client.get("/")).status_code == 200
        # The dashboard cookie does not open the API, so a web page cannot use it there.
        assert (await client.get("/api/reviews")).status_code == 401
        await client.post("/logout", data={"csrf_token": csrf})
        again = await client.get("/", headers={"cookie": f"{COOKIE}={cookie}"})
        assert again.status_code == 303


async def test_forms_need_the_csrf_token(settings: Settings, github: FakeGitHub):
    async with serve(settings, github, FakeClaude()) as client:
        await sign_in(client)
        for path in ["/reviews", "/reviews/1/publish", "/findings/1/decision", "/logout"]:
            for data in ({}, {"csrf_token": "guess"}):
                response = await client.post(path, data={"decision": "approved", **data})
                assert response.status_code == 403, path
        assert (await client.get("/api/reviews", headers=TOKEN)).json() == []


async def test_review_decide_preview_and_post(settings: Settings, github: FakeGitHub):
    claude = FakeClaude(
        answer(
            [
                finding(title="Low one", severity="low", start_line=1, end_line=1),
                finding(
                    title="SQL injection",
                    start_line=2,
                    end_line=2,
                    explanation="See @property.",
                    replacement_code="    return 1\n",
                ),
                finding(title="Wrong", start_line=1, end_line=1),
            ]
        )
    )
    async with serve(settings, github, claude) as client:
        csrf = await sign_in(client)
        submitted = await client.post("/reviews", data={"csrf_token": csrf, "pr_url": URL})
        assert submitted.headers["location"] == "/reviews/1"
        client.headers.update(TOKEN)
        await finished(client, 1)
        del client.headers["authorization"]

        page = (await client.get("/reviews/1")).text
        assert page.index("SQL injection") < page.index("Low one")
        assert "3 findings still need a decision" in page
        # Cannot skip ahead.
        early = await client.get("/reviews/1/publish")
        assert early.headers["location"] == "/reviews/1"
        assert (await client.post("/reviews/1/publish", data={"csrf_token": csrf})).is_redirect
        assert github.posted == []

        async def act(finding_id: int, action: str, **data: str) -> httpx2.Response:
            path = f"/findings/{finding_id}/{action}"
            response = await client.post(path, data={"csrf_token": csrf, **data})
            assert response.headers["location"] == f"/reviews/1#finding-{finding_id}"
            return await client.get("/reviews/1")

        assert "Not saved" in (await act(3, "decision", decision="rejected")).text
        assert "Not saved" in (await act(3, "decision", decision="published")).text
        await act(3, "decision", decision="rejected", reject_reason="intended", note="By design")
        await act(1, "decision", decision="approved")
        edited = await act(
            2,
            "edit",
            title="SQL injection in find_user",
            category="security",
            severity="critical",
            explanation="Line one.\r\nLine two with @property.",
            evidence="",
            suggested_fix="Use parameters.",
            replacement_code="    return 1\r\n",
        )
        assert "Intended behaviour: By design" in edited.text
        assert "Preview and post" in edited.text

        preview = (await client.get("/reviews/1/publish")).text
        assert "Line one.\nLine two with @&lt;!-- --&gt;property." in preview
        assert github.posted == []

        await client.post("/reviews/1/publish", data={"csrf_token": csrf})
        done = (await client.get("/reviews/1")).text
        assert "See it on GitHub" in done
        assert "/findings/" not in done  # no more decisions to make

        detail = (await client.get("/api/reviews/1", headers=TOKEN)).json()

    [posted] = github.posted
    bodies = [comment["body"] for comment in posted["comments"]]
    assert bodies[0].startswith("**Critical (security): SQL injection in find_user**")
    assert "```suggestion\n    return 1\n```" in bodies[0]
    assert "\r" not in str(posted)
    assert len(bodies) == 2
    assert "Wrong" not in str(posted)
    assert detail["publish_status"] == "posted"
    # The replacement only changed in how the browser sent its line breaks.
    assert detail["findings"][1]["replacement_code"] == "    return 1\n"


async def test_hostile_text_is_shown_and_not_run(
    settings: Settings, github: FakeGitHub, repo: GitRepo
):
    github.pull["title"] = HOSTILE
    github.pull["head"]["sha"] = repo.commit(
        {"app/users.py": f"x = 1  # {HOSTILE}\n", f"{'a' * 3}<b>.py": "y = 1\n"}
    )
    text_fields = ["title", "explanation", "evidence", "suggested_fix", "replacement_code"]
    claude = FakeClaude(answer([finding(**dict.fromkeys(text_fields, HOSTILE))], summary=HOSTILE))
    async with serve(settings, github, claude) as client:
        await client.post("/api/reviews", json={"pr_url": URL})
        await finished(client, 1)
        await client.patch("/api/findings/1", json={"status": "approved"})
        await sign_in(client)
        for path in ["/", "/reviews/1", "/reviews/1/publish"]:
            response = await client.get(path)
            assert response.status_code == 200
            assert "alert(1)" in response.text
            assert "<script" not in response.text
            assert "<img" not in response.text
            policy = response.headers["content-security-policy"]
            assert "default-src 'none'" in policy
            assert "script-src" not in policy


async def test_api_decisions_and_posting(settings: Settings, github: FakeGitHub):
    async with serve(settings, github, FakeClaude(answer([finding()]))) as client:
        await client.post("/api/reviews", json={"pr_url": URL})
        await finished(client, 1)
        early = await client.post("/api/reviews/1/publish")
        assert early.status_code == 409
        for bad in [
            {"status": "rejected"},
            {"status": "approved", "reject_reason": "other"},
            {"status": "published"},
            {"title": ""},
            {"path": "elsewhere.py"},
        ]:
            response = await client.patch("/api/findings/1", json=bad)
            assert response.status_code == 422, bad
        approved = await client.patch("/api/findings/1", json={"status": "approved"})
        assert approved.json()["status"] == "approved"
        assert (await client.patch("/api/findings/9", json={})).status_code == 404
        posted = await client.post("/api/reviews/1/publish")
        assert posted.json()["github_review_url"].startswith("https://github.com/octo/app/pull/7")
        late = await client.patch("/api/findings/1", json={"status": "pending"})
        assert late.status_code == 409
    assert len(github.posted) == 1


async def test_unknown_pages(settings: Settings, github: FakeGitHub):
    async with serve(settings, github, FakeClaude()) as client:
        csrf = await sign_in(client)
        missing = await client.get("/reviews/99")
        assert missing.status_code == 404
        assert "no review with this id" in missing.text
        gone = await client.post(
            "/findings/99/decision", data={"csrf_token": csrf, "decision": "approved"}
        )
        assert gone.status_code == 404
        bad = await client.post("/reviews", data={"csrf_token": csrf, "pr_url": "nope"})
        assert bad.headers["location"] == "/"
        assert "Expected a URL like" in (await client.get("/")).text


async def test_password_is_generated_when_unset(
    settings: Settings, github: FakeGitHub, caplog: pytest.LogCaptureFixture
):
    settings.app_password = None
    async with serve(settings, github, FakeClaude()) as client:
        assert (await client.get("/api/reviews")).status_code == 401
        password = caplog.text.split("Password for this run: ")[1].split()[0]
        headers = {"authorization": f"Bearer {password}"}
        assert (await client.get("/api/reviews", headers=headers)).status_code == 200
    assert PY_HEAD  # the fixture repository is the Python one


@pytest.mark.parametrize(
    ("form", "expected"),
    [
        ({"replacement_code": "x = 1\r\n"}, "x = 1\n"),
        ({"replacement_code": "x = 1", "delete_if_empty": "true"}, "x = 1"),
        ({"replacement_code": "", "delete_if_empty": "true"}, ""),
        ({"replacement_code": ""}, None),
    ],
)
async def test_editing_replacement_code(
    settings: Settings, github: FakeGitHub, form: dict[str, str], expected: str | None
):
    async with serve(settings, github, FakeClaude(answer([finding()]))) as client:
        await client.post("/api/reviews", json={"pr_url": URL})
        await finished(client, 1)
        csrf = await sign_in(client)
        kept = {"title": "T", "category": "bug", "severity": "low", "explanation": "E"}
        await client.post("/findings/1/edit", data={"csrf_token": csrf, **kept, **form})
        [saved] = (await client.get("/api/reviews/1", headers=TOKEN)).json()["findings"]
    assert (saved["status"], saved["replacement_code"]) == ("approved", expected)


async def test_uncertain_post_can_be_finished_from_the_page(settings: Settings, github: FakeGitHub):
    github.post_outcomes = ["lost reply"]
    async with serve(settings, github, FakeClaude(answer([finding()]))) as client:
        await client.post("/api/reviews", json={"pr_url": URL})
        await finished(client, 1)
        await client.patch("/api/findings/1", json={"status": "approved"})
        csrf = await sign_in(client)
        await client.post("/reviews/1/publish", data={"csrf_token": csrf})
        page = (await client.get("/reviews/1")).text
        assert page.count("not known whether") == 1
        assert "Check GitHub and finish posting" in page
        assert "Check posting" in (await client.get("/")).text
        await client.post("/reviews/1/publish", data={"csrf_token": csrf})
        assert "See it on GitHub" in (await client.get("/reviews/1")).text
    assert len(github.posted) == 1


async def test_only_the_running_review_refreshes(settings: Settings, github: FakeGitHub):
    async with serve(settings, github, FakeClaude(answer([]))) as client:
        await client.post("/api/reviews", json={"pr_url": URL})
        await sign_in(client)
        # Reloading the list would clear a URL that is being typed.
        assert "http-equiv" not in (await client.get("/")).text
        assert "http-equiv" in (await client.get("/reviews/1")).text
        client.headers.update(TOKEN)
        await finished(client, 1)
        assert "http-equiv" not in (await client.get("/reviews/1")).text


async def test_team_results_are_explained(settings: Settings, github: FakeGitHub):
    settings.review_mode = "team"
    claude = FakeTeam(
        correctness=[answer([finding(title="Kept")])],
        security=[answer([finding(title=HOSTILE), finding(title="Copy")])],
        verifier=[rulings((1, "real"), (2, "not_real"), (3, "duplicate", 1))],
    )
    async with serve(settings, github, claude) as client:
        created = await client.post("/api/reviews", json={"pr_url": URL})
        await finished(client, created.json()["id"])
        await sign_in(client)
        page = (await client.get("/reviews/1")).text
    assert "from the correctness reviewer" in page
    assert "What the checker found" in page
    assert "Checked 1." in page
    assert "Ruled out by the checker (2)" in page
    assert "Same as “Kept”" in page
    assert "Performance reviewer: completed, $0.00" in page
    assert "<script>alert" not in page


async def test_held_and_replaced_reviews(settings: Settings, github: FakeGitHub):
    async with serve(settings, github, FakeClaude()) as client:
        async with client._transport.app.state.sessions.begin() as session:
            common = {"owner": "octo", "repo": "app", "head_sha": github.pull["head"]["sha"]}
            for number, status, posted in [
                (7, "completed", None),
                (7, "completed", "posted"),
                (7, "partial", None),
                (8, "completed", None),
            ]:
                review = Review(
                    **common, pr_number=number, status=status, publish_status=posted, summary="x"
                )
                run = AgentRun(role="reviewer", model="m", review=review)
                session.add(run)
                await session.flush()
                extra = {"agent_run_id": run.id, "snippet": "", "in_diff": True}
                session.add(Finding(review_id=review.id, **finding(), **extra))
            session.add(
                Review(
                    **common,
                    pr_number=9,
                    status="held",
                    automatic=True,
                    error=f"Because. {HOSTILE}",
                )
            )
        await sign_in(client)
        listing = (await client.get("/")).text
        rows = re.findall(r'<li>.*?href="/reviews/(\d)".*?</li>', listing, re.DOTALL)
        assert rows == ["5", "4", "3", "2", "1"]
        badges = re.findall(r'<span class="badge[^"]*">([^<]+)</span>', listing)
        assert badges == [
            *("Not started", "1 to decide", "1 to decide", "Partial", "Posted", "Replaced"),
        ]
        assert listing.count("· automatic") == 1

        pages = [(await client.get(f"/reviews/{number}")).text for number in range(1, 6)]
        assert ["newer review" in page for page in pages] == [True, False, False, False, False]
        assert 'href="/reviews/3">newer review' in pages[0]
        assert "was not started. Because." in pages[4]
        assert "Review this PR now" in pages[4]
        assert "<script" not in pages[4]


@pytest.mark.parametrize("has_app", [True, False])
async def test_preview_says_who_posts(settings: Settings, github: FakeGitHub, has_app: bool):
    async with serve(settings, github, FakeClaude(answer([finding()]))) as client:
        await client.post("/api/reviews", json={"pr_url": URL})
        await finished(client, 1)
        await client.patch("/api/findings/1", json={"status": "approved"})
        client._transport.app.state.has_github_app = has_app
        await sign_in(client)
        page = (await client.get("/reviews/1/publish")).text
    assert ("from your GitHub App" in page) is has_app
