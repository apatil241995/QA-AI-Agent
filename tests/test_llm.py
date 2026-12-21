"""Models at OpenAI, Groq, Ollama and NVIDIA, and choosing the provider in the settings."""

import json

import httpx2
import pytest
from pydantic import ValidationError

from app.agents.loop import AgentResult, Limits, Purse, run_agent
from app.check import check_model
from app.config import Settings
from app.github.client import PullRequestRef
from app.llm import ModelError, connect, has_price
from app.llm.claude import ClaudeClient
from app.llm.openai_compatible import PRESETS, OpenAICompatibleClient
from app.llm.pricing import price_list
from app.schemas import ReviewOutput, RunStatus
from tests.conftest import PY_BASE, PY_HEAD
from tests.fakes import FakeGitHub, FakeOpenAI, GitRepo, call, completion, final, finding
from tests.test_app import URL, finished, serve
from tests.test_loop import Echo

ANSWER = {"summary": "Fine.", "findings": []}


def limits(max_turns: int = 10, usd: float = 1, max_output_tokens: int | None = None) -> Limits:
    return Limits(max_turns=max_turns, max_output_tokens=max_output_tokens, purse=Purse(usd))


async def run(
    fake: FakeOpenAI, within: Limits | None = None, *, tools: bool = True
) -> AgentResult[ReviewOutput]:
    return await run_agent(
        fake.client,
        model="llama-3.3-70b-versatile",
        effort="high",
        system="Be good.",
        content=[
            {"type": "text", "text": "The PR.", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "Review this."},
        ],
        tools=Echo() if tools else None,
        output_type=ReviewOutput,
        limits=within or limits(),
    )


def names(request: dict) -> list[str]:
    return [tool["function"]["name"] for tool in request["tools"]]


async def test_tool_round_trip_and_final_answer():
    fake = FakeOpenAI(
        completion(
            "Let me look.",
            call("echo", {"n": 1}, "a"),
            call("echo", {"bad": True}, "b"),
            call("echo", "{not json", "c"),
            finish="tool_calls",
        ),
        completion(None, call("final_answer", ANSWER, "d"), finish="tool_calls"),
    )
    result = await run(fake)

    assert result.status is RunStatus.COMPLETED, result.error
    assert result.output.summary == "Fine."
    assert result.turns == 2
    first, second = (request["messages"] for request in fake.requests)
    assert second[: len(first)] == first
    system, user = first
    assert system["role"] == "system"
    assert system["content"].startswith("Be good.")
    assert "final_answer" in system["content"]
    assert user == {"role": "user", "content": "The PR.\n\nReview this."}
    assert second[2]["role"] == "assistant"
    assert [call["id"] for call in second[2]["tool_calls"]] == ["a", "b", "c"]
    assert second[3:] == [
        {"role": "tool", "tool_call_id": "a", "content": '{"n": 1}'},
        {"role": "tool", "tool_call_id": "b", "content": 'Error: {"bad": true}'},
        # Arguments that are not JSON reach the tool as they are, so it can say what is wrong.
        {"role": "tool", "tool_call_id": "c", "content": '"{not json"'},
    ]
    request = fake.requests[0]
    assert names(request) == ["echo", "final_answer"]
    assert "tool_choice" not in request
    assert not {"max_tokens", "max_completion_tokens", "reasoning_effort"} & set(request)
    parameters = json.dumps(request["tools"][1]["function"]["parameters"])
    assert "$ref" not in parameters
    assert "$defs" not in parameters
    assert "start_line" in parameters
    # What was sent is what is stored, without the system prompt.
    assert result.messages[:-1] == second[1:]
    assert result.messages[-1]["tool_calls"][0]["function"]["name"] == "final_answer"


@pytest.mark.parametrize(
    "text",
    [
        json.dumps(ANSWER),
        f"```json\n{json.dumps(ANSWER)}\n```",
        f"<think>\nLooks fine.\n</think>\n\n{json.dumps(ANSWER)}",
    ],
)
async def test_an_answer_in_text_is_accepted(text: str):
    result = await run(FakeOpenAI(completion(text)))
    assert result.status is RunStatus.COMPLETED, result.error
    assert result.output.summary == "Fine."


async def test_an_unusable_answer_is_corrected():
    fake = FakeOpenAI(
        completion(
            None,
            call("final_answer", {"summary": 1}, "x"),
            call("echo", {"n": 1}, "y"),
            finish="tool_calls",
        ),
        completion("Here is my review: it is fine."),
        completion(None, call("final_answer", ANSWER, "z"), finish="tool_calls"),
    )
    result = await run(fake)
    assert result.status is RunStatus.COMPLETED, result.error
    assert result.turns == 3
    wrong_answer, no_answer = (request["messages"] for request in fake.requests[1:])
    reply_x, reply_y = wrong_answer[-2:]
    assert reply_x["tool_call_id"] == "x"
    assert "summary: Input should be a valid string" in reply_x["content"]
    assert "findings: Field required" in reply_x["content"]
    assert (reply_y["tool_call_id"], reply_y["content"]) == (
        "y",
        "Not run, because it came with your final answer.",
    )
    assert no_answer[-1]["role"] == "user"
    assert "Call final_answer again" in no_answer[-1]["content"]


async def test_three_unusable_answers_fail():
    fake = FakeOpenAI(*(completion("not json") for _ in range(3)))
    result = await run(fake)
    assert result.status is RunStatus.FAILED
    assert "expected format" in result.error
    assert len(fake.requests) == 3


@pytest.mark.parametrize(("provider", "named"), [("groq", True), ("ollama", False)])
async def test_wrap_up_offers_only_the_final_answer(provider: str, named: bool):
    fake = FakeOpenAI(
        completion(None, call("echo", {}), finish="tool_calls"),
        final(summary="Partial."),
        provider=provider,
    )
    result = await run(fake, limits(max_turns=2))
    assert result.status is RunStatus.LIMITED
    assert result.output.summary == "Partial."
    last = fake.requests[-1]
    assert names(last) == ["final_answer"]
    assert "final answer now" in last["messages"][-1]["content"]
    choice = {"type": "function", "function": {"name": "final_answer"}}
    assert last.get("tool_choice") == (choice if named else None)


async def test_without_tools_only_the_final_answer_is_offered():
    fake = FakeOpenAI(final())
    result = await run(fake, tools=False)
    assert result.status is RunStatus.COMPLETED
    assert names(fake.requests[0]) == ["final_answer"]


async def test_tool_calls_count_even_when_the_provider_says_stop():
    # Ollama does this.
    fake = FakeOpenAI(
        completion(None, call("echo", {"n": 1}), finish="stop"), final(), provider="ollama"
    )
    result = await run(fake)
    assert result.status is RunStatus.COMPLETED
    assert fake.requests[1]["messages"][-1]["role"] == "tool"


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (completion('{"summ', finish="length"), "cut off"),
        (completion(None, call("final_answer", '{"summ'), finish="length"), "cut off"),
        (completion(None, refusal="I cannot help."), "Groq declined the request: I cannot help."),
        (completion(None, finish="content_filter"), "Groq declined the request (content filter)"),
        (httpx2.Response(401, json={"error": {"message": "bad key"}}), "rejected the API key"),
        (httpx2.Response(429, json={"error": {"message": "slow"}}), "Groq API rate limit"),
        (httpx2.Response(500, json={"error": {"message": "oops"}}), "error (500)"),
        (httpx2.Response(404, json={"error": {"message": "no model"}}), "does not know the model"),
        (completion(None, finish="weird"), "stopped unexpectedly (weird)"),
    ],
)
async def test_failures_are_failures_and_not_empty_reviews(response, expected: str):
    result = await run(FakeOpenAI(response))
    assert result.status is RunStatus.FAILED
    assert result.output is None
    assert expected in result.error


async def test_unreachable_ollama():
    def refuse(body: dict) -> dict:
        raise httpx2.ConnectError("refused")

    result = await run(FakeOpenAI(refuse, provider="ollama"))
    assert result.status is RunStatus.FAILED
    assert result.error == "Could not reach Ollama at http://localhost:11434/v1. Is Ollama running?"


async def test_cost_counts_cached_tokens_and_uses_the_prices_set():
    million = 1_000_000
    usage = {
        "prompt_tokens": million,
        "completion_tokens": million,
        "total_tokens": 2 * million,
        "prompt_tokens_details": {"cached_tokens": 400_000},
    }

    priced = await run(FakeOpenAI(final(usage=usage), prices=price_list("groq", 1, 2)))
    assert (priced.usage.input_tokens, priced.usage.cache_read_tokens) == (600_000, 400_000)
    assert priced.usage.cost_usd == pytest.approx(0.6 + 0.4 + 2)

    guessed = await run(FakeOpenAI(final(usage=usage)))
    assert guessed.usage.cost_usd == pytest.approx(6 + 0.4 + 50)

    local = await run(FakeOpenAI(final(usage=usage), provider="ollama"))
    assert local.usage.cost_usd == 0


@pytest.mark.parametrize(
    ("provider", "setting", "asked", "sent"),
    [
        ("openai", 4000, 1000, {"max_completion_tokens": 1000}),
        ("groq", 4000, None, {"max_completion_tokens": 4000}),
        ("ollama", 4000, 16_000, {"max_tokens": 4000}),
        ("nvidia", None, 16_000, {}),
    ],
)
async def test_output_limit_is_only_sent_when_set(
    provider: str, setting: int | None, asked: int | None, sent: dict
):
    fake = FakeOpenAI(final(), provider=provider, max_output_tokens=setting)
    await run(fake, limits(max_output_tokens=asked))
    request = fake.requests[0]
    assert {k: v for k, v in request.items() if k in {"max_tokens", "max_completion_tokens"}} == (
        sent
    )


async def test_preflight():
    await FakeOpenAI(provider="ollama", models=["llama3.1:latest"]).client.preflight("llama3.1")
    # A provider without a list of models is not held against it.
    await FakeOpenAI().client.preflight("anything")
    with pytest.raises(ModelError, match="Run `ollama pull qwen3` first"):
        await FakeOpenAI(provider="ollama", models=["llama3.1:latest"]).client.preflight("qwen3")


async def test_check_model():
    ready = Settings(_env_file=None, llm_provider="ollama", model="qwen3")
    fake = FakeOpenAI(provider="ollama", models=["qwen3:latest"])
    assert [fine async for fine, _ in check_model(ready, fake.client)] == [True]

    unpriced = Settings(_env_file=None, llm_provider="groq", model="m", llm_api_key="k")
    found = [item async for item in check_model(unpriced, FakeOpenAI(models=["m"]).client)]
    assert [fine for fine, _ in found] == [True, False]
    assert "LLM_INPUT_PRICE" in found[1][1]


async def test_a_whole_review_with_another_provider(
    settings: Settings, repo: GitRepo, monkeypatch: pytest.MonkeyPatch
):
    base, head = repo.commit(PY_BASE), repo.commit(PY_HEAD)
    monkeypatch.setattr(PullRequestRef, "clone_url", str(repo.path))
    github = FakeGitHub(head=head, base=base)
    fake = FakeOpenAI(
        completion(None, call("read_file", {"path": "app/views.py"}), finish="tool_calls"),
        final([finding(title="SQL injection", start_line=2, end_line=2)], summary="Adds tenants."),
        provider="ollama",
    )
    async with serve(settings, github, fake) as client:
        created = await client.post("/api/reviews", json={"pr_url": URL})
        review = await finished(client, created.json()["id"])

    assert review["status"] == "completed", review["error"]
    assert review["summary"] == "Adds tenants."
    assert [f["title"] for f in review["findings"]] == ["SQL injection"]
    assert review["cost_usd"] == 0
    [run] = review["agent_runs"]
    assert (run["status"], run["turns"], run["model"]) == (
        "completed",
        2,
        "llama-3.3-70b-versatile",
    )
    read = fake.requests[1]["messages"][-1]
    assert read["role"] == "tool"
    assert "find_user(db, user_id)" in read["content"]


def test_connect_uses_the_settings(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENAI_ORG_ID", "org-somewhere-else")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://elsewhere.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-meant-for-something-else")
    for provider, preset in PRESETS.items():
        key = None if provider == "ollama" else "secret"
        client = connect(
            Settings(_env_file=None, llm_provider=provider, model="m", llm_api_key=key)
        )
        assert isinstance(client, OpenAICompatibleClient)
        assert client.base_url == preset.base_url
        assert client.sdk.api_key == (key or "unused")
        assert (client.sdk.organization is None) == (provider != "openai")

    own = Settings(
        _env_file=None,
        llm_provider="ollama",
        model="m",
        llm_base_url="http://gpu-box:11434/v1",
    )
    assert connect(own).base_url == "http://gpu-box:11434/v1"

    claude = connect(Settings(_env_file=None, llm_api_key="new", anthropic_api_key="old"))
    assert isinstance(claude, ClaudeClient)
    assert claude.sdk.api_key == "new"
    assert connect(Settings(_env_file=None, anthropic_api_key="old")).sdk.api_key == "old"
    proxied = connect(Settings(_env_file=None, llm_base_url="https://gateway.example"))
    assert str(proxied.sdk.base_url).startswith("https://gateway.example")


def test_settings_for_the_model(monkeypatch: pytest.MonkeyPatch):
    for name in ("MODEL", "LLM_MODEL", "LLM_PROVIDER", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert Settings(_env_file=None).model == "claude-opus-5-5"
    monkeypatch.setenv("MODEL", "claude-sonnet-5-5")
    assert Settings(_env_file=None).model == "claude-sonnet-5-5"
    monkeypatch.setenv("LLM_MODEL", "gpt-oss-120b")
    monkeypatch.setenv("LLM_PROVIDER", " Groq ")
    monkeypatch.setenv("LLM_API_KEY", "gsk")
    groq = Settings(_env_file=None)
    assert (groq.llm_provider, groq.model) == ("groq", "gpt-oss-120b")
    assert not has_price(groq)
    assert has_price(groq.model_copy(update={"llm_input_price": 1, "llm_output_price": 2}))


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ({"llm_provider": "ollama"}, "LLM_PROVIDER=ollama needs LLM_MODEL"),
        ({"llm_provider": "nvidia", "model": "m"}, "LLM_PROVIDER=nvidia needs LLM_API_KEY"),
        ({"llm_provider": "mistral", "model": "m"}, "anthropic"),
        ({"llm_input_price": 1}, "together"),
    ],
)
def test_model_settings_that_cannot_work(values: dict, expected: str):
    with pytest.raises(ValidationError, match=expected):
        Settings(_env_file=None, **values)
