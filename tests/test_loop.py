import json

import httpx2
import pytest

from app.agents.loop import AgentResult, Limits, Purse, run_agent
from app.schemas import ReviewOutput, RunStatus
from tests.fakes import FakeClaude, answer, reply, thinking, tool_use


def limits(max_turns: int = 10, usd: float = 1) -> Limits:
    return Limits(max_turns=max_turns, max_output_tokens=1000, purse=Purse(usd))


class Echo:
    definitions = [  # noqa: RUF012
        {"name": "echo", "description": "Echo.", "input_schema": {"type": "object"}}
    ]

    async def run(self, name: str, arguments: object) -> tuple[str, bool]:
        if arguments == {"crash": True}:
            raise RuntimeError("secret detail")
        return json.dumps(arguments), arguments == {"bad": True}


async def run(
    claude: FakeClaude, within: Limits | None = None, **extra
) -> AgentResult[ReviewOutput]:
    return await run_agent(
        claude.client,
        model="claude-opus-5-5",
        effort="high",
        system="Be good.",
        content=[{"type": "text", "text": "Review this."}],
        tools=Echo(),
        output_type=ReviewOutput,
        limits=within or limits(),
        **extra,
    )


async def test_tool_round_trip_and_append_only_history():
    claude = FakeClaude(
        reply(
            thinking("sig-1"),
            tool_use("echo", {"n": 1}, "a"),
            tool_use("echo", {"bad": True}, "b"),
            tool_use("echo", {"crash": True}, "c"),
            stop="tool_use",
        ),
        reply(thinking("sig-2"), tool_use("echo", {"n": 2}, "d"), stop="tool_use"),
        answer(summary="Fine."),
    )
    turns = []

    async def on_turn(result: AgentResult) -> None:
        turns.append(result.turns)

    result = await run(claude, on_turn=on_turn)

    assert result.status is RunStatus.COMPLETED
    assert result.output.summary == "Fine."
    assert turns == [1, 2, 3]
    first, second, third = (request["messages"] for request in claude.requests)
    assert second[: len(first)] == first
    assert third[: len(second)] == second
    assert second[1]["content"][0] == thinking("sig-1")
    assert [(r["tool_use_id"], r["is_error"]) for r in second[2]["content"]] == [
        ("a", False),
        ("b", True),
        ("c", True),
    ]
    assert "secret detail" not in json.dumps(second)


async def test_request_settings():
    claude = FakeClaude(answer())
    await run(claude)
    [request] = claude.requests
    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"]["effort"] == "high"
    assert request["output_config"]["format"]["schema"]["additionalProperties"] is False
    assert request["fallbacks"] == "default"
    assert request["tool_choice"] == {"type": "auto"}
    assert request["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert not {"temperature", "top_p", "top_k"} & set(request)


@pytest.mark.parametrize(
    "within",
    [
        limits(max_turns=2, usd=100),
        # One turn costs 0.0014 dollars, which is over 80% of this.
        limits(max_turns=100, usd=0.0015),
    ],
)
async def test_limits_ask_for_an_answer_instead_of_losing_the_work(within: Limits):
    claude = FakeClaude(reply(tool_use("echo", {}), stop="tool_use"), answer(summary="Partial."))
    result = await run(claude, within)
    assert result.status is RunStatus.LIMITED
    assert result.output.summary == "Partial."
    assert "limit" in result.error
    last = claude.requests[-1]
    assert last["tool_choice"] == {"type": "none"}
    assert "final answer now" in last["messages"][-1]["content"][-1]["text"]


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            reply(stop="refusal", stop_details={"type": "refusal", "category": "cyber"}),
            "declined the request (category: cyber)",
        ),
        (reply({"type": "text", "text": '{"summ'}, stop="max_tokens"), "cut off"),
        (reply({"type": "text", "text": "not json"}), "expected format"),
        (httpx2.Response(401, json={"error": {"message": "bad key"}}), "rejected the credentials"),
        (httpx2.Response(429, json={"error": {"message": "slow"}}), "rate limit"),
        (httpx2.Response(500, json={"error": {"message": "oops"}}), "error (500)"),
    ],
)
async def test_failures_are_failures_and_not_empty_reviews(response, expected: str):
    result = await run(FakeClaude(response))
    assert result.status is RunStatus.FAILED
    assert result.output is None
    assert expected in result.error


async def test_cost_counts_cache_and_fallback_attempts():
    million = 1_000_000
    plain = FakeClaude(
        answer(
            usage={
                "input_tokens": million,
                "output_tokens": million,
                "cache_read_input_tokens": million,
                "cache_creation_input_tokens": million,
            }
        )
    )
    assert (await run(plain)).usage.cost_usd == pytest.approx(4 + 20 + 0.20 + 5)

    def attempt(kind: str, model: str) -> dict:
        return {
            "type": kind,
            "model": model,
            "input_tokens": million,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        }

    fallback = FakeClaude(
        answer(
            model="claude-opus-4-8",
            usage={
                "iterations": [
                    attempt("message", "claude-opus-5-5"),
                    attempt("fallback_message", "claude-opus-4-8"),
                ]
            },
        )
    )
    result = await run(fallback)
    assert result.model == "claude-opus-4-8"
    assert result.usage.cost_usd == pytest.approx(4 + 5)
