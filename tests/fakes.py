"""Stand-ins for the outside services. The real SDKs talk to these over a fake transport."""

import asyncio
import functools
import json
import subprocess
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import jwt
import openai
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from app.agents.prompts import TEAM, VERIFIER_SYSTEM
from app.github.app import GitHubApp
from app.github.client import GitHubClient
from app.llm.claude import ClaudeClient
from app.llm.openai_compatible import PRESETS, OpenAICompatibleClient
from app.llm.pricing import PriceList, price_list

DEFAULT_USAGE = {
    "input_tokens": 100,
    "output_tokens": 50,
    "cache_read_input_tokens": 0,
    "cache_creation_input_tokens": 0,
}


def tool_use(name: str, arguments: Any, call_id: str = "toolu_1") -> dict:
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def thinking(signature: str = "sig") -> dict:
    return {"type": "thinking", "thinking": "", "signature": signature}


def reply(*content: dict, stop: str = "end_turn", **extra: Any) -> dict:
    return {
        "content": list(content),
        "stop_reason": stop,
        "stop_details": extra.pop("stop_details", None),
        "model": extra.pop("model", "claude-opus-5-5"),
        "usage": {**DEFAULT_USAGE, **extra.pop("usage", {})},
    }


def answer(findings: Iterable[dict] = (), summary: str = "A summary.", **extra: Any) -> dict:
    text = json.dumps({"summary": summary, "findings": list(findings)})
    return reply({"type": "text", "text": text}, **extra)


def finding(**overrides: Any) -> dict:
    return {
        "title": "A problem",
        "category": "bug",
        "severity": "high",
        "confidence": "high",
        "path": "app/users.py",
        "start_line": 1,
        "end_line": 1,
        "explanation": "It breaks.",
        "evidence": "app/users.py:1",
        "suggested_fix": "Fix it.",
        "replacement_code": None,
        **overrides,
    }


class FakeClaude:
    """Plays back scripted replies and records every request body."""

    def __init__(self, *replies: dict | httpx2.Response | Callable[[dict], dict]) -> None:
        self._replies = list(replies)
        self.requests: list[dict] = []
        sdk = AsyncAnthropic(
            api_key="test-key",
            max_retries=0,
            http_client=DefaultAsyncHttpxClient(transport=httpx2.MockTransport(self._handle)),
        )
        self.client = ClaudeClient(sdk, price_list("anthropic"))
        # The app opens a client for each review and closes it. Here, all reviews share this one.
        self.client.close = self._stay_open

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/messages"
        body = json.loads(request.content)
        self.requests.append(body)
        item = self._next(body)
        if callable(item):
            item = item(body)
        if isinstance(item, httpx2.Response):
            return item
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=_stream(item)
        )

    async def _stay_open(self) -> None:
        pass

    def _next(self, body: dict) -> Any:
        return self._replies.pop(0)


class FakeTeam(FakeClaude):
    """Gives each agent its own script, because reviewers run at the same time.

    A script is a list of replies, or a function that makes one. Agents without a script find
    nothing.
    """

    def __init__(self, **scripts: list | Callable[[dict], dict]) -> None:
        super().__init__()
        self._scripts = scripts

    def _next(self, body: dict) -> Any:
        script = self._scripts.get(role_of(body))
        if script is None:
            return answer()
        return script if callable(script) else script.pop(0)

    def asked(self, role: str) -> list[dict]:
        return [body for body in self.requests if role_of(body) == role]


def role_of(body: dict) -> str:
    if body["system"][0]["text"] == VERIFIER_SYSTEM:
        return "verifier"
    task = body["messages"][0]["content"][1]["text"]
    return next((role for role, focus in TEAM.items() if focus in task), "reviewer")


def call(name: str, arguments: Any, call_id: str = "call_1") -> dict:
    """A tool call in an OpenAI chat completion. String arguments are sent as they are."""
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": text}}


def completion(
    content: str | None = None,
    *calls: dict,
    finish: str = "stop",
    model: str = "llama-3.3-70b-versatile",
    usage: dict | None = None,
    refusal: str | None = None,
) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "refusal": refusal,
                    "tool_calls": list(calls) or None,
                },
            }
        ],
        "usage": usage or {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
    }


def final(findings: Iterable[dict] = (), summary: str = "A summary.", **extra: Any) -> dict:
    """A reviewer's final answer, through the final_answer tool."""
    arguments = {"summary": summary, "findings": list(findings)}
    return completion(
        None, call("final_answer", arguments, "call_end"), finish="tool_calls", **extra
    )


class FakeOpenAI:
    """An OpenAI-compatible provider that plays back scripted completions."""

    def __init__(
        self,
        *replies: dict | httpx2.Response | Callable[[dict], dict],
        provider: str = "groq",
        max_output_tokens: int | None = None,
        prices: PriceList | None = None,
        models: list[str] | None = None,
    ) -> None:
        self._replies = list(replies)
        self.requests: list[dict] = []
        # What GET /models lists. None: the provider has no list.
        self.models = models
        sdk = openai.AsyncOpenAI(
            api_key="test-key",
            base_url=PRESETS[provider].base_url,
            max_retries=0,
            http_client=openai.DefaultAsyncHttpxClient(
                transport=httpx2.MockTransport(self._handle)
            ),
        )
        self.client = OpenAICompatibleClient(
            provider,
            sdk,
            prices or price_list(provider),
            max_output_tokens=max_output_tokens,
        )
        self.client.close = self._stay_open

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/models"):
            if self.models is None:
                return httpx2.Response(404, json={"error": {"message": "Not found"}})
            data = [
                {"id": name, "object": "model", "created": 0, "owned_by": "x"}
                for name in self.models
            ]
            return httpx2.Response(200, json={"object": "list", "data": data})
        assert request.url.path.endswith("/chat/completions")
        body = json.loads(request.content)
        self.requests.append(body)
        item = self._replies.pop(0)
        if callable(item):
            item = item(body)
        if isinstance(item, httpx2.Response):
            return item
        return httpx2.Response(200, json=item)

    async def _stay_open(self) -> None:
        pass


def rulings(*items: tuple) -> dict:
    """Each item is (finding, decision) or (finding, "duplicate", kept finding)."""
    found = [
        {
            "finding": number,
            "reason": f"Checked {number}.",
            "decision": decision,
            "duplicate_of": kept[0] if kept else None,
            "severity": "medium",
            "confidence": "low",
        }
        for number, decision, *kept in items
    ]
    return reply({"type": "text", "text": json.dumps({"rulings": found})})


def _stream(message: dict) -> bytes:
    start = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": message["model"],
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {**message["usage"], "output_tokens": 0},
    }
    events: list[dict] = [{"type": "message_start", "message": start}]
    for index, block in enumerate(message["content"]):
        if block["type"] == "text":
            empty, delta = {**block, "text": ""}, {"type": "text_delta", "text": block["text"]}
        elif block["type"] == "tool_use":
            empty = {**block, "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        else:
            empty = {**block, "signature": ""}
            delta = {"type": "signature_delta", "signature": block["signature"]}
        events += [
            {"type": "content_block_start", "index": index, "content_block": empty},
            {"type": "content_block_delta", "index": index, "delta": delta},
            {"type": "content_block_stop", "index": index},
        ]
    events += [
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": message["stop_reason"],
                "stop_sequence": None,
                "stop_details": message["stop_details"],
            },
            "usage": message["usage"],
        },
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


class FakeGitHub:
    def __init__(self, *, head: str, base: str, merge_base: str | None = None) -> None:
        self.pull = {
            "title": "Change users",
            "body": "Makes users better.",
            "user": {"login": "octocat"},
            "state": "open",
            "draft": False,
            "merged_at": None,
            "base": {"ref": "main", "sha": base, "repo": {"id": 1, "private": False}},
            "head": {"ref": "feature", "sha": head, "repo": {"id": 1}},
        }
        self.merge_base = merge_base or base
        self.status = 200
        # Reviews on the PR, as GitHub stores them.
        self.posted: list[dict] = []
        # What happens to posts, in order. The default is to accept them.
        self.post_outcomes: list[str] = []
        self.requests: list[httpx2.Request] = []
        self.client = GitHubClient("gh-token", transport=httpx2.MockTransport(self._handle))

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if self.status != 200:
            return httpx2.Response(self.status, json={"message": "nope"})
        if request.url.path.endswith("/reviews"):
            return self._reviews(request)
        if "/compare/" in request.url.path:
            return httpx2.Response(200, json={"merge_base_commit": {"sha": self.merge_base}})
        return httpx2.Response(200, json=self.pull)

    def _reviews(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET":
            page = int(request.url.params["page"])
            size = int(request.url.params["per_page"])
            return httpx2.Response(200, json=self.posted[(page - 1) * size : page * size])
        outcome = self.post_outcomes.pop(0) if self.post_outcomes else "accept"
        if outcome.isdigit():
            return httpx2.Response(int(outcome), json={"message": "nope"})
        if outcome != "lost request":
            url = f"https://github.com/octo/app/pull/7#pullrequestreview-{len(self.posted) + 1}"
            self.posted.append({**json.loads(request.content), "html_url": url})
        if outcome in {"lost request", "lost reply"}:
            raise httpx2.ReadTimeout("no answer", request=request)
        return httpx2.Response(200, json=self.posted[-1])


@functools.cache
def app_key() -> tuple[str, rsa.RSAPublicKey]:
    """(private key file, public key)"""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    )
    return pem.decode(), key.public_key()


class FakeApp:
    """GitHub's side of a GitHub App that is installed on octo/app."""

    def __init__(self) -> None:
        self.status = 200
        self.requested = asyncio.Event()
        self.issued: list[dict] = []
        self.redelivered: list[int] = []
        self.deliveries: list[dict] = []
        self.details = {
            "name": "Reviewer",
            "html_url": "https://github.com/apps/reviewer",
            "permissions": {"contents": "read", "pull_requests": "write", "metadata": "read"},
            "events": ["pull_request"],
        }
        self.webhook_url = "https://reviews.example/webhooks/github"
        self.app = GitHubApp("123", app_key()[0], transport=httpx2.MockTransport(self._handle))

    def delivery(
        self, guid: str, status_code: int = 502, *, days_ago: float = 0, event: str = "pull_request"
    ) -> dict:
        when = datetime.now(UTC) - timedelta(days=days_ago)
        item = {
            "id": len(self.deliveries) + 1,
            "guid": guid,
            "event": event,
            "status": "OK" if status_code < 300 else "failed to connect to host",
            "status_code": status_code,
            "delivered_at": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        self.deliveries.append(item)
        return item

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requested.set()
        token = request.headers["authorization"].removeprefix("Bearer ")
        claims = jwt.decode(token, app_key()[1], algorithms=["RS256"])
        assert claims["iss"] == "123"
        if self.status != 200:
            return httpx2.Response(self.status, json={"message": "nope"})
        path = request.url.path
        if path == "/repos/octo/app/installation":
            return httpx2.Response(200, json={"id": 99})
        if path.endswith("/installation"):
            return httpx2.Response(404, json={"message": "Not Found"})
        if path == "/app/installations/99/access_tokens":
            self.issued.append(json.loads(request.content))
            return httpx2.Response(201, json={"token": f"app-token-{len(self.issued)}"})
        if path == "/app/hook/config":
            return httpx2.Response(200, json={"url": self.webhook_url})
        if path == "/app/hook/deliveries":
            return self._page(request)
        if path.endswith("/attempts"):
            self.redelivered.append(int(path.split("/")[-2]))
            return httpx2.Response(202, json={})
        assert path == "/app"
        return httpx2.Response(200, json=self.details)

    def _page(self, request: httpx2.Request) -> httpx2.Response:
        start = int(request.url.params.get("cursor", 0))
        size = int(request.url.params["per_page"])
        more = start + size < len(self.deliveries)
        following = f"https://api.github.com/app/hook/deliveries?cursor={start + size}"
        return httpx2.Response(
            200,
            json=self.deliveries[start : start + size],
            headers={"link": f'<{following}>; rel="next"'} if more else {},
        )


class GitRepo:
    """A real repository on disk that plays the part of the GitHub remote."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.mkdir()
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")
        # GitHub also lets clients fetch a commit by its id.
        self.git("config", "uploadpack.allowAnySHA1InWant", "true")

    def git(self, *args: str) -> str:
        done = subprocess.run(
            ["git", *args], cwd=self.path, check=True, capture_output=True, text=True
        )
        return done.stdout.strip()

    def commit(self, files: dict[str, str | bytes | None]) -> str:
        """Write the files (None deletes one), commit, and return the commit id."""
        for name, content in files.items():
            target = self.path / name
            if content is None:
                target.unlink()
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                target.write_bytes(content)
            else:
                target.write_text(content)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "change")
        return self.git("rev-parse", "HEAD")
