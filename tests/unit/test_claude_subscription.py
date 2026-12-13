"""``authfi claude --use-subscription``: the caller's Claude sign-in reaches the gateway, the credential moves."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from authfi import AgentKey, AsyncAuthFI, claude_code, cli
from authfi._adapters import async_gateway_for
from authfi._model_proxy import ModelProxy
from tests.fake_agent_gateway import AgentGateway
from tests.fake_gateway import FakeGateway

AGENT = "agt_subscription1"
CLAUDE_TOKEN = "fake-claude-oauth-token-0123456789"
BETA = "oauth-2025-04-20,claude-code-20250219"
MODEL_REQUEST = {"model": "claude-haiku-5-5", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}


class SubscriptionGateway(AgentGateway):
    """The gateway side of the contract: the agent's credential is in ``AuthFI-Authorization``."""

    def _post(self, path: str, headers: dict[str, str], body: bytes) -> tuple[int, dict[str, str], bytes]:
        if path.startswith("/gateway/llm") and "authfi-authorization" in headers:
            headers = {**headers, "authorization": headers["authfi-authorization"]}
        return super()._post(path, headers, body)


@pytest.fixture(scope="module")
def key_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("subscription") / "agent.key"
    AgentKey.generate(kid="k1").write(path)
    return path.resolve()


@pytest.fixture
def gw() -> Iterator[SubscriptionGateway]:
    with SubscriptionGateway(nonce=True) as gateway:
        yield gateway


@pytest.fixture
async def project(gw: SubscriptionGateway) -> AsyncIterator[AsyncAuthFI]:
    async with AsyncAuthFI(gw.issuer) as af:
        yield af


async def _proxy_url(project: AsyncAuthFI, key_file: Path, *, subscription: bool) -> tuple[ModelProxy, str]:
    agent = project.agent(AGENT, AgentKey.from_file(key_file, kid="k1"))
    proxy = ModelProxy(
        async_gateway_for(agent), on_refused=lambda _e: None, on_run=lambda _r: None, subscription=subscription
    )
    return proxy, await proxy.start()


async def _call(url: str, headers: Mapping[str, str]) -> httpx.Response:
    async with httpx.AsyncClient() as http:
        return await http.post(url + "/v1/messages", headers=dict(headers), json=MODEL_REQUEST)


def _model_requests(gw: FakeGateway) -> list[dict[str, Any]]:
    return [r for r in gw.requests if r["path"] == "/gateway/llm/v1/messages"]


async def test_the_gateway_gets_the_callers_token_and_the_agents_credential_apart(
    gw: SubscriptionGateway, project: AsyncAuthFI, key_file: Path
) -> None:
    proxy, url = await _proxy_url(project, key_file, subscription=True)
    try:
        answer = await _call(url, {"Authorization": f"Bearer {CLAUDE_TOKEN}", "anthropic-beta": BETA})
    finally:
        await proxy.aclose()

    assert answer.status_code == 200
    (request,) = _model_requests(gw)
    headers = request["headers"]
    assert headers["authorization"] == f"Bearer {CLAUDE_TOKEN}"
    assert headers["anthropic-beta"] == BETA
    credential = headers["authfi-authorization"]
    assert credential.startswith("DPoP ") and credential.removeprefix("DPoP ") in gw.issued
    assert headers["dpop"]
    assert "x-authfi-subscription-authorization" not in headers


async def test_the_callers_token_is_never_logged_or_answered(
    gw: SubscriptionGateway, project: AsyncAuthFI, key_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    proxy, url = await _proxy_url(project, key_file, subscription=True)
    try:
        answered = await _call(url, {"Authorization": f"Bearer {CLAUDE_TOKEN}", "anthropic-beta": BETA})
        refused = await _call(url, {"Authorization": f"Bearer {CLAUDE_TOKEN} extra"})
        bad_scheme = await _call(url, {"Authorization": f"Basic {CLAUDE_TOKEN}"})
    finally:
        await proxy.aclose()

    assert answered.status_code == 200 and refused.status_code == bad_scheme.status_code == 401
    assert CLAUDE_TOKEN not in caplog.text
    for response in (answered, refused, bad_scheme):
        assert CLAUDE_TOKEN not in response.text
        assert CLAUDE_TOKEN not in str(dict(response.headers))


async def test_without_subscription_the_callers_authorization_is_dropped(
    gw: SubscriptionGateway, project: AsyncAuthFI, key_file: Path
) -> None:
    proxy, url = await _proxy_url(project, key_file, subscription=False)
    try:
        answer = await _call(url, {"Authorization": f"Bearer {CLAUDE_TOKEN}", "x-marker": "1"})
    finally:
        await proxy.aclose()

    assert answer.status_code == 200
    (request,) = _model_requests(gw)
    assert CLAUDE_TOKEN not in str(request["headers"])
    assert request["headers"]["authorization"].startswith("DPoP ")
    assert "authfi-authorization" not in request["headers"]


async def test_a_caller_cannot_set_the_private_marker(
    gw: SubscriptionGateway, project: AsyncAuthFI, key_file: Path
) -> None:
    proxy, url = await _proxy_url(project, key_file, subscription=False)
    try:
        await _call(url, {"x-authfi-subscription-authorization": "Bearer forged"})
    finally:
        await proxy.aclose()

    (request,) = _model_requests(gw)
    assert "forged" not in str(request["headers"])
    assert request["headers"]["authorization"].startswith("DPoP ")


@pytest.mark.parametrize("headers", [{}, {"Authorization": ""}, {"Authorization": "Bearer"}])
async def test_a_call_without_a_bearer_token_is_refused_unsent(
    gw: SubscriptionGateway, project: AsyncAuthFI, key_file: Path, headers: dict[str, str]
) -> None:
    proxy, url = await _proxy_url(project, key_file, subscription=True)
    try:
        answer = await _call(url, headers)
    finally:
        await proxy.aclose()

    assert answer.status_code == 401
    assert answer.json() == {
        "type": "error",
        "error": {"type": "authentication_error", "message": "sign in to Claude in Claude Code first (/login)"},
    }
    assert _model_requests(gw) == []


async def test_a_call_that_is_not_the_proxys_is_not_changed_by_the_hook(
    gw: SubscriptionGateway, project: AsyncAuthFI, key_file: Path
) -> None:
    gateway = async_gateway_for(project.agent(AGENT, AgentKey.from_file(key_file, kid="k1")))
    proxy = ModelProxy(gateway, on_refused=lambda _e: None, on_run=lambda _r: None, subscription=True)
    client = gateway.http_client(httpx)
    hooks = len(client.event_hooks["request"])
    try:
        await proxy.start()
        await proxy.start()
        assert len(client.event_hooks["request"]) == hooks + 1  # one hook, however often it starts
        await client.post(gw.issuer + "/gateway/llm/v1/messages", headers={"anthropic-beta": BETA}, json=MODEL_REQUEST)
    finally:
        await proxy.aclose()

    (request,) = _model_requests(gw)
    assert request["headers"]["authorization"].startswith("DPoP ")
    assert "authfi-authorization" not in request["headers"]
    assert request["headers"]["anthropic-beta"] == BETA


def test_the_proxy_takes_subscription_for_the_anthropic_format_only() -> None:
    with pytest.raises(ValueError, match="anthropic"):
        ModelProxy(
            None,  # type: ignore[arg-type]
            on_refused=lambda _e: None,
            on_run=lambda _r: None,
            api="openai",
            subscription=True,
        )


# --- the command ---------------------------------------------------------------------------------------


def test_the_subscription_environment_keeps_the_sign_in_and_blanks_api_keys() -> None:
    base = {"ANTHROPIC_API_KEY": "sk-fake", "ANTHROPIC_AUTH_TOKEN": "fake", "HOME": "/home/p"}
    env, overridden = claude_code.child_environment(base, "http://127.0.0.1:1/s", "m", subscription=True)

    assert overridden == ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"]
    assert env["ANTHROPIC_API_KEY"] == env["ANTHROPIC_AUTH_TOKEN"] == ""
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:1/s"
    assert "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS" not in env
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert env["CLAUDE_CODE_ATTRIBUTION_HEADER"] == "0"


async def test_the_command_runs_claude_code_without_the_key_helper(key_file: Path) -> None:
    with FakeGateway() as fake:
        said: list[str] = []
        seen: dict[str, Any] = {}

        async def as_claude_code(argv: Sequence[str], env: Mapping[str, str]) -> int:
            seen["argv"], seen["env"] = list(argv), dict(env)
            return 0

        env = {
            "AUTHFI_ISSUER": fake.issuer,
            "AUTHFI_AGENT_ID": AGENT,
            "AUTHFI_AGENT_KEY_FILE": str(key_file),
            "AUTHFI_AGENT_KID": "k1",
            "PATH": "",
            "ANTHROPIC_API_KEY": "sk-fake",
        }
        code = await claude_code.run(
            ["--resume", "abc"], env=env, claude="claude", spawn=as_claude_code, warn=said.append, subscription=True
        )

    assert code == 0
    assert seen["argv"] == ["claude", "--model", "claude-haiku-5-5", "--resume", "abc"]
    assert seen["env"]["ANTHROPIC_API_KEY"] == ""
    assert any("ANTHROPIC_API_KEY" in line for line in said)
    assert said[-1] == claude_code.SUBSCRIPTION_NOTICE
    assert "does not keep it" in said[-1]


def test_the_flag_reaches_the_command(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def command(args: Sequence[str], **kwargs: Any) -> int:
        calls.append({"args": list(args), **kwargs})
        return 0

    monkeypatch.setattr(claude_code, "command", command)
    assert cli.main(["claude", "--use-subscription", "--", "-p", "hi"]) == 0
    assert cli.main(["claude"]) == 0
    assert calls[0] == {
        "args": ["-p", "hi"],
        "model": claude_code.DEFAULT_MODEL,
        "small_model": claude_code.DEFAULT_MODEL,
        "subscription": True,
    }
    assert "subscription" not in calls[1]
    assert json.dumps(calls)
