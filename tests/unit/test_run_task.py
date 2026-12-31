"""An autonomous instance's framework run works under a task its approval group approves, with no code of its own."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast
from unittest.mock import create_autospec

import httpx
import jwt
import pytest

import authfi
from authfi import _dpop, _run_task
from authfi._adapters import async_gateway_for
from authfi._protocol.agent import group_task_request
from authfi._run_task import RunTask, for_run
from authfi.agents import AgentAuth, AsyncAgentAuth
from authfi.agents.agent import _AgentResource, _AsyncAgentResource  # pyright: ignore[reportPrivateUsage]
from authfi.gateway import AsyncGateway
from authfi.instance import AsyncInstanceAuth, InstanceAuth
from tests.instance_platform import InstancePlatform
from tests.support import FakeClock, form_of, json_response
from tests.unit.test_instance_task import MANDATE, env_for

TEMPLATE = "support.answer"


@dataclass
class GroupTaskPlatform(InstancePlatform):
    """The instance routes plus a task start with no person, and the poll that collects its root."""

    asked: list[dict[str, str]] = field(default_factory=list[dict[str, str]])
    polls: int = 0
    #: An OAuth error the poll answers instead of the root.
    answer: str = ""
    #: How many starts answer ``slow_down`` before one is taken.
    busy: int = 0
    holder: dict[str, Any] = field(default_factory=dict[str, Any])
    #: The task id a start answers with.
    mandate_id: str | None = MANDATE

    def _instance_ciba_start(self, request: httpx.Request) -> httpx.Response:
        claims, refusal = self._instance_agent(request)
        if refusal is not None or claims is None:
            return refusal or self.refuse("unauthorized", 401)
        form = form_of(request)
        if "login_hint" in form or "authorization_details" not in form:
            return self.refuse("invalid_request", 400)
        if self.busy:
            self.busy -= 1
            return json_response({"error": "slow_down"}, status=400)
        self.asked.append(form)
        self.holder = claims["cnf"]
        return json_response(
            {"auth_req_id": "req-task", "expires_in": 300, "interval": 1, "authfi_mandate_id": self.mandate_id}
        )

    def _token(self, request: httpx.Request) -> httpx.Response:
        if form_of(request).get("auth_req_id") != "req-task":
            return super()._token(request)
        self.polls += 1
        if self.answer:
            return json_response({"error": self.answer}, status=400)
        root = self.agent_token(self.issuer + "/gateway/mcp", cnf=self.holder, scope="")
        detail: dict[str, Any] = {
            "type": "authfi_mandate",
            "mandate_id": MANDATE,
            "template": TEMPLATE,
            "tools": [],
            "budgets": {},
        }
        return json_response(
            {"access_token": root, "token_type": "DPoP", "expires_in": 300, "authorization_details": [detail]}
        )


@pytest.fixture(autouse=True)
def fresh_nonces(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_dpop, "nonces", _dpop.NonceCache())


@pytest.fixture
def platform() -> GroupTaskPlatform:
    return GroupTaskPlatform()


@pytest.fixture
def token_file(tmp_path: Path, platform: GroupTaskPlatform) -> Path:
    path = tmp_path / "token"
    path.write_text(platform.k8s_token())
    return path


def connect(platform: GroupTaskPlatform, token_file: Path) -> AsyncInstanceAuth:
    env = env_for(platform, token_file)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    agent = authfi.connect_async(env, http_client=platform.async_client(), clock=FakeClock())
    assert isinstance(agent, AsyncInstanceAuth)
    return agent


async def test_with_no_template_named_the_agent_keeps_its_own_token(
    platform: GroupTaskPlatform, token_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AUTHFI_TASK", raising=False)
    agent = connect(platform, token_file)
    assert for_run(agent) is agent
    await agent.project.aclose()


async def test_the_first_call_asks_the_group_once_and_every_call_carries_the_task(
    platform: GroupTaskPlatform, token_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTHFI_TASK", TEMPLATE)
    agent = connect(platform, token_file)
    source = for_run(agent)
    assert isinstance(source, RunTask)
    assert not platform.asked, "nothing is asked before the run makes a call"

    gateway = source.gateway()
    tools = await source.headers("POST", gateway.mcp_url)
    model = await source.headers("POST", gateway.llm_url + "/v1/messages")

    assert len(platform.asked) == 1 and platform.polls == 1
    assert json.loads(platform.asked[0]["authorization_details"])[0]["template"] == TEMPLATE
    for headers in (tools, model):
        scheme, _, token = headers["Authorization"].partition(" ")
        assert scheme == "DPoP"
        assert jwt.decode(token, options={"verify_signature": False})["cnf"] == platform.holder
    assert gateway is source.gateway() and isinstance(gateway, AsyncGateway)
    await agent.project.aclose()


@pytest.mark.parametrize(
    ("answer", "raised"), [("access_denied", authfi.ConsentDenied), ("expired_token", authfi.ConsentExpired)]
)
async def test_a_refused_or_run_out_request_is_not_asked_again(
    platform: GroupTaskPlatform, token_file: Path, answer: str, raised: type[Exception]
) -> None:
    platform.answer = answer
    agent = connect(platform, token_file)
    source = for_run(agent, TEMPLATE)
    url = agent.gateway().mcp_url
    for _ in range(3):
        with pytest.raises(raised):
            await source.headers("POST", url)
    assert len(platform.asked) == 1 and platform.polls == 1
    await agent.project.aclose()


async def test_too_many_open_approvals_is_waited_out_with_growing_pauses(
    platform: GroupTaskPlatform, token_file: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pauses: list[float] = []

    async def pause(seconds: float) -> None:
        pauses.append(seconds)

    monkeypatch.setattr(_run_task, "_sleep", pause)
    platform.busy = 7
    agent = connect(platform, token_file)
    source = for_run(agent, TEMPLATE)
    await source.headers("POST", agent.gateway().mcp_url)
    assert pauses == [30, 60, 120, 240, 480, 600, 600]
    assert len(platform.asked) == 1
    assert "waiting: too many approvals are open for this agent" in caplog.text
    await agent.project.aclose()


async def test_every_helper_of_one_agent_shares_the_runs_task(
    platform: GroupTaskPlatform, token_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTHFI_TASK", TEMPLATE)
    agent = connect(platform, token_file)
    first, second = async_gateway_for(agent), async_gateway_for(agent)
    assert first is second and isinstance(first.source, RunTask)
    await agent.project.aclose()


async def test_a_source_that_cannot_ask_is_refused_when_a_task_is_named_in_code() -> None:
    with pytest.raises(authfi.ConfigurationError):
        for_run(object(), TEMPLATE)


async def test_a_key_agent_under_authfi_task_is_refused_not_run_on_its_own_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTHFI_TASK", TEMPLATE)
    plain = object()  # a token held for a person, or a task, is what it already is
    assert for_run(plain) is plain
    with pytest.raises(authfi.ConfigurationError):
        for_run(plain, TEMPLATE)


@pytest.mark.parametrize("kind", [AgentAuth, AsyncAgentAuth, InstanceAuth, AsyncInstanceAuth])
async def test_an_agents_token_for_one_resource_is_refused_under_authfi_task(
    kind: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTHFI_TASK", TEMPLATE)
    agent = create_autospec(kind, instance=True)
    agent.observing = False
    wrapper = _AsyncAgentResource if issubclass(kind, AsyncAgentAuth) else _AgentResource
    with pytest.raises(authfi.ConfigurationError):
        for_run(wrapper(agent, "https://api.example.com", cast(Any, None)))


async def test_an_observed_instances_token_for_one_resource_stays_as_it_is(
    platform: GroupTaskPlatform, token_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTHFI_TASK", TEMPLATE)
    monkeypatch.setattr(AsyncInstanceAuth, "observing", True)
    agent = connect(platform, token_file)
    bound = agent.for_resource("https://api.example.com", send_to=["https://api.example.com"])
    assert for_run(bound) is bound
    await agent.project.aclose()


async def test_a_run_has_one_task(platform: GroupTaskPlatform, token_file: Path) -> None:
    agent = connect(platform, token_file)
    source = for_run(agent, TEMPLATE)
    assert for_run(agent) is source, "a later helper that names none works under the same task"
    with pytest.raises(authfi.ConfigurationError):
        for_run(agent, "support.other")
    await agent.project.aclose()


async def test_a_start_whose_answer_was_lost_is_not_sent_again(
    platform: GroupTaskPlatform, token_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    starts: list[str] = []

    async def lost(self: AsyncInstanceAuth, template: str) -> Any:
        starts.append(template)
        raise authfi.TransportError("the answer was lost")

    monkeypatch.setattr(AsyncInstanceAuth, "_request_group_task", lost)
    agent = connect(platform, token_file)
    source = for_run(agent, TEMPLATE)
    for _ in range(3):
        with pytest.raises(authfi.TransportError):
            await source.headers("POST", agent.gateway().mcp_url)
    assert starts == [TEMPLATE]
    await agent.project.aclose()


async def test_a_caller_that_gives_up_does_not_send_a_second_request(
    platform: GroupTaskPlatform, token_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = asyncio.Event()
    real = AsyncInstanceAuth._request_group_task  # pyright: ignore[reportPrivateUsage]

    async def slow(self: AsyncInstanceAuth, template: str) -> Any:
        await release.wait()
        return await real(self, template)

    monkeypatch.setattr(AsyncInstanceAuth, "_request_group_task", slow)
    agent = connect(platform, token_file)
    source = for_run(agent, TEMPLATE)
    url = agent.gateway().mcp_url
    first = asyncio.ensure_future(source.headers("POST", url))
    for _ in range(20):
        await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    await source.headers("POST", url)
    assert len(platform.asked) == 1
    await agent.project.aclose()


async def test_the_langgraph_helper_takes_the_template_from_the_environment(
    platform: GroupTaskPlatform, token_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("langgraph")
    monkeypatch.setenv("AUTHFI_TASK", TEMPLATE)
    agent = connect(platform, token_file)
    integration = agent.langgraph()
    assert isinstance(integration.source, RunTask)
    assert integration.gateway is integration.source.gateway()
    assert integration.agent_id == agent.agent_id
    await agent.project.aclose()


@pytest.mark.parametrize("mandate_id", [None, ""])
async def test_a_start_answered_without_the_tasks_id_is_refused_and_never_polled(
    platform: GroupTaskPlatform, token_file: Path, mandate_id: str | None
) -> None:
    platform.mandate_id = mandate_id
    agent = connect(platform, token_file)
    source = for_run(agent, TEMPLATE)
    with pytest.raises(authfi.OAuthError, match="without its id"):
        await source.headers("POST", agent.gateway().mcp_url)
    assert platform.polls == 0
    await agent.project.aclose()


@pytest.mark.parametrize(
    ("template", "params", "words"),
    [
        (" ", None, "template is required"),
        (TEMPLATE, ["not", "a", "mapping"], "params"),
        (TEMPLATE, {"amount": float("nan")}, "params must be JSON"),
        (TEMPLATE, {"amount": object()}, "params must be JSON"),
    ],
)
def test_a_task_that_cannot_be_named_is_refused_before_anything_is_sent(template: str, params: Any, words: str) -> None:
    def present(method: str, url: str) -> dict[str, str]:
        raise AssertionError("no token is presented for a request that is never built")

    with pytest.raises(authfi.ConfigurationError, match=words):
        group_task_request(
            "https://acme.authfi.io/apis/regional/v1/ai/auth/backchannel-authorize",
            "agent-1",
            present,
            template,
            params,
        )
