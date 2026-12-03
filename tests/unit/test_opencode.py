"""``authfi opencode``: OpenCode behind a loopback proxy that adds the signed-in person's token to each model call."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import httpx
import pytest

from authfi import _login, _setup, cli, opencode
from authfi._login import Runtime
from authfi.errors import ConfigurationError
from tests.support import Platform
from tests.unit.test_login import ISSUER, FakeAS, MemoryVault, browser

CHAT = "/llm/v1/chat/completions"
BODY = {"model": "gpt-x", "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def platform() -> Platform:
    return Platform(issuer=ISSUER)


@pytest.fixture
def server(platform: Platform) -> FakeAS:
    return FakeAS(platform)


@pytest.fixture
def signed_in(platform: Platform, server: FakeAS, tmp_path: Path) -> Runtime:
    rt = Runtime(
        env={"AUTHFI_CONFIG_DIR": str(tmp_path / "config")},
        vault=MemoryVault(),
        http_client=platform.client(),
        open_browser=browser(server),
        out=lambda text: None,
        err=lambda text: None,
    )
    assert _login.login(rt, ISSUER, timeout=10, setup=False) == 0
    return rt


def test_the_environment_gives_opencode_the_proxy_and_a_placeholder_never_a_token() -> None:
    base = {"PATH": "/bin", "AUTHFI_LLM_KEY": "mine", "AUTHFI_AGENT_ID": "agt_x", "OTHER": "1"}
    env, overridden = opencode.child_environment(base, "http://127.0.0.1:9/abc")
    assert env[_setup.OPENCODE_BASE_URL_VARIABLE] == "http://127.0.0.1:9/abc/v1"
    assert env[_setup.OPENCODE_KEY_VARIABLE] == "authfi-loopback"
    assert env["OTHER"] == "1" and "AUTHFI_AGENT_ID" not in env
    assert overridden == ["AUTHFI_LLM_KEY"]


async def test_a_model_call_leaves_with_the_persons_token_and_nothing_the_tool_sent(
    platform: Platform, server: FakeAS, signed_in: Runtime, tmp_path: Path
) -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, headers={"content-type": "application/json"}, stream=httpx.ByteStream(b'{"id": "x", "choices": []}')
        )

    platform.route("POST", CHAT, answer)
    results: list[int] = []
    child_env: dict[str, str] = {}

    async def spawn(argv: Sequence[str], env: Mapping[str, str]) -> int:
        child_env.update(env)
        base = env[_setup.OPENCODE_BASE_URL_VARIABLE]
        async with httpx.AsyncClient() as client:
            reply = await client.post(
                base + "/chat/completions",
                json=BODY,
                headers={"Authorization": "Bearer " + env[_setup.OPENCODE_KEY_VARIABLE], "X-Api-Key": "caller-key"},
            )
        results.append(reply.status_code)
        return 0

    code = await opencode.run(
        ["--continue"],
        runtime=signed_in,
        issuer=ISSUER,
        opencode="/bin/opencode",
        spawn=spawn,
        transport=httpx.MockTransport(platform),
    )
    assert code == 0 and results == [200]
    (request,) = seen
    token = request.headers["Authorization"].removeprefix("Bearer ")
    assert token and token != "authfi-loopback"
    assert "x-api-key" not in request.headers
    assert not any(token in value for value in child_env.values())


async def test_a_token_is_never_sent_to_another_origin() -> None:
    gateway = opencode.PersonGateway(
        ISSUER, lambda: "secret-token", transport=httpx.MockTransport(lambda r: httpx.Response(200))
    )
    with pytest.raises(httpx.UnsupportedProtocol):
        await gateway.http_client().post("https://evil.example/llm/v1/chat/completions", json={})
    await gateway.aclose()


async def test_not_signed_in_says_so_before_anything_starts(tmp_path: Path) -> None:
    rt = Runtime(env={"AUTHFI_CONFIG_DIR": str(tmp_path / "config"), "AUTHFI_ISSUER": ISSUER}, vault=MemoryVault())
    started: list[str] = []

    async def spawn(argv: Sequence[str], env: Mapping[str, str]) -> int:
        started.append("x")
        return 0

    with pytest.raises(_login.LoginError):
        await opencode.run(runtime=rt, opencode="/bin/opencode", spawn=spawn)
    assert started == []


async def test_without_opencode_on_the_path_it_says_so(signed_in: Runtime) -> None:
    with pytest.raises(ConfigurationError):
        await opencode.run(runtime=signed_in, issuer=ISSUER)


def test_the_command_exists() -> None:
    assert cli._parser().parse_args(["opencode", "--", "--continue"]).command == "opencode"  # pyright: ignore[reportPrivateUsage]
