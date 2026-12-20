"""``authfi opencode``: OpenCode behind a loopback proxy that adds the signed-in person's token to each model call."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from authfi import _login, _setup, cli, opencode
from authfi._login import Runtime
from authfi._model_proxy import ModelProxy
from authfi.errors import ConfigurationError
from tests.support import Platform
from tests.unit.test_login import ISSUER, FakeAS, MemoryVault, browser

CHAT = "/gateway/llm/v1/chat/completions"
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
    env, overridden = opencode.child_environment(base, "http://127.0.0.1:9/abc", "run-key")
    assert env[_setup.OPENCODE_BASE_URL_VARIABLE] == "http://127.0.0.1:9/abc/v1"
    assert env[_setup.OPENCODE_KEY_VARIABLE] == "run-key"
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
    assert token and token != child_env[_setup.OPENCODE_KEY_VARIABLE]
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


async def test_a_request_without_the_runs_key_or_with_another_is_refused_unsent_and_the_proxy_closes_with_opencode(
    platform: Platform, server: FakeAS, signed_in: Runtime
) -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, headers={"content-type": "application/json"}, stream=httpx.ByteStream(b'{"id": "x", "choices": []}')
        )

    platform.route("POST", CHAT, answer)
    statuses: dict[str, int] = {}
    urls: list[str] = []

    async def spawn(argv: Sequence[str], env: Mapping[str, str]) -> int:
        base = env[_setup.OPENCODE_BASE_URL_VARIABLE]
        urls.append(base)
        key = env[_setup.OPENCODE_KEY_VARIABLE]
        attempts = {
            "no credential": {},
            "unrelated bearer": {"Authorization": "Bearer _"},
            "wrong bearer": {"Authorization": "Bearer " + key + "x"},
            "a prefix of the key": {"Authorization": "Bearer " + key[:-1]},
            "wrong x-api-key": {"X-Api-Key": "nope"},
            "basic scheme": {"Authorization": "Basic " + key},
            "right key as bearer": {"Authorization": "Bearer " + key},
            "right key as x-api-key": {"X-Api-Key": key},
        }
        async with httpx.AsyncClient() as client:
            for name, headers in attempts.items():
                reply = await client.post(base + "/chat/completions", json=BODY, headers=headers)
                statuses[name] = reply.status_code
            # the right key without the run's secret path is not served either
            other = base.rsplit("/", 2)[0] + "/wrong-secret/v1"
            statuses["wrong path secret"] = (
                await client.post(other + "/chat/completions", json=BODY, headers={"Authorization": "Bearer " + key})
            ).status_code
        return 0

    await opencode.run(
        runtime=signed_in, issuer=ISSUER, opencode="/bin/opencode", spawn=spawn, transport=httpx.MockTransport(platform)
    )
    served = {name for name, status in statuses.items() if status == 200}
    assert served == {"right key as bearer", "right key as x-api-key"}, statuses
    refused = {name: status for name, status in statuses.items() if name not in served}
    assert set(refused.values()) <= {401, 404}, refused
    assert len(seen) == 2, "a refused request was sent to the gateway"
    assert urls[0].startswith("http://127.0.0.1:")
    # OpenCode has exited: nothing listens any more
    async with httpx.AsyncClient() as client:
        with pytest.raises(httpx.TransportError):
            await client.post(urls[0] + "/chat/completions", json=BODY)


async def test_every_run_makes_its_own_key(platform: Platform, server: FakeAS, signed_in: Runtime) -> None:
    keys: list[str] = []

    async def spawn(argv: Sequence[str], env: Mapping[str, str]) -> int:
        keys.append(env[_setup.OPENCODE_KEY_VARIABLE])
        return 0

    for _ in range(2):
        await opencode.run(
            runtime=signed_in,
            issuer=ISSUER,
            opencode="/bin/opencode",
            spawn=spawn,
            transport=httpx.MockTransport(platform),
        )
    assert len(set(keys)) == 2 and all(len(k) >= 40 for k in keys)


async def test_the_proxy_listens_on_the_loopback_interface_only_on_a_port_of_the_systems_choosing() -> None:
    gateway = opencode.PersonGateway(ISSUER, lambda: "t", transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    proxy = ModelProxy(
        cast("Any", gateway), on_refused=lambda _r: None, on_run=lambda _r: None, api="openai", api_key="k"
    )
    try:
        await proxy.start()
        server = proxy._server  # pyright: ignore[reportPrivateUsage]
        assert server is not None
        hosts = {sock.getsockname()[0] for sock in server.sockets}
        assert hosts == {"127.0.0.1"}
    finally:
        await proxy.aclose()
        await gateway.aclose()


async def test_a_request_without_the_key_is_refused_before_its_body_is_read() -> None:
    gateway = opencode.PersonGateway(ISSUER, lambda: "t", transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    proxy = ModelProxy(
        cast("Any", gateway), on_refused=lambda _r: None, on_run=lambda _r: None, api="openai", api_key="k"
    )
    try:
        base = await proxy.start()
        host, port = base.split("//")[1].split("/")[0].split(":")
        path = "/" + base.split("/", 3)[3] + "/v1/chat/completions"
        reader, writer = await asyncio.open_connection(host, int(port))
        # a large body is announced and never sent: a proxy that waited for it would hang until its own timeout
        writer.write(
            f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            "Content-Length: 5000000\r\n\r\n".encode()
        )
        await writer.drain()
        answer = await asyncio.wait_for(reader.readline(), timeout=3)
        assert b" 401 " in answer, answer
        writer.close()
    finally:
        await proxy.aclose()
        await gateway.aclose()


def test_an_empty_key_is_refused_at_construction_because_it_would_admit_every_request() -> None:
    gateway = opencode.PersonGateway(ISSUER, lambda: "t", transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    with pytest.raises(ValueError, match="empty"):
        ModelProxy(cast("Any", gateway), on_refused=lambda _r: None, on_run=lambda _r: None, api="openai", api_key="")
