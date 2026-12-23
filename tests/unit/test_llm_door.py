"""A token is for one door: models go to ``<issuer>/gateway/llm`` with a token minted for it, tools to the MCP door."""

from __future__ import annotations

import gzip
import time
from collections.abc import Iterator
from typing import Any

import httpx
import jwt
import pytest

from authfi import AsyncAuthFI, AuthFI, ConfigurationError, Secret, _dpop
from authfi.agents import AgentKey
from authfi.gateway import AsyncGateway, Gateway
from tests.fake_agent_gateway import AgentGateway
from tests.support import Platform

AGENT = "agt_door1"


@pytest.fixture(scope="module")
def key() -> AgentKey:
    return AgentKey.generate(kid="k1")


@pytest.fixture(autouse=True)
def _fresh_nonces() -> Iterator[None]:
    _dpop.nonces._nonces.clear()  # pyright: ignore[reportPrivateUsage]
    yield
    _dpop.nonces._nonces.clear()  # pyright: ignore[reportPrivateUsage]


@pytest.fixture
def gw() -> Iterator[AgentGateway]:
    with AgentGateway() as gateway:
        yield gateway


def person() -> Secret:
    return Secret(jwt.encode({"sub": "usr_1", "exp": int(time.time()) + 3600}, "k" * 32, algorithm="HS256"))


def rpc(method: str, **params: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}


def message() -> dict[str, Any]:
    return {"model": "claude-haiku-5-5", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}


def last(gw: AgentGateway, path: str) -> dict[str, Any]:
    return [r for r in gw.requests if r["path"] == path][-1]


def token_of(gw: AgentGateway, request: dict[str, Any]) -> str:
    return str(request["headers"]["authorization"].split(" ", 1)[1])


def test_the_model_bases_are_on_the_llm_door_and_the_tools_stay_on_mcp(gw: AgentGateway, key: AgentKey) -> None:
    with AuthFI(gw.issuer) as af:
        gateway = af.agent(AGENT, key).gateway()
        assert gateway.mcp_url == gw.issuer + "/gateway/mcp"
        assert gateway.llm_url == gw.issuer + "/gateway/llm"
        assert gateway.model_base_url("anthropic") == gw.issuer + "/gateway/llm"
        assert gateway.model_base_url("openai") == gw.issuer + "/gateway/llm/v1"


def test_each_door_gets_the_token_minted_for_it_and_never_the_other(gw: AgentGateway, key: AgentKey) -> None:
    with AuthFI(gw.issuer) as af:
        gateway = af.agent(AGENT, key).gateway()
        client = gateway.http_client()
        assert client.post(gateway.model_base_url("anthropic") + "/v1/messages", json=message()).status_code == 200
        assert client.post(gateway.mcp_url, json=rpc("tools/list")).status_code == 200
    model, tools = last(gw, "/gateway/llm/v1/messages"), last(gw, "/gateway/mcp")
    assert model["path"] == "/gateway/llm/v1/messages" and tools["path"] == "/gateway/mcp"
    assert gw.issued[token_of(gw, model)]["claims"]["aud"] == gw.issuer + "/gateway/llm"
    assert gw.issued[token_of(gw, tools)]["claims"]["aud"] == gw.issuer + "/gateway/mcp"
    assert token_of(gw, model) != token_of(gw, tools)
    assert gw.wrong_door == []


def test_both_tokens_are_bound_to_the_one_key_so_the_run_stays_one(gw: AgentGateway, key: AgentKey) -> None:
    with AuthFI(gw.issuer) as af:
        gateway = af.agent(AGENT, key).gateway()
        client = gateway.http_client()
        client.post(gateway.model_base_url("anthropic") + "/v1/messages", json=message())
        client.post(gateway.mcp_url, json=rpc("tools/list"))
    model, tools = last(gw, "/gateway/llm/v1/messages"), last(gw, "/gateway/mcp")
    assert gw.issued[token_of(gw, model)]["jkt"] == gw.issued[token_of(gw, tools)]["jkt"] is not None
    assert gw.run_calls[-2][1] == gw.run_calls[-1][1]


def test_the_fake_refuses_a_token_at_the_other_door(gw: AgentGateway, key: AgentKey) -> None:
    """The wrong-door rule the platform enforces, so the tests above fail if the wrong token were sent."""
    with AuthFI(gw.issuer) as af:
        agent = af.agent(AGENT, key)
        wrong = Gateway(af, agent).with_llm_source(agent)  # the /mcp token offered as the model door's
        answer = wrong.http_client().post(wrong.llm_url + "/v1/messages", json=message())
    assert answer.status_code == 401
    assert gw.wrong_door == [("/gateway/llm", gw.issuer + "/gateway/mcp")]


def test_a_token_held_for_a_person_has_no_llm_token_and_the_call_is_refused_before_it_is_sent(
    gw: AgentGateway, key: AgentKey
) -> None:
    with AuthFI(gw.issuer) as af:
        delegated = af.agent(AGENT, key).token_as_user("priya@acme.com", binding_message="Refund order 4411")
        gateway = Gateway(af, delegated)
        sent = len(gw.requests)
        with pytest.raises(ConfigurationError, match=r"with_llm_source"):
            gateway.http_client().post(gateway.llm_url + "/v1/messages", json=message())
        assert len(gw.requests) == sent  # nothing left the process
        assert gateway.http_client().post(gateway.mcp_url, json=rpc("tools/list")).status_code == 200


def test_a_person_token_with_a_token_for_the_llm_door_calls_the_models(gw: AgentGateway, key: AgentKey) -> None:
    with AuthFI(gw.issuer) as af:
        agent = af.agent(AGENT, key)
        delegated = agent.token_as_user("priya@acme.com", binding_message="Refund order 4411")
        gateway = Gateway(af, delegated).with_llm_source(agent.for_resource(gw.issuer + "/gateway/llm"))
        assert gateway.http_client().post(gateway.llm_url + "/v1/messages", json=message()).status_code == 200
    assert gw.issued[token_of(gw, gw.requests[-1])]["claims"]["aud"] == gw.issuer + "/gateway/llm"


def test_a_task_is_accepted_at_both_doors_and_serves_both(gw: AgentGateway, key: AgentKey) -> None:
    with AuthFI(gw.issuer) as af:
        agent = af.agent(AGENT, key)
        with agent.task("support.refund", subject_token=person(), params={"order": "4411"}) as task:
            gateway = task.gateway()
            gateway.http_client().post(gateway.llm_url + "/v1/messages", json=message())
            model = gw.requests[-1]
            gateway.http_client().post(gateway.mcp_url, json=rpc("tools/list"))
            tools = gw.requests[-1]
    assert model["path"] == "/gateway/llm/v1/messages" and tools["path"] == "/gateway/mcp"
    assert token_of(gw, model) == token_of(gw, tools) and gw.issued[token_of(gw, model)]["kind"] == "task"
    assert gw.wrong_door == []


async def test_the_async_gateway_sends_each_door_its_own_token(gw: AgentGateway, key: AgentKey) -> None:
    async with AsyncAuthFI(gw.issuer) as af:
        gateway = af.agent(AGENT, key).gateway()
        client = gateway.http_client()
        assert (await client.post(gateway.llm_url + "/v1/messages", json=message())).status_code == 200
        assert (await client.post(gateway.mcp_url, json=rpc("tools/list"))).status_code == 200
    model, tools = last(gw, "/gateway/llm/v1/messages"), last(gw, "/gateway/mcp")
    assert gw.issued[token_of(gw, model)]["claims"]["aud"] == gw.issuer + "/gateway/llm"
    assert gw.issued[token_of(gw, tools)]["claims"]["aud"] == gw.issuer + "/gateway/mcp"
    assert gw.wrong_door == []


async def test_an_async_person_token_has_no_llm_token_either(gw: AgentGateway, key: AgentKey) -> None:
    async with AsyncAuthFI(gw.issuer) as af:
        agent = af.agent(AGENT, key)
        delegated = await agent.token_as_user("priya@acme.com", binding_message="Refund order 4411")
        url = gw.issuer + "/gateway/llm/v1/messages"
        with pytest.raises(ConfigurationError, match=r"with_llm_source"):
            AsyncGateway(af, delegated).source_for(url)
        given = AsyncGateway(af, delegated).with_llm_source(agent.for_resource(gw.issuer + "/gateway/llm"))
        assert given.source_for(url) is not given.source


def test_a_machine_client_asks_for_a_token_for_each_door(platform: Platform) -> None:
    with AuthFI(platform.issuer, http_client=platform.client()) as af:
        m2m = af.client_credentials("app_agent", Secret("s3cret"), resource=af.issuer + "/gateway/mcp")
        gateway = m2m.gateway()
        assert gateway.source_for(gateway.mcp_url) is m2m
        llm = gateway.source_for(gateway.llm_url + "/v1/messages")
        assert llm is not m2m and getattr(llm, "resource", None) == af.issuer + "/gateway/llm"
        assert gateway.source_for(gateway.llm_url + "/v1/messages") is llm
        assert m2m.resource == af.issuer + "/gateway/mcp"


def test_only_the_llm_door_is_a_model_route() -> None:
    from authfi._protocol.input_source import is_model_request

    assert is_model_request("/gateway/llm/v1/messages") and is_model_request("/gateway/llm/v1/chat/completions")
    assert not is_model_request("/mcp/v1/messages")  # the old door is gone
    assert not is_model_request("/llm/v1/messages")  # and so is the root spelling


def test_a_lookalike_of_the_llm_door_is_not_the_llm_door(gw: AgentGateway, key: AgentKey) -> None:
    with AuthFI(gw.issuer) as af:
        gateway = Gateway(af, af.agent(AGENT, key))
        assert gateway.source_for("https://evil.example" + "/gateway/llm/v1/messages") is gateway.source
        with pytest.raises(ConfigurationError):
            gateway.source_for(gw.issuer + "/gateway/llm/v1/messages")  # no llm token: refused, not sent with /mcp's
        assert isinstance(gateway.http_client(), httpx.Client)


@pytest.mark.parametrize(
    "path", ["/apis/things", "/oauth/token", "/gateway", "/gateway/mcpx", "/gateway/llmx/v1/messages"]
)
def test_a_token_goes_to_its_own_door_only(gw: AgentGateway, key: AgentKey, path: str) -> None:
    with AuthFI(gw.issuer) as af:
        gateway = af.agent(AGENT, key).gateway()
        with pytest.raises(ConfigurationError, match="is not a gateway address"):
            gateway.source_for(gw.issuer + path)
        with pytest.raises(ConfigurationError, match="is not a gateway address"):
            gateway.http_client().get(gw.issuer + path)
        assert not [r for r in gw.requests if r["path"] == path]


@pytest.mark.parametrize(
    ("path", "door"),
    [
        ("/gateway/llm/v1/messages", "llm"),
        ("/gateway/llm", "llm"),
        ("/gateway/mcp", "mcp"),
        ("/gateway/mcp/cloud/credentials/c1/secret", "mcp"),
        ("/gateway/otlp/v1/traces", "mcp"),
    ],
)
def test_plain_paths_pick_their_door_whatever_the_case_or_port_of_the_host(
    gw: AgentGateway, key: AgentKey, path: str, door: str
) -> None:
    with AuthFI(gw.issuer) as af:
        gateway = Gateway(af, af.agent(AGENT, key)).with_llm_source(
            af.agent(AGENT, key).for_resource(gw.issuer + "/gateway/llm")
        )
        picked = gateway.source_for(gw.issuer + path)
        assert (picked is gateway.source) == (door == "mcp")


@pytest.mark.parametrize(
    "path",
    [
        "/gateway/llm/../mcp",
        "/gateway/mcp/../llm/v1/x",
        "/gateway/%6Cllm/v1/x",
        "/gateway/llm%2F..%2Fmcp",
        "/gateway//llm/v1/x",
        "/gateway/llm/./v1/x",
        "/gateway/llm\\..\\mcp",
    ],
)
def test_a_path_that_could_mean_either_door_is_refused_not_guessed(gw: AgentGateway, key: AgentKey, path: str) -> None:
    with AuthFI(gw.issuer) as af:
        gateway = Gateway(af, af.agent(AGENT, key))
        with pytest.raises(ConfigurationError, match="either door"):
            gateway.source_for(gw.issuer + path)


def test_the_host_is_compared_as_a_url_does(gw: AgentGateway, key: AgentKey) -> None:
    with AuthFI("https://acme.authfi.io", http_client=httpx.Client()) as af:
        gateway = Gateway(af, af.agent(AGENT, key)).with_llm_source(
            af.agent(AGENT, key).for_resource(af.issuer + "/gateway/llm")
        )
        for url in ("https://ACME.authfi.io/gateway/llm/v1/x", "https://acme.authfi.io:443/gateway/llm/v1/x"):
            assert gateway.source_for(url) is not gateway.source


def test_an_answer_with_no_error_code_says_what_it_was() -> None:
    from authfi._protocol.errors import describe
    from authfi._protocol.http import HttpResponse

    url = "https://acme.authfi.io/oauth/token"
    response = HttpResponse(403, (("CF-Ray", "abc"),), b"x", url, "r1", line="error code: 1020")
    said = str(describe(response, "the token endpoint"))
    assert "403" in said and "error code: 1020" in said and "cf-ray abc" in said


def test_an_answer_line_never_repeats_what_was_sent() -> None:
    from urllib.parse import quote, urlencode

    from authfi._protocol.answer_line import answer_line

    secret = "sk+client/secret=0123456789"
    body = urlencode({"grant_type": "client_credentials", "client_secret": secret}).encode()
    for echoed in (secret, quote(secret, safe=""), body.decode()):
        assert "0123456789" not in answer_line(403, f"blocked: {echoed}".encode(), {}, body)
    assert "sk+client" not in answer_line(403, ("x" * 190 + secret).encode(), {}, body)
    assert "tok_abcdefgh" not in answer_line(401, b"no: tok_abcdefgh", {"Authorization": "Bearer tok_abcdefgh"}, b"")
    assert answer_line(201, b'{"refresh_token":"rt_1234567890"}', {}, body) == ""
    assert answer_line(400, b'{"detail":"rt_1234567890"}', {}, body) == "a JSON answer"
    assert answer_line(403, b"a\x1b[31mred", {}, b"") == "a [31mred"


def test_only_a_page_from_in_front_is_called_stopped() -> None:
    from authfi._protocol.answer_line import stopped_in_front

    said = stopped_in_front(403, "TEXT/HTML; charset=UTF-8", "abc-BOM", None)
    assert "stopped in front of AuthFi" in said and said.endswith("abc-BOM")
    assert stopped_in_front(403, "text/html", "abc", "r1") == ""  # AuthFi passed it on
    assert stopped_in_front(403, "application/json", "abc", None) == ""
    assert "reference" not in stopped_in_front(403, "text/html", "a b<c>", None)


class _BlockPage(httpx.BaseTransport, httpx.AsyncBaseTransport):
    """A network page in front of the gateway, compressed as such pages are."""

    def _answer(self) -> httpx.Response:
        body = gzip.compress(b"<html>This request was blocked</html>")
        headers = {"content-type": "text/html", "content-encoding": "gzip", "cf-ray": "abc-BOM"}
        return httpx.Response(403, headers=headers, stream=httpx.ByteStream(body))

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._answer()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return self._answer()


def test_a_request_stopped_in_front_says_so_through_the_client(gw: AgentGateway, key: AgentKey) -> None:
    with AuthFI(gw.issuer) as af:
        gateway = af.agent(AGENT, key).gateway()
        with gateway.new_http_client() as client:
            client._transport = _BlockPage()  # pyright: ignore[reportPrivateUsage]
            response = client.post(gateway.mcp_url, json={})
        assert response.status_code == 403 and "abc-BOM" in response.json()["error"]["message"]


async def test_a_request_stopped_in_front_says_so_through_the_async_client(gw: AgentGateway, key: AgentKey) -> None:
    async with AsyncAuthFI(gw.issuer) as af:
        gateway = af.agent(AGENT, key).gateway()
        async with gateway.new_http_client() as client:
            client._transport = _BlockPage()  # pyright: ignore[reportPrivateUsage]
            response = await client.post(gateway.mcp_url, json={})
        assert response.status_code == 403 and response.json()["error"]["code"] == "request_blocked"
