"""Sub-agents: an agent of its own, made by a running agent, holding no more than its parent."""

from __future__ import annotations

import copy
import json
import pickle
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import jwt
import pytest

from authfi import AgentKey, APIError, AsyncAuthFI, AuthFI, ConfigurationError
from authfi._protocol.http import HttpResponse
from authfi._protocol.subagent import MAX_SUB_AGENT_PERMISSIONS, parse_sub_agent
from authfi.agents import AgentAuth, AsyncAgentAuth, AsyncSubAgent, SubAgent
from tests.agent_platform import AGENT, AgentPlatform
from tests.support import FakeClock, json_response

SPAWN = "/apis/regional/v1/ai/agents/subagents"


class Tree:
    """The platform's side of a delegation: who holds what, and the rule that a child never holds more."""

    def __init__(self, platform: AgentPlatform) -> None:
        self.platform = platform
        self.held: dict[str, list[str]] = {AGENT: list(platform.capabilities)}
        self.parent: dict[str, str] = {}
        self.profile_of: dict[str, str] = {}
        self.minted = 0
        self.tamper: Callable[[dict[str, Any]], None] | None = None
        self.renew_bodies: list[dict[str, Any]] = []
        self.profiles = {"worker", "reviewer"}
        platform.route("POST", SPAWN, self._spawn)

    def _caller(self, request: httpx.Request) -> str | None:
        raw = request.headers.get("authorization", "").split(" ", 1)[-1]
        try:
            return str(jwt.decode(raw, options={"verify_signature": False}).get("sub"))
        except jwt.PyJWTError:
            return None

    def _chain(self, agent: str) -> list[str]:
        out: list[str] = []
        while agent in self.parent:
            agent = self.parent[agent]
            out.append(agent)
        return out

    def _answer(self, child: str, name: str, status: int, renewal: bool = False) -> httpx.Response:
        self.minted += 1
        chain = self._chain(child)
        token = self.platform.access_token(
            sub=child, client_id=child, parent_agent=self.parent[child], agent_chain=chain
        )
        data = {
            "agent_id": child,
            "wimse_id": f"spiffe://proj.example/ai/agent/{child}",
            "name": name,
            "parent_agent_id": self.parent[child],
            "root_agent_id": chain[-1],
            "depth": len(chain),
            "chain": chain,
            "capabilities": self.held[child],
            "profile": self.profile_of[child],
            "profile_check": "approved",
            "cfg_ver": 7,
            "scope": " ".join(self.held[child]),
            "access_token": token,
            "token_type": "Bearer",
            "expires_in": 900,
        }
        if renewal:
            # What agent-identity's token route answers: the lineage left unset, no name, no profile, no cfg_ver.
            for field in ("wimse_id", "name", "profile", "profile_check", "cfg_ver"):
                del data[field]
            data.update(parent_agent_id="", root_agent_id="", depth=0, chain=None)
        if self.tamper:
            self.tamper(data)
        return json_response({"data": data}, status=status)

    def _spawn(self, request: httpx.Request) -> httpx.Response:
        caller = self._caller(request)
        if caller is None or caller not in self.held:
            return json_response({"error": "unauthorized", "error_description": "no"}, status=401)
        body = json.loads(request.content)
        unknown = set(body) - {"name", "profile", "permissions", "audience", "framework"}
        if unknown:
            return json_response({"error": "bad_request", "error_description": "unknown field"}, status=400)
        if not body.get("profile"):
            return json_response({"error": "ESUBAGENT008", "error_description": "no profile"}, status=400)
        if body["profile"] not in self.profiles:
            return json_response({"error": "ESUBAGENT009", "error_description": "profile not listed"}, status=403)
        if len(self._chain(caller)) >= 4:
            return json_response({"error": "ESUBAGENT003", "error_description": "fifth generation"}, status=403)
        missing = [p for p in body["permissions"] if p not in self.held[caller]]
        if missing:
            return json_response(
                {"error": "ESUBAGENT002", "error_description": "a sub-agent cannot hold " + " ".join(missing)},
                status=403,
            )
        child = f"agt_sub{len(self.parent) + 1}"
        self.parent[child] = caller
        self.held[child] = list(body["permissions"])
        self.profile_of[child] = body["profile"]
        self.platform.route("POST", f"{SPAWN}/{child}/token", self.handle_token)
        self.last_body = body
        return self._answer(child, body["name"], 201)

    def handle_token(self, request: httpx.Request) -> httpx.Response:
        caller = self._caller(request)
        child = request.url.path.split("/")[-2]
        if caller is None or self.parent.get(child) != caller:
            return json_response(
                {"error": "ESUBAGENT006", "error_description": "no such sub-agent of yours"}, status=403
            )
        self.renew_bodies.append(json.loads(request.content or b"{}"))
        # What the child holds now is what its parent still holds.
        self.held[child] = [p for p in self.held[child] if p in self.held[caller]]
        return self._answer(child, child, 200, renewal=True)


@pytest.fixture(scope="module")
def key() -> AgentKey:
    return AgentKey.generate("ES256", kid="k1")


@pytest.fixture
def platform(key: AgentKey) -> AgentPlatform:
    return AgentPlatform(agent_jwk=key.public_jwk(), capabilities=["mcp:crm.read", "mcp:crm.write", "send_email"])


@pytest.fixture
def tree(platform: AgentPlatform) -> Tree:
    return Tree(platform)


@pytest.fixture
def af(platform: AgentPlatform, tree: Tree, clock: FakeClock) -> Iterator[AuthFI]:
    with AuthFI(platform.issuer, http_client=platform.client(), clock=clock) as project:
        yield project


@pytest.fixture
def agent(af: AuthFI, key: AgentKey) -> AgentAuth:
    return af.agent(AGENT, key)


def claims_of(raw: str) -> dict[str, Any]:
    return jwt.decode(raw, options={"verify_signature": False})


def test_a_sub_agent_has_an_identity_of_its_own(agent: AgentAuth, tree: Tree) -> None:
    sub = agent.sub_agent("crm lookup", profile="worker", permissions=["mcp:crm.read"], framework="langgraph")
    assert isinstance(sub, SubAgent)
    assert sub.agent_id.startswith("agt_") and sub.agent_id != AGENT
    assert sub.parent_agent_id == AGENT and sub.root_agent_id == AGENT and sub.depth == 1
    assert sub.chain == (AGENT,)
    assert sub.permissions == ("mcp:crm.read",)
    assert sub.wimse_id.endswith(sub.agent_id)
    assert sub.name == "crm lookup"
    # The credential is the sub-agent's: its calls name it, not the parent.
    assert claims_of(sub.token())["sub"] == sub.agent_id
    assert tree.last_body == {
        "name": "crm lookup",
        "profile": "worker",
        "permissions": ["mcp:crm.read"],
        "framework": "langgraph",
    }


def test_a_request_the_parent_cannot_cover_is_refused_whole(agent: AgentAuth, tree: Tree) -> None:
    with pytest.raises(APIError) as caught:
        agent.sub_agent("greedy", profile="worker", permissions=["mcp:crm.read", "mcp:billing.refund"])
    assert caught.value.code == "ESUBAGENT002"
    assert "mcp:billing.refund" in str(caught.value)
    assert tree.parent == {}, "a refused request made a sub-agent"


def test_three_levels_each_inside_the_one_above(agent: AgentAuth) -> None:
    one = agent.sub_agent("one", profile="worker", permissions=["mcp:crm.read", "mcp:crm.write"])
    two = one.sub_agent("two", profile="worker", permissions=["mcp:crm.read"])
    three = two.sub_agent("three", profile="worker", permissions=["mcp:crm.read"])
    assert (one.depth, two.depth, three.depth) == (1, 2, 3)
    assert three.chain == (two.agent_id, one.agent_id, AGENT)
    assert three.root_agent_id == AGENT and three.parent_agent_id == two.agent_id
    assert claims_of(three.token())["agent_chain"] == [two.agent_id, one.agent_id, AGENT]
    with pytest.raises(APIError) as caught:
        two.sub_agent(
            "wider", profile="worker", permissions=["mcp:crm.write"]
        )  # level one held it; level two never did
    assert caught.value.code == "ESUBAGENT002"


def test_a_token_is_renewed_from_what_the_parent_holds_now(agent: AgentAuth, tree: Tree, clock: FakeClock) -> None:
    sub = agent.sub_agent("kid", profile="worker", permissions=["mcp:crm.read", "mcp:crm.write"])
    first = sub.token()
    tree.held[AGENT].remove("mcp:crm.write")
    assert sub.token() == first and tree.minted == 1, "a token still in date was renewed early"
    clock.advance(1000)
    assert sub.token() and tree.minted == 2, "an ended token was not renewed"
    assert sub.permissions == ("mcp:crm.read",), "a grant the parent lost is still on the sub-agent"


def test_the_headers_carry_the_sub_agents_token_to_authfi_only(agent: AgentAuth, platform: AgentPlatform) -> None:
    sub = agent.sub_agent("kid", profile="worker", permissions=["mcp:crm.read"])
    h = sub.headers("POST", platform.issuer + "/mcp")
    assert claims_of(h["Authorization"].split(" ", 1)[1])["sub"] == sub.agent_id
    with pytest.raises(ConfigurationError):
        sub.headers("GET", "https://elsewhere.example/api")


def test_a_closed_sub_agent_forgets_its_credential(agent: AgentAuth) -> None:
    with agent.sub_agent("kid", profile="worker", permissions=["mcp:crm.read"]) as sub:
        assert sub.token()
    with pytest.raises(ConfigurationError):
        sub.token()
    with pytest.raises(TypeError):
        pickle.dumps(sub)


def test_a_request_with_no_permission_or_a_space_is_refused_before_it_is_sent(
    agent: AgentAuth, platform: AgentPlatform
) -> None:
    for bad in ([], ["mcp:crm read"], ""):
        with pytest.raises(ConfigurationError):
            agent.sub_agent("x", profile="worker", permissions=bad)
    with pytest.raises(ConfigurationError):
        agent.sub_agent("  ", profile="worker", permissions=["mcp:crm.read"])
    assert platform.calls("POST", SPAWN) == []


async def test_the_asyncio_agent_makes_the_same_sub_agent(
    platform: AgentPlatform, tree: Tree, key: AgentKey, clock: FakeClock
) -> None:
    async with AsyncAuthFI(platform.issuer, http_client=platform.async_client(), clock=clock) as project:
        agent: AsyncAgentAuth = project.agent(AGENT, key)
        sub = await agent.sub_agent("crm", profile="worker", permissions=["mcp:crm.read"])
        assert isinstance(sub, AsyncSubAgent)
        assert sub.parent_agent_id == AGENT and sub.depth == 1
        assert claims_of(await sub.token())["sub"] == sub.agent_id
        deeper = await sub.sub_agent("deeper", profile="worker", permissions=["mcp:crm.read"])
        assert deeper.chain == (sub.agent_id, AGENT)
        with pytest.raises(APIError) as caught:
            await sub.sub_agent("wider", profile="worker", permissions=["mcp:crm.write"])
        assert caught.value.code == "ESUBAGENT002"


def test_the_profile_and_its_check_are_on_the_grant(agent: AgentAuth) -> None:
    sub = agent.sub_agent("kid", profile="reviewer", permissions=["mcp:crm.read"])
    assert (sub.grant.profile, sub.grant.profile_check, sub.grant.cfg_ver) == ("reviewer", "approved", 7)


def test_a_profile_is_required_and_blank_is_refused_before_it_is_sent(
    agent: AgentAuth, platform: AgentPlatform
) -> None:
    with pytest.raises(TypeError):
        agent.sub_agent("kid", permissions=["mcp:crm.read"])  # type: ignore[call-arg]
    with pytest.raises(ConfigurationError):
        agent.sub_agent("kid", profile="  ", permissions=["mcp:crm.read"])
    assert platform.calls("POST", SPAWN) == []


def test_a_profile_the_root_does_not_list_is_the_platforms_refusal(agent: AgentAuth, tree: Tree) -> None:
    with pytest.raises(APIError) as caught:
        agent.sub_agent("kid", profile="unlisted", permissions=["mcp:crm.read"])
    assert caught.value.code == "ESUBAGENT009"
    assert tree.parent == {}


def test_the_fifth_generation_is_the_platforms_refusal(agent: AgentAuth) -> None:
    sub = agent.sub_agent("g1", profile="worker", permissions=["mcp:crm.read"])
    for n in (2, 3, 4):
        sub = sub.sub_agent(f"g{n}", profile="worker", permissions=["mcp:crm.read"])
    assert sub.depth == 4
    with pytest.raises(APIError) as caught:
        sub.sub_agent("g5", profile="worker", permissions=["mcp:crm.read"])
    assert caught.value.code == "ESUBAGENT003"


def test_the_request_has_no_run_id_field(agent: AgentAuth) -> None:
    with pytest.raises(TypeError):
        agent.sub_agent("kid", profile="worker", permissions=["mcp:crm.read"], run_id="r")  # type: ignore[call-arg]


def test_a_sub_agent_is_one_object_whatever_copies_it_and_says_who_it_is(
    agent: AgentAuth, platform: AgentPlatform
) -> None:
    sub = agent.sub_agent("kid", profile="worker", permissions=["mcp:crm.read"])
    assert copy.copy(sub) is sub and copy.deepcopy(sub) is sub
    assert sub.agent_id in repr(sub) and "depth=1" in repr(sub)
    assert sub.send_to == agent.send_to
    assert sub.bound_key() is None  # the fake platform issues a Bearer token
    assert sub.retry_headers("GET", platform.issuer + "/mcp", 200, None, None) is None


async def test_a_closed_asyncio_sub_agent_forgets_its_credential(
    platform: AgentPlatform, tree: Tree, key: AgentKey, clock: FakeClock
) -> None:
    async with AsyncAuthFI(platform.issuer, http_client=platform.async_client(), clock=clock) as project:
        agent: AsyncAgentAuth = project.agent(AGENT, key)
        async with await agent.sub_agent("crm", profile="worker", permissions=["mcp:crm.read"]) as sub:
            assert await sub.token()
            assert sub.permissions == ("mcp:crm.read",)
        with pytest.raises(ConfigurationError):
            await sub.token()


def test_an_audience_is_sent_and_too_many_permissions_are_refused_before_sending(
    agent: AgentAuth, tree: Tree, platform: AgentPlatform
) -> None:
    agent.sub_agent("kid", profile="worker", permissions=["mcp:crm.read"], audience="https://api.example/")
    assert tree.last_body["audience"] == "https://api.example/"
    too_many = [f"mcp:t{n}.read" for n in range(MAX_SUB_AGENT_PERMISSIONS + 1)]
    before = len(platform.calls("POST", SPAWN))
    with pytest.raises(ConfigurationError):
        agent.sub_agent("kid", profile="worker", permissions=too_many)
    assert len(platform.calls("POST", SPAWN)) == before


@pytest.mark.parametrize(
    "body",
    [b"[]", b'{"data": 1}', b'{"data": {"agent_id": ""}}'],
)
def test_an_answer_without_the_sub_agent_is_an_invalid_response(body: bytes) -> None:
    response = HttpResponse(status=201, headers=(), body=body, url="https://x.example/", request_id="r")
    with pytest.raises(APIError) as caught:
        parse_sub_agent(response)
    assert caught.value.code == "invalid_response"


async def test_an_asyncio_sub_agent_renews_and_never_retries_a_bearer_token(
    platform: AgentPlatform, tree: Tree, key: AgentKey, clock: FakeClock
) -> None:
    async with AsyncAuthFI(platform.issuer, http_client=platform.async_client(), clock=clock) as project:
        agent: AsyncAgentAuth = project.agent(AGENT, key)
        sub = await agent.sub_agent("crm", profile="worker", permissions=["mcp:crm.read"])
        await sub.token()
        clock.advance(1000)
        assert await sub.token() and tree.minted == 2, "an ended token was not renewed"
        assert await sub.token(force=True) and tree.minted == 3
        assert await sub.headers("POST", platform.issuer + "/mcp")
        assert await sub.retry_headers("GET", platform.issuer + "/mcp", 401, None, "n") is None


def test_a_sub_agent_renews_when_forced(agent: AgentAuth, tree: Tree) -> None:
    sub = agent.sub_agent("kid", profile="worker", permissions=["mcp:crm.read"])
    sub.token()
    assert sub.token(force=True) and tree.minted == 2


def test_the_headers_renew_a_token_that_is_about_to_end(
    agent: AgentAuth, platform: AgentPlatform, tree: Tree, clock: FakeClock
) -> None:
    sub = agent.sub_agent("kid", profile="worker", permissions=["mcp:crm.read"])
    clock.advance(1000)
    assert sub.headers("POST", platform.issuer + "/mcp") and tree.minted == 2


async def test_the_asyncio_headers_renew_a_token_that_is_about_to_end(
    platform: AgentPlatform, tree: Tree, key: AgentKey, clock: FakeClock
) -> None:
    async with AsyncAuthFI(platform.issuer, http_client=platform.async_client(), clock=clock) as project:
        sub = await project.agent(AGENT, key).sub_agent("crm", profile="worker", permissions=["mcp:crm.read"])
        clock.advance(1000)
        assert await sub.headers("POST", platform.issuer + "/mcp") and tree.minted == 2


def test_a_closed_sub_agent_is_not_revived_by_force(agent: AgentAuth, tree: Tree) -> None:
    sub = agent.sub_agent("kid", profile="worker", permissions=["mcp:crm.read"])
    sub.close()
    minted = tree.minted
    with pytest.raises(ConfigurationError):
        sub.token(force=True)
    with pytest.raises(ConfigurationError):
        sub.token()
    assert tree.minted == minted, "a closed sub-agent asked the platform for a token"


async def test_a_closed_asyncio_sub_agent_is_not_revived_by_force(
    platform: AgentPlatform, tree: Tree, key: AgentKey, clock: FakeClock
) -> None:
    async with AsyncAuthFI(platform.issuer, http_client=platform.async_client(), clock=clock) as project:
        sub = await project.agent(AGENT, key).sub_agent("crm", profile="worker", permissions=["mcp:crm.read"])
        sub.close()
        minted = tree.minted
        with pytest.raises(ConfigurationError):
            await sub.token(force=True)
        assert tree.minted == minted


@pytest.mark.parametrize(
    "tamper",
    [
        lambda d: d.pop("parent_agent_id"),
        lambda d: d.pop("root_agent_id"),
        lambda d: d.pop("depth"),
        lambda d: d.pop("chain"),
        lambda d: d.update(chain=[]),
        lambda d: d.update(chain=["agt_other"]),
        lambda d: d.pop("capabilities"),
        lambda d: d.update(expires_in=-5),
        lambda d: d.update(expires_in=0),
        lambda d: d.update(expires_in="abc"),
        lambda d: d.update(expires_in=None),
        lambda d: d.pop("expires_in"),
        lambda d: d.update(agent_id=AGENT),
        lambda d: d.update(agent_id=d["parent_agent_id"]),
    ],
)
def test_an_invalid_platform_answer_fails_closed(
    agent: AgentAuth, tree: Tree, tamper: Callable[[dict[str, Any]], None]
) -> None:
    tree.tamper = tamper
    with pytest.raises(APIError) as caught:
        agent.sub_agent("kid", profile="worker", permissions=["mcp:crm.read"])
    assert caught.value.code == "invalid_response"


def test_a_renewal_answering_for_another_agent_is_refused(agent: AgentAuth, tree: Tree, clock: FakeClock) -> None:
    sub = agent.sub_agent("kid", profile="worker", permissions=["mcp:crm.read"])
    tree.tamper = lambda d: d.update(agent_id="agt_someone_else")
    clock.advance(1000)
    with pytest.raises(APIError):
        sub.token()


def test_a_renewal_sends_the_audience_the_sub_agent_was_made_for(
    agent: AgentAuth, tree: Tree, clock: FakeClock
) -> None:
    sub = agent.sub_agent("kid", profile="worker", permissions=["mcp:crm.read"], audience="https://api.example/")
    clock.advance(1000)
    sub.token()
    assert tree.renew_bodies == [{"audience": "https://api.example/"}]


def test_exactly_the_most_permissions_is_sent(platform: AgentPlatform, tree: Tree, agent: AgentAuth) -> None:
    exact = [f"mcp:t{n}.read" for n in range(MAX_SUB_AGENT_PERMISSIONS)]
    tree.held[AGENT].extend(exact)
    sub = agent.sub_agent("kid", profile="worker", permissions=exact)
    assert len(sub.permissions) == MAX_SUB_AGENT_PERMISSIONS


def _grant_answer(**over: Any) -> HttpResponse:
    data: dict[str, Any] = {
        "agent_id": "agt_c",
        "parent_agent_id": "agt_p",
        "root_agent_id": "agt_r",
        "depth": 2,
        "chain": ["agt_p", "agt_r"],
        "capabilities": ["mcp:crm.read"],
        "expires_in": 900,
        "access_token": "t",
    }
    data.update(over)
    return HttpResponse(
        status=201, headers=(), body=json.dumps({"data": data}).encode(), url="https://x/", request_id="r"
    )


def test_the_well_formed_answer_parses() -> None:
    assert parse_sub_agent(_grant_answer()).chain == ("agt_p", "agt_r")


@pytest.mark.parametrize(
    "over",
    [
        {"depth": 0},
        {"depth": True},
        {"expires_in": True},
        {"agent_id": "agt_r"},
        {"agent_id": "agt_p"},
        {"chain": ["agt_x", "agt_r"]},
        {"chain": ["agt_p", "agt_x"]},
        {"chain": []},
    ],
)
def test_each_rule_of_a_well_formed_answer_refuses_on_its_own(over: dict[str, Any]) -> None:
    with pytest.raises(APIError) as caught:
        parse_sub_agent(_grant_answer(**over))
    assert caught.value.code == "invalid_response"


@pytest.mark.parametrize(
    "forge",
    [
        lambda d: d.update(root_agent_id="agt_forged", chain=[d["parent_agent_id"], "agt_forged"]),
        lambda d: d.update(chain=[d["parent_agent_id"], "agt_forged", AGENT]),
        lambda d: d.update(chain=[d["parent_agent_id"], AGENT, AGENT], depth=3),
        lambda d: d.update(depth=5),
        lambda d: d.update(parent_agent_id="agt_forged", chain=["agt_forged", AGENT]),
    ],
)
def test_a_grandchild_must_extend_its_parents_chain_and_share_its_root(
    agent: AgentAuth, tree: Tree, forge: Callable[[dict[str, Any]], None]
) -> None:
    one = agent.sub_agent("one", profile="worker", permissions=["mcp:crm.read"])
    tree.tamper = forge
    with pytest.raises(APIError) as caught:
        one.sub_agent("two", profile="worker", permissions=["mcp:crm.read"])
    assert caught.value.code == "invalid_response"


def test_a_first_generation_that_names_another_parent_is_refused(agent: AgentAuth, tree: Tree) -> None:
    tree.tamper = lambda d: d.update(parent_agent_id="agt_x", root_agent_id="agt_x", chain=["agt_x"])
    with pytest.raises(APIError) as caught:
        agent.sub_agent("kid", profile="worker", permissions=["mcp:crm.read"])
    assert caught.value.code == "invalid_response"


async def test_an_asyncio_renewal_sends_the_audience(
    platform: AgentPlatform, tree: Tree, key: AgentKey, clock: FakeClock
) -> None:
    async with AsyncAuthFI(platform.issuer, http_client=platform.async_client(), clock=clock) as project:
        sub = await project.agent(AGENT, key).sub_agent(
            "crm", profile="worker", permissions=["mcp:crm.read"], audience="https://api.example/"
        )
        clock.advance(1000)
        await sub.token()
        assert tree.renew_bodies == [{"audience": "https://api.example/"}]
