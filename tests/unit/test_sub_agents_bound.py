"""A sub-agent's token is bound to the key its parent proved: every call and renewal carries that key's proof.

agent-identity binds every sub-agent token to the parent's ``cnf.jkt``, so the proof path is the one that always runs on
the platform. The gateway fake here refuses a bound token sent as Bearer and a proof by any other key.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from typing import Any

import httpx
import jwt
import pytest

from authfi import AgentKey, AsyncAuthFI, AuthFI, _dpop
from authfi._protocol.oauth import b64url
from authfi.agents import AgentAuth, SubAgent
from tests.fake_agent_gateway import AgentGateway, thumbprint

AGENT = "agt_bound1"
TOOLS: dict[str, Any] = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}


@pytest.fixture(scope="module")
def key() -> AgentKey:
    return AgentKey.generate(kid="k1")


@pytest.fixture(autouse=True)
def _fresh_nonces() -> Iterator[None]:
    _dpop.nonces._nonces.clear()  # pyright: ignore[reportPrivateUsage]
    yield
    _dpop.nonces._nonces.clear()  # pyright: ignore[reportPrivateUsage]


@pytest.fixture
def gateway() -> Iterator[AgentGateway]:
    with AgentGateway() as gw:
        yield gw


def make(sub_of: AgentAuth | SubAgent, name: str, *permissions: str) -> SubAgent:
    return sub_of.sub_agent(name, profile="worker", permissions=list(permissions))


def assert_proved_by(gateway: AgentGateway, sub: SubAgent, parent_key: _dpop.DPoPKey) -> None:
    """The headers are DPoP, and the proof names the child's token (``ath``) and is signed by the parent's key."""
    headers = sub.headers("POST", gateway.mcp_url)
    scheme, _, token = headers["Authorization"].partition(" ")
    assert scheme == "DPoP", "a bound sub-agent sent its token as Bearer"
    claims = jwt.decode(headers["DPoP"], options={"verify_signature": False})
    assert claims["ath"] == b64url(hashlib.sha256(token.encode("ascii")).digest())
    jwk = jwt.get_unverified_header(headers["DPoP"])["jwk"]
    assert thumbprint(jwk) == parent_key.thumbprint
    assert gateway.issued[token]["jkt"] == parent_key.thumbprint
    assert sub.bound_key() is parent_key


def call(gateway: AgentGateway, sub: SubAgent) -> int:
    return httpx.post(gateway.mcp_url, headers=dict(sub.headers("POST", gateway.mcp_url)), json=TOOLS).status_code


def test_a_child_proves_the_parents_key_on_a_call(gateway: AgentGateway, key: AgentKey) -> None:
    with AuthFI(gateway.issuer) as af:
        agent = af.agent(AGENT, key)
        child = make(agent, "crm", "mcp:crm.read")
        parent_key = agent.bound_key()
        assert parent_key is not None
        assert_proved_by(gateway, child, parent_key)
        assert call(gateway, child) == 200
    assert gateway.refused_proofs == []
    assert gateway.run_calls[-1][2] == "dpop"


def test_a_grandchild_proves_the_same_key(gateway: AgentGateway, key: AgentKey) -> None:
    with AuthFI(gateway.issuer) as af:
        agent = af.agent(AGENT, key)
        child = make(agent, "one", "mcp:crm.read", "mcp:crm.write")
        grandchild = make(child, "two", "mcp:crm.read")
        parent_key = agent.bound_key()
        assert parent_key is not None
        assert grandchild.depth == 2
        assert_proved_by(gateway, grandchild, parent_key)
        assert call(gateway, grandchild) == 200
    assert gateway.refused_proofs == []


def test_a_renewal_is_proved_by_the_parent_and_the_new_token_stays_bound(gateway: AgentGateway, key: AgentKey) -> None:
    with AuthFI(gateway.issuer) as af:
        agent = af.agent(AGENT, key)
        child = make(agent, "crm", "mcp:crm.read")
        first = child.token()
        second = child.token(force=True)
        parent_key = agent.bound_key()
        assert parent_key is not None
        assert second != first
        assert_proved_by(gateway, child, parent_key)
        assert call(gateway, child) == 200
        # A renewal answer names no lineage; the child still knows where it sits.
        assert (child.parent_agent_id, child.root_agent_id, child.depth, child.chain) == (AGENT, AGENT, 1, (AGENT,))
        assert child.grant.cfg_ver == 7
    assert gateway.refused_proofs == []
    assert [who for who, _ in gateway.renewals_of_subagents] == [child.agent_id]


def test_a_grandchilds_renewal_is_proved_by_the_child_with_the_same_key(gateway: AgentGateway, key: AgentKey) -> None:
    with AuthFI(gateway.issuer) as af:
        agent = af.agent(AGENT, key)
        child = make(agent, "one", "mcp:crm.read")
        grandchild = make(child, "two", "mcp:crm.read")
        first = grandchild.token()
        assert grandchild.token(force=True) != first
        parent_key = agent.bound_key()
        assert parent_key is not None
        assert_proved_by(gateway, grandchild, parent_key)
        assert call(gateway, grandchild) == 200
    assert gateway.refused_proofs == []


def test_the_token_is_refused_as_bearer_so_the_proof_is_what_makes_the_call_work(
    gateway: AgentGateway, key: AgentKey
) -> None:
    with AuthFI(gateway.issuer) as af:
        child = make(af.agent(AGENT, key), "crm", "mcp:crm.read")
        bearer = httpx.post(gateway.mcp_url, headers={"Authorization": "Bearer " + child.token()}, json=TOOLS)
    assert bearer.status_code == 401
    assert gateway.refused_proofs == ["token_dpop_proof_required"]


async def test_the_asyncio_sub_agent_proves_the_parents_key(gateway: AgentGateway, key: AgentKey) -> None:
    async with AsyncAuthFI(gateway.issuer) as af:
        agent = af.agent(AGENT, key)
        child = await agent.sub_agent("crm", profile="worker", permissions=["mcp:crm.read"])
        grandchild = await child.sub_agent("two", profile="worker", permissions=["mcp:crm.read"])
        await grandchild.token(force=True)
        for sub in (child, grandchild):
            headers = await sub.headers("POST", gateway.mcp_url)
            assert headers["Authorization"].startswith("DPoP ")
            assert thumbprint(jwt.get_unverified_header(headers["DPoP"])["jwk"]) == agent.bound_key().thumbprint  # type: ignore[union-attr]
            assert sub.bound_key() is agent.bound_key()
    assert gateway.refused_proofs == []
