"""A voice session's own token: fresh per session, bound, signed once for its upgrade, dropped at close.

The recorded contract of the Realtime door (``tests/contracts/mcp_realtime_door.json``, taken from authfi-regional-mcp)
drives a stand-in door that checks what the real one checks: the route and ``model`` query, the audience, the proof's
method, URL, token hash and key, and that a proof is good once.
"""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import jwt
import pytest

from authfi import AgentKey, AsyncAuthFI, AuthFI, ConfigurationError, NotSupportedError, VoiceSessionError, _dpop
from tests.fake_agent_gateway import AgentGateway, thumbprint
from tests.support import FakeClock

CONTRACT: dict[str, Any] = json.loads(
    (Path(__file__).parents[1] / "contracts" / "mcp_realtime_door.json").read_text("utf-8")
)
AGENT = "agt_voice"
MODEL = "openai/gpt-realtime-2.1"


@pytest.fixture(scope="module")
def key() -> AgentKey:
    return AgentKey.generate(kid="k1")


@pytest.fixture(autouse=True)
def _fresh_nonces() -> Iterator[None]:
    _dpop.nonces._nonces.clear()  # pyright: ignore[reportPrivateUsage]
    yield
    _dpop.nonces._nonces.clear()  # pyright: ignore[reportPrivateUsage]


class Door:
    """The Realtime door's checks, read from the recorded contract."""

    def __init__(self, issuer: str) -> None:
        self.issuer = issuer
        self.seen_proofs: set[str] = set()

    def admit(self, url: str, headers: dict[str, str]) -> dict[str, Any]:
        """The token's claims if the door would open the session, else the contract's refusal reason."""
        route = CONTRACT["route"]
        path, _, query = url.removeprefix(self.issuer.replace("http", "ws", 1)).partition("?")
        assert path == route["path"]
        assert query.startswith(route["query"] + "=") and len(query) - 6 <= route["model_max_length"]
        scheme, _, token = headers["Authorization"].partition(" ")
        assert scheme == CONTRACT["proof"]["scheme"] and CONTRACT["proof"]["header"] in headers
        claims = jwt.decode(token, options={"verify_signature": False})
        assert claims["aud"] == self.issuer + CONTRACT["token"]["audience_suffix"]
        assert claims["exp"] > 0
        proof = headers["DPoP"]
        head = jwt.get_unverified_header(proof)
        body = jwt.decode(proof, jwt.PyJWK(head["jwk"], algorithm=head["alg"]).key, algorithms=[head["alg"]])
        assert body["htm"] == CONTRACT["proof"]["htm"]
        assert body["htu"] == self.issuer + route["path"]
        assert body["ath"] == base64.urlsafe_b64encode(hashlib.sha256(token.encode()).digest()).rstrip(b"=").decode()
        assert thumbprint(head["jwk"]) == claims["cnf"]["jkt"]
        assert body["jti"] not in self.seen_proofs, CONTRACT["proof"]["refusals"]["replayed"]
        self.seen_proofs.add(body["jti"])
        return claims


def test_each_session_mints_its_own_token_and_the_door_admits_it(key: AgentKey) -> None:
    with AgentGateway() as gateway, AuthFI(gateway.issuer) as af:
        agent_gateway = af.agent(AGENT, key).gateway()
        door = Door(gateway.issuer)
        claims: list[dict[str, Any]] = []
        for _ in range(3):
            with agent_gateway.voice_session(model=MODEL) as session:
                assert session.bound and session.url.endswith("/gateway/llm/v1/realtime?model=" + MODEL)
                claims.append(door.admit(session.url, session.headers()))
    assert len({c["jti"] for c in claims}) == 3  # three sessions, three tokens: none shared
    assert len(gateway.minted) == 3


def test_a_session_never_takes_the_cached_token_nor_leaves_its_own_in_the_cache(key: AgentKey) -> None:
    with AgentGateway() as gateway, AuthFI(gateway.issuer) as af:
        agent = af.agent(AGENT, key)
        llm = agent.for_resource(gateway.issuer + "/gateway/llm")
        cached = llm.token()
        with agent.gateway().voice_session(model=MODEL) as session:
            held = session.headers()["Authorization"].partition(" ")[2]
        assert held != cached
        assert llm.token() == cached  # the cache still holds what it held; the session's token is not in it


def test_the_one_upgrade_is_signed_once_and_a_second_call_is_spent(key: AgentKey) -> None:
    with AgentGateway() as gateway, AuthFI(gateway.issuer) as af:
        with af.agent(AGENT, key).gateway().voice_session(model=MODEL) as session:
            session.headers()
            with pytest.raises(VoiceSessionError) as spent:
                session.headers()
    assert spent.value.code == "voice_session_spent"


def test_a_nonce_challenge_gets_one_retry_with_a_new_proof(key: AgentKey) -> None:
    with AgentGateway() as gateway, AuthFI(gateway.issuer) as af:
        with af.agent(AGENT, key).gateway().voice_session(model=MODEL) as session:
            assert session.retry_headers(401, 'DPoP error="use_dpop_nonce"', "n1") is None  # no upgrade yet
            first = session.headers()
            again = session.retry_headers(401, 'DPoP error="use_dpop_nonce"', "n1")
            assert again is not None and again["DPoP"] != first["DPoP"]
            assert again["Authorization"] == first["Authorization"]  # same token, new proof
            assert session.retry_headers(401, 'DPoP error="use_dpop_nonce"', "n2") is None  # one retry only
            assert session.retry_headers(403, None, None) is None


def test_close_drops_the_token_and_is_safe_twice(key: AgentKey) -> None:
    with AgentGateway() as gateway, AuthFI(gateway.issuer) as af:
        session = af.agent(AGENT, key).gateway().voice_session(model=MODEL)
        session.close()
        session.close()
        assert session.closed and session.expires_at == 0.0
        with pytest.raises(VoiceSessionError) as closed:
            session.headers()
        assert closed.value.code == "voice_session_closed"
        assert "ey" not in repr(session)  # no token in the repr


def test_the_context_manager_closes_on_error(key: AgentKey) -> None:
    with AgentGateway() as gateway, AuthFI(gateway.issuer) as af:
        with pytest.raises(RuntimeError), af.agent(AGENT, key).gateway().voice_session(model=MODEL) as session:
            raise RuntimeError("socket failed")
        assert session.closed


def test_a_token_about_to_expire_is_refused_before_a_socket_is_opened(key: AgentKey) -> None:
    clock = FakeClock()
    with AgentGateway() as gateway, AuthFI(gateway.issuer, clock=clock) as af:
        with af.agent(AGENT, key).gateway().voice_session(model=MODEL) as session:
            clock.advance(gateway.token_lifetime - 10)
            with pytest.raises(VoiceSessionError) as late:
                session.headers()
    assert late.value.code == "voice_session_expired"


def test_renew_is_a_new_session_with_a_new_token_and_closes_the_old(key: AgentKey) -> None:
    with AgentGateway() as gateway, AuthFI(gateway.issuer) as af:
        first = af.agent(AGENT, key).gateway().voice_session(model=MODEL)
        token = first.headers()["Authorization"]
        second = first.renew()
        assert first.closed and not second.closed
        assert second.headers()["Authorization"] != token
        assert second.model == MODEL
        second.close()


def test_an_unbound_token_is_bearer_with_no_proof(key: AgentKey) -> None:
    with AgentGateway(bind=False) as gateway, AuthFI(gateway.issuer) as af:
        with af.agent(AGENT, key).gateway().voice_session(model=MODEL) as session:
            assert not session.bound
            headers = session.headers()
    assert headers["Authorization"].startswith("Bearer ") and "DPoP" not in headers


@pytest.mark.parametrize("model", ["", "   ", "x" * 201, "bad\nname", "\u00e9" * 101])
def test_a_model_the_door_would_refuse_is_refused_before_any_mint(key: AgentKey, model: str) -> None:
    with AgentGateway() as gateway, AuthFI(gateway.issuer) as af:
        with pytest.raises(ConfigurationError):
            af.agent(AGENT, key).gateway().voice_session(model=model)
        assert gateway.minted == []


def test_the_model_is_encoded_in_the_query(key: AgentKey) -> None:
    with AgentGateway() as gateway, AuthFI(gateway.issuer) as af:
        with af.agent(AGENT, key).gateway().voice_session(model="a b&c=d") as session:
            assert session.url.endswith("?model=a%20b%26c%3Dd")
        with af.agent(AGENT, key).gateway().voice_session(model="m#1?x+y\u00e9") as session:
            assert session.url.endswith("?model=m%231%3Fx%2By%C3%A9")


def test_a_credential_that_cannot_mint_its_own_has_no_voice_session() -> None:
    from authfi import Gateway, TokenSource

    class Held(TokenSource):
        @property
        def send_to(self) -> tuple[str, ...]:
            return ()

        def token(self, *, force: bool = False) -> str:
            return "held"

    with AgentGateway() as gateway, AuthFI(gateway.issuer) as af, pytest.raises(NotSupportedError):
        Gateway(af, Held()).voice_session(model=MODEL)


async def test_the_asyncio_gateway_has_the_same_sessions(key: AgentKey) -> None:
    with AgentGateway() as gateway:
        async with AsyncAuthFI(gateway.issuer) as af:
            agent_gateway = af.agent(AGENT, key).gateway()
            door = Door(gateway.issuer)
            seen: set[Any] = set()
            for _ in range(2):
                async with await agent_gateway.voice_session(model=MODEL) as session:
                    seen.add(door.admit(session.url, session.headers())["jti"])
                    with pytest.raises(VoiceSessionError):
                        session.headers()
                assert session.closed
            renewed = await (await agent_gateway.voice_session(model=MODEL)).renew()
            assert not renewed.closed
    assert len(seen) == 2


def _instance_gateway(platform: Any, token_file: Path) -> Any:
    from tests.unit.test_instance import connect

    return connect(platform, token_file).gateway()


def test_an_attested_instance_signs_each_session_with_the_instance_key(tmp_path: Path) -> None:
    from tests.instance_platform import InstancePlatform

    platform = InstancePlatform()
    token_file = tmp_path / "token"
    token_file.write_text(platform.k8s_token())
    gateway = _instance_gateway(platform, token_file)
    cached = gateway.source.token()
    sessions = [gateway.voice_session(model=MODEL) for _ in range(2)]
    tokens: list[str] = []
    for session in sessions:
        headers = session.headers()
        token = headers["Authorization"].partition(" ")[2]
        head = jwt.get_unverified_header(headers["DPoP"])
        assert thumbprint(head["jwk"]) == jwt.decode(token, options={"verify_signature": False})["cnf"]["jkt"]
        tokens.append(token)
        session.close()
    assert len({*tokens, cached}) == 3  # neither session took the cached token, nor each other's


async def test_an_attested_instance_has_the_asyncio_sessions_too(tmp_path: Path) -> None:
    import authfi
    from tests.instance_platform import InstancePlatform
    from tests.unit.test_instance import env_for

    platform = InstancePlatform()
    token_file = tmp_path / "token"
    token_file.write_text(platform.k8s_token())
    credential = authfi.connect_async(env_for(platform, token_file), http_client=platform.async_client())
    gateway = credential.gateway()
    cached = await gateway.source.token()
    async with await gateway.voice_session(model=MODEL) as session:
        headers = session.headers()
    assert headers["Authorization"].partition(" ")[2] != cached
    assert "DPoP" in headers
