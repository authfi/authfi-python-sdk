"""The Realtime door: the WebSocket upgrade GET carries the DPoP proof of the key the token is bound to.

A fake door accepts the upgrade on a real socket and keeps the headers it received; each test connects with
what ``Gateway.realtime_headers()`` returned and reads those headers as the gateway would.
"""

from __future__ import annotations

import base64
import hashlib
import socket
import threading
from collections.abc import Iterator

import jwt
import pytest

from authfi import AgentKey, AsyncAuthFI, AuthFI, _dpop
from tests.fake_agent_gateway import AgentGateway, thumbprint

AGENT = "agt_realtime"
PATH = "/gateway/llm/v1/realtime"


class FakeDoor:
    """A listener that answers a WebSocket upgrade with 101 and records the request it read."""

    def __init__(self) -> None:
        self._listener = socket.socket()
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(8)
        self.requests: list[tuple[str, dict[str, str]]] = []
        threading.Thread(target=self._serve, daemon=True).start()

    def connect(self, headers: dict[str, str]) -> None:
        """Open the socket the way a WebSocket client would, sending ``headers`` on the upgrade."""
        with socket.create_connection(self._listener.getsockname()) as sock:
            lines = [f"GET {PATH} HTTP/1.1", "Host: door", "Upgrade: websocket", "Connection: Upgrade"]
            lines += ["Sec-WebSocket-Version: 13", "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ=="]
            lines += [f"{name}: {value}" for name, value in headers.items()]
            sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
            assert sock.recv(64).startswith(b"HTTP/1.1 101")

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self._listener.accept()
            except OSError:
                return
            with conn:
                raw = b""
                while b"\r\n\r\n" not in raw:
                    raw += conn.recv(4096)
                head = raw.decode().split("\r\n\r\n")[0].split("\r\n")
                headers = {k.lower(): v for k, _, v in (line.partition(": ") for line in head[1:])}
                self.requests.append((head[0], headers))
                conn.sendall(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")

    def close(self) -> None:
        self._listener.close()


@pytest.fixture
def door() -> Iterator[FakeDoor]:
    fake = FakeDoor()
    yield fake
    fake.close()


@pytest.fixture(scope="module")
def key() -> AgentKey:
    return AgentKey.generate(kid="k1")


@pytest.fixture(autouse=True)
def _fresh_nonces() -> Iterator[None]:
    _dpop.nonces._nonces.clear()  # pyright: ignore[reportPrivateUsage]
    yield
    _dpop.nonces._nonces.clear()  # pyright: ignore[reportPrivateUsage]


def _proof_claims(proof: str, token: str) -> dict[str, object]:
    header = jwt.get_unverified_header(proof)
    assert header["typ"] == "dpop+jwt"
    public = jwt.PyJWK(header["jwk"], algorithm=header["alg"])
    claims: dict[str, object] = jwt.decode(proof, public.key, algorithms=[header["alg"]])
    bound = jwt.decode(token, options={"verify_signature": False})["cnf"]["jkt"]
    assert thumbprint(header["jwk"]) == bound  # signed by the key the token is bound to
    return claims


def test_a_bound_token_connects_with_a_proof_for_the_door(door: FakeDoor, key: AgentKey) -> None:
    with AgentGateway() as gateway, AuthFI(gateway.issuer) as af:
        gateway_client = af.agent(AGENT, key).gateway()
        assert gateway_client.realtime_url == "ws://" + gateway.issuer.split("://", 1)[1] + PATH
        door.connect(gateway_client.realtime_headers())

    _, received = door.requests[0]
    scheme, _, sent = received["authorization"].partition(" ")
    assert scheme == "DPoP"
    claims = _proof_claims(received["dpop"], sent)
    assert jwt.decode(sent, options={"verify_signature": False})["aud"] == gateway.issuer + "/gateway/llm"
    assert claims["htm"] == "GET"
    assert claims["htu"] == gateway.issuer + PATH  # no query, no fragment
    assert claims["ath"] == base64.urlsafe_b64encode(hashlib.sha256(sent.encode()).digest()).rstrip(b"=").decode()
    assert isinstance(claims["iat"], int) and claims["jti"]


def test_every_connect_signs_a_proof_of_its_own(door: FakeDoor, key: AgentKey) -> None:
    with AgentGateway() as gateway, AuthFI(gateway.issuer) as af:
        gateway_client = af.agent(AGENT, key).gateway()
        for _ in range(3):
            door.connect(gateway_client.realtime_headers())

    proofs = [headers["dpop"] for _, headers in door.requests]
    sent = door.requests[0][1]["authorization"].partition(" ")[2]
    jtis = {_proof_claims(proof, sent)["jti"] for proof in proofs}
    assert len(jtis) == 3


def test_an_unbound_token_stays_bearer_with_no_proof(door: FakeDoor, key: AgentKey) -> None:
    with AgentGateway(bind=False) as gateway, AuthFI(gateway.issuer) as af:
        headers = af.agent(AGENT, key).gateway().realtime_headers()
        door.connect(headers)

    _, received = door.requests[0]
    assert received["authorization"].startswith("Bearer ")
    assert "dpop" not in received
    token = received["authorization"].partition(" ")[2]
    assert jwt.decode(token, options={"verify_signature": False})["aud"] == gateway.issuer + "/gateway/llm"


def test_a_bearer_token_asked_for_with_dpop_off_sends_no_proof(door: FakeDoor, key: AgentKey) -> None:
    with AgentGateway() as gateway, AuthFI(gateway.issuer) as af:
        door.connect(af.agent(AGENT, key, dpop=False).gateway().realtime_headers())

    assert door.requests[0][1]["authorization"].startswith("Bearer ")
    assert "dpop" not in door.requests[0][1]


async def test_the_asyncio_gateway_signs_the_same_proof(door: FakeDoor, key: AgentKey) -> None:
    with AgentGateway() as gateway:
        async with AsyncAuthFI(gateway.issuer) as af:
            headers = await af.agent(AGENT, key).gateway().realtime_headers()
    door.connect(headers)
    _, received = door.requests[0]
    claims = _proof_claims(received["dpop"], received["authorization"].partition(" ")[2])
    assert claims["htm"] == "GET" and claims["htu"] == gateway.issuer + PATH


def test_a_credential_that_is_not_the_agents_own_cannot_open_the_door() -> None:
    from authfi import Gateway, NotSupportedError, TokenSource

    class Held(TokenSource):
        @property
        def send_to(self) -> tuple[str, ...]:
            return ()

        def token(self, *, force: bool = False) -> str:
            return "held"

    with AgentGateway() as gateway, AuthFI(gateway.issuer) as af:
        with pytest.raises(NotSupportedError):
            Gateway(af, Held()).realtime_headers()
