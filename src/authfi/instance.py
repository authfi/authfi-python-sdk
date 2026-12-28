"""Sign in as an instance of an agent: the credential ``authfi.connect()`` returns on a bound workload.

An agent has no long-lived secret here. Each execution (an *instance*) makes a key in memory, shows where
it runs, and trades that for a 15-minute attestation and a token bound to its key::

    af = authfi.connect()        # AUTHFI_ISSUER and AUTHFI_AGENT_ID; nothing else on a bound pod

It finds its evidence itself: the projected service-account token on Kubernetes
(``/var/run/secrets/kubernetes.io/serviceaccount/token``, or ``AUTHFI_SERVICE_ACCOUNT_TOKEN_FILE``; project it
with ``audience`` = the project's origin and ``expirationSeconds: 600``), or the device key named by
``AUTHFI_DEVICE_KEY_FILE``. With neither, it looks for a cloud identity: an AWS IAM role (a signed
``sts:GetCallerIdentity`` request; needs ``authfi[aws]``) or a Google service account (an ID token from the
metadata server). Both at once is an error, and a named agent key file turns this looking off.
``AUTHFI_EVIDENCE`` (``aws``, ``gcp``, ``k8s`` or ``device``) chooses one and wins over all of it.
``AUTHFI_CONFIG_VERSION`` and ``AUTHFI_CONFIG_DIGEST`` name the signed
configuration the instance runs, and ``AUTHFI_IMAGE_DIGEST`` its image.

A brand-new agent has no approved version yet. While a person has an observation window open for it in the
console, ``AUTHFI_CONFIG_OBSERVE=1`` (or ``connect(observe=True)``, or ``Configuration.observe()``) signs the
instance in naming no version, so what it does can be observed and a version approved from it. That is never
the default: an instance that names nothing is refused before anything is sent. An instance admitted this way
cannot ask a person or act for one until a version is approved.

Sign-in is challenge and attest, then the token request (``OAuth-Client-Attestation``, ``-PoP`` and
``DPoP`` headers). The token is bound to the instance key, so every call carries ``Authorization: DPoP``
and a fresh proof; ``headers()`` does that, and the gateway and the exporters call it. The attestation is
renewed before it expires.

Acting for a person (CIBA), the approval calls and token exchange work with the instance's own credentials, and
need no agent key. Asking a person (``request_user_token``) and opening an approval (``request_approval``)
present the instance's access token with a DPoP proof of the instance key; waiting for the person
(``await_user_token``) presents the attestation, as the token request does.
"""

from __future__ import annotations

import asyncio
import os
import re
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from authfi import _cloud, _dpop
from authfi._clock import Clock, SystemClock
from authfi._protocol.agent import Presenter, TaskPending, group_task_request, parse_group_task_start
from authfi._protocol.discovery import ServerMetadata
from authfi._protocol.http import Flow, HttpRequest, HttpResponse, call
from authfi._protocol.instance import POP_TYP as _POP_TYP
from authfi._protocol.instance import PROOF_TYP as _PROOF_TYP
from authfi._protocol.instance import (
    Attestation,
    Configuration,
    attest_request,
    attestation_headers,
    attested_token_request,
    challenge_request,
    observe_only_refusal,
    parse_attestation,
    parse_challenge,
    pop_claims,
)
from authfi._protocol.instance_backoff import AttestBackoff, evidence_used, note_retry_after, shared_hold
from authfi._protocol.oauth import ACCESS_TOKEN_TYPE, ClientAuth, b64url, parse_token_response
from authfi._protocol.retry import parse_retry_after
from authfi._protocol.urls import origin_of
from authfi._protocol.verify import unverified_claims
from authfi.agents.agent import (
    AgentAuth,
    AsyncAgentAuth,
    _AgentResource,  # pyright: ignore[reportPrivateUsage]
    _AsyncAgentResource,  # pyright: ignore[reportPrivateUsage]
    _ciba_endpoint,  # pyright: ignore[reportPrivateUsage]
    _exchange_supported,  # pyright: ignore[reportPrivateUsage]
    _Minted,  # pyright: ignore[reportPrivateUsage]
)
from authfi.agents.keys import AgentKey, Signer
from authfi.client import AsyncAuthFI, AuthFI
from authfi.errors import AuthFIError, ConfigurationError, NotSupportedError
from authfi.tokens import AsyncTokenSource, TokenSource, check_destination

__all__ = [
    "AsyncInstanceAuth",
    "AttestBackoff",
    "Configuration",
    "Evidence",
    "InstanceAuth",
    "find_evidence",
    "observe_asked",
]

K8S_TOKEN_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/token"
#: What a device key signs, ahead of the nonce, the agent and the instance key (the platform checks these exact bytes).
_DEVICE_PREFIX = "authfi-agent-attest\n"
_IMAGE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_NONCE_ERROR = "use_dpop_nonce"


@dataclass(frozen=True, slots=True)
class Evidence:
    """Where this instance runs: ``kind`` is ``k8s``, ``device``, ``aws`` or ``gcp``.

    ``path`` is the file that proves it, empty for a cloud identity, which the runtime itself proves.
    """

    kind: str
    path: str = ""
    kid: str | None = None


def find_evidence(env: Mapping[str, str] | None = None) -> Evidence | None:
    """The evidence this process can show, or ``None``.

    ``AUTHFI_EVIDENCE`` chooses. Else the device key if named, else the projected token, else the one cloud
    identity found. A cloud identity is looked for only when no agent key is named, and two are an error.
    """
    source = os.environ if env is None else env
    chosen = source.get("AUTHFI_EVIDENCE", "").strip().lower()
    if chosen not in ("", "device", "k8s", "aws", "gcp"):
        raise ConfigurationError(f"AUTHFI_EVIDENCE is aws, gcp, k8s or device; got {chosen!r}")
    device = source.get("AUTHFI_DEVICE_KEY_FILE", "").strip()
    if chosen == "device" or (device and not chosen):
        if not device:
            raise ConfigurationError("AUTHFI_EVIDENCE=device needs AUTHFI_DEVICE_KEY_FILE")
        return Evidence("device", device, source.get("AUTHFI_DEVICE_KEY_KID", "").strip() or None)
    named = source.get("AUTHFI_SERVICE_ACCOUNT_TOKEN_FILE", "").strip()
    path = named or K8S_TOKEN_PATH
    if chosen == "k8s" or (not chosen and (named or Path(path).is_file())):
        return Evidence("k8s", path)
    if chosen:
        return Evidence(chosen)
    if source.get("AUTHFI_AGENT_KEY_FILE", "").strip() or source.get("AUTHFI_AGENT_PRIVATE_KEY", "").strip():
        return None
    found: list[str] = []
    if _cloud.aws_present(source):
        found.append("aws")
    if _cloud.google_present():
        found.append("gcp")
    if len(found) > 1:
        raise ConfigurationError(
            "both an AWS role and a Google service account were found: set AUTHFI_EVIDENCE to aws or gcp"
        )
    return Evidence(found[0]) if found else None


def observe_asked(env: Mapping[str, str], observe: bool = False) -> bool:
    """Whether the instance asked, explicitly, to be admitted with no approved version (to be observed)."""
    if observe:
        return True
    raw = env.get("AUTHFI_CONFIG_OBSERVE", "").strip().lower()
    if raw in ("", "0", "false"):
        return False
    if raw in ("1", "true"):
        return True
    raise ConfigurationError(f"AUTHFI_CONFIG_OBSERVE is 1 to be observed, or unset; got {raw!r}")


def _config_from(env: Mapping[str, str], observe: bool = False) -> Configuration | None:
    version, digest = env.get("AUTHFI_CONFIG_VERSION", "").strip(), env.get("AUTHFI_CONFIG_DIGEST", "").strip()
    if observe_asked(env, observe):
        if version or digest:
            raise ConfigurationError(
                "an instance runs an approved version or asks to be observed, not both: unset "
                "AUTHFI_CONFIG_OBSERVE, or unset AUTHFI_CONFIG_VERSION and AUTHFI_CONFIG_DIGEST"
            )
        return Configuration.observe()
    if not version and not digest:
        return None
    if not (version.isdigit() and digest.startswith("sha256:")):
        raise ConfigurationError(
            "AUTHFI_CONFIG_VERSION is the approved version number and AUTHFI_CONFIG_DIGEST is sha256:<hex>; "
            f"got {version!r} and {digest!r}"
        )
    return Configuration(int(version), digest)


class _InstanceSigner:
    """The instance key as an agent signer: it names the key, and signs nothing an agent key would."""

    @property
    def alg(self) -> str:
        return _dpop.run_key().alg

    @property
    def kid(self) -> str:
        return _dpop.run_key().thumbprint

    def sign(self, data: bytes) -> bytes:
        raise NotSupportedError("instance_assertion", _NO_ASSERTION)

    def public_jwk(self) -> dict[str, str]:
        return _dpop.run_key().public_jwk()


_NO_ASSERTION = (
    "An instance holds no agent key, so it signs no client assertion: it authenticates with its attestation and its "
    "DPoP-bound token. This call names the agent by an assertion, which only an agent key can sign."
)


class _Core:
    """What the blocking and asyncio instance credentials share: evidence, bodies and proofs."""

    def __init__(
        self,
        evidence: Evidence,
        agent_id: str,
        issuer: str,
        config: Configuration | None,
        image_digest: str | None,
        backoff: AttestBackoff | None = None,
        clock: Clock | None = None,
    ) -> None:
        if config is None:
            raise ConfigurationError(
                "an instance runs one approved configuration: set AUTHFI_CONFIG_VERSION and AUTHFI_CONFIG_DIGEST "
                "(sha256:<hex>), or pass config=Configuration(version, digest). The platform attests no instance "
                "without one. A new agent that a person is observing asks for that with AUTHFI_CONFIG_OBSERVE=1."
            )
        if image_digest is not None and not _IMAGE_DIGEST.fullmatch(image_digest):
            raise ConfigurationError(
                f"AUTHFI_IMAGE_DIGEST is sha256: and 64 lowercase hex digits; got {image_digest!r}"
            )
        self.evidence = evidence
        self.agent_id = agent_id
        self.issuer = issuer
        self.config = config
        self.image_digest = image_digest
        self.attestation: Attestation | None = None
        self._last_evidence: str | None = None
        self._aws = _cloud.AwsRole()
        self._fetched: str | None = None
        timeline = None if clock is None or isinstance(clock, SystemClock) else clock
        self.hold = shared_hold(
            (issuer, agent_id, evidence, config, image_digest, timeline), backoff or AttestBackoff()
        )
        self.attest_lock = threading.Lock()
        self.attest_alock = asyncio.Lock()

    def key(self) -> _dpop.DPoPKey:
        return _dpop.run_key()

    def reusable(self, now: float, skew: float) -> Attestation | None:
        held = self.attestation
        if held is not None and held.key_thumbprint == self.key().thumbprint and held.expires_at - now > skew:
            return held
        return None

    def _read(self) -> str:
        try:
            return Path(self.evidence.path).read_text(encoding="utf-8").strip()
        except OSError as error:
            raise ConfigurationError(
                f"cannot read the evidence file {self.evidence.path} ({error.strerror}). On Kubernetes project a "
                f"service-account token there (audience {origin_of(self.issuer)}, expirationSeconds 600), or set "
                "AUTHFI_SERVICE_ACCOUNT_TOKEN_FILE to where it is."
            ) from error

    def prepare(self) -> None:
        """A cloud identity's network calls, made ahead of signing in so asyncio code can leave the loop free."""
        if self.evidence.kind == "aws":
            self._aws.prepare()
        elif self.evidence.kind == "gcp" and not self.evidence.path:
            self._fetched = _cloud.google_id_token(origin_of(self.issuer))

    def _google_token(self) -> str:
        token, self._fetched = self._fetched or _cloud.google_id_token(origin_of(self.issuer)), None
        if token == self._last_evidence:
            raise evidence_used(
                "Google's metadata server answered the same ID token as the last sign-in, and it works once. It "
                "gives a new one when this one nears its expiry."
            )
        self._last_evidence = token
        return token

    def evidence_token(self, nonce: str) -> str:
        if self.evidence.kind == "aws":
            return self._aws.evidence(origin_of(self.issuer), nonce, self.agent_id)
        if self.evidence.kind == "gcp" and not self.evidence.path:
            return self._google_token()
        if self.evidence.kind == "device":
            try:
                device = AgentKey.from_file(self.evidence.path, kid=self.evidence.kid)
            except (OSError, ConfigurationError) as error:
                raise ConfigurationError(
                    f"cannot use the device key {self.evidence.path}: {error}. Set AUTHFI_DEVICE_KEY_FILE to the "
                    "key file the device was bound with and AUTHFI_DEVICE_KEY_KID to its key id."
                ) from error
            return _device_signature(device, self.agent_id, nonce, self.key().thumbprint)
        token = self._read()
        if not token:
            raise ConfigurationError(f"the evidence file {self.evidence.path} is empty")
        self._check_k8s(token)
        if token == self._last_evidence:
            raise evidence_used(
                f"the service-account token in {self.evidence.path} has not rotated since it was used, and it "
                "works once. Project it with expirationSeconds: 600 so the kubelet renews it every 8 minutes."
            )
        self._last_evidence = token
        return token

    def _check_k8s(self, token: str) -> None:
        try:
            aud = unverified_claims(token).get("aud")
        except Exception as error:
            raise ConfigurationError(f"{self.evidence.path} does not hold a service-account JWT") from error
        accepted = {origin_of(self.issuer), self.issuer}
        audiences: set[str] = set()
        if isinstance(aud, str):
            audiences.add(aud)
        elif isinstance(aud, list):
            audiences.update(a for a in cast("list[object]", aud) if isinstance(a, str))
        if not audiences & accepted:
            raise ConfigurationError(
                f"the service-account token in {self.evidence.path} is for {sorted(audiences) or 'no audience'}, "
                f"not {origin_of(self.issuer)}. Project one with audience {origin_of(self.issuer)}."
            )

    def attest_body(self, nonce: str, now: float) -> dict[str, Any]:
        key = self.key()
        proof = key.sign_jwt(
            {"nonce": nonce, "agent_id": self.agent_id, "aud": self.issuer, "iat": int(now), "jti": str(uuid.uuid4())},
            typ=_PROOF_TYP,
        )
        body: dict[str, Any] = {
            "agent_id": self.agent_id,
            "evidence": {"kind": self.evidence.kind, "token": self.evidence_token(nonce)},
            "instance_key": key.public_jwk(),
            "config": {"version": self.config.version, "digest": self.config.digest},
            "proof": proof,
        }
        if self.image_digest:
            body["image_digest"] = self.image_digest
        return body

    def pop(self, now: float) -> str:
        return self.key().sign_jwt(pop_claims(self.agent_id, self.issuer, now), typ=_POP_TYP)

    def ensure(self, origin: str, clock: Clock, skew: float) -> Flow[Attestation]:
        """The held attestation, or a new one (challenge, then attest) when it has less than ``skew`` seconds left."""
        held = self.reusable(clock.time(), skew)
        if held is not None:
            return held
        ticket, sent = self.hold.check(clock.monotonic(), clock.time()), False
        try:
            challenge = yield from call(challenge_request(origin))
            sent = True
            self.attestation = yield from self._attest_once(origin, challenge, clock)
            self.hold.succeeded()
            return self.attestation
        except AuthFIError as error:
            self.hold.failed(error, clock.monotonic(), ticket, sent=sent)
            raise
        finally:
            self.hold.release(ticket, clock.monotonic())

    def _attest_once(self, origin: str, challenge: HttpResponse, clock: Clock) -> Flow[Attestation]:
        try:
            nonce = parse_challenge(challenge)
        except AuthFIError as error:
            note_retry_after(error, parse_retry_after(challenge.header("Retry-After"), clock.time()))
            raise
        response = yield from call(attest_request(origin, self.attest_body(nonce, clock.time())))
        try:
            return parse_attestation(
                response,
                agent_id=self.agent_id,
                key_thumbprint=self.key().thumbprint,
                now=clock.time(),
                observe=self.config.is_observe,
            )
        except AuthFIError as error:
            note_retry_after(error, parse_retry_after(response.header("Retry-After"), clock.time()))
            raise

    def present(self, now: float) -> dict[str, str]:
        """The headers that present the held attestation at the token endpoint, with a new proof of the key."""
        held = self.attestation
        if held is None:
            raise ConfigurationError("the instance has not been attested; sign in before presenting the attestation")
        return attestation_headers(held, self.pop(now))

    def token_request(self, endpoint: str, attestation: Attestation, resource: str | None, clock: Clock) -> HttpRequest:
        """The token request: attestation, proof of the key, and a DPoP proof, fresh per attempt."""
        key = self.key()

        def pop() -> str:
            return self.pop(clock.time())

        def dpop() -> str:
            return key.proof("POST", endpoint, now=clock.time(), nonce=_dpop.nonces.get(endpoint))

        return attested_token_request(endpoint, self.agent_id, attestation, pop=pop, dpop=dpop, resource=resource)


def _device_signature(device: Signer, agent_id: str, nonce: str, instance_key_thumbprint: str) -> str:
    """The device key's evidence: its signature over the nonce, the agent and the instance key, base64url.

    Binding the instance key means a captured signature cannot be spent for an attestation naming another key.
    """
    message = f"{_DEVICE_PREFIX}{nonce}\n{agent_id}\n{instance_key_thumbprint}".encode()
    return b64url(device.sign(message))


def _dpop_headers(core: _Core, clock_time: float, method: str, url: str, token: str) -> dict[str, str]:
    proof = core.key().proof(method, url, now=clock_time, access_token=token, nonce=_dpop.nonces.get(url))
    return {"Authorization": "DPoP " + token, "DPoP": proof}


class _BoundResource(_AgentResource):
    """The instance's token for one resource (a customer API, a remote agent): DPoP, sent only to ``send_to``."""

    __slots__ = ()

    def headers(self, method: str, url: str) -> dict[str, str]:
        """``Authorization: DPoP`` and a proof of the instance key for ``method url``."""
        check_destination(url, self.send_to)
        agent = cast("InstanceAuth", self._agent)
        return _dpop_headers(agent._core, agent._clock.time(), method, url, self.token())  # pyright: ignore[reportPrivateUsage]

    def headers_with(self, minted: _Minted, method: str, url: str) -> dict[str, str]:
        """See :meth:`_AgentResource.headers_with`: the proof is the instance key's."""
        check_destination(url, self.send_to)
        agent = cast("InstanceAuth", self._agent)
        return _dpop_headers(agent._core, agent._clock.time(), method, url, minted.access_token.reveal())  # pyright: ignore[reportPrivateUsage]


class _AsyncBoundResource(_AsyncAgentResource):
    """:class:`_BoundResource` for asyncio code."""

    __slots__ = ()

    async def headers(self, method: str, url: str) -> dict[str, str]:
        """See :meth:`_BoundResource.headers`."""
        check_destination(url, self.send_to)
        agent = cast("AsyncInstanceAuth", self._agent)
        return _dpop_headers(agent._core, agent._clock.time(), method, url, await self.token())  # pyright: ignore[reportPrivateUsage]

    def headers_with(self, minted: _Minted, method: str, url: str) -> dict[str, str]:
        """See :meth:`_BoundResource.headers_with`."""
        check_destination(url, self.send_to)
        agent = cast("AsyncInstanceAuth", self._agent)
        return _dpop_headers(agent._core, agent._clock.time(), method, url, minted.access_token.reveal())  # pyright: ignore[reportPrivateUsage]


def _needs_nonce(status: int, body: Mapping[str, Any] | None) -> bool:
    return status in (400, 401) and body is not None and body.get("error") == _NONCE_ERROR


def _agent_id(env: Mapping[str, str]) -> str:
    agent_id = env.get("AUTHFI_AGENT_ID", "").strip()
    if not agent_id:
        raise ConfigurationError("AUTHFI_AGENT_ID is required (agt_...)")
    return agent_id


class InstanceAuth(AgentAuth):
    """An agent instance that signs in by attestation, for blocking code. See the module text."""

    sign_in = "instance"

    def __init__(
        self,
        project: AuthFI,
        agent_id: str,
        evidence: Evidence,
        *,
        config: Configuration | None = None,
        image_digest: str | None = None,
        resource: str | None = None,
        refresh_skew: float = 60.0,
        attest_backoff: AttestBackoff | None = None,
    ) -> None:
        self._init(project, agent_id, cast("Signer", _InstanceSigner()), resource=resource, refresh_skew=refresh_skew)
        self._core = _Core(evidence, self.agent_id, project.issuer, config, image_digest, attest_backoff, self._clock)
        self._auth = ClientAuth.attested(self.agent_id, lambda: self._core.present(self._clock.time()))

    @classmethod
    def from_environment(
        cls,
        project: AuthFI,
        env: Mapping[str, str] | None = None,
        *,
        resource: str | None = None,
        observe: bool = False,
        attest_backoff: AttestBackoff | None = None,
    ) -> InstanceAuth:
        """The instance the environment names; :class:`~authfi.ConfigurationError` when it shows no evidence.

        ``observe`` (or ``AUTHFI_CONFIG_OBSERVE=1``) asks to be admitted with no approved version, while a person has
        an observation window open for the agent.
        """
        source = os.environ if env is None else env
        evidence = find_evidence(source)
        if evidence is None:
            raise ConfigurationError(_NO_EVIDENCE)
        chosen = resource or source.get("AUTHFI_AGENT_RESOURCE", "").strip() or None
        return cls(
            project,
            _agent_id(source),
            evidence,
            config=_config_from(source, observe),
            image_digest=source.get("AUTHFI_IMAGE_DIGEST", "").strip() or None,
            resource=chosen,
            attest_backoff=attest_backoff,
        )

    @property
    def instance_id(self) -> str | None:
        """The id the platform gave this instance, once it has signed in."""
        held = self._core.attestation
        return held.instance_id if held else None

    def _assertion(self, audience: str) -> str:
        raise NotSupportedError("instance_assertion", _NO_ASSERTION)

    def _explain(self, error: AuthFIError) -> AuthFIError:
        return observe_only_refusal(error)

    def _ciba_key(self, metadata: ServerMetadata, resource: str | None) -> _dpop.DPoPKey | None:
        return self._core.key()

    _task_actor_type = ACCESS_TOKEN_TYPE

    def _task_key(self, metadata: ServerMetadata) -> _dpop.DPoPKey:
        _exchange_supported(metadata)
        return self._core.key()

    def _task_actor(self, key: _dpop.DPoPKey) -> Callable[[str], str]:
        """A task is started with the instance's own access token, bound to the key that holds the task."""
        token = self._authfi_bearer()
        return lambda audience: token

    def _presenter(self) -> Presenter | None:
        minted = self._current(None)
        return lambda method, url: self._bearing(minted, method, url, self._project_ref.authfi_origins)

    def _ciba_prepare(self) -> Callable[[], Flow[Any]] | None:
        origin = self.project.resolve_api_origin()
        return lambda: self._renewed(origin)

    @property
    def observing(self) -> bool:
        """Whether this instance was admitted only to be observed, with no approved version."""
        return self._core.config.is_observe

    def _renewed(self, origin: str) -> Flow[Attestation]:
        return self._core.ensure(origin, self._clock, self.refresh_skew)

    def _attest(self) -> Attestation:
        core = self._core
        held = core.reusable(self._clock.time(), self.refresh_skew)
        if held is not None:
            return held
        with core.attest_lock:
            held = core.reusable(self._clock.time(), self.refresh_skew)
            if held is not None:
                return held
            try:
                origin = self.project.resolve_api_origin()
            except AuthFIError as error:
                core.hold.failed(error, self._clock.monotonic())
                raise
            attestation = self.project._transport.run(self._renewed(origin))  # pyright: ignore[reportPrivateUsage]
        self._log.debug("instance %s of agent %s attested", attestation.instance_id, self.agent_id)
        return attestation

    def _mint(self, resource: str | None) -> tuple[_Minted, float]:
        metadata = self.project.metadata()
        if not metadata.supports_grant("client_credentials"):
            raise NotSupportedError(
                "client_credentials", "This AuthFI project does not offer the client credentials grant."
            )
        attestation = self._attest()
        endpoint = metadata.token_endpoint

        def attested() -> HttpRequest:
            return self._core.token_request(endpoint, attestation, resource, self._clock)

        response = self._send(attested())
        _dpop.nonces.remember(endpoint, response.header("DPoP-Nonce"))
        if _needs_nonce(response.status, response.json_object()):
            response = self._send(attested())
            _dpop.nonces.remember(endpoint, response.header("DPoP-Nonce"))
        parsed = parse_token_response(response, "the token endpoint")
        self._log.debug("minted an instance token for agent %s", self.agent_id)
        return self._minted(parsed, self._core.key())

    def headers(self, method: str, url: str) -> dict[str, str]:
        """``Authorization: DPoP <token>`` and a fresh proof of the instance key for ``method url``."""
        check_destination(url, self.send_to)
        return _dpop_headers(self._core, self._clock.time(), method, url, self.token())

    def for_resource(self, resource: str, *, send_to: Sequence[str] = ()) -> TokenSource:
        """The instance's token for ``resource`` (DPoP-bound), sent only to ``send_to``."""
        if not resource or not resource.strip():
            raise ConfigurationError("resource is required")
        return _BoundResource(self, resource.strip(), self._check_destination_args(resource.strip(), send_to))

    def __repr__(self) -> str:
        return f"InstanceAuth(agent_id={self.agent_id!r}, evidence={self._core.evidence.kind!r})"


class AsyncInstanceAuth(AsyncAgentAuth):
    """:class:`InstanceAuth` for asyncio code."""

    sign_in = "instance"

    def __init__(
        self,
        project: AsyncAuthFI,
        agent_id: str,
        evidence: Evidence,
        *,
        config: Configuration | None = None,
        image_digest: str | None = None,
        resource: str | None = None,
        refresh_skew: float = 60.0,
        attest_backoff: AttestBackoff | None = None,
    ) -> None:
        super().__init__(
            project, agent_id, cast("Signer", _InstanceSigner()), resource=resource, refresh_skew=refresh_skew
        )
        self._core = _Core(evidence, self.agent_id, project.issuer, config, image_digest, attest_backoff, self._clock)
        self._auth = ClientAuth.attested(self.agent_id, lambda: self._core.present(self._clock.time()))

    @classmethod
    def from_environment(
        cls,
        project: AsyncAuthFI,
        env: Mapping[str, str] | None = None,
        *,
        resource: str | None = None,
        observe: bool = False,
        attest_backoff: AttestBackoff | None = None,
    ) -> AsyncInstanceAuth:
        """See :meth:`InstanceAuth.from_environment`."""
        source = os.environ if env is None else env
        evidence = find_evidence(source)
        if evidence is None:
            raise ConfigurationError(_NO_EVIDENCE)
        chosen = resource or source.get("AUTHFI_AGENT_RESOURCE", "").strip() or None
        return cls(
            project,
            _agent_id(source),
            evidence,
            config=_config_from(source, observe),
            image_digest=source.get("AUTHFI_IMAGE_DIGEST", "").strip() or None,
            resource=chosen,
            attest_backoff=attest_backoff,
        )

    @property
    def instance_id(self) -> str | None:
        """The id the platform gave this instance, once it has signed in."""
        held = self._core.attestation
        return held.instance_id if held else None

    def _assertion(self, audience: str) -> str:
        raise NotSupportedError("instance_assertion", _NO_ASSERTION)

    def _explain(self, error: AuthFIError) -> AuthFIError:
        return observe_only_refusal(error)

    def _ciba_key(self, metadata: ServerMetadata, resource: str | None) -> _dpop.DPoPKey | None:
        return self._core.key()

    _task_actor_type = ACCESS_TOKEN_TYPE

    def _task_key(self, metadata: ServerMetadata) -> _dpop.DPoPKey:
        _exchange_supported(metadata)
        return self._core.key()

    async def _task_actor_for(self, key: _dpop.DPoPKey) -> Callable[[str], str]:
        """A task is started with the instance's own access token, bound to the key that holds the task."""
        token = await self._authfi_bearer()
        return lambda audience: token

    async def _presenter(self) -> Presenter | None:
        minted = await self._current(None)
        return lambda method, url: self._bearing(minted, method, url, self._project_ref.authfi_origins)

    async def _ciba_prepare(self) -> Callable[[], Flow[Any]] | None:
        origin = await self.project.resolve_api_origin()
        return lambda: self._renewed(origin)

    def _renewed(self, origin: str) -> Flow[Attestation]:
        return self._core.ensure(origin, self._clock, self.refresh_skew)

    @property
    def observing(self) -> bool:
        """Whether this instance was admitted only to be observed, with no approved version."""
        return self._core.config.is_observe

    async def _request_group_task(self, template: str) -> TaskPending:
        """Ask ``template``'s approval group for a task, held by this instance's key; wait with :meth:`await_task`."""
        metadata = await self.project.metadata()
        self._task_key(metadata)
        present = await self._presenter()
        if present is None:
            raise ConfigurationError("this credential cannot present its own token, so it cannot ask for a task")
        request = group_task_request(_ciba_endpoint(metadata), self.agent_id, present, template)
        with self._explaining():
            return parse_group_task_start(await self._send_presented(request, present))

    async def _attest(self) -> Attestation:
        core = self._core
        held = core.reusable(self._clock.time(), self.refresh_skew)
        if held is not None:
            return held
        async with core.attest_alock:
            held = core.reusable(self._clock.time(), self.refresh_skew)
            if held is not None:
                return held
            try:
                if core.evidence.kind in ("aws", "gcp"):
                    await asyncio.to_thread(core.prepare)
                origin = await self.project.resolve_api_origin()
            except AuthFIError as error:
                core.hold.failed(error, self._clock.monotonic())
                raise
            attestation = await self.project._transport.run(  # pyright: ignore[reportPrivateUsage]
                self._renewed(origin)
            )
        self._log.debug("instance %s of agent %s attested", attestation.instance_id, self.agent_id)
        return attestation

    async def _mint(self, resource: str | None) -> tuple[_Minted, float]:
        metadata = await self.project.metadata()
        if not metadata.supports_grant("client_credentials"):
            raise NotSupportedError(
                "client_credentials", "This AuthFI project does not offer the client credentials grant."
            )
        attestation = await self._attest()
        endpoint = metadata.token_endpoint

        async def attested() -> HttpRequest:
            return self._core.token_request(endpoint, attestation, resource, self._clock)

        response = await self._send(await attested())
        _dpop.nonces.remember(endpoint, response.header("DPoP-Nonce"))
        if _needs_nonce(response.status, response.json_object()):
            response = await self._send(await attested())
            _dpop.nonces.remember(endpoint, response.header("DPoP-Nonce"))
        parsed = parse_token_response(response, "the token endpoint")
        self._log.debug("minted an instance token for agent %s", self.agent_id)
        return self._minted(parsed, self._core.key())

    async def headers(self, method: str, url: str) -> dict[str, str]:
        """See :meth:`InstanceAuth.headers`."""
        check_destination(url, self.send_to)
        return _dpop_headers(self._core, self._clock.time(), method, url, await self.token())

    def for_resource(self, resource: str, *, send_to: Sequence[str] = ()) -> AsyncTokenSource:
        """See :meth:`InstanceAuth.for_resource`."""
        if not resource or not resource.strip():
            raise ConfigurationError("resource is required")
        return _AsyncBoundResource(self, resource.strip(), self._check_destination_args(resource.strip(), send_to))

    def __repr__(self) -> str:
        return f"AsyncInstanceAuth(agent_id={self.agent_id!r}, evidence={self._core.evidence.kind!r})"


_NO_EVIDENCE = (
    "this agent shows no evidence of where it runs: on Kubernetes project a service-account token at "
    f"{K8S_TOKEN_PATH} (or name it in AUTHFI_SERVICE_ACCOUNT_TOKEN_FILE); on a device set "
    "AUTHFI_DEVICE_KEY_FILE; on AWS or Google Cloud give the runtime a role or service account, or set "
    "AUTHFI_EVIDENCE to aws or gcp"
)
