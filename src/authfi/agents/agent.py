"""An AI agent: its own token, acting for a person with their consent, the action gate and approvals.

An agent is an OAuth client with a key. Its token comes from the same token endpoint and the same
code as a machine client's; an API verifies it with the same verifier as a person's.

::

    agent = af.agent("agt_123", AgentKey.from_file("/run/secrets/agent.key", kid="k1"))
    agent.token()                                   # its own token, for <issuer>/gateway/mcp by default

    request = agent.request_user_token("priya@acme.com", binding_message="Refund order 4411")
    as_priya = agent.await_user_token(request)      # the person approved on their own device

    as_her = agent.exchange(signed_in_person)       # the person signed in to your app

Two ways of asking a person, two names: ``request_user_token`` / ``await_user_token`` end in a
token the agent uses to act for the person (CIBA); ``request_approval`` / ``wait_for_approval``
end in a decision about one action, and no token.
"""

from __future__ import annotations

import asyncio
import math
import threading
import warnings
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, NoReturn, Self, cast, overload

from typing_extensions import deprecated

from authfi import _dpop
from authfi._cache import AsyncCache, SyncCache
from authfi._frameworks import FrameworkCredential
from authfi._protocol.agent import (
    CIBA_GRANT,
    TASK_ACTOR_ASSERTION,
    TOKEN_EXCHANGE_GRANT,
    AgentEndpoints,
    ApprovalRecord,
    CibaStart,
    Presenter,
    TaskPending,
    approval_request,
    approval_url,
    authorize_request,
    ciba_poll_flow,
    ciba_start_request,
    exchange_request,
    label_claims,
    parse_action_decision,
    parse_agent_configuration,
    parse_approval,
    parse_ciba_start,
    parse_take_over,
    parse_task_start,
    parse_transaction_token,
    read_approval_request,
    take_over_request,
    task_details,
    task_request,
    token_lifetime,
    transaction_token_request,
    transaction_token_url,
)
from authfi._protocol.discovery import ServerMetadata, ttl_from_headers
from authfi._protocol.http import DOCUMENT_LIMIT, Flow, HttpRequest, HttpResponse, Retry
from authfi._protocol.ids import link_step_owner
from authfi._protocol.instance_backoff import token_still_serves
from authfi._protocol.oauth import ClientAuth, TokenResponse, client_credentials_request, parse_token_response
from authfi.agents._legacy import LegacyAgentMixin, is_legacy_agent, legacy_agent_arguments
from authfi.agents.keys import Signer, client_assertion
from authfi.agents.task import AsyncTask, Handover, Task, refuse_nested
from authfi.errors import (
    AuthFIDeprecationWarning,
    AuthFIError,
    ConfigurationError,
    ConsentExpired,
    DiscoveryError,
    KeyMoveRefused,
    NotSupportedError,
    OAuthError,
    WaitTimeout,
)
from authfi.gateway import AsyncCloudAccess, AsyncGateway, CloudAccess, Gateway
from authfi.secret import Secret
from authfi.tokens import AsyncTokenSource, Destinations, TokenSource, check_destination
from authfi.verify import Principal

if TYPE_CHECKING:
    from authfi.client import AsyncAuthFI, AuthFI

__all__ = [
    "ActionDecision",
    "AgentAuth",
    "Approval",
    "AsyncAgentAuth",
    "AsyncDelegatedToken",
    "CibaRequest",
    "DelegatedToken",
    "TransactionToken",
]

_APPROVAL_POLL = 3.0
_PENDING = "pending"


@dataclass(frozen=True, slots=True, repr=False)
class CibaRequest:
    """A person was asked; poll it with ``await_user_token``. ``auth_req_id`` is a bearer handle."""

    auth_req_id: Secret
    expires_in: int
    interval: float
    approval_url: str | None
    deadline: float = field(compare=False)

    def __repr__(self) -> str:
        return f"CibaRequest(expires_in={self.expires_in}, interval={self.interval})"

    def __reduce__(self) -> NoReturn:
        raise TypeError("A CibaRequest cannot be pickled: its auth_req_id is a bearer handle")


@dataclass(frozen=True, slots=True, repr=False)
class TransactionToken:
    """A frozen action: 60 seconds in which the gate can decide exactly this action, and no other."""

    token: Secret
    txn: str
    action: str
    resource: str | None
    context: Mapping[str, Any]
    expires_at: datetime

    def __repr__(self) -> str:
        return f"TransactionToken(txn={self.txn!r}, action={self.action!r}, expires_at={self.expires_at.isoformat()})"


@dataclass(frozen=True, slots=True)
class ActionDecision:
    """The gate's decision. ``approval_required`` means a person must approve; ``approval_id`` names it."""

    decision: Literal["allow", "deny", "approval_required"]
    approval_id: str | None
    reason: str | None


def _when(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class Approval:
    """A person's approval of one action. ``status``: ``pending``, ``approved``, ``denied``, ``expired``."""

    approval_id: str
    status: str
    action: str
    created_at: datetime | None
    expires_at: datetime | None
    resolved_at: datetime | None
    context: Mapping[str, Any]

    @classmethod
    def of(cls, record: ApprovalRecord) -> Approval:
        """From the platform's record."""
        return cls(
            record.approval_id,
            record.status,
            record.action,
            _when(record.created_at),
            _when(record.expires_at),
            _when(record.resolved_at),
            record.context,
        )

    @property
    def decided(self) -> bool:
        """``True`` once it is no longer pending."""
        return self.status != _PENDING


@dataclass(frozen=True, slots=True, repr=False)
class _Minted:
    access_token: Secret
    capabilities: frozenset[str]
    expires_at: float
    #: The key the token is bound to (``cnf.jkt``), or ``None`` for a Bearer token.
    key: _dpop.DPoPKey | None = None


def _capabilities(response: TokenResponse) -> frozenset[str]:
    names = response.extra.get("capabilities")
    if isinstance(names, list):
        return frozenset(n for n in cast(list[object], names) if isinstance(n, str))
    return response.scope or frozenset()


def _check_agent_grant(metadata: ServerMetadata, signer: Signer) -> None:
    if not metadata.supports_grant("client_credentials"):
        raise NotSupportedError("client_credentials", "This AuthFI project does not offer agent tokens.")
    methods = metadata.token_endpoint_auth_methods_supported
    if methods and "private_key_jwt" not in methods:
        raise NotSupportedError("private_key_jwt", "This AuthFI project does not accept a signed client assertion.")
    algs = metadata.token_endpoint_auth_signing_alg_values_supported
    if algs and signer.alg not in algs:
        raise NotSupportedError(signer.alg, f"This AuthFI project does not accept {signer.alg} assertions.")


def _ciba_endpoint(metadata: ServerMetadata) -> str:
    endpoint = metadata.backchannel_authentication_endpoint
    if not endpoint or not metadata.supports_grant(CIBA_GRANT):
        raise NotSupportedError("ciba", "This AuthFI project does not offer acting for a person without a browser.")
    return endpoint


def _require_bound(held: _dpop.DPoPKey | None) -> None:
    """Refuse a Bearer token when the caller asked for a bound one."""
    if held is None:
        raise OAuthError(
            "dpop_binding_mismatch", "the token endpoint left the token unbound, and bind=True was asked", 200
        )


def _exchange_supported(metadata: ServerMetadata) -> None:
    if not metadata.supports_grant(TOKEN_EXCHANGE_GRANT):
        raise NotSupportedError("token_exchange", "This AuthFI project does not offer token exchange.")


def _labels(raw: str, agent_id: str) -> tuple[Principal, Principal, frozenset[str]]:
    claims = label_claims(raw)
    sub = claims.get("sub")
    act = claims.get("act")
    actor_sub = cast(Mapping[str, Any], act).get("sub") if isinstance(act, dict) else None
    subject = Principal.parse(sub, "user") if isinstance(sub, str) else Principal("user", "")
    actor = Principal.parse(actor_sub, "agent") if isinstance(actor_sub, str) else Principal("agent", agent_id)
    scope = claims.get("scope")
    return subject, actor, frozenset(scope.split()) if isinstance(scope, str) else frozenset()


def _check_poll(poll_interval: float) -> None:
    given = cast(object, poll_interval)
    if not isinstance(given, int | float) or isinstance(given, bool) or not math.isfinite(given) or given <= 0:
        raise ConfigurationError("poll_interval must be a finite, positive number of seconds")


def _ciba_interval(request_interval: float, poll_interval: float | None) -> float:
    """The wait between CIBA polls: the caller's, raised to the server's interval when it is smaller."""
    if poll_interval is None:
        return request_interval
    _check_poll(poll_interval)
    return max(float(poll_interval), request_interval)


def _approval_wait_timeout(approval_id: str) -> WaitTimeout:
    return WaitTimeout(
        f"approval {approval_id} is still pending: the person had not decided in time, and it stays open",
        pending_id=approval_id,
    )


def _secret_alive(secret: Secret, now: float) -> bool:
    """``False`` only for a token whose ``exp`` has passed; one with no ``exp`` is the platform's to judge."""
    exp = label_claims(secret.reveal()).get("exp")
    if exp is None:
        return True
    return isinstance(exp, int | float) and not isinstance(exp, bool) and exp > now


class _AgentBase:
    """Configuration and rules shared by the sync and async agent clients."""

    def __init__(
        self,
        project: AuthFI | AsyncAuthFI,
        agent_id: str,
        key: Signer,
        *,
        resource: str | None,
        send_to: Sequence[str],
        refresh_skew: float,
        legacy: bool = False,
        dpop: bool = True,
    ) -> None:
        agent = str(agent_id or "").strip()
        if not agent:
            raise ConfigurationError("agent_id is required (agt_...)")
        if not isinstance(cast(object, key), Signer):
            raise ConfigurationError(
                "key must be an AgentKey (or another Signer): an agent authenticates with a key it holds, and "
                "there is no secret fallback"
            )
        if not 0 <= refresh_skew <= 600:
            raise ConfigurationError("refresh_skew must be from 0 to 600 seconds")
        self.agent_id = agent
        self.key = key
        self.resource = resource.strip() if resource else None
        if not legacy:
            self._refuse_customer_resource(project, send_to)
        self._destinations = Destinations(project, self.resource, send_to)
        self.refresh_skew = float(refresh_skew)
        #: ``False`` for a credential handed to a process that cannot hold this one's key (a Bearer token).
        self.dpop = bool(dpop)
        self._project_ref = project
        self._auth = ClientAuth.private_key_jwt(agent, self._assertion)
        self._clock = project.clock
        self._log = project.logger
        #: The key of the token whose headers were last made: what a gateway call signs its proof with.
        self._last_key: _dpop.DPoPKey | None = None
        self._bearer_warned = False

    def _refuse_customer_resource(self, project: AuthFI | AsyncAuthFI, send_to: Sequence[str]) -> None:
        """The agent's own token is for AuthFI; a customer API's token is ``for_resource(...)``.

        The agent sends its own token to AuthFI's endpoints (the action gate, approvals, token
        exchange), so a token minted for another API must never be the one it holds by default.
        """
        if self.resource is not None and not project.names_authfi(self.resource):
            raise ConfigurationError(
                f"resource {self.resource!r} is not AuthFI's own: use agent.for_resource({self.resource!r}, "
                "send_to=[...]) for a customer API"
            )
        if send_to:
            raise ConfigurationError(
                "send_to is for a customer API's token: use agent.for_resource(resource, send_to=[...]). "
                "The agent's own token goes only to AuthFI."
            )

    def _assertion(self, audience: str) -> str:
        return client_assertion(self.key, self.agent_id, audience, now=self._clock.time())

    def _explain(self, error: AuthFIError) -> AuthFIError:
        """``error`` as the caller should read it. An agent key adds nothing; an instance names its own fixes."""
        return error

    @contextmanager
    def _explaining(self) -> Generator[None]:
        """Raise what :meth:`_explain` makes of a platform refusal inside the block."""
        try:
            yield
        except AuthFIError as error:
            explained = self._explain(error)
            if explained is error:
                raise
            raise explained from error

    def _ciba_key(self, metadata: ServerMetadata, resource: str | None) -> _dpop.DPoPKey | None:
        """The key the CIBA redeem is proved with and the delegated token bound to."""
        return self._proof_key(metadata, resource)

    @property
    def send_to(self) -> tuple[str, ...]:
        """See :attr:`authfi.TokenSource.send_to`."""
        return self._destinations.origins

    def _resource(self, resource: str | None) -> str | None:
        return resource.strip() if resource else self.resource

    def _minted(self, response: TokenResponse, key: _dpop.DPoPKey | None) -> tuple[_Minted, float]:
        lifetime = token_lifetime(response, self._clock.time())
        minted = _Minted(response.access_token, _capabilities(response), self._clock.time() + lifetime, key)
        return minted, max(min(1.0, lifetime), lifetime - self.refresh_skew)

    def _proof_key(self, metadata: ServerMetadata, resource: str | None, *, bind: bool = False) -> _dpop.DPoPKey | None:
        """The run key to bind a token for ``resource`` to: this process's, if the project accepts its algorithm.

        A token for AuthFI itself is bound. One for a customer's API is a Bearer token, because that API verifies it,
        unless the caller asks with ``bind``: then it is bound or nothing, never Bearer.
        """
        if bind:
            key = _dpop.key_for(metadata.dpop_signing_alg_values_supported) if self.dpop else None
            if key is None:
                raise ConfigurationError(
                    "bind=True needs a DPoP key: the agent was made with dpop=False, or the project accepts no "
                    "DPoP algorithm this process has"
                )
            return key
        if not self._project_ref.names_authfi(resource):
            return None
        if not self.dpop:
            self._warn_bearer("dpop=False: this agent's tokens for AuthFI are Bearer")
            return None
        key = _dpop.key_for(metadata.dpop_signing_alg_values_supported)
        if key is None:
            self._warn_bearer("the project accepts no DPoP algorithm this process has: agent tokens stay Bearer")
        return key

    def _warn_bearer(self, why: str) -> None:
        """Say once, at warning level, that this agent's token is not bound to a key.

        A project can require sender-constrained agent tokens, and a new project does: the platform then refuses to
        mint an unbound token, so the fallback that used to be silent is a failure waiting for the day the project
        moves. The first sight of it is a warning, not an INFO line nobody reads.
        """
        if self._bearer_warned:
            return
        self._bearer_warned = True
        self._log.warning("%s. A project that requires sender-constrained agent tokens will refuse it.", why)

    def _signer(self, key: _dpop.DPoPKey | None) -> Callable[[str, str, str | None], str] | None:
        return _dpop.signer(key, self._clock.time) if key is not None else None

    def _bearing(
        self, minted: _Minted, method: str, url: str, send_to: Sequence[str] | None = None
    ) -> _dpop.AuthHeaders:
        """The headers that send ``minted`` to ``url``: a proof of its key when it is bound.

        ``send_to`` is where the token may go: AuthFI's origins unless it is for a customer's API.
        """
        check_destination(url, self.send_to if send_to is None else send_to)
        self._last_key = minted.key
        return _dpop.authorization_headers(
            minted.access_token.reveal(), minted.key, method, url, clock=self._clock.time
        )

    def _frozen_proof(self, minted: _Minted, txn: TransactionToken) -> _dpop.ProofSigner | None:
        """The proof a frozen action is asked about with: of the key the agent's own token is bound to, if it is."""
        if minted.key is None:
            return None
        return _dpop.signer(minted.key, self._clock.time, txn.token.reveal())

    #: The ``actor_token_type`` of a task's start: an assertion the agent's own key signs, unless it holds none.
    _task_actor_type: str = TASK_ACTOR_ASSERTION

    def _task_actor(self, key: _dpop.DPoPKey) -> Callable[[str], str]:
        """Signs the actor assertion of a task's start: the agent's, naming the key that will hold the task."""

        def sign(audience: str) -> str:
            return client_assertion(
                self.key, self.agent_id, audience, now=self._clock.time(), confirmation={"jkt": key.thumbprint}
            )

        return sign

    def _task_key(self, metadata: ServerMetadata) -> _dpop.DPoPKey:
        _exchange_supported(metadata)
        key = _dpop.key_for(metadata.dpop_signing_alg_values_supported)
        if key is None:
            raise NotSupportedError(
                "dpop", "This AuthFI project accepts no DPoP key this process can make, so it cannot hold a task."
            )
        return key

    def _task_root(self, response: TokenResponse, key: _dpop.DPoPKey) -> _dpop.DPoPKey:
        held = _dpop.bound_key(response, key)
        if held is None:
            raise OAuthError(
                "invalid_response", "the token endpoint answered a task that no key holds: it is not usable", 200
            )
        return held

    def _take_over_request(self, handover: Handover, key: _dpop.DPoPKey, endpoint: str) -> HttpRequest:
        """The request that moves ``handover``'s task to ``key``, after the refusals that need no platform."""
        if handover.to != key.thumbprint:
            raise ConfigurationError(
                "this handover was signed for another process's key: ask this process for its run_key_thumbprint() "
                "and have the sender hand over to that",
                code="handover_for_another_key",
            )
        if self._clock.time() >= handover.expires_at:
            raise KeyMoveRefused("invalid_grant", "the key move has expired: it lives 30 seconds, ask for a new one")
        return take_over_request(
            endpoint,
            root=handover.root.reveal(),
            mandate_id=handover.mandate_id,
            key_move=handover.move.reveal(),
            actor_assertion=self._task_actor(key),
            dpop=_dpop.signer(key, self._clock.time),
        )

    def _taken_over(self, handover: Handover, response: TokenResponse, key: _dpop.DPoPKey) -> _dpop.DPoPKey:
        """The key that holds the task the platform answered, which must be the one that was handed over."""
        held = self._task_root(response, key)
        if task_details(response).mandate_id != handover.mandate_id:
            raise OAuthError(
                "invalid_response", "the token endpoint answered a different task than was handed over", 200
            )
        self._log.info("agent %s took over task %s", self.agent_id, handover.mandate_id)
        return held

    def _pending_task(self, pending: TaskPending) -> TaskPending:
        self._log.info("agent %s asked a person to approve task %s", self.agent_id, pending.mandate_id)
        return pending

    def _ciba_request(self, start: CibaStart, now: float) -> CibaRequest:
        return CibaRequest(
            start.auth_req_id, start.expires_in, start.interval, start.approval_url, now + start.expires_in
        )

    def _check_destination_args(self, resource: str | None, send_to: Sequence[str]) -> Destinations:
        return Destinations(self._project_ref, resource, send_to)

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        return self

    def __repr__(self) -> str:
        return f"{type(self).__name__}(agent_id={self.agent_id!r}, kid={self.key.kid!r})"


class _AgentResource(TokenSource):
    """The agent's own token for one resource, sent only to that resource's origins."""

    __slots__ = ("__weakref__", "_agent", "_destinations", "_resource")

    def __init__(self, agent: AgentAuth, resource: str, destinations: Destinations) -> None:
        self._agent = agent
        self._resource = resource
        self._destinations = destinations
        link_step_owner(self, agent)

    @property
    def send_to(self) -> tuple[str, ...]:
        """See :attr:`authfi.TokenSource.send_to`."""
        return self._destinations.origins

    def token(self, *, force: bool = False) -> str:
        """The agent's token for this resource."""
        return self._agent.token(resource=self._resource, force=force)

    def headers(self, method: str, url: str) -> dict[str, str]:
        """The token for this resource to ``url``, with a proof of its key when it is bound."""
        check_destination(url, self.send_to)
        minted = self._agent._own(self._resource, False)  # pyright: ignore[reportPrivateUsage]
        return self._agent._bearing(minted, method, url, self.send_to)  # pyright: ignore[reportPrivateUsage]

    def retry_headers(
        self, method: str, url: str, status: int, www_authenticate: str | None, nonce: str | None
    ) -> dict[str, str] | None:
        """The one retry a server nonce asks for."""
        if self._agent._own(self._resource, False).key is not None and _dpop.learn_nonce(  # pyright: ignore[reportPrivateUsage]
            url, status, www_authenticate, nonce
        ):
            return self.headers(method, url)
        return None

    def mint_uncached(self) -> _Minted:
        """A token for this resource minted now and held nowhere else: the cache never sees it."""
        return self._agent._mint(self._resource)[0]  # pyright: ignore[reportPrivateUsage]

    def headers_with(self, minted: _Minted, method: str, url: str) -> dict[str, str]:
        """``minted`` to ``url``, with a new proof of its key when it is bound."""
        check_destination(url, self.send_to)
        return self._agent._bearing(minted, method, url, self.send_to)  # pyright: ignore[reportPrivateUsage]

    def __repr__(self) -> str:
        return f"AgentAuth.for_resource({self._resource!r})"


#: After an exchange fails, the next one waits this long.
_RENEW_BACKOFF = 30.0

#: The platform's code for an exchange refused because the sign-in behind ``subject_token`` has ended. It opens the
#: description of the ``invalid_grant``.
_SUBJECT_SIGN_IN_ENDED = "EIDENTITY018"


def _sign_in_ended(error: OAuthError) -> OAuthError:
    """That refusal as :class:`ConsentExpired`. Every other ``invalid_grant`` may pass later with the same token."""
    if error.code != "invalid_grant" or not (error.description or "").startswith(_SUBJECT_SIGN_IN_ENDED):
        return error
    return ConsentExpired(
        "invalid_grant",
        f"{error.description}. Once they have signed in again, call exchange() with their new token",
        error.status,
        request_id=error.request_id,
    )


def _is_final(error: AuthFIError) -> bool:
    return isinstance(error, ConsentExpired) and (error.description or "").startswith(_SUBJECT_SIGN_IN_ENDED)


class _Renewal:
    """When a delegated token may be exchanged again.

    Once for each token it holds, and after a failure not until a wait ends. Once the person's sign-in has ended,
    never.
    """

    __slots__ = ("_after", "_error")

    def __init__(self) -> None:
        self._after = 0.0
        self._error: AuthFIError | None = None

    def use_held(self, now: float, expires_at: float, force: bool) -> bool:
        """``True`` to answer the held token without asking. Raises the last failure once that token has expired."""
        if now >= self._after or (force and self._after != math.inf):
            return False
        if not force and now < expires_at:
            return True
        if self._error is None:
            return False
        raise self._error.with_traceback(None)

    def succeeded(self, now: float, expires_at: float, skew: float) -> None:
        # A token already within the skew ends with the person's own: another exchange would answer no longer one.
        self._error = None
        self._after = expires_at if expires_at - skew <= now else 0.0

    def failed(self, error: AuthFIError, now: float) -> None:
        self._error = error
        self._after = math.inf if _is_final(error) else now + _RENEW_BACKOFF


class DelegatedToken(TokenSource):
    """A token an agent holds to act for a person: ``sub`` is the person, ``act.sub`` the agent.

    - From CIBA (``via == "ciba"``) it is never renewed: the person's approval was for this token.
      ``refresh_skew`` before it expires, :meth:`token` raises :class:`ConsentExpired`, so no call
      is made with a token about to die. Acting for them again means asking them again.
    - From token exchange (``via == "exchange"``) it is exchanged again within ``refresh_skew`` of its expiry, and
      the held token is used until it expires when that exchange fails or answers a token that ends as soon. It
      raises :class:`ConsentExpired` once the person's sign-in has ended: they sign in again, and you call
      ``exchange()`` with their new token.

    It does not print its token and does not pickle: a checkpoint stores an id, never a token.
    """

    __slots__ = (
        "__weakref__",
        "_current",
        "_destinations",
        "_lock",
        "_renew",
        "_renewal",
        "_skew",
        "_time",
        "actor",
        "project",
        "subject",
        "via",
    )

    def __init__(
        self,
        *,
        response: TokenResponse,
        via: Literal["ciba", "exchange"],
        agent_id: str,
        destinations: Destinations,
        renew: Callable[[], tuple[TokenResponse, _dpop.DPoPKey | None]] | None,
        refresh_skew: float,
        time: Callable[[], float],
        project: Any = None,
        key: _dpop.DPoPKey | None = None,
        steps_of: object | None = None,
    ) -> None:
        #: The project that issued the token: what the gateway helpers and adapters attach to.
        self.project = project
        if steps_of is not None:  # the agent the framework exports its steps for: this token's calls name them
            link_step_owner(self, steps_of)
        self.via: Literal["ciba", "exchange"] = via
        self._renew = renew
        self._renewal = _Renewal()
        self._skew = refresh_skew
        self._time = time
        self._destinations = destinations
        self._lock = threading.Lock()
        self.subject: Principal
        self.actor: Principal
        self._current: tuple[Secret, float, frozenset[str], _dpop.DPoPKey | None]
        self._take(response, key, agent_id)

    def _take(self, response: TokenResponse, key: _dpop.DPoPKey | None, agent_id: str) -> None:
        subject, actor, scopes = _labels(response.access_token.reveal(), agent_id)
        self.subject, self.actor = subject, actor
        now = self._time()
        lifetime = token_lifetime(response, now)
        self._current = (response.access_token, now + lifetime, response.scope or scopes, key)
        self._renewal.succeeded(now, now + lifetime, self._skew)

    @property
    def send_to(self) -> tuple[str, ...]:
        """See :attr:`authfi.TokenSource.send_to`."""
        return self._destinations.origins

    @property
    def scopes(self) -> frozenset[str]:
        """What the token may do: the person's approval intersected with the agent's grants."""
        return self._current[2]

    @property
    def expires_at(self) -> datetime:
        """When the current token expires."""
        return datetime.fromtimestamp(self._current[1], UTC)

    def token(self, *, force: bool = False) -> str:
        """The current token; renewed (exchange) or refused (:class:`ConsentExpired`) near its expiry."""
        with self._lock:
            held = self._current
            token, expires_at, *_ = held
            if not force and self._time() < expires_at - self._skew:
                return token.reveal()
            if self._renew is None:
                raise ConsentExpired(
                    "expired_token",
                    f"the token acting for {self.subject} has run out, and only they can approve again",
                )
            now = self._time()
            if self._renewal.use_held(now, expires_at, force):
                return token.reveal()
            try:
                self._take(*self._renew(), self.actor.id)
                if self._current[1] <= self._time():
                    raise ConsentExpired("expired_token", "the person's sign-in has run out; they must sign in again")
            except AuthFIError as error:
                now = self._time()
                self._renewal.failed(error, now)
                if now < expires_at:
                    self._current = held  # a dead answer never replaces a live token
                    if not force:
                        return token.reveal()
                raise
            return self._current[0].reveal()

    def headers(self, method: str, url: str) -> dict[str, str]:
        """The token to ``url``, with a proof of its key when it is bound to one."""
        check_destination(url, self.send_to)
        token = self.token()
        return _dpop.authorization_headers(token, self._current[3], method, url, clock=self._time)

    def bound_key(self) -> _dpop.DPoPKey | None:
        """The key the token is bound to, or ``None`` for a Bearer token."""
        return self._current[3]

    def retry_headers(
        self, method: str, url: str, status: int, www_authenticate: str | None, nonce: str | None
    ) -> dict[str, str] | None:
        """The one retry a server nonce asks for."""
        if self._current[3] is not None and _dpop.learn_nonce(url, status, www_authenticate, nonce):
            return self.headers(method, url)
        return None

    def __repr__(self) -> str:
        return (
            f"DelegatedToken(subject={str(self.subject)!r}, actor={str(self.actor)!r}, via={self.via!r}, "
            f"expires_at={self.expires_at.isoformat()})"
        )

    def __copy__(self) -> DelegatedToken:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> DelegatedToken:
        return self

    def __reduce__(self) -> NoReturn:
        raise TypeError(
            "A DelegatedToken cannot be pickled: a checkpoint would store a person's token. Store the person's id "
            "and ask again, or exchange again."
        )


class AsyncDelegatedToken(AsyncTokenSource):
    """See :class:`DelegatedToken`; for asyncio code."""

    __slots__ = (
        "__weakref__",
        "_current",
        "_destinations",
        "_lock",
        "_renew",
        "_renewal",
        "_skew",
        "_time",
        "actor",
        "project",
        "subject",
        "via",
    )

    def __init__(
        self,
        *,
        response: TokenResponse,
        via: Literal["ciba", "exchange"],
        agent_id: str,
        destinations: Destinations,
        renew: Callable[[], Awaitable[tuple[TokenResponse, _dpop.DPoPKey | None]]] | None,
        refresh_skew: float,
        time: Callable[[], float],
        project: Any = None,
        key: _dpop.DPoPKey | None = None,
        steps_of: object | None = None,
    ) -> None:
        #: The project that issued the token: what the gateway helpers and adapters attach to.
        self.project = project
        if steps_of is not None:  # the agent the framework exports its steps for: this token's calls name them
            link_step_owner(self, steps_of)
        self.via: Literal["ciba", "exchange"] = via
        self._renew = renew
        self._renewal = _Renewal()
        self._skew = refresh_skew
        self._time = time
        self._destinations = destinations
        self._lock = asyncio.Lock()
        self.subject: Principal
        self.actor: Principal
        self._current: tuple[Secret, float, frozenset[str], _dpop.DPoPKey | None]
        self._take(response, key, agent_id)

    def _take(self, response: TokenResponse, key: _dpop.DPoPKey | None, agent_id: str) -> None:
        subject, actor, scopes = _labels(response.access_token.reveal(), agent_id)
        self.subject, self.actor = subject, actor
        now = self._time()
        lifetime = token_lifetime(response, now)
        self._current = (response.access_token, now + lifetime, response.scope or scopes, key)
        self._renewal.succeeded(now, now + lifetime, self._skew)

    @property
    def send_to(self) -> tuple[str, ...]:
        """See :attr:`authfi.TokenSource.send_to`."""
        return self._destinations.origins

    @property
    def scopes(self) -> frozenset[str]:
        """See :attr:`DelegatedToken.scopes`."""
        return self._current[2]

    @property
    def expires_at(self) -> datetime:
        """See :attr:`DelegatedToken.expires_at`."""
        return datetime.fromtimestamp(self._current[1], UTC)

    async def token(self, *, force: bool = False) -> str:
        """See :meth:`DelegatedToken.token`."""
        async with self._lock:
            held = self._current
            token, expires_at, *_ = held
            if not force and self._time() < expires_at - self._skew:
                return token.reveal()
            if self._renew is None:
                raise ConsentExpired(
                    "expired_token",
                    f"the token acting for {self.subject} has run out, and only they can approve again",
                )
            now = self._time()
            if self._renewal.use_held(now, expires_at, force):
                return token.reveal()
            try:
                self._take(*(await self._renew()), self.actor.id)
                if self._current[1] <= self._time():
                    raise ConsentExpired("expired_token", "the person's sign-in has run out; they must sign in again")
            except AuthFIError as error:
                now = self._time()
                self._renewal.failed(error, now)
                if now < expires_at:
                    self._current = held  # a dead answer never replaces a live token
                    if not force:
                        return token.reveal()
                raise
            return self._current[0].reveal()

    async def headers(self, method: str, url: str) -> dict[str, str]:
        """See :meth:`DelegatedToken.headers`."""
        check_destination(url, self.send_to)
        token = await self.token()
        return _dpop.authorization_headers(token, self._current[3], method, url, clock=self._time)

    def bound_key(self) -> _dpop.DPoPKey | None:
        """The key the token is bound to, or ``None`` for a Bearer token."""
        return self._current[3]

    async def retry_headers(
        self, method: str, url: str, status: int, www_authenticate: str | None, nonce: str | None
    ) -> dict[str, str] | None:
        """The one retry a server nonce asks for."""
        if self._current[3] is not None and _dpop.learn_nonce(url, status, www_authenticate, nonce):
            return await self.headers(method, url)
        return None

    def __repr__(self) -> str:
        return (
            f"AsyncDelegatedToken(subject={str(self.subject)!r}, actor={str(self.actor)!r}, via={self.via!r}, "
            f"expires_at={self.expires_at.isoformat()})"
        )

    def __copy__(self) -> AsyncDelegatedToken:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> AsyncDelegatedToken:
        return self

    def __reduce__(self) -> NoReturn:
        raise TypeError("An AsyncDelegatedToken cannot be pickled: a checkpoint would store a person's token.")


def _legacy_ciba_request(request: CibaRequest | Mapping[str, Any] | str, now: float) -> CibaRequest:
    if isinstance(request, CibaRequest):
        return request
    if isinstance(request, str):
        return CibaRequest(Secret(request), 300, 5.0, None, now + 300)
    auth_req_id = request.get("auth_req_id")
    if not isinstance(auth_req_id, str) or not auth_req_id:
        raise ConfigurationError("no auth_req_id to wait on")
    interval = request.get("interval")
    expires_in = request.get("expires_in")
    lifetime = expires_in if isinstance(expires_in, int) and expires_in > 0 else 300
    wait = float(interval) if isinstance(interval, int | float) and interval > 0 else 5.0
    return CibaRequest(Secret(auth_req_id), lifetime, wait, None, now + lifetime)


def _subject_value(subject_token: TokenSource | Secret) -> str:
    if isinstance(subject_token, Secret):
        return subject_token.reveal()
    if isinstance(subject_token, TokenSource):  # pyright: ignore[reportUnnecessaryIsInstance]
        return subject_token.token()
    raise ConfigurationError("subject_token must be a TokenSource or a Secret, never a plain string")


async def _async_subject_value(subject_token: AsyncTokenSource | Secret) -> str:
    if isinstance(subject_token, Secret):
        return subject_token.reveal()
    if isinstance(subject_token, AsyncTokenSource):  # pyright: ignore[reportUnnecessaryIsInstance]
        return await subject_token.token()
    raise ConfigurationError("subject_token must be an AsyncTokenSource or a Secret, never a plain string")


class AgentAuth(LegacyAgentMixin, FrameworkCredential, _AgentBase, TokenSource):
    """An AI agent, for blocking code. Make it with :meth:`authfi.AuthFI.agent`.

    It is a :class:`~authfi.TokenSource` for its own token (``<issuer>/gateway/mcp`` unless ``resource``
    names another), so the gateway helpers and framework adapters take it directly.
    """

    @overload
    def __init__(
        self,
        project: AuthFI,
        agent_id: str,
        key: Signer,
        *,
        resource: str | None = None,
        refresh_skew: float = 60.0,
        dpop: bool = True,
    ) -> None: ...

    @overload
    @deprecated(
        "AgentAuth(agent_id, key, platform_url=...) is AuthFI(platform_url).agent(agent_id, key)",
        category=AuthFIDeprecationWarning,
    )
    def __init__(
        self,
        agent_id: str,
        key: Signer,
        platform_url: str | None = None,
        audience: str | None = None,
        token_endpoint: str | None = None,
        backchannel_endpoint: str | None = None,
        discovery_url: str | None = None,
        refresh_skew: float = 60,
    ) -> None: ...

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if is_legacy_agent(args, kwargs):
            project, agent_id, key, options = legacy_agent_arguments(args, kwargs)
            self._init(project, agent_id, key, legacy=True, **options)
        else:
            self._init(*args, **kwargs)

    def _init(
        self,
        project: AuthFI,
        agent_id: str,
        key: Signer,
        *,
        resource: str | None = None,
        send_to: Sequence[str] = (),
        refresh_skew: float = 60.0,
        legacy: bool = False,
        dpop: bool = True,
    ) -> None:
        super().__init__(
            project,
            agent_id,
            key,
            resource=resource,
            send_to=send_to,
            refresh_skew=refresh_skew,
            legacy=legacy,
            dpop=dpop,
        )
        self.project = project
        self._tokens: SyncCache[_Minted] = SyncCache(project.clock, max_entries=32)
        self._endpoints: SyncCache[AgentEndpoints] = SyncCache(project.clock, max_entries=1)
        self._gateway = Gateway(project, self, llm=self.for_resource(project.issuer + "/gateway/llm"))

    def _send(self, request: HttpRequest) -> HttpResponse:
        return self.project._transport.send(request)  # pyright: ignore[reportPrivateUsage]

    def _presenter(self) -> Presenter | None:
        """How this agent presents its own access token to a route that takes one in place of an assertion.

        ``None`` for an agent that signs an assertion with its key; a workload-bound instance has none to sign.
        """
        return None

    def _ciba_prepare(self) -> Callable[[], Flow[Any]] | None:
        """Work to do before each CIBA poll (an instance renews its attestation); none for an agent key."""
        return None

    def _send_presented(self, request: HttpRequest, present: Presenter | None) -> HttpResponse:
        """Send ``request``; when its DPoP-proved token needs the server's nonce, send it once more with it."""
        response = self._send(request)
        if present is not None and _dpop.learn_nonce(
            request.url, response.status, response.header("WWW-Authenticate"), response.header(_dpop.NONCE_HEADER)
        ):
            response = self._send(request)
        return response

    # --- its own token -------------------------------------------------------------------------------

    def _mint(self, resource: str | None) -> tuple[_Minted, float]:
        metadata = self.project.metadata()
        _check_agent_grant(metadata, self.key)
        key = self._proof_key(metadata, resource)
        request = client_credentials_request(
            metadata.token_endpoint, self._auth, resource=resource, dpop=self._signer(key)
        )
        response = parse_token_response(self._send(request), "the token endpoint")
        held = _dpop.bound_key(response, key)
        self._log.debug("minted a %s token for agent %s", "DPoP-bound" if held else "Bearer", self.agent_id)
        return self._minted(response, held)

    def _own(self, resource: str | None, force: bool) -> _Minted:
        chosen = self._resource(resource)
        return self._current(chosen, force)

    def _current(self, chosen: str | None, force: bool = False) -> _Minted:
        """The token for ``chosen``; one not yet expired while the platform cannot answer, but not after a refusal."""
        try:
            return self._tokens.get(chosen or "", lambda: self._mint(chosen), refresh=force)
        except AuthFIError as error:
            kept = None if force else self._tokens.last(chosen or "")
            if kept is None or not token_still_serves(error) or self._clock.time() >= kept.expires_at:
                raise
            return kept

    def _send_own(self, method: str, url: str, build: Callable[[Mapping[str, str]], HttpRequest]) -> HttpResponse:
        """Call AuthFI's own endpoint with the token minted for AuthFI, proving it when it is bound.

        A bound token sent as Bearer is refused, and so is one proved without the nonce the server asks for: that
        refusal gets the one retry.
        """
        minted = self._current(None)
        response = self._send(build(self._bearing(minted, method, url, self._project_ref.authfi_origins)))
        if minted.key is not None and _dpop.learn_nonce(
            url, response.status, response.header("WWW-Authenticate"), response.header("DPoP-Nonce")
        ):
            response = self._send(build(self._bearing(minted, method, url, self._project_ref.authfi_origins)))
        return response

    def _authfi_bearer(self) -> str:
        """The token for AuthFI's own endpoints: minted for AuthFI, whatever the default resource is."""
        return self._current(None).access_token.reveal()

    @overload
    def token(self, *, resource: str | None = None, force: bool = False) -> str: ...

    @overload
    @deprecated("AgentAuth.token(audience) is AgentAuth.token(resource=audience)", category=AuthFIDeprecationWarning)
    def token(self, audience: str | None, force: bool = False) -> str: ...

    def token(self, audience: str | None = None, force: bool = False, *, resource: str | None = None) -> str:
        """The agent's own token: cached, renewed ``refresh_skew`` before it expires, one mint at a time."""
        if audience is not None:
            warnings.warn(
                "AgentAuth.token(audience) is AgentAuth.token(resource=audience)",
                AuthFIDeprecationWarning,
                stacklevel=2,
            )
            resource = resource or audience
        return self._own(resource, force).access_token.reveal()

    def headers(self, method: str, url: str) -> dict[str, str]:
        """The agent's credential to ``url``: ``Authorization: DPoP`` and a fresh proof when its token is bound."""
        check_destination(url, self.send_to)  # before a token is minted for nowhere
        return self._bearing(self._own(None, False), method, url)

    def bound_key(self) -> _dpop.DPoPKey | None:
        """The key the agent's token is bound to, or ``None`` for a Bearer token."""
        return self._own(None, False).key

    def retry_headers(
        self, method: str, url: str, status: int, www_authenticate: str | None, nonce: str | None
    ) -> dict[str, str] | None:
        """The one retry a server nonce asks for."""
        if self.bound_key() is not None and _dpop.learn_nonce(url, status, www_authenticate, nonce):
            return self.headers(method, url)
        return None

    def capabilities(self, *, resource: str | None = None) -> frozenset[str]:
        """The capability names granted to the agent, as its token carries them."""
        return self._own(resource, False).capabilities

    def for_resource(self, resource: str, *, send_to: Sequence[str] = ()) -> TokenSource:
        """The agent's own token for ``resource``, sent only to ``send_to`` (or AuthFI, for its own)."""
        if not resource or not resource.strip():
            raise ConfigurationError("resource is required")
        return _AgentResource(self, resource.strip(), self._check_destination_args(resource.strip(), send_to))

    # --- acting for a person -------------------------------------------------------------------------

    def request_user_token(
        self,
        login_hint: str,
        *,
        binding_message: str,
        scope: Sequence[str] | None = None,
        expires_in: int | None = None,
    ) -> CibaRequest:
        """Ask a person, on their own device, to let this agent act for them (CIBA).

        ``binding_message`` is what they read ("Refund order 4411"). The agent never sees or relays a
        code. Wait for their decision with :meth:`await_user_token`.
        """
        metadata = self.project.metadata()
        endpoint = _ciba_endpoint(metadata)
        present = self._presenter()
        request = ciba_start_request(
            endpoint,
            self._auth,
            metadata.token_endpoint,
            login_hint=login_hint,
            binding_message=binding_message,
            scope=scope,
            expires_in=expires_in,
            present=present,
        )
        with self._explaining():
            start = parse_ciba_start(self._send_presented(request, present))
        self._log.info("agent %s asked a person to approve acting for them", self.agent_id)
        return self._ciba_request(start, self._clock.monotonic())

    @overload
    def await_user_token(
        self,
        request: CibaRequest,
        *,
        timeout: float = 300.0,
        poll_interval: float | None = None,
        resource: str | None = None,
        send_to: Sequence[str] = (),
    ) -> DelegatedToken: ...

    @overload
    @deprecated("await_user_token takes the CibaRequest request_user_token returns", category=AuthFIDeprecationWarning)
    def await_user_token(
        self,
        request: Mapping[str, Any] | str,
        timeout: float = 300.0,
        audience: str | None = None,
        sleep: object = None,
    ) -> DelegatedToken: ...

    def await_user_token(
        self,
        request: CibaRequest | Mapping[str, Any] | str,
        timeout: float = 300.0,
        audience: str | None = None,
        sleep: object = None,
        *,
        poll_interval: float | None = None,
        resource: str | None = None,
        send_to: Sequence[str] = (),
    ) -> DelegatedToken:
        """Wait for the person's decision, then return the token that acts for them.

        Polls at the request's interval, waiting it before the first poll. ``poll_interval`` may ask
        for a longer wait; a value smaller than the server's interval is raised to it, since polling
        faster than the server asks is refused (``slow_down``). It must be finite and above zero
        (:class:`ConfigurationError`). ``timeout`` (seconds) is
        how long to wait: when it passes, :class:`WaitTimeout` is raised and the request stays open,
        so waiting on it again continues it. A refusal is :class:`ConsentDenied`; a request that ran
        out is :class:`ConsentExpired`.
        """
        if not isinstance(request, CibaRequest) or audience is not None or sleep is not None:
            warnings.warn(
                "await_user_token takes the CibaRequest request_user_token returns; audience is resource, and "
                "sleep is not used",
                AuthFIDeprecationWarning,
                stacklevel=2,
            )
            request = _legacy_ciba_request(request, self._clock.monotonic())
            resource = resource or audience
        chosen = self._resource(resource)
        destinations = self._check_destination_args(chosen, send_to)
        metadata = self.project.metadata()
        key = self._ciba_key(metadata, chosen)
        flow = ciba_poll_flow(
            metadata.token_endpoint,
            self._auth,
            auth_req_id=request.auth_req_id,
            interval=_ciba_interval(request.interval, poll_interval),
            wait_deadline=self._clock.monotonic() + timeout,
            request_deadline=request.deadline,
            now=self._clock.monotonic,
            resource=chosen,
            dpop=self._signer(key),
            prepare=self._ciba_prepare(),
        )
        with self._explaining():
            response = self.project._transport.run(flow)  # pyright: ignore[reportPrivateUsage]
        self._log.info("agent %s now acts for a person (CIBA)", self.agent_id)
        return DelegatedToken(
            response=response,
            via="ciba",
            agent_id=self.agent_id,
            destinations=destinations,
            renew=None,
            refresh_skew=self.refresh_skew,
            time=self._clock.time,
            project=self.project,
            steps_of=self,
            key=_dpop.bound_key(response, key),
        )

    def token_as_user(
        self,
        login_hint: str,
        *,
        binding_message: str,
        scope: Sequence[str] | None = None,
        expires_in: int | None = None,
        timeout: float = 300.0,
        poll_interval: float | None = None,
        resource: str | None = None,
        send_to: Sequence[str] = (),
    ) -> DelegatedToken:
        """:meth:`request_user_token`, then :meth:`await_user_token`."""
        request = self.request_user_token(
            login_hint, binding_message=binding_message, scope=scope, expires_in=expires_in
        )
        return self.await_user_token(
            request, timeout=timeout, poll_interval=poll_interval, resource=resource, send_to=send_to
        )

    def exchange(
        self,
        subject_token: TokenSource | Secret,
        *,
        resource: str | None = None,
        scope: Sequence[str] | None = None,
        send_to: Sequence[str] = (),
        bind: bool = False,
    ) -> DelegatedToken:
        """Act for the person whose token this is (RFC 8693): ``sub`` = them, ``act.sub`` = this agent.

        ``subject_token`` is their session (a :class:`~authfi.TokenSource`) or their access token held
        as a :class:`~authfi.Secret`. The project's policy decides whether this agent may act for
        them; a refusal is :class:`~authfi.OAuthError` ``access_denied``. The result is exchanged
        again near its expiry, while their own token lives.

        ``bind=True`` binds a token for a customer's API to this process's key (DPoP), for an API behind an AuthFI
        API gateway: :meth:`~authfi.TokenSource.headers` then sends a fresh proof with each call.
        """
        chosen = self._resource(resource)
        destinations = self._check_destination_args(chosen, send_to)
        metadata = self.project.metadata()
        _exchange_supported(metadata)
        key = self._proof_key(metadata, chosen, bind=bind)

        def mint() -> tuple[TokenResponse, _dpop.DPoPKey | None]:
            if isinstance(subject_token, Secret) and not _secret_alive(subject_token, self._clock.time()):
                raise ConsentExpired("expired_token", "the person's own token has expired; they must sign in again")
            subject = _subject_value(subject_token)

            def ask(actor: str) -> TokenResponse:
                request = exchange_request(
                    metadata.token_endpoint,
                    subject_token=subject,
                    actor_token=actor,
                    resource=chosen,
                    scope=scope,
                    dpop=self._signer(key),
                )
                return parse_token_response(self._send(request), "the token endpoint")

            try:
                try:
                    response = ask(self._authfi_bearer())
                except OAuthError as error:
                    # The agent's own token may have been ended (a Stop, since released): renew it and ask once more.
                    # Not when the person's sign-in has ended: a new agent token changes nothing there.
                    if error.code != "invalid_grant" or _sign_in_ended(error) is not error:
                        raise
                    response = ask(self._tokens.get("", lambda: self._mint(None), refresh=True).access_token.reveal())
            except OAuthError as error:
                ended = _sign_in_ended(error)
                if ended is error:
                    raise
                raise ended from error
            held = _dpop.bound_key(response, key)
            if bind:
                _require_bound(held)
            return response, held

        first, held = mint()
        delegated = DelegatedToken(
            response=first,
            key=held,
            via="exchange",
            agent_id=self.agent_id,
            destinations=destinations,
            renew=mint,
            refresh_skew=self.refresh_skew,
            time=self._clock.time,
            project=self.project,
            steps_of=self,
        )
        self._log.info("agent %s now acts for a person (token exchange)", self.agent_id)
        return delegated

    # --- tasks ---------------------------------------------------------------------------------------

    def request_task(
        self,
        template: str,
        *,
        subject_token: TokenSource | Secret,
        params: Mapping[str, Any] | None = None,
        ttl_seconds: int | None = None,
    ) -> Task | TaskPending:
        """Ask for a task: a person's authority for one piece of work, bounded by a template of the project's.

        ``subject_token`` is the person's token from an app linked to this agent (their session, a
        :class:`~authfi.TokenSource`, or their access token as a :class:`~authfi.Secret`). The answer is
        the :class:`~authfi.Task`, or a :class:`~authfi.TaskPending` when the person must approve first:
        show them ``approval_url`` and wait with :meth:`await_task`. A task is one level deep: this is refused
        inside one.
        """
        refuse_nested()
        metadata = self.project.metadata()
        key = self._task_key(metadata)
        request = task_request(
            metadata.token_endpoint,
            subject_token=_subject_value(subject_token),
            actor_assertion=self._task_actor(key),
            template=template,
            params=params,
            ttl_seconds=ttl_seconds,
            resource=None,
            dpop=_dpop.signer(key, self._clock.time),
            actor_token_type=self._task_actor_type,
        )
        started = parse_task_start(self._send(request))
        if isinstance(started, TaskPending):
            return self._pending_task(started)
        task = Task(self, started, self._task_root(started, key), self._clock.time)
        self._log.info("agent %s holds task %s", self.agent_id, task.mandate_id)
        return task

    def await_task(self, pending: TaskPending, *, timeout: float = 300.0, poll_interval: float | None = None) -> Task:
        """Wait for the person's decision on a task, then return it.

        As :meth:`await_user_token`: :class:`~authfi.ConsentDenied` when they refuse,
        :class:`~authfi.ConsentExpired` when it ran out, :class:`~authfi.WaitTimeout` when ``timeout``
        passes first (the request stays open, and waiting again continues it).
        """
        refuse_nested()
        metadata = self.project.metadata()
        key = self._task_key(metadata)
        flow = ciba_poll_flow(
            metadata.token_endpoint,
            self._auth,
            auth_req_id=pending.auth_req_id,
            interval=_ciba_interval(pending.interval, poll_interval),
            wait_deadline=self._clock.monotonic() + timeout,
            request_deadline=math.inf,
            now=self._clock.monotonic,
            resource=None,
            dpop=_dpop.signer(key, self._clock.time),
        )
        response = self.project._transport.run(flow)  # pyright: ignore[reportPrivateUsage]
        task = Task(self, response, self._task_root(response, key), self._clock.time)
        self._log.info("agent %s holds task %s", self.agent_id, task.mandate_id)
        return task

    def run_key_thumbprint(self) -> str:
        """The thumbprint of this process's run key: what a sender hands a task over to (:meth:`Task.hand_over`).

        The public half only. The key itself is made once in this process, stays in its memory, and is never
        written, logged or sent.
        """
        return self._task_key(self.project.metadata()).thumbprint

    def take_over(self, handover: Handover | str) -> Task:
        """Hold a task another process handed over, under this process's run key.

        ``handover`` is what the sender's :meth:`Task.hand_over` made, or the text of its ``to_wire()``. The
        platform renews the task's root for this key on the sender's signed key move, and from then on refuses the
        sender's root. A refusal is a :class:`~authfi.TakeOverRefused` (see its subclasses). A task is one level
        deep: this is refused inside one.
        """
        refuse_nested()
        handed = Handover.from_wire(handover) if isinstance(handover, str) else handover
        metadata = self.project.metadata()
        key = self._task_key(metadata)
        request = self._take_over_request(handed, key, metadata.token_endpoint)
        response = parse_take_over(self._send(request))
        return Task(self, response, self._taken_over(handed, response, key), self._clock.time)

    def task(
        self,
        template: str,
        *,
        subject_token: TokenSource | Secret,
        params: Mapping[str, Any] | None = None,
        ttl_seconds: int | None = None,
        timeout: float = 300.0,
    ) -> Task:
        """A task, waiting for the person's approval when it needs one. Use it as ``with agent.task(...) as task:``.

        The task is a credential: give it to an adapter in place of the agent (``LangGraphIntegration(task)``),
        or take ``task.gateway()``. Leaving the ``with`` forgets it.
        """
        started = self.request_task(template, subject_token=subject_token, params=params, ttl_seconds=ttl_seconds)
        if isinstance(started, TaskPending):
            return self.await_task(started, timeout=timeout)
        return started

    @property
    def cloud(self) -> CloudAccess:
        """Short-lived cloud credentials through the gateway: ``agent.cloud.credentials(account, role)``."""
        return self._gateway.cloud

    # --- the gateways --------------------------------------------------------------------------------

    def gateway(self) -> Gateway:
        """The AuthFI doors (MCP tools and cloud credentials, LLM models) with this agent's own tokens.

        A token is for one door: the ``<issuer>/gateway/mcp`` one goes to tools and cloud credentials, a second one,
        requested with ``resource=<issuer>/gateway/llm`` and bound to the same key, goes to model calls.

        One per agent: every call returns the same object, so its HTTP clients are made once and
        closed with the project.
        """
        return self._gateway

    # --- the action gate -----------------------------------------------------------------------------

    def transaction_token(
        self,
        action: str,
        *,
        resource: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> TransactionToken:
        """Freeze ``action`` (with ``resource`` and ``context``) for 60 seconds, for the gate to decide.

        Constraints are checked before the token is made, so an action over a limit never gets one.
        This is AuthFI's own action gate, named after the IETF Transaction Tokens draft without
        following it.
        """
        url = transaction_token_url(self.project.resolve_api_origin())
        response = self._send_own(
            "POST",
            url,
            lambda credential: transaction_token_request(
                url, credential, action=action, resource=resource, context=context
            ),
        )
        token, txn, expires_in = parse_transaction_token(response)
        expires_at = datetime.fromtimestamp(self._clock.time() + expires_in, UTC)
        return TransactionToken(token, txn, action, resource, dict(context or {}), expires_at)

    def authorize_action(self, txn: TransactionToken) -> ActionDecision:
        """The gate's decision on a frozen action: ``allow``, ``deny`` or ``approval_required``."""
        request = authorize_request(
            self._agent_endpoints().authorize,
            self.project.resolve_api_origin(),
            agent_id=self.agent_id,
            transaction_token=txn.token,
            action=txn.action,
            resource=txn.resource,
            context=txn.context,
            dpop=self._frozen_proof(self._current(None), txn),
        )
        decision, approval_id, reason = parse_action_decision(self._send(request))
        self._log.info("the gate decided %s for agent %s: %s", txn.action, self.agent_id, decision)
        return ActionDecision(decision, approval_id, reason)

    # --- approvals -----------------------------------------------------------------------------------

    def _agent_endpoints(self) -> AgentEndpoints:
        def fetch() -> tuple[AgentEndpoints, float]:
            request = HttpRequest(
                "GET",
                self.project.issuer + "/.well-known/agent-configuration",
                what="the agent configuration",
                headers={"Accept": "application/json"},
                retry=Retry.SAFE,
                max_bytes=DOCUMENT_LIMIT,
            )
            response = self._send(request)
            if response.status == 404:
                return AgentEndpoints(None, None, None), ttl_from_headers(None)
            if response.status != 200:
                raise DiscoveryError(f"the agent configuration answered HTTP {response.status}", status=response.status)
            doc = response.json_object()
            return parse_agent_configuration(self.project.issuer, doc), ttl_from_headers(
                response.header("Cache-Control")
            )

        return self._endpoints.get("endpoints", fetch)

    def request_approval(
        self,
        action: str,
        *,
        context: Mapping[str, Any] | None = None,
        expires_in: int = 300,
    ) -> Approval:
        """Ask a person to approve one ``action``. No token results; wait with :meth:`wait_for_approval`."""
        endpoint = self._agent_endpoints().request_approval
        if endpoint is None:
            raise NotSupportedError("agent_approval", "This AuthFI project does not offer approvals to agents.")
        present = self._presenter()
        request = approval_request(
            endpoint,
            agent_id=self.agent_id,
            sign=None if present is not None else self._assertion,
            audience=self.project.issuer,
            action=action,
            context=context,
            expires_in=expires_in,
            present=present,
        )
        with self._explaining():
            approval = Approval.of(parse_approval(self._send_presented(request, present), reading=False))
        self._log.info("agent %s asked for approval %s", self.agent_id, approval.approval_id)
        return approval

    def approval(self, approval_id: str) -> Approval:
        """The current state of an approval this agent raised."""
        template = self._agent_endpoints().approval
        if template is None:
            raise NotSupportedError(
                "agent_approval_status", "This AuthFI project does not offer approval status to agents."
            )
        url = approval_url(template, approval_id)
        response = self._send_own("GET", url, lambda credential: read_approval_request(url, credential))
        return Approval.of(parse_approval(response, reading=True, asked=approval_id))

    def wait_for_approval(
        self, approval_id: str, *, timeout: float = 300.0, poll_interval: float = _APPROVAL_POLL
    ) -> Approval:
        """Poll :meth:`approval` every ``poll_interval`` seconds until a person decides.

        Returns the approval whatever they decided (``approved``, ``denied`` or ``expired``). When
        ``timeout`` passes first it raises :class:`WaitTimeout` carrying the approval's id; the
        approval stays open, and waiting on it again continues.
        """
        _check_poll(poll_interval)
        deadline = self._clock.monotonic() + timeout
        while True:
            current = self.approval(approval_id)
            if current.decided:
                return current
            if self._clock.monotonic() + poll_interval > deadline:
                raise _approval_wait_timeout(approval_id)
            self._clock.sleep(poll_interval)


class AsyncAgentAuth(FrameworkCredential, _AgentBase, AsyncTokenSource):
    """An AI agent, for asyncio code. Make it with :meth:`authfi.AsyncAuthFI.agent`. See :class:`AgentAuth`."""

    def __init__(
        self,
        project: AsyncAuthFI,
        agent_id: str,
        key: Signer,
        *,
        resource: str | None = None,
        refresh_skew: float = 60.0,
        dpop: bool = True,
    ) -> None:
        super().__init__(project, agent_id, key, resource=resource, send_to=(), refresh_skew=refresh_skew, dpop=dpop)
        self.project = project
        self._tokens: AsyncCache[_Minted] = AsyncCache(project.clock, max_entries=32)
        self._endpoints: AsyncCache[AgentEndpoints] = AsyncCache(project.clock, max_entries=1)
        self._gateway = AsyncGateway(project, self, llm=self.for_resource(project.issuer + "/gateway/llm"))

    async def _send(self, request: HttpRequest) -> HttpResponse:
        return await self.project._transport.send(request)  # pyright: ignore[reportPrivateUsage]

    async def _presenter(self) -> Presenter | None:
        """See :meth:`AgentAuth._presenter`."""
        return None

    async def _ciba_prepare(self) -> Callable[[], Flow[Any]] | None:
        """See :meth:`AgentAuth._ciba_prepare`."""
        return None

    async def _send_presented(self, request: HttpRequest, present: Presenter | None) -> HttpResponse:
        """See :meth:`AgentAuth._send_presented`."""
        response = await self._send(request)
        if present is not None and _dpop.learn_nonce(
            request.url, response.status, response.header("WWW-Authenticate"), response.header(_dpop.NONCE_HEADER)
        ):
            response = await self._send(request)
        return response

    async def _mint(self, resource: str | None) -> tuple[_Minted, float]:
        metadata = await self.project.metadata()
        _check_agent_grant(metadata, self.key)
        key = self._proof_key(metadata, resource)
        request = client_credentials_request(
            metadata.token_endpoint, self._auth, resource=resource, dpop=self._signer(key)
        )
        response = parse_token_response(await self._send(request), "the token endpoint")
        held = _dpop.bound_key(response, key)
        self._log.debug("minted a %s token for agent %s", "DPoP-bound" if held else "Bearer", self.agent_id)
        return self._minted(response, held)

    async def _own(self, resource: str | None, force: bool) -> _Minted:
        chosen = self._resource(resource)
        return await self._current(chosen, force)

    async def _current(self, chosen: str | None, force: bool = False) -> _Minted:
        """The token for ``chosen``; one not yet expired while the platform cannot answer, but not after a refusal."""
        try:
            return await self._tokens.get(chosen or "", lambda: self._mint(chosen), refresh=force)
        except AuthFIError as error:
            kept = None if force else self._tokens.last(chosen or "")
            if kept is None or not token_still_serves(error) or self._clock.time() >= kept.expires_at:
                raise
            return kept

    async def _send_own(self, method: str, url: str, build: Callable[[Mapping[str, str]], HttpRequest]) -> HttpResponse:
        """See :meth:`AgentAuth._send_own`."""
        minted = await self._current(None)
        response = await self._send(build(self._bearing(minted, method, url, self._project_ref.authfi_origins)))
        if minted.key is not None and _dpop.learn_nonce(
            url, response.status, response.header("WWW-Authenticate"), response.header("DPoP-Nonce")
        ):
            response = await self._send(build(self._bearing(minted, method, url, self._project_ref.authfi_origins)))
        return response

    async def _authfi_bearer(self) -> str:
        """See :meth:`AgentAuth._authfi_bearer`."""
        return (await self._current(None)).access_token.reveal()

    async def token(self, *, resource: str | None = None, force: bool = False) -> str:
        """See :meth:`AgentAuth.token`."""
        return (await self._own(resource, force)).access_token.reveal()

    async def headers(self, method: str, url: str) -> dict[str, str]:
        """See :meth:`AgentAuth.headers`."""
        check_destination(url, self.send_to)  # before a token is minted for nowhere
        return self._bearing(await self._own(None, False), method, url)

    def bound_key(self) -> _dpop.DPoPKey | None:
        """The key of the headers last made, or ``None`` for a Bearer token."""
        return self._last_key

    async def retry_headers(
        self, method: str, url: str, status: int, www_authenticate: str | None, nonce: str | None
    ) -> dict[str, str] | None:
        """The one retry a server nonce asks for."""
        if self.bound_key() is not None and _dpop.learn_nonce(url, status, www_authenticate, nonce):
            return await self.headers(method, url)
        return None

    async def capabilities(self, *, resource: str | None = None) -> frozenset[str]:
        """See :meth:`AgentAuth.capabilities`."""
        return (await self._own(resource, False)).capabilities

    def for_resource(self, resource: str, *, send_to: Sequence[str] = ()) -> AsyncTokenSource:
        """See :meth:`AgentAuth.for_resource`."""
        if not resource or not resource.strip():
            raise ConfigurationError("resource is required")
        return _AsyncAgentResource(self, resource.strip(), self._check_destination_args(resource.strip(), send_to))

    async def request_user_token(
        self,
        login_hint: str,
        *,
        binding_message: str,
        scope: Sequence[str] | None = None,
        expires_in: int | None = None,
    ) -> CibaRequest:
        """See :meth:`AgentAuth.request_user_token`."""
        metadata = await self.project.metadata()
        endpoint = _ciba_endpoint(metadata)
        present = await self._presenter()
        request = ciba_start_request(
            endpoint,
            self._auth,
            metadata.token_endpoint,
            login_hint=login_hint,
            binding_message=binding_message,
            scope=scope,
            expires_in=expires_in,
            present=present,
        )
        with self._explaining():
            start = parse_ciba_start(await self._send_presented(request, present))
        self._log.info("agent %s asked a person to approve acting for them", self.agent_id)
        return self._ciba_request(start, self._clock.monotonic())

    async def await_user_token(
        self,
        request: CibaRequest,
        *,
        timeout: float = 300.0,
        poll_interval: float | None = None,
        resource: str | None = None,
        send_to: Sequence[str] = (),
    ) -> AsyncDelegatedToken:
        """See :meth:`AgentAuth.await_user_token`. Cancel the task to stop waiting."""
        chosen = self._resource(resource)
        destinations = self._check_destination_args(chosen, send_to)
        metadata = await self.project.metadata()
        key = self._ciba_key(metadata, chosen)
        flow = ciba_poll_flow(
            metadata.token_endpoint,
            self._auth,
            auth_req_id=request.auth_req_id,
            interval=_ciba_interval(request.interval, poll_interval),
            wait_deadline=self._clock.monotonic() + timeout,
            request_deadline=request.deadline,
            now=self._clock.monotonic,
            resource=chosen,
            dpop=self._signer(key),
            prepare=await self._ciba_prepare(),
        )
        with self._explaining():
            response = await self.project._transport.run(flow)  # pyright: ignore[reportPrivateUsage]
        self._log.info("agent %s now acts for a person (CIBA)", self.agent_id)
        return AsyncDelegatedToken(
            response=response,
            via="ciba",
            agent_id=self.agent_id,
            destinations=destinations,
            renew=None,
            refresh_skew=self.refresh_skew,
            time=self._clock.time,
            project=self.project,
            steps_of=self,
            key=_dpop.bound_key(response, key),
        )

    async def token_as_user(
        self,
        login_hint: str,
        *,
        binding_message: str,
        scope: Sequence[str] | None = None,
        expires_in: int | None = None,
        timeout: float = 300.0,
        poll_interval: float | None = None,
        resource: str | None = None,
        send_to: Sequence[str] = (),
    ) -> AsyncDelegatedToken:
        """See :meth:`AgentAuth.token_as_user`."""
        request = await self.request_user_token(
            login_hint, binding_message=binding_message, scope=scope, expires_in=expires_in
        )
        return await self.await_user_token(
            request, timeout=timeout, poll_interval=poll_interval, resource=resource, send_to=send_to
        )

    async def exchange(
        self,
        subject_token: AsyncTokenSource | Secret,
        *,
        resource: str | None = None,
        scope: Sequence[str] | None = None,
        send_to: Sequence[str] = (),
        bind: bool = False,
    ) -> AsyncDelegatedToken:
        """See :meth:`AgentAuth.exchange`."""
        chosen = self._resource(resource)
        destinations = self._check_destination_args(chosen, send_to)
        metadata = await self.project.metadata()
        _exchange_supported(metadata)
        key = self._proof_key(metadata, chosen, bind=bind)

        async def mint() -> tuple[TokenResponse, _dpop.DPoPKey | None]:
            if isinstance(subject_token, Secret):
                if not _secret_alive(subject_token, self._clock.time()):
                    raise ConsentExpired("expired_token", "the person's own token has expired; they must sign in again")
                subject = subject_token.reveal()
            elif isinstance(subject_token, AsyncTokenSource):  # pyright: ignore[reportUnnecessaryIsInstance]
                subject = await subject_token.token()
            else:
                raise ConfigurationError("subject_token must be an AsyncTokenSource or a Secret, never a plain string")

            async def ask(actor: str) -> TokenResponse:
                request = exchange_request(
                    metadata.token_endpoint,
                    subject_token=subject,
                    actor_token=actor,
                    resource=chosen,
                    scope=scope,
                    dpop=self._signer(key),
                )
                return parse_token_response(await self._send(request), "the token endpoint")

            try:
                try:
                    response = await ask(await self._authfi_bearer())
                except OAuthError as error:
                    # The agent's own token may have been ended (a Stop, since released): renew it and ask once more.
                    # Not when the person's sign-in has ended: a new agent token changes nothing there.
                    if error.code != "invalid_grant" or _sign_in_ended(error) is not error:
                        raise
                    renewed = await self._tokens.get("", lambda: self._mint(None), refresh=True)
                    response = await ask(renewed.access_token.reveal())
            except OAuthError as error:
                ended = _sign_in_ended(error)
                if ended is error:
                    raise
                raise ended from error
            held = _dpop.bound_key(response, key)
            if bind:
                _require_bound(held)
            return response, held

        first, held = await mint()
        delegated = AsyncDelegatedToken(
            response=first,
            key=held,
            via="exchange",
            agent_id=self.agent_id,
            destinations=destinations,
            renew=mint,
            refresh_skew=self.refresh_skew,
            time=self._clock.time,
            project=self.project,
            steps_of=self,
        )
        self._log.info("agent %s now acts for a person (token exchange)", self.agent_id)
        return delegated

    # --- tasks ---------------------------------------------------------------------------------------

    async def _task_actor_for(self, key: _dpop.DPoPKey) -> Callable[[str], str]:
        """The actor of a task's start, made where a credential has to be awaited first."""
        return self._task_actor(key)

    async def request_task(
        self,
        template: str,
        *,
        subject_token: AsyncTokenSource | Secret,
        params: Mapping[str, Any] | None = None,
        ttl_seconds: int | None = None,
    ) -> AsyncTask | TaskPending:
        """Ask for a task: a person's authority for one piece of work, bounded by a template of the project's.

        ``subject_token`` is the person's token from an app linked to this agent (their session, a
        :class:`~authfi.TokenSource`, or their access token as a :class:`~authfi.Secret`). The answer is
        the :class:`~authfi.AsyncTask`, or a :class:`~authfi.TaskPending` when the person must approve first:
        show them ``approval_url`` and wait with :meth:`await_task`. A task is one level deep: this is refused
        inside one.
        """
        refuse_nested()
        metadata = await self.project.metadata()
        key = self._task_key(metadata)
        request = task_request(
            metadata.token_endpoint,
            subject_token=await _async_subject_value(subject_token),
            actor_assertion=await self._task_actor_for(key),
            template=template,
            params=params,
            ttl_seconds=ttl_seconds,
            resource=None,
            dpop=_dpop.signer(key, self._clock.time),
            actor_token_type=self._task_actor_type,
        )
        started = parse_task_start(await self._send(request))
        if isinstance(started, TaskPending):
            return self._pending_task(started)
        task = AsyncTask(self, started, self._task_root(started, key), self._clock.time)
        self._log.info("agent %s holds task %s", self.agent_id, task.mandate_id)
        return task

    async def await_task(
        self, pending: TaskPending, *, timeout: float = 300.0, poll_interval: float | None = None
    ) -> AsyncTask:
        """Wait for the person's decision on a task, then return it.

        As :meth:`await_user_token`: :class:`~authfi.ConsentDenied` when they refuse,
        :class:`~authfi.ConsentExpired` when it ran out, :class:`~authfi.WaitTimeout` when ``timeout``
        passes first (the request stays open, and waiting again continues it).
        """
        refuse_nested()
        metadata = await self.project.metadata()
        key = self._task_key(metadata)
        flow = ciba_poll_flow(
            metadata.token_endpoint,
            self._auth,
            auth_req_id=pending.auth_req_id,
            interval=_ciba_interval(pending.interval, poll_interval),
            wait_deadline=self._clock.monotonic() + timeout,
            request_deadline=math.inf,
            now=self._clock.monotonic,
            resource=None,
            dpop=_dpop.signer(key, self._clock.time),
        )
        response = await self.project._transport.run(flow)  # pyright: ignore[reportPrivateUsage]
        task = AsyncTask(self, response, self._task_root(response, key), self._clock.time)
        self._log.info("agent %s holds task %s", self.agent_id, task.mandate_id)
        return task

    async def run_key_thumbprint(self) -> str:
        """See :meth:`AgentAuth.run_key_thumbprint`."""
        return self._task_key(await self.project.metadata()).thumbprint

    async def take_over(self, handover: Handover | str) -> AsyncTask:
        """See :meth:`AgentAuth.take_over`."""
        refuse_nested()
        handed = Handover.from_wire(handover) if isinstance(handover, str) else handover
        metadata = await self.project.metadata()
        key = self._task_key(metadata)
        request = self._take_over_request(handed, key, metadata.token_endpoint)
        response = parse_take_over(await self._send(request))
        return AsyncTask(self, response, self._taken_over(handed, response, key), self._clock.time)

    async def task(
        self,
        template: str,
        *,
        subject_token: AsyncTokenSource | Secret,
        params: Mapping[str, Any] | None = None,
        ttl_seconds: int | None = None,
        timeout: float = 300.0,
    ) -> AsyncTask:
        """A task, waiting for the person's approval when it needs one. Use it as ``with agent.task(...) as task:``.

        The task is a credential: give it to an adapter in place of the agent (``LangGraphIntegration(task)``),
        or take ``task.gateway()``. Leaving the ``with`` forgets it.
        """
        started = await self.request_task(template, subject_token=subject_token, params=params, ttl_seconds=ttl_seconds)
        if isinstance(started, TaskPending):
            return await self.await_task(started, timeout=timeout)
        return started

    @property
    def cloud(self) -> AsyncCloudAccess:
        """Short-lived cloud credentials through the gateway: ``agent.cloud.credentials(account, role)``."""
        return self._gateway.cloud

    def gateway(self) -> AsyncGateway:
        """See :meth:`AgentAuth.gateway`."""
        return self._gateway

    async def transaction_token(
        self,
        action: str,
        *,
        resource: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> TransactionToken:
        """See :meth:`AgentAuth.transaction_token`."""
        url = transaction_token_url(await self.project.resolve_api_origin())
        response = await self._send_own(
            "POST",
            url,
            lambda credential: transaction_token_request(
                url, credential, action=action, resource=resource, context=context
            ),
        )
        token, txn, expires_in = parse_transaction_token(response)
        expires_at = datetime.fromtimestamp(self._clock.time() + expires_in, UTC)
        return TransactionToken(token, txn, action, resource, dict(context or {}), expires_at)

    async def authorize_action(self, txn: TransactionToken) -> ActionDecision:
        """See :meth:`AgentAuth.authorize_action`."""
        request = authorize_request(
            (await self._agent_endpoints()).authorize,
            await self.project.resolve_api_origin(),
            agent_id=self.agent_id,
            transaction_token=txn.token,
            action=txn.action,
            resource=txn.resource,
            context=txn.context,
            dpop=self._frozen_proof(await self._current(None), txn),
        )
        decision, approval_id, reason = parse_action_decision(await self._send(request))
        self._log.info("the gate decided %s for agent %s: %s", txn.action, self.agent_id, decision)
        return ActionDecision(decision, approval_id, reason)

    async def _agent_endpoints(self) -> AgentEndpoints:
        async def fetch() -> tuple[AgentEndpoints, float]:
            request = HttpRequest(
                "GET",
                self.project.issuer + "/.well-known/agent-configuration",
                what="the agent configuration",
                headers={"Accept": "application/json"},
                retry=Retry.SAFE,
                max_bytes=DOCUMENT_LIMIT,
            )
            response = await self._send(request)
            if response.status == 404:
                return AgentEndpoints(None, None, None), ttl_from_headers(None)
            if response.status != 200:
                raise DiscoveryError(f"the agent configuration answered HTTP {response.status}", status=response.status)
            doc = response.json_object()
            return parse_agent_configuration(self.project.issuer, doc), ttl_from_headers(
                response.header("Cache-Control")
            )

        return await self._endpoints.get("endpoints", fetch)

    async def request_approval(
        self,
        action: str,
        *,
        context: Mapping[str, Any] | None = None,
        expires_in: int = 300,
    ) -> Approval:
        """See :meth:`AgentAuth.request_approval`."""
        endpoint = (await self._agent_endpoints()).request_approval
        if endpoint is None:
            raise NotSupportedError("agent_approval", "This AuthFI project does not offer approvals to agents.")
        present = await self._presenter()
        request = approval_request(
            endpoint,
            agent_id=self.agent_id,
            sign=None if present is not None else self._assertion,
            audience=self.project.issuer,
            action=action,
            context=context,
            expires_in=expires_in,
            present=present,
        )
        with self._explaining():
            approval = Approval.of(parse_approval(await self._send_presented(request, present), reading=False))
        self._log.info("agent %s asked for approval %s", self.agent_id, approval.approval_id)
        return approval

    async def approval(self, approval_id: str) -> Approval:
        """See :meth:`AgentAuth.approval`."""
        template = (await self._agent_endpoints()).approval
        if template is None:
            raise NotSupportedError(
                "agent_approval_status", "This AuthFI project does not offer approval status to agents."
            )
        url = approval_url(template, approval_id)
        response = await self._send_own("GET", url, lambda credential: read_approval_request(url, credential))
        return Approval.of(parse_approval(response, reading=True, asked=approval_id))

    async def wait_for_approval(
        self, approval_id: str, *, timeout: float = 300.0, poll_interval: float = _APPROVAL_POLL
    ) -> Approval:
        """See :meth:`AgentAuth.wait_for_approval`. Cancel the task to stop waiting."""
        _check_poll(poll_interval)
        deadline = self._clock.monotonic() + timeout
        while True:
            current = await self.approval(approval_id)
            if current.decided:
                return current
            if self._clock.monotonic() + poll_interval > deadline:
                raise _approval_wait_timeout(approval_id)
            await self._clock.asleep(poll_interval)


class _AsyncAgentResource(AsyncTokenSource):
    """See :class:`_AgentResource`."""

    __slots__ = ("__weakref__", "_agent", "_destinations", "_resource")

    def __init__(self, agent: AsyncAgentAuth, resource: str, destinations: Destinations) -> None:
        self._agent = agent
        self._resource = resource
        self._destinations = destinations
        link_step_owner(self, agent)

    @property
    def send_to(self) -> tuple[str, ...]:
        """See :attr:`authfi.TokenSource.send_to`."""
        return self._destinations.origins

    async def token(self, *, force: bool = False) -> str:
        """The agent's token for this resource."""
        return await self._agent.token(resource=self._resource, force=force)

    async def headers(self, method: str, url: str) -> dict[str, str]:
        """See :meth:`_AgentResource.headers`."""
        check_destination(url, self.send_to)
        minted = await self._agent._own(self._resource, False)  # pyright: ignore[reportPrivateUsage]
        return self._agent._bearing(minted, method, url, self.send_to)  # pyright: ignore[reportPrivateUsage]

    async def retry_headers(
        self, method: str, url: str, status: int, www_authenticate: str | None, nonce: str | None
    ) -> dict[str, str] | None:
        """The one retry a server nonce asks for."""
        if _dpop.learn_nonce(url, status, www_authenticate, nonce):
            return await self.headers(method, url)
        return None

    async def mint_uncached(self) -> _Minted:
        """See :meth:`_AgentResource.mint_uncached`."""
        return (await self._agent._mint(self._resource))[0]  # pyright: ignore[reportPrivateUsage]

    def headers_with(self, minted: _Minted, method: str, url: str) -> dict[str, str]:
        """See :meth:`_AgentResource.headers_with`."""
        check_destination(url, self.send_to)
        return self._agent._bearing(minted, method, url, self.send_to)  # pyright: ignore[reportPrivateUsage]

    def __repr__(self) -> str:
        return f"AsyncAgentAuth.for_resource({self._resource!r})"
