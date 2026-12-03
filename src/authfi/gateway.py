"""The AuthFI gateways, read the same way by every framework adapter.

``<issuer>/mcp`` is the MCP gateway (governed tools) and ``<issuer>/llm`` is the AI gateway (model calls).
Each door takes only a token minted for it, so a :class:`Gateway` holds two tokens on one key (one run): the
credential's own for ``/mcp`` and a second, requested with ``resource=<issuer>/llm``, for ``/llm``. It gives
them to any HTTP client that talks to the gateways, each to its own door and never to the other, reads what
the gateway answered (:class:`ToolOutcome`), and asks for cloud credentials::

    gateway = agent.gateway()
    client = gateway.http_client()                 # the current token on every request; no redirects
    outcome = gateway.read_result(call_result)     # allowed, refused or approval_required

A refused tool call and a held one are tool results, not exceptions: the framework hands them to
the model as the tool's answer. Only the token itself being refused (HTTP 401) is an exception,
:class:`~authfi.GatewayTokenRefused`, and it ends the run.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, cast, overload
from urllib.parse import urlsplit

import httpx

from authfi import _dpop
from authfi._decision_span import record_decision
from authfi._log import warn_once
from authfi._protocol.gateway import (
    APPROVAL_ARGUMENT,
    HOLD_MESSAGE,
    OTHER_RUN_REFUSAL,
    CloudCredential,
    CloudHandle,
    ToolAllowed,
    ToolApprovalRequired,
    ToolOutcome,
    ToolRefused,
    cloud_issue_request,
    cloud_redeem_request,
    cloud_redeem_url,
    governance_of,
    parse_cloud_handle,
    parse_cloud_secret,
    read_result,
    scope_of,
    strip_approval_argument,
    with_approval,
)
from authfi._protocol.http import HttpRequest
from authfi._protocol.ids import (
    IdempotencyLedger,
    inject_traceparent,
    request_id,
    step_traceparent,
    valid_traceparent,
)
from authfi._protocol.input_source import HEADER as INPUT_SOURCE_HEADER
from authfi._protocol.input_source import UNTRUSTED, is_model_request, request_is_untrusted
from authfi._transport import user_agent
from authfi.errors import ConfigurationError, GatewayTokenRefused, NotSupportedError, WaitTimeout
from authfi.tokens import AsyncTokenSource, TokenSource, door_auth

if TYPE_CHECKING:
    from authfi.client import AsyncAuthFI, AuthFI

__all__ = [
    "APPROVAL_ARGUMENT",
    "HOLD_MESSAGE",
    "OTHER_RUN_REFUSAL",
    "TOKEN_REFUSED_MESSAGE",
    "AsyncGateway",
    "CloudCredential",
    "CloudCredentialOutcome",
    "Gateway",
    "PendingApproval",
    "ToolAllowed",
    "ToolApprovalRequired",
    "ToolOutcome",
    "ToolRefused",
    "asked_for_nonce",
    "learn_nonce_from",
    "token_refusal",
]

ModelApi = Literal["anthropic", "openai"]

#: Where the AI gateway's model routes begin, under its own resource (``<issuer>/llm``).
MODEL_PATH_PREFIX = "/llm/v1/"

#: The JSON-RPC error an MCP client gets when the gateway refuses the token (see ``mcp_client_factory``).
TOKEN_REFUSED_RPC_CODE = -32001
#: Its message, which a framework that hands every MCP failure to the model as text carries along.
TOKEN_REFUSED_MESSAGE = "The AuthFI gateway refused this credential"
_REFUSAL_DATA = "authfi_refusal"


@dataclass(frozen=True, slots=True)
class PendingApproval:
    """A tool call the gateway holds until a person approves it: the one vocabulary every adapter uses.

    ``approval_id`` names the approval to resume the call with, ``tool`` is the gateway's tool name
    (``<server>__<tool>``) and ``args`` the call's arguments. An adapter subclasses it to add what its
    framework needs to find the call again.
    """

    approval_id: str
    tool: str
    args: dict[str, Any]


@dataclass(frozen=True, slots=True)
class CloudCredentialOutcome:
    """``issued`` with the ``credential``, or ``approval_required`` with the ``approval_id`` to retry with."""

    kind: Literal["issued", "approval_required"]
    credential: CloudCredential | None = None
    approval_id: str | None = None


def _refused_response(response: object) -> GatewayTokenRefused | None:
    # httpx and httpx2 responses alike: provider SDKs are built on either.
    if getattr(response, "status_code", None) != 401:
        return None
    try:
        url = str(getattr(getattr(response, "request", None), "url", "") or "")
    except RuntimeError:  # a response built without its request
        url = ""
    headers = getattr(response, "headers", None)
    get = getattr(headers, "get", None)
    challenge = get("www-authenticate") if callable(get) else None
    answer_id = get("x-request-id") if callable(get) else None
    return GatewayTokenRefused(
        url,
        challenge if isinstance(challenge, str) else None,
        request_id=answer_id if isinstance(answer_id, str) else None,
    )


def _refused_rpc_error(error: BaseException) -> GatewayTokenRefused | None:
    # The mcp 1.x SDK keeps the JSON-RPC error's data on ``error.error``; the 2.x SDK keeps it on the error itself.
    data = getattr(getattr(error, "error", None), "data", None)
    if not isinstance(data, Mapping):
        data = getattr(error, "data", None)
    if not isinstance(data, Mapping):
        return None
    detail = cast(Mapping[str, Any], data)
    if detail.get(_REFUSAL_DATA) != "gateway_token_refused":
        return None
    challenge, url = detail.get("www_authenticate"), detail.get("url")
    return GatewayTokenRefused(url if isinstance(url, str) else "", challenge if isinstance(challenge, str) else None)


def token_refusal(error: BaseException) -> GatewayTokenRefused | None:
    """The gateway's refusal of the token itself, found anywhere in ``error``'s chain or group."""
    seen: set[int] = set()
    stack: list[BaseException | None] = [error]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, GatewayTokenRefused):
            return current
        refused = _refused_response(getattr(current, "response", None)) or _refused_rpc_error(current)
        if refused is not None:
            return refused
        stack.extend(getattr(current, "exceptions", None) or ())
        stack.append(current.__cause__)
        stack.append(current.__context__)
    return None


def asked_for_nonce(error: BaseException) -> bool:
    """``True`` once ``error`` is the gateway asking for its DPoP nonce: it is learned, so send the call once more.

    For a client that cannot answer by itself (LiteLLM, given the proof in a header). A call the gateway
    refused for its token is not this: that is :func:`token_refusal`.
    """
    seen: set[int] = set()
    stack: list[BaseException | None] = [error]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        response = getattr(current, "response", None)
        headers = getattr(response, "headers", None)
        get = getattr(headers, "get", None)
        if callable(get) and getattr(response, "status_code", None) == 401:
            try:
                url = str(getattr(getattr(response, "request", None), "url", "") or "")
            except RuntimeError:  # a response built without its request
                url = ""
            challenge, nonce = get("www-authenticate"), get("dpop-nonce")
            if (
                url
                and isinstance(challenge, str)
                and isinstance(nonce, str)
                and _dpop.learn_nonce(url, 401, challenge, nonce)
            ):
                return True
        stack.extend(getattr(current, "exceptions", None) or ())
        stack.append(current.__cause__)
        stack.append(current.__context__)
    return False


def learn_nonce_from(response: object, url: str) -> bool:
    """Keep the nonce an httpx or httpx2 ``response`` asked for; ``True`` when it refused the call for want of one.

    For a client that makes the request itself and cannot send it again (CrewAI's transport interceptor): the
    next attempt, which the provider SDK's retry makes, then carries the nonce.
    """
    headers = getattr(response, "headers", None)
    get = getattr(headers, "get", None)
    status = getattr(response, "status_code", None)
    if not callable(get) or not isinstance(status, int):
        return False
    challenge, nonce = get("www-authenticate"), get("dpop-nonce")
    return _dpop.learn_nonce(
        url, status, challenge if isinstance(challenge, str) else None, nonce if isinstance(nonce, str) else None
    )


def _ignore(refused: GatewayTokenRefused | None) -> None:
    return None


def _proofless(headers: Mapping[str, str]) -> tuple[dict[str, str], Callable[[str, str, str | None], str] | None]:
    """``headers`` without their proof, and the signer that makes one per attempt (``None`` for a Bearer token)."""
    signer = getattr(headers, "signer", None)
    if signer is None:  # a credential of your own: its proof, if it made one, goes as it is
        return dict(headers), None
    return {k: v for k, v in headers.items() if k.lower() != "dpop"}, signer


#: Set on the answer a refused token was turned into: the call is still to be sent again, with its key.
_REFUSED_EXTENSION = "authfi_token_refused"
#: Statuses that leave a tool call open: the caller may send it again, and the attempt must carry the same key.
_OPEN_STATUSES = frozenset({401, 408, 425, 429})


class _RefusalAsJsonRpc:
    """An async transport that answers a 401 to a JSON-RPC request as that request's JSON-RPC error."""

    def __init__(
        self, package: ModuleType, inner: Any, seen: Callable[[GatewayTokenRefused | None], None] | None = None
    ) -> None:
        self._package = package
        self._inner = inner
        self._seen = seen or _ignore

    async def handle_async_request(self, request: Any) -> Any:
        response = await self._inner.handle_async_request(request)
        if response.status_code != 401:
            if response.status_code < 400:
                self._seen(None)
            return response
        challenge = response.headers.get("www-authenticate")
        if not request.extensions.get("authfi_nonce_asked") and _dpop.is_nonce_challenge_headers(
            401, challenge, response.headers.get("dpop-nonce")
        ):
            # The server wants its nonce in the proof: the credential's auth flow sends the call once more.
            request.extensions["authfi_nonce_asked"] = True
            return response
        self._seen(GatewayTokenRefused(str(request.url), challenge))
        if request.method != "POST":
            return response
        try:
            message = json.loads(request.content or b"null")
        except ValueError:
            message = None
        rid = cast(Mapping[str, Any], message).get("id") if isinstance(message, Mapping) else None
        if rid is None:
            return response
        await response.aclose()
        error = {
            "code": TOKEN_REFUSED_RPC_CODE,
            "message": TOKEN_REFUSED_MESSAGE,
            "data": {_REFUSAL_DATA: "gateway_token_refused", "url": str(request.url), "www_authenticate": challenge},
        }
        return self._package.Response(
            200,
            json={"jsonrpc": "2.0", "id": rid, "error": error},
            request=request,
            extensions={_REFUSED_EXTENSION: True},
        )

    async def __aenter__(self) -> _RefusalAsJsonRpc:
        await self._inner.__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._inner.__aexit__(*exc)

    async def aclose(self) -> None:
        await self._inner.aclose()


class CloudAccess:
    """Cloud credentials for the agent, on the gateway: ``agent.cloud.credentials("prod", "deployer")``."""

    def __init__(self, gateway: Gateway) -> None:
        self._gateway = gateway

    def credentials(
        self,
        account: str,
        role: str,
        duration: int = 900,
        *,
        session_policy: Mapping[str, Any] | None = None,
        approval_id: str | None = None,
    ) -> CloudCredentialOutcome:
        """:meth:`Gateway.cloud_credentials` with ``duration`` seconds (1 to 900) for ``role`` in ``account``."""
        return self._gateway.cloud_credentials(
            account, role, expires_in=duration, session_policy=session_policy, approval_id=approval_id
        )


class AsyncCloudAccess:
    """See :class:`CloudAccess`; for asyncio code."""

    def __init__(self, gateway: AsyncGateway) -> None:
        self._gateway = gateway

    async def credentials(
        self,
        account: str,
        role: str,
        duration: int = 900,
        *,
        session_policy: Mapping[str, Any] | None = None,
        approval_id: str | None = None,
    ) -> CloudCredentialOutcome:
        """See :meth:`CloudAccess.credentials`."""
        return await self._gateway.cloud_credentials(
            account, role, expires_in=duration, session_policy=session_policy, approval_id=approval_id
        )


class _GatewayBase:
    def __init__(self, project: AuthFI | AsyncAuthFI) -> None:
        self._project = project
        #: ``<issuer>/mcp``: the MCP gateway (governed tools), with the cloud credential secret door under it.
        self.mcp_url = project.issuer + "/mcp"
        self._mcp_path = urlsplit(self.mcp_url).path
        self._calls = IdempotencyLedger()
        #: ``<issuer>/llm``: the AI gateway (model calls), the resource of the model token.
        self.llm_url = project.issuer + "/llm"
        self._llm_path = urlsplit(self.llm_url).path

    def model_base_url(self, api: ModelApi) -> str:
        """The base URL to give a provider SDK: ``<issuer>/llm`` for Anthropic, ``<issuer>/llm/v1`` for OpenAI."""
        if api == "anthropic":
            return self.llm_url
        if api == "openai":
            return self.llm_url + "/v1"
        raise ConfigurationError(f"the AI gateway speaks the anthropic and openai APIs, not {api!r}")

    def _on_llm_door(self, path: str) -> bool:
        """Whether ``path`` is under the AI gateway's resource, so it takes the model token and nothing else."""
        return path == self._llm_path or path.startswith(self._llm_path + "/")

    def _no_llm_token(self) -> ConfigurationError:
        return ConfigurationError(
            f"{type(getattr(self, 'source', None)).__name__} cannot make a token for the AI gateway ({self.llm_url}), "
            "which refuses the token meant for the tool gateway. Use an agent or a machine client for model calls."
        )

    @staticmethod
    def scope_of(tool: object) -> str | None:
        """The grant object a tool from ``tools/list`` needs, or ``None`` for a tool with no AuthFI ``_meta``."""
        return scope_of(tool)

    @staticmethod
    def governance_of(tool: object) -> str | None:
        """The agent's advisory outlook for a tool from ``tools/list``; the gateway still decides each call.

        ``no_policy_restriction``, ``may_require_approval``, ``never_allowed``, or ``None``.
        """
        return governance_of(tool)

    @staticmethod
    def read_result(result: object) -> ToolOutcome:
        """What the gateway did with one tool call (see :class:`ToolOutcome`).

        The decision is also recorded as a child span of the current OpenTelemetry span, when there is one.
        """
        outcome = read_result(result)
        record_decision(outcome)
        return outcome

    @staticmethod
    def with_approval(arguments: Mapping[str, Any] | None, approval_id: str) -> dict[str, Any]:
        """``arguments`` with the approval a person gave, to send a held call again."""
        return with_approval(arguments, approval_id)

    def strip_approval_argument(self, arguments: Mapping[str, Any] | None) -> dict[str, Any]:
        """``arguments`` without a model-written approval id; logs when one was removed."""
        clean, stripped = strip_approval_argument(arguments)
        if stripped:
            self._project.logger.warning(
                "removed %s from a tool call's arguments: only the adapter adds an approval, on its resume",
                APPROVAL_ARGUMENT,
            )
        return clean

    def _user_agent(self) -> str:
        """The ``User-Agent``; a machine client's calls say so, which the gateway records as the caller's claim."""
        kind = getattr(getattr(self, "source", None), "credential_kind", "agent")
        return user_agent("authfi-credential/client-credentials" if kind == "client_credentials" else None)

    def _next_request_id(self) -> str:
        """``<run id>.<n>`` for a credential that has a run, else a fresh id for the call."""
        next_in_run = getattr(getattr(self, "source", None), "next_request_id", None)
        return cast(str, next_in_run()) if callable(next_in_run) else request_id()

    def _stamp(self, request: httpx.Request) -> None:
        self._warn_if_unproven(request)
        self._mark_input_source(request)
        if "x-request-id" not in request.headers:
            request.headers["X-Request-Id"] = self._next_request_id()
        self._idempotent(request)
        headers = dict(request.headers)
        carried = self._carried_traceparent(request)
        if carried is not None:
            headers.setdefault("traceparent", carried)
        inject_traceparent(headers, getattr(self, "source", None))
        if "traceparent" in headers and "traceparent" not in request.headers:
            request.headers["traceparent"] = headers["traceparent"]

    @staticmethod
    def _mark_input_source(request: httpx.Request) -> None:
        """Mark a model request that holds content which did not come from the person.

        That is tool output, fetched text or anything this code cannot tell. It only adds the header: the gateway lets
        code add taint and never remove it.
        """
        path = request.url.path
        if request.method != "POST" or not is_model_request(path) or INPUT_SOURCE_HEADER in request.headers:
            return
        try:
            body: bytes | None = request.content
        except httpx.RequestNotRead:  # a streamed body cannot be read here
            body = None
        if request_is_untrusted(path, body):
            request.headers[INPUT_SOURCE_HEADER] = UNTRUSTED

    def _stepped(self, request: HttpRequest) -> HttpRequest:
        """``request`` carrying the executing step's ``traceparent``; without a step the transport adds its own."""
        stepped = step_traceparent(getattr(self, "source", None))
        return replace(request, headers={**request.headers, "traceparent": stepped}) if stepped else request

    def _rpc_message(self, request: httpx.Request) -> Mapping[str, Any] | None:
        """The JSON-RPC message a POST to the MCP gateway carries, when the body can be read."""
        if request.method != "POST" or request.url.path != self._mcp_path:
            return None
        try:
            body: object = json.loads(request.content)
        except (httpx.RequestNotRead, ValueError):  # a streamed body, or not JSON
            return None
        return cast("Mapping[str, Any]", body) if isinstance(body, dict) else None

    def _carried_traceparent(self, request: httpx.Request) -> str | None:
        """The step an MCP request names in its ``_meta.traceparent``, which is the one that made the call.

        An MCP client sends a request from a background task that began with its session, so the step that is
        executing when the request leaves is the session's, not the call's. The MCP convention for trace context
        is ``params._meta.traceparent``, which the caller writes while its own step is current.
        """
        body = self._rpc_message(request)
        params = body.get("params") if body is not None else None
        meta = cast("Mapping[str, Any]", params).get("_meta") if isinstance(params, dict) else None
        return valid_traceparent(cast("Mapping[str, Any]", meta).get("traceparent")) if isinstance(meta, dict) else None

    def _idempotent(self, request: httpx.Request) -> None:
        """Give a ``tools/call`` its ``Idempotency-Key``: fresh for each logical call, the same on each attempt of it.

        The call is named by its session, JSON-RPC id, tool and arguments (without an approval id, which the
        adapter adds when it sends a held call again). A key the caller set is kept.
        """
        body = self._rpc_message(request)
        if body is None or body.get("method") != "tools/call":
            return
        params = body.get("params")
        fields: Mapping[str, Any] = cast("Mapping[str, Any]", params) if isinstance(params, dict) else {}
        arguments: object = fields.get("arguments")
        shown, _ = strip_approval_argument(
            cast("Mapping[str, Any]", arguments) if isinstance(arguments, dict) else None
        )
        digest = hashlib.sha256(json.dumps(shown, sort_keys=True, separators=(",", ":"), default=str).encode()).digest()
        call = (request.headers.get("mcp-session-id", ""), repr(body.get("id")), str(fields.get("name")), digest)
        request.extensions["authfi_call"] = call
        if "idempotency-key" not in request.headers:
            request.headers["Idempotency-Key"] = self._calls.key(call)

    def _answered(self, response: httpx.Response) -> None:
        """Forget the key of a call the platform answered, so a later call that looks the same is a new one."""
        call = response.request.extensions.get("authfi_call")
        if call is None or response.extensions.get(_REFUSED_EXTENSION):
            return
        if response.status_code not in _OPEN_STATUSES and response.status_code < 500:
            self._calls.done(call)

    def _warn_if_unproven(self, request: httpx.Request) -> None:
        """Say once that a model call has no DPoP proof, which the AI gateway refuses when its check enforces."""
        path = request.url.path
        if not path.startswith(MODEL_PATH_PREFIX) or "dpop" in request.headers:
            return
        warn_once(
            self._project.logger,
            ("model-call-unproven", self.llm_url),
            "a model call to %s carries a Bearer token and no DPoP proof; the AI gateway refuses such a call once its "
            "proof check (MCP_MODEL_PROOF_CHECK) is enforced, unless the workload is caged. Use a credential that is "
            "bound to this process's key (authfi.connect(), or agent(..., dpop=True)).",
            self.llm_url,
        )

    def _now(self) -> float:
        return self._project.clock.time()


class Gateway(_GatewayBase):
    """The gateways for one credential, in blocking code. Make it with ``agent.gateway()``."""

    def __init__(self, project: AuthFI, source: TokenSource) -> None:
        if not isinstance(source, TokenSource):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ConfigurationError("Gateway takes a TokenSource; for asyncio code use AsyncGateway")
        super().__init__(project)
        self.project = project
        self.source = source
        self._llm: TokenSource | bool | None = False
        self._clients: dict[str, Any] = {}
        #: Short-lived cloud credentials: ``gateway.cloud.credentials(account, role)``.
        self.cloud = CloudAccess(self)
        project._track(self)  # pyright: ignore[reportPrivateUsage]

    @property
    def llm_source(self) -> TokenSource:
        """The credential's token for ``<issuer>/llm``.

        Requested with that resource on the same key and cached apart from :attr:`source`'s. Raises
        :class:`~authfi.ConfigurationError` for a credential that cannot make one.
        """
        if self._llm is False:
            self._llm = self.source.for_llm(self.llm_url)
        if self._llm is None:
            raise self._no_llm_token()
        return cast(TokenSource, self._llm)

    def _source_for(self, path: str) -> TokenSource:
        """The credential whose token ``path`` takes: the model token under ``/llm``, the tool token anywhere else."""
        return self.llm_source if self._on_llm_door(path) else self.source

    def headers(self, method: str, url: str) -> dict[str, str]:
        """The headers that carry the right token to ``url``: the model token under ``/llm``, else the tool token."""
        return self._source_for(urlsplit(url).path).headers(method, url)

    @overload
    def http_client(self) -> httpx.Client: ...

    @overload
    def http_client(self, module: ModuleType) -> Any: ...

    def http_client(self, module: ModuleType | None = None) -> Any:
        """An HTTP client for the gateways: the credential per request, sent nowhere else, no redirects.

        ``module`` is the httpx package the caller needs: ``httpx`` by default, or ``httpx2`` for the
        newer provider SDKs. The client is made once per package and closed by ``AuthFI.close()``;
        do not close it yourself. A refused token is a 401 the caller's SDK reports; adapters turn it
        into :class:`~authfi.GatewayTokenRefused` (see :func:`token_refusal`).
        """
        package = module or httpx
        client = self._clients.get(package.__name__)
        if client is None:
            client = self.new_http_client(module=package)
            self._clients[package.__name__] = client
        return client

    def new_http_client(
        self,
        headers: Mapping[str, str] | None = None,
        timeout: Any = None,
        *,
        module: ModuleType | None = None,
    ) -> Any:
        """A new client the caller owns and closes, set up as :meth:`http_client`'s."""
        package = module or httpx

        def on_request(request: Any) -> None:
            self._stamp(request)

        def on_response(response: Any) -> None:
            self._answered(response)

        return package.Client(
            auth=door_auth(package, self.source, self._source_for),
            follow_redirects=False,
            timeout=timeout
            if timeout is not None
            else package.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0),
            headers={"User-Agent": self._user_agent(), **(headers or {})},
            event_hooks={"request": [on_request], "response": [on_response]},
        )

    def await_approval(self, approval_id: str, *, timeout: float = 300.0, poll_interval: float = 3.0) -> str:
        """Wait for a person to decide a held call's approval; the call is then sent again and the gateway decides.

        Polls the approval with the agent's own token (a token held for a person is refused by that route, so
        this needs the agent itself). Returns ``approved``, ``denied``, ``expired`` or ``cancelled`` once decided,
        or ``pending`` when ``timeout`` seconds pass first (the approval stays open). Raises
        :class:`~authfi.ApprovalUnavailable` at once when the agent's token is refused, the agent may not read
        approvals or the approval is unknown: waiting longer cannot help.
        """
        wait = getattr(self.source, "wait_for_approval", None)
        if not callable(wait):
            raise NotSupportedError(
                "approval_poll",
                "Polling an approval needs the agent's own credential: the route refuses a token held for a person.",
            )
        try:
            decided = cast("Any", wait)(approval_id, timeout=timeout, poll_interval=poll_interval)
        except WaitTimeout:
            return "pending"
        self.project.logger.info("approval %s is %s", approval_id, decided.status)
        return cast(str, decided.status)

    def cloud_credentials(
        self,
        account: str,
        role: str,
        *,
        expires_in: int = 900,
        session_policy: Mapping[str, Any] | None = None,
        approval_id: str | None = None,
    ) -> CloudCredentialOutcome:
        """Short-lived credentials for ``role`` in cloud ``account``, through the gateway.

        ``issued`` carries the credential; ``approval_required`` the approval to call again with,
        once a person has decided. A refusal raises :class:`~authfi.APIError` with the gateway's
        code. The platform caps ``expires_in``.
        """
        authorization, proof = _proofless(self.source.headers("POST", self.mcp_url))
        request = cloud_issue_request(
            self.mcp_url,
            authorization,
            account=account,
            role=role,
            expires_in=expires_in,
            session_policy=session_policy,
            approval_id=approval_id,
            dpop=proof,
        )
        transport = self.project._transport  # pyright: ignore[reportPrivateUsage]
        response = transport.send(self._stepped(request))
        if response.status == 401:
            raise GatewayTokenRefused(
                self.mcp_url, response.header("WWW-Authenticate"), request_id=response.answer_request_id
            )
        handle, held = parse_cloud_handle(response)
        if held is not None:
            self.project.logger.info("cloud credentials for %s wait for approval %s", role, held)
            return CloudCredentialOutcome("approval_required", approval_id=held)
        return CloudCredentialOutcome("issued", credential=self._redeem(handle))

    def _redeem(self, handle: CloudHandle | None) -> CloudCredential:
        """The secret of an issued handle, fetched once with the credential that was issued it."""
        if handle is None:  # pragma: no cover - parse_cloud_handle returns a handle or an approval
            raise ConfigurationError("no cloud credential handle to redeem")
        url = cloud_redeem_url(self.mcp_url, handle.credential_id)
        authorization, proof = _proofless(self.source.headers("POST", url))
        response = self.project._transport.send(  # pyright: ignore[reportPrivateUsage]
            self._stepped(cloud_redeem_request(url, authorization, proof))
        )
        if response.status == 401:
            raise GatewayTokenRefused(url, response.header("WWW-Authenticate"), request_id=response.answer_request_id)
        return parse_cloud_secret(response, handle, self._now())

    def close(self) -> None:
        """Close the HTTP clients this gateway made."""
        for client in self._clients.values():
            client.close()
        self._clients.clear()

    def __repr__(self) -> str:
        return f"Gateway({self.mcp_url!r}, {self.source!r})"


class AsyncGateway(_GatewayBase):
    """The gateways for one credential, in asyncio code. Make it with ``agent.gateway()``."""

    def __init__(self, project: AsyncAuthFI, source: AsyncTokenSource) -> None:
        if not isinstance(source, AsyncTokenSource):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ConfigurationError("AsyncGateway takes an AsyncTokenSource; for blocking code use Gateway")
        super().__init__(project)
        self.project = project
        self.source = source
        self._llm: AsyncTokenSource | bool | None = False
        #: The gateway's refusal of this credential, as an MCP client last saw it; ``None`` once it is
        #: accepted again. For frameworks that turn every tool failure into text for the model.
        self.token_refused: GatewayTokenRefused | None = None
        self._clients: dict[str, Any] = {}
        #: See :attr:`Gateway.cloud`.
        self.cloud = AsyncCloudAccess(self)
        project._track(self)  # pyright: ignore[reportPrivateUsage]

    async def await_approval(self, approval_id: str, *, timeout: float = 300.0, poll_interval: float = 3.0) -> str:
        """Wait for a person to decide a held call's approval; the call is then sent again and the gateway decides.

        Polls the approval with the agent's own token (a token held for a person is refused by that route, so
        this needs the agent itself). Returns ``approved``, ``denied``, ``expired`` or ``cancelled`` once decided,
        or ``pending`` when ``timeout`` seconds pass first (the approval stays open). Raises
        :class:`~authfi.ApprovalUnavailable` at once when the agent's token is refused, the agent may not read
        approvals or the approval is unknown: waiting longer cannot help.
        """
        wait = getattr(self.source, "wait_for_approval", None)
        if not callable(wait):
            raise NotSupportedError(
                "approval_poll",
                "Polling an approval needs the agent's own credential: the route refuses a token held for a person.",
            )
        try:
            decided = await cast("Any", wait)(approval_id, timeout=timeout, poll_interval=poll_interval)
        except WaitTimeout:
            return "pending"
        self.project.logger.info("approval %s is %s", approval_id, decided.status)
        return cast(str, decided.status)

    @property
    def llm_source(self) -> AsyncTokenSource:
        """See :attr:`Gateway.llm_source`."""
        if self._llm is False:
            self._llm = self.source.for_llm(self.llm_url)
        if self._llm is None:
            raise self._no_llm_token()
        return cast(AsyncTokenSource, self._llm)

    def _source_for(self, path: str) -> AsyncTokenSource:
        """See :meth:`Gateway._source_for`."""
        return self.llm_source if self._on_llm_door(path) else self.source

    async def headers(self, method: str, url: str) -> dict[str, str]:
        """See :meth:`Gateway.headers`."""
        return await self._source_for(urlsplit(url).path).headers(method, url)

    @overload
    def http_client(self) -> httpx.AsyncClient: ...

    @overload
    def http_client(self, module: ModuleType) -> Any: ...

    def http_client(self, module: ModuleType | None = None) -> Any:
        """See :meth:`Gateway.http_client`; closed by ``AsyncAuthFI.aclose()``."""
        package = module or httpx
        client = self._clients.get(package.__name__)
        if client is None:
            client = self.new_http_client(module=package)
            self._clients[package.__name__] = client
        return client

    def new_http_client(
        self,
        headers: Mapping[str, str] | None = None,
        timeout: Any = None,
        *,
        module: ModuleType | None = None,
    ) -> Any:
        """A new client the caller owns and closes, set up as :meth:`http_client`'s.

        It has the signature an MCP client factory takes (``headers``, ``timeout``), so
        ``functools.partial(gateway.new_http_client, module=httpx)`` is one.
        """
        return self._client(module or httpx, headers, timeout, None)

    def _client(self, package: ModuleType, headers: Mapping[str, str] | None, timeout: Any, transport: Any) -> Any:
        async def on_request(request: Any) -> None:
            self._stamp(request)

        async def on_response(response: Any) -> None:
            self._answered(response)

        return package.AsyncClient(
            auth=door_auth(package, self.source, self._source_for),
            follow_redirects=False,
            timeout=timeout
            if timeout is not None
            else package.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0),
            headers={"User-Agent": self._user_agent(), **(headers or {})},
            event_hooks={"request": [on_request], "response": [on_response]},
            transport=transport,
        )

    def _saw(self, refused: GatewayTokenRefused | None) -> None:
        self.token_refused = refused

    def mcp_client_factory(self, module: ModuleType | None = None) -> Callable[..., Any]:
        """An MCP client's HTTP client factory (``headers``, ``timeout``, ``auth``) for the MCP gateway.

        Each client is set up as :meth:`new_http_client`'s. MCP clients keep a session open and
        answer each request from a background task, where an HTTP 401 is logged and the request then
        waits for its timeout. So a 401 to a JSON-RPC request reaches the client as a JSON-RPC error
        instead, which :func:`token_refusal` reads as :class:`~authfi.GatewayTokenRefused`.
        ``auth`` is refused: the credential is this gateway's.
        """
        package = module or httpx

        def factory(headers: Mapping[str, str] | None = None, timeout: Any = None, auth: Any = None) -> Any:
            if auth is not None:
                raise ConfigurationError("the MCP gateway client carries the agent's credential; pass no auth")
            transport = _RefusalAsJsonRpc(package, package.AsyncHTTPTransport(), self._saw)
            return self._client(package, headers, timeout, transport)

        return factory

    async def cloud_credentials(
        self,
        account: str,
        role: str,
        *,
        expires_in: int = 900,
        session_policy: Mapping[str, Any] | None = None,
        approval_id: str | None = None,
    ) -> CloudCredentialOutcome:
        """See :meth:`Gateway.cloud_credentials`."""
        authorization, proof = _proofless(await self.source.headers("POST", self.mcp_url))
        request = cloud_issue_request(
            self.mcp_url,
            authorization,
            account=account,
            role=role,
            expires_in=expires_in,
            session_policy=session_policy,
            approval_id=approval_id,
            dpop=proof,
        )
        transport = self.project._transport  # pyright: ignore[reportPrivateUsage]
        response = await transport.send(self._stepped(request))
        if response.status == 401:
            raise GatewayTokenRefused(
                self.mcp_url, response.header("WWW-Authenticate"), request_id=response.answer_request_id
            )
        handle, held = parse_cloud_handle(response)
        if held is not None:
            self.project.logger.info("cloud credentials for %s wait for approval %s", role, held)
            return CloudCredentialOutcome("approval_required", approval_id=held)
        return CloudCredentialOutcome("issued", credential=await self._redeem(handle))

    async def _redeem(self, handle: CloudHandle | None) -> CloudCredential:
        """See :meth:`Gateway._redeem`."""
        if handle is None:  # pragma: no cover - parse_cloud_handle returns a handle or an approval
            raise ConfigurationError("no cloud credential handle to redeem")
        url = cloud_redeem_url(self.mcp_url, handle.credential_id)
        authorization, proof = _proofless(await self.source.headers("POST", url))
        response = await self.project._transport.send(  # pyright: ignore[reportPrivateUsage]
            self._stepped(cloud_redeem_request(url, authorization, proof))
        )
        if response.status == 401:
            raise GatewayTokenRefused(url, response.header("WWW-Authenticate"), request_id=response.answer_request_id)
        return parse_cloud_secret(response, handle, self._now())

    async def aclose(self) -> None:
        """Close the HTTP clients this gateway made."""
        for client in self._clients.values():
            await client.aclose()
        self._clients.clear()

    def __repr__(self) -> str:
        return f"AsyncGateway({self.mcp_url!r}, {self.source!r})"
