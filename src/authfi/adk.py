"""Google ADK: the model's credential, the gateway's tools, approvals through ADK's tool confirmation.

Needs the ``adk`` extra: https://github.com/authfi/authfi-python-sdk#install

::

    from google.adk.runners import InMemoryRunner
    from authfi import AsyncAuthFI
    from authfi.adk import ADKIntegration

    af = AsyncAuthFI.from_env()
    adk = ADKIntegration(af.agent_from_env())
    adk.configure_tracing()                    # before the runner is built
    agent = adk.agent(name="research", instruction="...", model="claude-haiku-5-5")
    # run it with an ADK runner; a held call arrives as ADK's tool confirmation:
    for pending in adk.held_approvals(events):  # once the person has decided in AuthFI
        message = adk.answer(pending, confirmed=True)

- **The model** is LiteLLM on the AI gateway. It puts the current token on each call itself,
  where ADK's traces do not record it; LiteLLM's required key is a placeholder.
- **The tools** are ADK's ``McpToolset`` on the gateway, with the gateway's HTTP client, so every
  request carries the current token, even a session ADK opens outside a run. ADK replaces an MCP
  connection's client with a Google mTLS client when it finds Google credentials, which would send
  no AuthFI token; that is turned off for this toolset only.
- **Refusals** reach the model as ``{"error": "<why>"}``. A refused token raises
  :class:`~authfi.GatewayTokenRefused`.
- **Approvals.** A held call becomes ADK's tool confirmation. Answer it once the person has decided
  in AuthFI; the call is then sent with the approval, and the gateway decides. The approval id stays
  in the confirmation, which ADK keeps from the model.
"""

from __future__ import annotations

# ADK deprecates its workflow agents for Workflow, which cannot yet be a sub-agent; marking them is the point here.
# pyright: reportDeprecated=false
import functools
import inspect
import os
from collections.abc import AsyncGenerator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from typing_extensions import override

try:
    import httpx
    from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
    from google.adk.agents.base_agent import BaseAgent
    from google.adk.agents.readonly_context import ReadonlyContext
    from google.adk.events import Event
    from google.adk.models.lite_llm import LiteLlm
    from google.adk.models.llm_request import LlmRequest
    from google.adk.models.llm_response import LlmResponse
    from google.adk.plugins.base_plugin import BasePlugin
    from google.adk.tools.base_tool import BaseTool
    from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams
    from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
    from google.adk.tools.tool_context import ToolContext
    from google.genai import types
    from pydantic import PrivateAttr
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "authfi.adk needs Google ADK: install the SDK's adk extra, see "
        "https://github.com/authfi/authfi-python-sdk#install"
    ) from exc

from authfi import _steps
from authfi._adapters import PLACEHOLDER_KEY, agent_id_of, async_gateway_for
from authfi._holds import Held, HeldCalls
from authfi._protocol.ids import inject_traceparent
from authfi._protocol.input_source import add_mark, contents_are_untrusted
from authfi.errors import ConfigurationError, GatewayTokenRefused, IntegrationError
from authfi.gateway import (
    HOLD_MESSAGE,
    TOKEN_REFUSED_MESSAGE,
    AsyncGateway,
    ToolApprovalRequired,
    ToolRefused,
    asked_for_nonce,
    token_refusal,
)
from authfi.gateway import PendingApproval as BasePendingApproval
from authfi.tokens import AsyncTokenSource

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider

    from authfi.client import AsyncAuthFI

__all__ = ["ADKIntegration", "AuthFILiteLlm", "AuthFIStepsPlugin", "PendingApproval"]

#: The function call ADK asks the application with for a tool confirmation.
CONFIRMATION_CALL = "adk_request_confirmation"

#: The confirmation payload key that carries the AuthFI approval id.
PAYLOAD_KEY = "authfi_approval_id"

#: The google-adk versions whose private MCP seam this module is tested with.
TESTED = "google-adk 2.12 and 2.13"


@dataclass(frozen=True, slots=True)
class PendingApproval(BasePendingApproval):
    """A call the gateway holds until a person approves it; ``call_id`` is ADK's confirmation request."""

    call_id: str


# --- steps: the shape of a workflow, and the callbacks, guardrails and state changes that are not spans ----------

#: The agent callbacks, each with the step it is and what returning a value means.
#: ``blocked``: the callback stopped the step; ``changed``: it replaced what the step made.
_CALLBACKS: dict[str, tuple[str, str]] = {
    "before_agent_callback": ("callback", "blocked"),
    "after_agent_callback": ("callback", "changed"),
    "before_model_callback": ("guardrail", "blocked"),
    "after_model_callback": ("callback", "changed"),
    "before_tool_callback": ("guardrail", "blocked"),
    "after_tool_callback": ("callback", "changed"),
}
_WATCHED = "_authfi_watched"


def _callback_name(callback: Any) -> str:
    return str(getattr(callback, "__name__", None) or type(callback).__name__)


def _watched(callback: Any, kind: str, returned: str) -> Any:
    """``callback`` that also records a step: its name and whether it passed, or blocked or changed what it was given.

    Only the name and the outcome are recorded; never the arguments or what the callback returned.
    """
    if getattr(callback, _WATCHED, False) or isinstance(getattr(callback, "__self__", None), ADKIntegration):
        return callback
    name = _callback_name(callback)

    @functools.wraps(callback)
    async def watched(*args: Any, **kwargs: Any) -> Any:
        try:
            result = callback(*args, **kwargs)
            if inspect.isawaitable(result):
                result = await result
        except BaseException:
            _steps.emit(kind, name, outcome="blocked")
            raise
        _steps.emit(kind, name, outcome=returned if result is not None else "passed")
        return result

    setattr(watched, _WATCHED, True)
    return watched


def _each(value: Any, wrap: Any) -> Any:
    if isinstance(value, list | tuple):
        return [wrap(c) for c in cast(Sequence[Any], value)]
    return wrap(value) if value is not None else None


def _agents(root: BaseAgent) -> Iterable[BaseAgent]:
    pending = [root]
    seen: set[int] = set()
    while pending:
        agent = pending.pop(0)
        if id(agent) in seen:
            continue
        seen.add(id(agent))
        yield agent
        pending.extend(agent.sub_agents)


def _container_of(agent: BaseAgent) -> str | None:
    if isinstance(agent, LoopAgent):
        return "loop"
    if isinstance(agent, ParallelAgent):
        return "parallel"
    return "sequential" if isinstance(agent, SequentialAgent) else None


def mark_steps(root: BaseAgent, *, callbacks: bool = True) -> BaseAgent:
    """Say what each agent under ``root`` is, and record its callbacks and guardrails as steps. Returns ``root``.

    A ``SequentialAgent``, ``ParallelAgent`` or ``LoopAgent`` is a ``sequential``, ``parallel`` or ``loop`` step with
    ``authfi.step.group`` its own name; each of its sub-agents carries that group, and a loop's sub-agents carry
    ``authfi.loop.round`` and, with ``max_iterations``, ``authfi.loop.max``. Callbacks you set on an agent become
    ``callback`` steps, and ``before_model`` and ``before_tool`` callbacks ``guardrail`` steps, each with its name and
    its outcome (``passed``, ``blocked``, or ``changed``). Call it once on the root agent, before the runner runs;
    ``callbacks=False`` only says what each agent is.
    """
    for agent in _agents(root):
        container = _container_of(agent)
        parent = agent.parent_agent
        group = limit = None
        member_of_loop = False
        if container is not None:
            group = agent.name
            limit = agent.max_iterations if isinstance(agent, LoopAgent) else None
        elif parent is not None and _container_of(parent) is not None:
            group = parent.name
            member_of_loop = isinstance(parent, LoopAgent)
            limit = parent.max_iterations if isinstance(parent, LoopAgent) else None
        _steps.register_structure(
            f"invoke_agent {agent.name}",
            _steps.Structure(kind=container, group=group, loop=member_of_loop, max=limit, name=agent.name),
        )
        for field, (kind, returned) in _CALLBACKS.items() if callbacks else ():
            current = getattr(agent, field, None)
            if current:
                setattr(agent, field, _each(current, functools.partial(_watched, kind=kind, returned=returned)))
    return root


class AuthFIStepsPlugin(BasePlugin):
    """ADK plugin: a state change is a ``state`` step with the names of the keys changed, never their values.

    With ``capture_content`` the reasoning summary the model gave is added as a content attribute of an ``llm`` step.
    The exporter sends it only when its own ``capture_content`` is on, and AuthFI seals it. Pass it to the runner:
    ``InMemoryRunner(agent=..., plugins=[adk.steps_plugin()])``.
    """

    def __init__(self, *, capture_content: bool = False) -> None:
        super().__init__(name="authfi_steps")
        self.capture_content = capture_content

    @override
    async def on_event_callback(self, *, invocation_context: Any, event: Event) -> Event | None:
        delta = getattr(event.actions, "state_delta", None)
        if delta:
            _steps.emit("state", None, outcome="changed", keys=[str(k) for k in cast(Mapping[Any, Any], delta)])
        if self.capture_content and event.content is not None:
            for part in event.content.parts or []:
                if getattr(part, "thought", False):
                    _steps.reasoning_step(part.text, capture_content=True)
        return None


class AuthFILiteLlm(LiteLlm):
    """LiteLLM on the AI gateway that puts the current token on each call. Make it with ``model()``.

    The token goes in the request's HTTP headers, which ADK leaves out of its traces. A refused
    token raises :class:`~authfi.GatewayTokenRefused`.
    """

    _authfi_gateway: AsyncGateway | None = PrivateAttr(default=None)

    @classmethod
    def on_gateway(cls, gateway: AsyncGateway, model: str, **kwargs: Any) -> AuthFILiteLlm:
        """Claude ``model`` on ``gateway``; ``kwargs`` are ``LiteLlm``'s."""
        params: dict[str, Any] = {
            **kwargs,
            "model": f"anthropic/{model}",
            "api_base": gateway.model_base_url("anthropic"),
            "api_key": PLACEHOLDER_KEY,
        }
        llm = cls(**params)
        llm._authfi_gateway = gateway
        return llm

    @override
    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        gateway = cast(AsyncGateway, self._authfi_gateway)
        original = llm_request.config
        url = gateway.model_base_url("anthropic") + "/v1/messages"
        for attempt in (1, 2):
            config = original.model_copy()
            options = (config.http_options or types.HttpOptions()).model_copy()
            headers = {**(options.headers or {}), **(await gateway.source_for(url).headers("POST", url))}
            inject_traceparent(headers, gateway.source)  # LiteLLM's own HTTP client does not stamp it
            add_mark(headers, contents_are_untrusted(llm_request.contents))  # nor does it say where content came from
            options.headers = headers
            config.http_options = options
            llm_request.config = config
            started = False
            try:
                async for response in super().generate_content_async(llm_request, stream=stream):
                    started = True
                    yield response
                return
            except Exception as error:
                if attempt == 1 and not started and asked_for_nonce(error):  # the gateway wants its nonce: once more
                    continue
                refused = token_refusal(error)
                if refused is not None:
                    raise refused from error
                raise


def _no_google_mtls(toolset: McpToolset) -> None:
    # ADK swaps a streamable HTTP MCP connection's client for a Google mTLS one when it finds Google
    # credentials: the AuthFI token would not be sent, and off Google Cloud the probe costs seconds per
    # event loop. ADK has no setting for one toolset, so the probe is answered "none" here.
    manager = getattr(toolset, "_mcp_session_manager", None)
    if manager is None or not callable(getattr(manager, "_get_mtls_transport", None)):
        raise IntegrationError(
            "authfi.adk keeps Google's mTLS client off the AuthFI gateway through "
            f"McpToolset._mcp_session_manager._get_mtls_transport, which this google-adk does not have. It is "
            f"tested with {TESTED}."
        )

    async def no_mtls_transport() -> None:
        return None

    manager._get_mtls_transport = no_mtls_transport


class ADKIntegration:
    """The AuthFI gateways for Google ADK.

    Args:
        source: an asyncio credential (``AsyncAuthFI.agent(...)``, or the ``AsyncDelegatedToken``
            it holds for a person). ADK runs on asyncio.
        project: the project, for a credential of your own that does not name it.

    """

    def __init__(
        self,
        source: AsyncTokenSource,
        *,
        project: AsyncAuthFI | None = None,
        approval_timeout: float = 900.0,
        poll_interval: float = 3.0,
    ) -> None:
        self.approval_timeout = approval_timeout
        self.poll_interval = poll_interval
        self.source = source
        self.gateway = async_gateway_for(source, project)
        self.agent_id = agent_id_of(source)
        self._held = HeldCalls(self.gateway)

    # --- model and tools --------------------------------------------------------------------------------

    def model(self, model: str, **kwargs: Any) -> AuthFILiteLlm:
        """Claude on the AI gateway, through LiteLLM. ``kwargs`` are ``LiteLlm``'s, except the credential ones."""
        for refused in ("api_key", "api_base", "base_url", "extra_headers"):
            if refused in kwargs:
                raise ConfigurationError(f"{refused} is set by the integration; the credential is the agent's")
        return AuthFILiteLlm.on_gateway(self.gateway, model, **kwargs)

    def toolset(self, *, include_never_allowed: bool = False, **kwargs: Any) -> McpToolset:
        """ADK's ``McpToolset`` on the MCP gateway: the current token on every request.

        A tool the gateway marks ``never_allowed`` is left out unless ``include_never_allowed``; the
        tool list is cached for a minute unless ``tool_list_cache_ttl_seconds`` says otherwise.
        ``kwargs`` are ``McpToolset``'s.
        """
        params = StreamableHTTPConnectionParams(
            url=self.gateway.mcp_url,
            timeout=30.0,
            httpx_client_factory=self.gateway.mcp_client_factory(httpx),
        )
        given = kwargs.pop("tool_filter", None)

        def offered(tool: BaseTool, readonly_context: ReadonlyContext | None = None) -> bool:
            raw = getattr(tool, "raw_mcp_tool", None)
            if not include_never_allowed and self.gateway.governance_of(raw) == "never_allowed":
                self.gateway.project.logger.info("leaving out %s: never allowed for this agent", tool.name)
                return False
            if given is None:
                return True
            if isinstance(given, list | tuple | set):
                return tool.name in cast(Iterable[str], given)
            return bool(given(tool, readonly_context))

        kwargs.setdefault("tool_list_cache_ttl_seconds", 60.0)
        toolset = McpToolset(connection_params=params, tool_filter=offered, **kwargs)
        _no_google_mtls(toolset)
        return toolset

    # --- the callbacks -----------------------------------------------------------------------------------

    async def before_tool_callback(
        self, tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
    ) -> dict[str, Any] | None:
        """Remove an approval the model wrote, and send a confirmed or repeated held call with its approval.

        A call the person declined in your application is not sent.
        """
        clean = self.gateway.strip_approval_argument(args)
        args.clear()
        args.update(clean)
        confirmation = tool_context.tool_confirmation
        payload: object = confirmation.payload if confirmation is not None else None
        given = cast(Mapping[str, Any], payload).get(PAYLOAD_KEY) if isinstance(payload, Mapping) else None
        held = self._held.get(tool.name, clean)
        approval_id = held.approval_id if isinstance(held, Held) else (given if isinstance(given, str) else None)
        if confirmation is not None and not confirmation.confirmed:
            self._held.take(tool.name, clean)
            return {"error": "Not run: the action was not approved."}
        if approval_id:
            args.update(self.gateway.with_approval({}, approval_id))
        return None

    async def after_tool_callback(
        self, tool: BaseTool, args: dict[str, Any], tool_context: ToolContext, tool_response: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Turn a refusal into the tool's error and a hold into ADK's tool confirmation.

        ADK hands every MCP failure to the model as text; when the failure was the gateway refusing
        the token, this raises :class:`~authfi.GatewayTokenRefused` instead, ending the run. The
        refusal is read from this call's own response, never from state the gateway shares between
        calls, which ADK may run in parallel.
        """
        error = tool_response.get("error")
        if isinstance(error, str) and TOKEN_REFUSED_MESSAGE in error:
            raise GatewayTokenRefused(self.gateway.mcp_url, None)
        clean = self.gateway.strip_approval_argument(args)
        outcome = self.gateway.read_result(tool_response)
        logger = self.gateway.project.logger
        if not isinstance(outcome, ToolApprovalRequired | ToolRefused):
            self._held.take(tool.name, clean)
            return None
        if isinstance(outcome, ToolRefused):
            self._held.take(tool.name, clean)
            logger.info("the gateway refused %s: %s", tool.name, outcome.code or outcome.error)
            return {"error": outcome.model_text}
        approval_id = outcome.approval_id
        self._held.remember(tool.name, clean, Held(approval_id))
        logger.info("%s waits for approval %s", tool.name, approval_id)
        if tool_context.tool_confirmation is None:
            tool_context.request_confirmation(
                hint="A person must approve this action in AuthFI. Answer once they have decided.",
                payload={PAYLOAD_KEY: approval_id, "tool": tool.name, "args": clean},
            )
            tool_context.actions.skip_summarization = True
        # Confirmed before the person decided: ADK confirms a call once, so the model hears it waits,
        # and the same call made again goes under this approval and asks again.
        return {"status": HOLD_MESSAGE}

    def agent(self, *, name: str, instruction: str, model: str, tools: Sequence[Any] = (), **kwargs: Any) -> LlmAgent:
        """An ``LlmAgent`` with this model, the gateway's toolset and the tool callbacks.

        ``tools`` are added after the gateway's toolset. Tool callbacks you pass run after these.
        """
        callbacks: dict[str, list[Any]] = {
            "before_tool_callback": [self.before_tool_callback],
            "after_tool_callback": [self.after_tool_callback],
        }
        for name_, ours in callbacks.items():
            theirs = kwargs.pop(name_, None)
            if isinstance(theirs, list | tuple):
                ours.extend(cast(Sequence[Any], theirs))
            elif theirs is not None:
                ours.append(theirs)
        options: dict[str, Any] = {
            **kwargs,
            **callbacks,
            "name": name,
            "instruction": instruction,
            "model": self.model(model),
            "tools": [self.toolset(), *tools],
        }
        # Your callbacks stay as you gave them: ``mark_steps`` on the root agent is what records them as steps.
        return cast(LlmAgent, mark_steps(LlmAgent(**options), callbacks=False))

    # --- for the application -----------------------------------------------------------------------------

    @staticmethod
    def held_approvals(events: Iterable[Event]) -> list[PendingApproval]:
        """The calls the gateway holds, among ADK events: its confirmation requests carrying an approval."""
        out: list[PendingApproval] = []
        for event in events:
            for call in event.get_function_calls():
                if call.name != CONFIRMATION_CALL or not call.id:
                    continue
                confirmation = cast(Mapping[str, Any], call.args or {}).get("toolConfirmation")
                payload = (
                    cast(Mapping[str, Any], confirmation).get("payload") if isinstance(confirmation, Mapping) else None
                )
                if not isinstance(payload, Mapping):
                    continue
                detail = cast(Mapping[str, Any], payload)
                approval_id, tool, args = detail.get(PAYLOAD_KEY), detail.get("tool"), detail.get("args")
                if isinstance(approval_id, str) and isinstance(tool, str):
                    given = cast(dict[str, Any], args) if isinstance(args, dict) else {}
                    out.append(PendingApproval(approval_id, tool, given, call.id))
        return out

    async def await_decision(self, pending: PendingApproval) -> types.Content | None:
        """Wait for a person to decide ``pending``, then the message that answers ADK's confirmation for it.

        Polls the approval with the agent's own token (``poll_interval`` seconds apart, for up to
        ``approval_timeout``). Approved: the answer confirms, the call is sent with its approval and the gateway
        decides. Denied, expired or cancelled: the answer declines, and the model reads that the action did not run.
        ``None`` when nobody decided in time; the approval stays open. A revoked or suspended agent raises
        :class:`~authfi.ApprovalUnavailable`. Send the answer to the run to continue it.
        """
        status = await self.gateway.await_approval(
            pending.approval_id, timeout=self.approval_timeout, poll_interval=self.poll_interval
        )
        if status == "pending":
            return None
        return self.answer(pending, confirmed=status == "approved")

    @staticmethod
    def answer(pending: PendingApproval, *, confirmed: bool) -> types.Content:
        """The message that answers ADK's confirmation for ``pending``: send it once the person has decided."""
        response = {"confirmed": confirmed, "payload": {PAYLOAD_KEY: pending.approval_id}}
        part = types.Part(
            function_response=types.FunctionResponse(id=pending.call_id, name=CONFIRMATION_CALL, response=response)
        )
        return types.Content(role="user", parts=[part])

    def configure_tracing(self, *, capture_content: bool = False) -> None:
        """ADK telemetry with metadata and no content, unless ``capture_content``. Call it before the runner.

        ADK puts prompts and tool results in its spans by default
        (``ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS``). This turns that off, sets the OpenTelemetry GenAI
        content mode to ``NO_CONTENT``, and adds ``authfi.agent_id`` to ``OTEL_RESOURCE_ATTRIBUTES``.
        Turning content on is the tenant's policy decision.
        """
        os.environ["ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS"] = "true" if capture_content else "false"
        # google-adk 2.13 puts content on its inference spans only in a span-bearing mode.
        mode = "SPAN_ONLY" if capture_content else "NO_CONTENT"
        os.environ["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] = mode
        ours = {"authfi.agent_id": self.agent_id} if self.agent_id else {}
        ours["authfi.run_id"] = self.run_id
        attributes = [
            a
            for a in (os.environ.get("OTEL_RESOURCE_ATTRIBUTES") or "").split(",")
            if a and a.split("=", 1)[0] not in ours
        ]
        attributes.extend(f"{name}={value}" for name, value in ours.items())
        os.environ["OTEL_RESOURCE_ATTRIBUTES"] = ",".join(attributes)

    @property
    def run_id(self) -> str:
        """The credential's run: on every gateway call (``X-Request-Id``) and every exported step."""
        return cast(str, getattr(self.source, "run_id", None) or "")

    @staticmethod
    def steps_plugin(*, capture_content: bool = False) -> AuthFIStepsPlugin:
        """The ADK plugin that records state changes as steps (and reasoning, with ``capture_content``)."""
        return AuthFIStepsPlugin(capture_content=capture_content)

    @staticmethod
    def mark_steps(root: BaseAgent) -> BaseAgent:
        """Say what each agent under ``root`` is and record its callbacks as steps; see :func:`mark_steps`."""
        return mark_steps(root)

    def export_steps(self, *, capture_content: bool = False, **options: Any) -> TracerProvider:
        """Send this agent's steps to AuthFI (extra ``otel``): ADK's own OpenTelemetry spans, content off.

        ADK traces through the global OpenTelemetry provider, so this registers the AuthFI exporter on it
        (see :func:`authfi.otel.register`) and calls :meth:`configure_tracing`. Call it once, before the runner.
        """
        from authfi import otel

        provider = otel.register(self.source, capture_content=capture_content, **options)
        self.configure_tracing(capture_content=capture_content)
        return provider
