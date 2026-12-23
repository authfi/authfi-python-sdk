"""The OpenAI Agents SDK: traces with no token and no content, governed tools, approvals through the SDK.

Needs the ``openai-agents`` extra: https://github.com/authfi/authfi-python-sdk#install

::

    from agents import Agent, Runner
    from authfi import AsyncAuthFI
    from authfi.openai_agents import OpenAIAgentsIntegration

    af = AsyncAuthFI.from_env()
    openai_agents = OpenAIAgentsIntegration(af.agent_from_env())
    openai_agents.configure_tracing()            # first: no default exporter, no content in spans

    async with openai_agents.mcp_server() as tools:
        agent = Agent(name="research", model=openai_agents.model("claude-haiku-5-5"), mcp_servers=[tools])
        result = await Runner.run(agent, "Describe pallets/flask's wiki", run_config=openai_agents.run_config())
        while result.interruptions:              # a tool call needs a person's approval
            state = result.to_state()
            waiting = await tools.resolve(state, result.interruptions)
            if waiting:
                ...                              # show them; once the person has decided, resolve again
                continue
            result = await Runner.run(agent, state, run_config=openai_agents.run_config())

**Tracing.** The SDK's default exporter sends every trace to OpenAI with ``Authorization: Bearer
<the OpenAI key>``, and ``trace_include_sensitive_data`` defaults to on. Where the AuthFI token
doubled as the OpenAI key, each export carried it, with the prompts and tool results.
:meth:`OpenAIAgentsIntegration.configure_tracing` removes that exporter and keeps content out of
spans; the model here never needs an OpenAI key.

**Approvals.** The SDK asks for approval before a call; the gateway decides when the call arrives.
A tool the gateway says may need approval pauses the run as the SDK's own ``ToolApprovalItem``.
:meth:`AuthFIMCPServer.resolve` sends the paused call to the gateway, which opens the approval, and
approves the item in the SDK only once the gateway has decided. The approval id never reaches the
model.
"""

from __future__ import annotations

import dataclasses
import json
import os
import threading
from collections import OrderedDict
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, cast

from typing_extensions import override

try:
    import httpx
    from agents import AgentBase, Model, ModelSettings, RunConfig, RunContextWrapper, RunState
    from agents.extensions.models.litellm_model import LitellmModel
    from agents.items import ToolApprovalItem
    from agents.mcp import MCPServerStreamableHttp
    from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
    from agents.tracing import (
        TracingProcessor,
        get_current_span,
        get_current_trace,
        set_trace_processors,
        set_tracing_disabled,
    )
    from agents.tracing.span_data import (
        AgentSpanData,
        CustomSpanData,
        FunctionSpanData,
        GenerationSpanData,
        GuardrailSpanData,
        HandoffSpanData,
        ResponseSpanData,
        SpeechGroupSpanData,
        SpeechSpanData,
        TranscriptionSpanData,
    )
    from agents.tracing.spans import Span
    from agents.tracing.traces import Trace
    from mcp.types import CallToolResult, TextContent
    from mcp.types import Tool as MCPTool
    from openai import AsyncOpenAI
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "authfi.openai_agents needs the OpenAI Agents SDK: install the SDK's openai-agents extra, see "
        "https://github.com/authfi/authfi-python-sdk#install"
    ) from exc

from authfi import _steps
from authfi._adapters import PLACEHOLDER_KEY, agent_id_of, async_gateway_for, httpx_of
from authfi._protocol.ids import Step, inject_traceparent, register_step_source, step_traceparent
from authfi._protocol.input_source import add_mark, responses_input_is_untrusted
from authfi.errors import ConfigurationError, IntegrationError
from authfi.gateway import (
    HOLD_MESSAGE,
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
    from opentelemetry.trace import Span as OtelSpan

    from authfi.client import AsyncAuthFI

__all__ = [
    "AuthFIMCPServer",
    "AuthFIModel",
    "AuthFIStepsProcessor",
    "AuthFITraceProcessor",
    "OpenAIAgentsIntegration",
    "PendingApproval",
]

#: How many held or decided calls a server remembers until the run comes back for them.
MEMORY = 10_000

#: The openai-agents versions the private seam on ``LitellmModel`` below is tested against.
TESTED = "openai-agents 0.24"

if not callable(getattr(LitellmModel, "_merge_headers", None)):  # pragma: no cover - exercised by a moved seam
    raise IntegrationError(
        "authfi.openai_agents puts the executing step's traceparent on a model call through "
        f"LitellmModel._merge_headers, which this openai-agents does not have. It is tested with {TESTED}."
    )


class OpenAIAgentsIntegration:
    """The AuthFI gateways for the OpenAI Agents SDK.

    Args:
        source: an asyncio credential (``AsyncAuthFI.agent(...)``, or the ``AsyncDelegatedToken``
            it holds for a person). The SDK runs on asyncio.
        project: the project, for a credential of your own that does not name it.

    """

    def __init__(self, source: AsyncTokenSource, *, project: AsyncAuthFI | None = None) -> None:
        self.source = source
        self.gateway = async_gateway_for(source, project)
        self.agent_id = agent_id_of(source)

    @property
    def run_id(self) -> str:
        """The credential's run: on every gateway call (``X-Request-Id``) and every exported step."""
        return cast(str, getattr(self.source, "run_id", None) or "")

    def model(self, model: str, *, api: Literal["anthropic", "openai"] = "anthropic") -> Model:
        """A model on the AI gateway, called with the agent's token.

        ``api="anthropic"`` (Claude) goes through LiteLLM's Anthropic client; ``api="openai"`` is the
        SDK's own Chat Completions model, for a project with an OpenAI-compatible provider. Neither
        needs an OpenAI key.
        """
        if api == "openai":
            client = AsyncOpenAI(
                base_url=self.gateway.model_base_url("openai"),
                api_key=PLACEHOLDER_KEY,
                http_client=self.gateway.http_client(httpx_of("openai._base_client")),
            )
            return OpenAIChatCompletionsModel(model=model, openai_client=client)
        if api != "anthropic":
            raise ConfigurationError(f"the AI gateway speaks the anthropic and openai APIs, not {api!r}")
        return AuthFIModel(self.gateway, model)

    def mcp_server(self, *, include_never_allowed: bool = False, **kwargs: Any) -> AuthFIMCPServer:
        """The MCP gateway as the SDK's MCP server. Use it with ``async with``; ``kwargs`` are the server's."""
        return AuthFIMCPServer(self.gateway, include_never_allowed=include_never_allowed, **kwargs)

    def run_config(self, *, capture_content: bool = False, **kwargs: Any) -> RunConfig:
        """A ``RunConfig`` whose trace names the agent (``authfi_agent_id``) and holds no content unless asked."""
        metadata = dict(kwargs.pop("trace_metadata", None) or {})
        if self.agent_id:
            metadata["authfi_agent_id"] = self.agent_id
        metadata["authfi_run_id"] = self.run_id
        kwargs.setdefault("trace_include_sensitive_data", capture_content)
        return RunConfig(trace_metadata=metadata or None, **kwargs)

    def configure_tracing(
        self, processors: Sequence[TracingProcessor] = (), *, capture_content: bool = False
    ) -> list[TracingProcessor]:
        """Trace without the token and, unless ``capture_content``, without content. Call it before the first run.

        This replaces every trace processor the application registered before it, not only the SDK's
        default exporter (to OpenAI, with the OpenAI key). ``processors`` take their place, each
        wrapped in :class:`AuthFITraceProcessor`: to keep one the application already has, pass it
        here. With none, tracing is off. A run made without :meth:`run_config` still reaches the
        processors without content, because the wrapper removes it; ``capture_content`` turns it on,
        which is the tenant's policy decision.
        """
        if (os.environ.get("OPENAI_API_KEY") or "").startswith("eyJ"):
            self.gateway.project.logger.warning(
                "OPENAI_API_KEY holds a JWT; if it is an AuthFI token, unset it: the gateway models do not need "
                "it, and an exporter that sends to OpenAI sends it"
            )
        wrapped: list[TracingProcessor] = [
            p if isinstance(p, AuthFITraceProcessor) else AuthFITraceProcessor(p, capture_content=capture_content)
            for p in processors
        ]
        set_trace_processors(wrapped)
        set_tracing_disabled(not wrapped)
        return wrapped

    def export_steps(
        self, processors: Sequence[TracingProcessor] = (), *, capture_content: bool = False, **options: Any
    ) -> TracerProvider:
        """Send this agent's steps to AuthFI (extra ``otel``): the SDK's trace as OpenTelemetry GenAI spans.

        Like :meth:`configure_tracing`, which it calls, this replaces the SDK's default exporter; ``processors``
        are kept beside the AuthFI one. The spans name the agent, each tool and each model call with timings,
        status and usage, and never the words. Call it once, before the first run.
        """
        from authfi import otel

        provider = otel.register(self.source, capture_content=capture_content, **options)
        steps = AuthFIStepsProcessor(provider, capture_content=capture_content)
        register_step_source(self.source, steps.current_step)
        self.configure_tracing([*processors, steps], capture_content=capture_content)
        return provider


#: Settings that can carry a credential or a user's data, dropped from a span's ``model_config``.
_MODEL_CONFIG_SECRETS = ("extra_headers", "extra_args", "extra_query")


def _without_secrets(model_config: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if model_config is None:
        return None
    return {k: v for k, v in model_config.items() if k not in _MODEL_CONFIG_SECRETS}


def _nanos(stamp: str | None) -> int | None:
    if not stamp:
        return None
    try:
        return int(datetime.fromisoformat(stamp).timestamp() * 1_000_000_000)
    except ValueError:
        return None


_USAGE = (("input_tokens", "gen_ai.usage.input_tokens"), ("output_tokens", "gen_ai.usage.output_tokens"))


def _step(data: object) -> tuple[str, dict[str, str | int | bool]]:
    """The OpenTelemetry GenAI name and attributes of one SDK span: the step, never its words."""
    attrs: dict[str, str | int | bool] = {}
    if isinstance(data, AgentSpanData):
        attrs["gen_ai.operation.name"] = "invoke_agent"
        attrs["gen_ai.agent.name"] = data.name
        attrs.update(_steps.attributes("agent", data.name))
        return f"invoke_agent {data.name}", attrs
    if isinstance(data, FunctionSpanData):
        attrs["gen_ai.operation.name"] = "execute_tool"
        attrs["gen_ai.tool.name"] = data.name
        attrs.update(_steps.attributes("tool", data.name))
        return f"execute_tool {data.name}", attrs
    if isinstance(data, GenerationSpanData | ResponseSpanData):
        attrs["gen_ai.operation.name"] = "chat"
        model = data.model if isinstance(data, GenerationSpanData) else None
        if model:
            attrs["gen_ai.request.model"] = model
        for source, target in _USAGE:
            value = (data.usage or {}).get(source)
            if isinstance(value, int):
                attrs[target] = value
        attrs.update(_steps.attributes("llm", model))
        return f"chat {model}" if model else "chat", attrs
    if isinstance(data, HandoffSpanData):
        attrs["gen_ai.operation.name"] = "handoff"
        attrs.update(_steps.attributes("handoff", data.from_agent, target=data.to_agent))
        return f"handoff {data.from_agent or '?'} to {data.to_agent or '?'}", attrs
    if isinstance(data, GuardrailSpanData):
        attrs.update(_steps.attributes("guardrail", data.name))  # the outcome is known when the span ends
        return f"guardrail {data.name}", attrs
    return str(getattr(data, "type", "span")), attrs


def _reasoning_of(data: object) -> str | None:
    """The reasoning summary of a model response, read only when content is captured."""
    response = getattr(data, "response", None)
    parts: list[str] = []
    for item in cast("list[Any]", getattr(response, "output", None) or []):
        if getattr(item, "type", None) == "reasoning":
            summaries = cast("list[Any]", item.summary or [])
            parts.extend(str(t) for t in (getattr(summary, "text", None) for summary in summaries) if t)
    return " ".join(parts) or None


class AuthFIStepsProcessor(TracingProcessor):
    """The Agents SDK's trace as OpenTelemetry GenAI spans on ``provider``: the agent's steps, never its words.

    No input, output, prompt or tool argument is read, so none can reach a span. A span is a child of the
    span the SDK says is its parent. Each is made when the SDK's span starts, so its ids are fixed from then:
    :meth:`current_step` names the one executing, for the ``traceparent`` of a gateway call made inside it.
    """

    def __init__(self, provider: TracerProvider, *, capture_content: bool = False) -> None:
        self.capture_content = capture_content
        self._tracer = provider.get_tracer("authfi.openai_agents")
        self._open: dict[str, OtelSpan] = {}
        self._lock = threading.Lock()

    def _begin(self, key: str, parent: str | None, name: str, attrs: Mapping[str, Any], started: int | None) -> None:
        with self._lock:
            parent_span = self._open.get(parent) if parent else None
        from opentelemetry.trace import set_span_in_context

        context = set_span_in_context(parent_span) if parent_span is not None else None
        span = self._tracer.start_span(name, context=context, attributes=dict(attrs), start_time=started)
        with self._lock:
            self._open[key] = span

    def _end(self, key: str, ended: int | None, error: object = None, data: object = None) -> None:
        with self._lock:
            span = self._open.pop(key, None)
        if span is None:
            return
        if isinstance(data, GuardrailSpanData):
            span.set_attributes(
                _steps.attributes("guardrail", data.name, outcome="blocked" if data.triggered else "passed")
            )
        elif isinstance(data, HandoffSpanData):  # the agent it went to is known when the span ends
            span.set_attributes(_steps.attributes("handoff", data.from_agent, target=data.to_agent))
        elif self.capture_content and isinstance(data, ResponseSpanData):
            reasoning = _reasoning_of(data)
            if reasoning:  # a content attribute: leaves the process only if the exporter is told to capture content
                span.set_attribute(_steps.REASONING, reasoning[: _steps.REASONING_LIMIT])
        if error:
            from opentelemetry.trace import Status, StatusCode

            span.set_status(Status(StatusCode.ERROR))
        span.end(end_time=ended)

    def current_step(self) -> Step | None:
        """The exported span of the SDK span (or, outside one, the trace) executing in this context."""
        sdk_span, sdk_trace = get_current_span(), get_current_trace()
        key = sdk_span.span_id if sdk_span is not None else sdk_trace.trace_id if sdk_trace is not None else None
        with self._lock:
            step = self._open.get(key) if key else None
        if step is None:
            return None
        context = step.get_span_context()
        return format(context.trace_id, "032x"), format(context.span_id, "016x")

    @override
    def on_trace_start(self, trace: Trace) -> None:
        self._begin(trace.trace_id, None, f"workflow {trace.name}", {"gen_ai.operation.name": "invoke_workflow"}, None)

    @override
    def on_trace_end(self, trace: Trace) -> None:
        self._end(trace.trace_id, None)

    @override
    def on_span_start(self, span: Span[Any]) -> None:
        name, attrs = _step(span.span_data)
        self._begin(span.span_id, span.parent_id or span.trace_id, name, attrs, _nanos(span.started_at))

    @override
    def on_span_end(self, span: Span[Any]) -> None:
        self._end(span.span_id, _nanos(span.ended_at), span.error, span.span_data)

    @override
    def shutdown(self) -> None:
        with self._lock:
            leftover, self._open = list(self._open.values()), {}
        for span in leftover:
            span.end()

    @override
    def force_flush(self) -> None:
        return


class AuthFITraceProcessor(TracingProcessor):
    """Hands spans to another processor without their content, unless ``capture_content``.

    Prompts, answers and tool inputs and outputs are removed from generation, response, function,
    custom, speech and transcription spans before ``inner`` sees them, and so are the model settings
    that can hold a header or a query (``extra_headers``, ``extra_args``, ``extra_query``), which this
    adapter puts the token in. Names, timings, ids, usage, the other settings and the trace's metadata
    are kept.
    """

    def __init__(self, inner: TracingProcessor, *, capture_content: bool = False) -> None:
        self.inner = inner
        self.capture_content = capture_content

    @override
    def on_trace_start(self, trace: Trace) -> None:
        self.inner.on_trace_start(trace)

    @override
    def on_trace_end(self, trace: Trace) -> None:
        self.inner.on_trace_end(trace)

    @override
    def on_span_start(self, span: Span[Any]) -> None:
        self.inner.on_span_start(span)

    @override
    def on_span_end(self, span: Span[Any]) -> None:
        data = span.span_data
        if isinstance(data, GenerationSpanData | SpeechSpanData | TranscriptionSpanData):
            # A header is never content, so these come off whether content is captured or not.
            data.model_config = _without_secrets(data.model_config)
        if not self.capture_content:
            self._scrub(data)
        self.inner.on_span_end(span)

    @staticmethod
    def _scrub(data: object) -> None:
        if isinstance(data, GenerationSpanData):
            data.input = None
            data.output = None
        elif isinstance(data, FunctionSpanData):
            data.input = None
            data.output = None
        elif isinstance(data, ResponseSpanData):
            if data.response is not None:  # keep the id, which the span exports, and drop the answer
                data._response_id = data.response.id  # pyright: ignore[reportPrivateUsage]
            data.response = None
            data.input = None
        elif isinstance(data, CustomSpanData):
            data.data = {}
        elif isinstance(data, SpeechSpanData | TranscriptionSpanData):
            data.input = None
            data.output = None
        elif isinstance(data, SpeechGroupSpanData):
            data.input = None

    @override
    def shutdown(self) -> None:
        self.inner.shutdown()

    @override
    def force_flush(self) -> None:
        self.inner.force_flush()


class AuthFIModel(LitellmModel):
    """Claude on the AI gateway, through LiteLLM, with the current token on each call.

    The token is added to one call's headers, which the SDK does not record; the agent's model
    settings are not changed. LiteLLM insists on an API key, which it sends as ``x-api-key``; a
    placeholder stands in, as the gateway reads ``Authorization``.
    """

    def __init__(self, gateway: AsyncGateway, model: str) -> None:
        super().__init__(
            model=f"anthropic/{model}", base_url=gateway.model_base_url("anthropic"), api_key=PLACEHOLDER_KEY
        )
        self.gateway = gateway

    @override
    def _merge_headers(self, model_settings: ModelSettings) -> dict[str, Any]:
        # Runs inside the SDK's generation span, so the step is the model call itself, which LiteLLM's own HTTP
        # client (not the gateway's) would otherwise send without one.
        headers: dict[str, Any] = super()._merge_headers(model_settings)  # pyright: ignore[reportUnknownMemberType]
        inject_traceparent(cast("dict[str, str]", headers), self.gateway.source)
        return headers

    async def _with_token(self, settings: ModelSettings, input: Any) -> ModelSettings:
        url = self.gateway.model_base_url("anthropic") + "/v1/messages"
        headers = {**(settings.extra_headers or {}), **(await self.gateway.source_for(url).headers("POST", url))}
        add_mark(
            headers, responses_input_is_untrusted(input)
        )  # LiteLLM's own client says nothing of where input came from
        return dataclasses.replace(settings, extra_headers=headers)

    @override
    async def get_response(
        self, system_instructions: str | None, input: Any, model_settings: ModelSettings, *args: Any, **kwargs: Any
    ) -> Any:
        for attempt in (1, 2):
            settings = await self._with_token(model_settings, input)
            try:
                return await super().get_response(system_instructions, input, settings, *args, **kwargs)
            except Exception as error:
                if attempt == 1 and asked_for_nonce(error):  # the gateway wants its nonce: once more, with it
                    continue
                refused = token_refusal(error)
                if refused is not None:
                    raise refused from error
                raise

    @override
    async def stream_response(
        self, system_instructions: str | None, input: Any, model_settings: ModelSettings, *args: Any, **kwargs: Any
    ) -> AsyncIterator[Any]:
        for attempt in (1, 2):
            settings = await self._with_token(model_settings, input)
            started = False
            try:
                async for event in super().stream_response(system_instructions, input, settings, *args, **kwargs):
                    started = True
                    yield event
                return
            except Exception as error:
                if attempt == 1 and not started and asked_for_nonce(error):  # asked before any event: once more
                    continue
                refused = token_refusal(error)
                if refused is not None:
                    raise refused from error
                raise


@dataclass(frozen=True, slots=True)
class PendingApproval(BasePendingApproval):
    """A paused tool call whose approval a person has not decided yet; ``item`` is the SDK's own."""

    item: ToolApprovalItem


@dataclass(frozen=True, slots=True)
class _Held:
    approval_id: str


@dataclass(frozen=True, slots=True)
class _Decided:
    result: CallToolResult


def _key(tool: str, args: Mapping[str, Any]) -> str:
    return tool + "\x00" + json.dumps(args, sort_keys=True, separators=(",", ":"), default=str)


def _text_result(text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], isError=True)


class AuthFIMCPServer(MCPServerStreamableHttp):
    """The MCP gateway as the SDK's streamable HTTP MCP server. Make it with ``mcp_server()``.

    Every request carries the current token. Tool names are the gateway's. A tool the gateway marks
    ``never_allowed`` is left out, unless ``include_never_allowed``. A refusal reaches the model as
    the tool's error, naming why. A tool the gateway marks ``may_require_approval`` pauses the run
    for approval (see :meth:`resolve`).
    """

    def __init__(
        self,
        gateway: AsyncGateway,
        *,
        include_never_allowed: bool = False,
        approval_poll: bool = False,
        approval_timeout: float = 900.0,
        poll_interval: float = 3.0,
        **kwargs: Any,
    ) -> None:
        for refused in ("params", "require_approval"):
            if refused in kwargs:
                raise ConfigurationError(f"{refused} is set by the integration")

        kwargs.setdefault("name", "authfi")
        kwargs.setdefault("client_session_timeout_seconds", 60)
        super().__init__(
            params={
                "url": gateway.mcp_url,
                "httpx_client_factory": gateway.mcp_client_factory(httpx),
                "timeout": 60,
                "sse_read_timeout": 300,
            },
            require_approval=self._needs_approval,
            **kwargs,
        )
        self.gateway = gateway
        self.include_never_allowed = include_never_allowed
        #: With ``approval_poll``, :meth:`resolve` waits (up to ``approval_timeout`` seconds, polling every
        #: ``poll_interval``) for a person to decide each held call, with the agent's own token, then sends it again.
        self.approval_poll = approval_poll
        self.approval_timeout = approval_timeout
        self.poll_interval = poll_interval
        self._calls: OrderedDict[str, _Held | _Decided] = OrderedDict()
        self._listed: set[str] = set()

    @override
    async def list_tools(
        self, run_context: RunContextWrapper[Any] | None = None, agent: AgentBase | None = None
    ) -> list[MCPTool]:
        out: list[MCPTool] = []
        for tool in await super().list_tools(run_context, agent):
            if self.gateway.governance_of(tool) == "never_allowed" and not self.include_never_allowed:
                self.gateway.project.logger.info("leaving out %s: never allowed for this agent", tool.name)
                continue
            out.append(tool)
            self._listed.add(tool.name)
        return out

    def _needs_approval(self, run_context: RunContextWrapper[Any], agent: AgentBase, tool: MCPTool) -> bool:
        if self.gateway.governance_of(tool) == "may_require_approval":
            return True
        prefix = tool.name + "\x00"
        return any(key.startswith(prefix) and isinstance(entry, _Held) for key, entry in self._calls.items())

    def _remember(self, key: str, entry: _Held | _Decided) -> None:
        self._calls[key] = entry
        self._calls.move_to_end(key)
        while len(self._calls) > MEMORY:
            self._calls.popitem(last=False)

    async def _send(
        self, tool: str, args: dict[str, Any], approval_id: str | None, meta: dict[str, Any] | None
    ) -> _Held | _Decided:
        sent = self.gateway.with_approval(args, approval_id) if approval_id else args
        try:
            result = await super().call_tool(tool, sent, self._with_step(meta))
        except Exception as error:
            refused = token_refusal(error)
            if refused is not None:
                raise refused from error
            raise
        outcome = self.gateway.read_result(result)
        if isinstance(outcome, ToolApprovalRequired):
            self.gateway.project.logger.info("%s waits for approval %s", tool, outcome.approval_id)
            return _Held(outcome.approval_id)
        if isinstance(outcome, ToolRefused):
            self.gateway.project.logger.info("the gateway refused %s: %s", tool, outcome.code or outcome.error)
            return _Decided(_text_result(outcome.model_text))
        return _Decided(result)

    def _with_step(self, meta: dict[str, Any] | None) -> dict[str, Any] | None:
        """``meta`` naming the executing step: the MCP session sends the call from a task that began with it."""
        stepped = step_traceparent(self.gateway.source)
        if stepped is None or "traceparent" in (meta or {}):
            return meta
        return {**(meta or {}), "traceparent": stepped}

    @override
    async def call_tool(
        self, tool_name: str, arguments: dict[str, Any] | None, meta: dict[str, Any] | None = None
    ) -> CallToolResult:
        args = self.gateway.strip_approval_argument(arguments)
        key = _key(tool_name, args)
        known = self._calls.pop(key, None)
        if isinstance(known, _Decided):  # resolve() already sent it and the gateway decided
            return known.result
        entry = await self._send(tool_name, args, known.approval_id if known else None, meta)
        if isinstance(entry, _Held):
            self._remember(key, entry)
            return _text_result(HOLD_MESSAGE)
        return entry.result

    async def resolve(self, state: RunState[Any, Any], interruptions: Sequence[Any]) -> list[PendingApproval]:
        """Approve in the SDK each paused call of this server that the gateway has decided.

        Each call is sent to the gateway with its approval, if it has one: the first time, the gateway
        opens the approval (or decides at once). A call the gateway decided is approved in ``state``,
        and the run gets the gateway's answer, the tool's result or the refusal, without sending it
        again. The calls still waiting for a person are returned; resolve again once they decide.
        """
        waiting: list[PendingApproval] = []
        for item in interruptions:
            if not isinstance(item, ToolApprovalItem):
                continue
            call = self._call_of(item)
            if call is None:
                continue
            tool, args = call
            key = _key(tool, args)
            known = self._calls.get(key)
            if not isinstance(known, _Decided):
                known = await self._send(tool, args, known.approval_id if known else None, None)
                self._remember(key, known)
            if isinstance(known, _Held) and self.approval_poll:
                status = await self.gateway.await_approval(
                    known.approval_id, timeout=self.approval_timeout, poll_interval=self.poll_interval
                )
                if status != "pending":
                    known = await self._send(tool, args, known.approval_id, None)
                    self._remember(key, known)
            if isinstance(known, _Held):
                waiting.append(PendingApproval(known.approval_id, tool, args, item))
                continue
            state.approve(item)
        return waiting

    def held(self) -> list[dict[str, Any]]:
        """The calls the gateway holds, as data to save beside the run's state: ``approval_id``, ``tool``, ``args``.

        A new process loads the run's state and gives these to :meth:`adopt`, so it resumes the call the
        person decided instead of raising a second approval. They never go to the model.
        """
        out: list[dict[str, Any]] = []
        for key, entry in self._calls.items():
            if isinstance(entry, _Held):
                tool, _, raw = key.partition("\x00")
                out.append({"approval_id": entry.approval_id, "tool": tool, "args": json.loads(raw)})
        return out

    def adopt(self, held: Sequence[Mapping[str, Any]]) -> None:
        """Remember calls saved by :meth:`held` elsewhere, so :meth:`resolve` sends them with their approval."""
        for call in held:
            approval_id, tool, args = call.get("approval_id"), call.get("tool"), call.get("args")
            if isinstance(approval_id, str) and isinstance(tool, str) and isinstance(args, Mapping):
                self._remember(_key(tool, cast(Mapping[str, Any], args)), _Held(approval_id))

    def _call_of(self, item: ToolApprovalItem) -> tuple[str, dict[str, Any]] | None:
        raw: object = item.raw_item
        name = item.tool_name or _attribute(raw, "name")
        arguments = _attribute(raw, "arguments")
        if name not in self._listed or arguments is None:
            return None
        try:
            parsed: object = json.loads(arguments) if isinstance(arguments, str) else arguments
        except ValueError:
            return None
        if not isinstance(parsed, Mapping):
            return None
        return name, self.gateway.strip_approval_argument(cast(Mapping[str, Any], parsed))


def _attribute(value: object, name: str) -> Any:
    if isinstance(value, Mapping):
        return cast(Mapping[str, Any], value).get(name)
    return getattr(value, name, None)
