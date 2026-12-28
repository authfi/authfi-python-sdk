"""An agent's steps to AuthFI: an OpenTelemetry exporter for ``<issuer origin>/gateway/otlp/v1/traces``.

Install the ``otel`` extra, connect, and make one call for the framework::

    af = authfi.connect_async()
    graph = af.langgraph()
    graph.export_steps()                      # or openai_agents(), adk(), claude_agent(), langchain()

or, for any OpenTelemetry-instrumented code, register the exporter yourself::

    authfi.otel.register(af)

The exporter sends OTLP/HTTP protobuf with the credential's *current* token on every export, so a token
that is renewed is never stale in a header. AuthFI keeps each span as the token's agent's, whatever
the payload says, and drops the content attributes; this module drops them first unless
``capture_content`` is set (the tenant's policy decision). Each span is tagged ``authfi.agent_id`` (or
``authfi.client_id``) and ``authfi.run_id``, and carries LangSmith's run type and trace name
(:mod:`authfi.tracing`), so the same spans go to LangSmith and to AuthFI. A secret never leaves in a span, with
content capture on or off. A gateway call made inside a span carries that span's
``traceparent``, so the gateway's record and the steps share a trace id.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from authfi import _langsmith_steps, _steps
from authfi._protocol.urls import origin_of
from authfi.errors import ConfigurationError
from authfi.tokens import AsyncTokenSource, TokenSource
from authfi.tracing import LangSmithAttributes, redact_span

try:
    import requests
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
    from opentelemetry.trace import StatusCode
    from requests.auth import AuthBase
except ImportError as error:  # pragma: no cover - exercised by installing the core package alone
    raise ConfigurationError(
        "authfi.otel needs the OpenTelemetry SDK and OTLP exporter: install the SDK's otel extra, see "
        f"https://github.com/authfi/authfi-python-sdk#install ({error})"
    ) from error

if TYPE_CHECKING:
    from opentelemetry.context import Context

__all__ = [
    "CONTENT_ATTRIBUTES",
    "AuthFISpanExporter",
    "StepAttributes",
    "StepStructure",
    "endpoint_for",
    "exporter",
    "register",
]

_LOG = logging.getLogger("authfi.otel")

TRACES_PATH = "/gateway/otlp/v1/traces"

#: GenAI attributes that carry what was said; AuthFI drops them on receipt, and this module before sending.
CONTENT_ATTRIBUTES = frozenset(
    {
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "gen_ai.system_instructions",
        "gen_ai.prompt",
        "gen_ai.completion",
        "gen_ai.tool.call.arguments",
        "gen_ai.tool.call.result",
        _steps.REASONING,
    }
)
_CONTENT_PREFIXES = ("gen_ai.prompt.", "gen_ai.completion.", "llm.input_messages", "llm.output_messages")

#: How long an export waits for a token held by an asyncio credential.
_TOKEN_WAIT = 10.0


def endpoint_for(source: TokenSource | AsyncTokenSource) -> str:
    """``<issuer origin>/gateway/otlp/v1/traces`` for the project behind ``source``."""
    project = getattr(source, "project", None)
    issuer = getattr(project, "issuer", None)
    if not isinstance(issuer, str):
        raise ConfigurationError("this credential does not name its AuthFI project: use connect() or af.agent(...)")
    return origin_of(issuer) + TRACES_PATH


def _is_content(key: str) -> bool:
    return key in CONTENT_ATTRIBUTES or key.startswith(_CONTENT_PREFIXES)


def _rebuilt(span: ReadableSpan, attributes: Mapping[str, Any], events: Sequence[Any]) -> ReadableSpan:
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=dict(attributes),
        events=tuple(events),
        links=span.links,
        kind=span.kind,
        status=span.status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


def _without_content(span: ReadableSpan) -> ReadableSpan:
    attributes = dict(span.attributes or {})
    events = tuple(e for e in span.events if not e.name.startswith("gen_ai."))
    clean = {k: v for k, v in attributes.items() if not _is_content(k)}
    if len(clean) == len(attributes) and len(events) == len(span.events):
        return span
    return _rebuilt(span, clean, events)


def _within_contract(span: ReadableSpan) -> ReadableSpan:
    """``span`` with the step vocabulary held to its contract (:func:`authfi._steps.clean`)."""
    attributes = dict(span.attributes or {})
    clean = _steps.clean(attributes)
    return span if clean == attributes else _rebuilt(span, clean, span.events)


class _CurrentToken(AuthBase):
    """Puts the credential's current token on each export, and refuses an origin the credential may not reach."""

    def __init__(self, source: TokenSource | AsyncTokenSource, loop: asyncio.AbstractEventLoop | None) -> None:
        self._source = source
        self._loop = loop

    def follow(self, source: TokenSource | AsyncTokenSource, loop: asyncio.AbstractEventLoop | None) -> None:
        """Authenticate every later export as ``source``."""
        self._source, self._loop = source, loop

    def _loop_for(self) -> asyncio.AbstractEventLoop:
        loop = self._loop
        if loop is None:
            loop = cast("Any", getattr(self._source, "project", None))._transport.bound_loop
        if loop is None or loop.is_closed():
            raise ConfigurationError(
                "the credential's event loop is not running, so its token cannot be renewed for this export"
            )
        return loop

    def _headers(self, url: str) -> dict[str, str]:
        source = self._source
        if isinstance(source, TokenSource):
            return source.headers("POST", url)
        future = asyncio.run_coroutine_threadsafe(source.headers("POST", url), self._loop_for())
        return future.result(_TOKEN_WAIT)

    def retry_headers(self, url: str, response: requests.Response) -> dict[str, str] | None:
        """The headers to send ``url`` once more after ``response``, when it asked for the server's DPoP nonce."""
        challenge, nonce = response.headers.get("www-authenticate"), response.headers.get("dpop-nonce")
        source = self._source
        if isinstance(source, TokenSource):
            return source.retry_headers("POST", url, response.status_code, challenge, nonce)
        future = asyncio.run_coroutine_threadsafe(
            source.retry_headers("POST", url, response.status_code, challenge, nonce), self._loop_for()
        )
        return future.result(_TOKEN_WAIT)

    def __call__(self, r: requests.PreparedRequest) -> requests.PreparedRequest:
        r.headers.update(self._headers(str(r.url)))
        return r

    def __repr__(self) -> str:
        return f"_CurrentToken({self._source!r})"


class _NonceSession(requests.Session):
    """A session that sends an export once more when AuthFI answered 401 asking for its DPoP nonce."""

    def __init__(self, auth: _CurrentToken) -> None:
        super().__init__()
        self.auth = auth
        self._current = auth

    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        response = super().send(request, **kwargs)
        if response.status_code != 401:
            return response
        headers = self._current.retry_headers(str(request.url), response)
        if headers is None:
            return response
        response.close()
        again = request.copy()
        again.headers.update(headers)
        return super().send(again, **kwargs)


class AuthFISpanExporter(SpanExporter):
    """OTLP/HTTP protobuf to AuthFI, authenticated as ``source`` on every export, content removed unless allowed."""

    def __init__(
        self,
        source: TokenSource | AsyncTokenSource,
        *,
        capture_content: bool = False,
        loop: asyncio.AbstractEventLoop | None = None,
        timeout: float = 10.0,
        endpoint: str | None = None,
    ) -> None:
        self._capture_content = capture_content
        url = endpoint or endpoint_for(source)
        self._auth = _CurrentToken(source, loop)
        session = _NonceSession(self._auth)
        self._inner = OTLPSpanExporter(endpoint=url, session=session, timeout=timeout)
        self.endpoint = url

    def follow(self, source: TokenSource | AsyncTokenSource, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Send every later export as ``source``, a newer credential of the same agent or client."""
        self._auth.follow(source, loop)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Send ``spans``; a failure (including a token that could not be renewed) is logged and reported."""
        batch = [redact_span(_within_contract(s if self._capture_content else _without_content(s))) for s in spans]
        try:
            return self._inner.export(batch)
        except Exception as error:  # a span exporter must not raise into the application
            _LOG.warning("steps were not exported to %s: %s", self.endpoint, error)
            return SpanExportResult.FAILURE

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        """Nothing is buffered here."""
        return self._inner.force_flush(timeout_millis)

    def shutdown(self) -> None:
        """Close the HTTP session."""
        cast("Any", self._inner).shutdown()


class StepAttributes(SpanProcessor):
    """Tags every span ``authfi.agent_id`` (or ``authfi.client_id``) and the credential's current ``authfi.run_id``."""

    def __init__(self, source: TokenSource | AsyncTokenSource) -> None:
        self._source = source

    def follow(self, source: TokenSource | AsyncTokenSource) -> None:
        """Tag every later span as ``source``'s."""
        self._source = source

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        """Set the identity attributes the span does not already have."""
        source = self._source
        agent_id = getattr(source, "agent_id", None)
        client_id = getattr(source, "client_id", None)
        run_id = getattr(source, "run_id", None)
        current = span.attributes or {}
        if isinstance(agent_id, str) and "authfi.agent_id" not in current:
            span.set_attribute("authfi.agent_id", agent_id)
        elif isinstance(client_id, str) and "authfi.client_id" not in current:
            span.set_attribute("authfi.client_id", client_id)
        if isinstance(run_id, str) and "authfi.run_id" not in current:
            span.set_attribute("authfi.run_id", run_id)

    def on_end(self, span: ReadableSpan) -> None:
        """Nothing to do at the end."""

    def shutdown(self) -> None:
        """Nothing to release."""

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        """Nothing is buffered."""
        return True


_CONTAINER_KINDS = frozenset({"parallel", "sequential", "loop"})


class StepStructure(SpanProcessor):
    """Says what each span is as a step: its kind, its place in a workflow, its round and its retry.

    On start it sets ``authfi.step.kind`` and a summary from the span's own GenAI attributes, then what the framework
    registered for the span's name (:func:`authfi._steps.register_structure`: the container and group of an ADK
    workflow agent, the loop a LangGraph node is in), the loop round, and the retry attempt of a model or tool call
    that follows a failed one. It never overrides an attribute the span already has, and reads no content.
    """

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        """Set the step attributes the span does not already have."""
        if span.name.startswith("authfi.step"):
            return
        current = span.attributes or {}
        structure = _steps.structure_of(span.name)
        kind = structure.kind if structure is not None and structure.kind else _steps.baseline_kind(current, span.name)
        trace_id, parent = _ids(span)
        looped = structure is not None and structure.loop
        round_ = _steps.tracker.round(trace_id, parent, span.name) if looped else None
        group = structure.group if structure is not None else None
        limit = structure.max if structure is not None else None
        if kind is None:  # framework plumbing the application still grouped: only where it sits
            values: dict[str, Any] = _steps.clean({_steps.GROUP: group, _steps.ROUND: round_, _steps.MAX: limit})
        else:
            name = structure.name if structure is not None and structure.name else _display_name(span, current)
            values = dict(_steps.attributes(kind, name, group=group, round=round_, max=limit))
        if not looped and kind not in _CONTAINER_KINDS:
            attempt = _node_attempt(span)
            if attempt is None:
                attempt = _steps.tracker.attempt(trace_id, parent, span.name)
            if attempt > 1:
                values[_steps.ATTEMPT] = attempt
        for key, value in values.items():
            if key not in current:
                span.set_attribute(key, value)

    def on_end(self, span: ReadableSpan) -> None:
        """Note whether a model or tool call failed, so that a call of the same name that follows is a retry."""
        if span.name.startswith("authfi.step") or span.context is None:
            return
        trace_id, parent = _ids(span)
        _steps.tracker.ended(trace_id, parent, span.name, span.status.status_code == StatusCode.ERROR)

    def shutdown(self) -> None:
        """Nothing to release."""

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        """Nothing is buffered."""
        return True


def _node_attempt(span: Span) -> int | None:
    """The attempt of a LangGraph node run, counted where the node runs, for the span made for it; else ``None``."""
    context = span.get_span_context()
    return _langsmith_steps.attempt_of(context.span_id)


def _ids(span: ReadableSpan) -> tuple[str, str]:
    context = span.get_span_context()
    parent = span.parent
    return (
        format(context.trace_id, "032x") if context is not None else "",
        format(parent.span_id, "016x") if parent is not None else "",
    )


def _display_name(span: ReadableSpan, attrs: Mapping[str, Any]) -> str | None:
    """The name a step is known by: its GenAI name attribute, else what follows the verb in its span name."""
    for key in ("gen_ai.agent.name", "gen_ai.tool.name", "gen_ai.request.model"):
        value = attrs.get(key)
        if isinstance(value, str) and value:
            return value
    _, _, rest = span.name.partition(" ")
    return rest or None


def exporter(
    source: TokenSource | AsyncTokenSource,
    *,
    capture_content: bool = False,
    loop: asyncio.AbstractEventLoop | None = None,
    endpoint: str | None = None,
) -> AuthFISpanExporter:
    """A span exporter to AuthFI for ``source`` (an agent, or a machine client), for a ``BatchSpanProcessor``.

    ``loop`` is the event loop an asyncio credential belongs to; it is found from the credential once it
    has been used, so it is rarely needed.
    """
    return AuthFISpanExporter(source, capture_content=capture_content, loop=loop, endpoint=endpoint)


@dataclass(slots=True)
class _Registration:
    """What :func:`register` added to a provider for one agent or client, and the credential it follows."""

    source: TokenSource | AsyncTokenSource
    steps: StepAttributes
    langsmith: LangSmithAttributes
    exporter: AuthFISpanExporter

    def follow(self, source: TokenSource | AsyncTokenSource, loop: asyncio.AbstractEventLoop | None) -> None:
        if source is self.source:
            return
        self.source = source
        self.steps.follow(source)
        self.langsmith.follow(source)
        self.exporter.follow(source, loop)


#: What is registered on a provider, by agent or client: a second call (a second integration, or the same agent
#: connected again) adds nothing.
_registered: weakref.WeakKeyDictionary[Any, dict[Any, _Registration]] = weakref.WeakKeyDictionary()
_register_lock = threading.Lock()


def _who(source: TokenSource | AsyncTokenSource) -> Any:
    """The agent or client ``source`` signs in as, or ``source`` itself when it names neither."""
    for name in ("agent_id", "client_id"):
        value = getattr(source, name, None)
        if isinstance(value, str) and value:
            return name, value
    return source


def register(
    source: TokenSource | AsyncTokenSource,
    *,
    capture_content: bool = False,
    tracer_provider: TracerProvider | None = None,
    loop: asyncio.AbstractEventLoop | None = None,
    resource_attributes: Mapping[str, str] | None = None,
) -> TracerProvider:
    """Export this process's OpenTelemetry spans to AuthFI as ``source`` and return the provider.

    Uses ``tracer_provider`` if given, else the global SDK provider if there is one, else makes one and
    makes it the global provider. Registering the same credential on a provider twice adds nothing. A newer
    credential of the same agent or client takes the older one's place, so a program that connects again keeps one
    exporter.
    """
    provider = tracer_provider
    if provider is None:
        current = trace.get_tracer_provider()
        if isinstance(current, TracerProvider):
            provider = current
        elif current.__class__.__name__ == "ProxyTracerProvider":
            provider = TracerProvider(resource=Resource.create(dict(resource_attributes or {})))
            trace.set_tracer_provider(provider)
        else:
            raise ConfigurationError(
                f"the tracer provider is a {type(current).__name__}, not the OpenTelemetry SDK's: pass tracer_provider="
            )
    key = (_who(source), endpoint_for(source), capture_content)
    with _register_lock:
        done = _registered.setdefault(provider, {})
        if key in done:
            done[key].follow(source, loop)
            return provider
        made = _Registration(
            source,
            StepAttributes(source),
            LangSmithAttributes(source),
            exporter(source, capture_content=capture_content, loop=loop),
        )
        provider.add_span_processor(made.steps)
        provider.add_span_processor(made.langsmith)
        provider.add_span_processor(StepStructure())
        provider.add_span_processor(BatchSpanProcessor(made.exporter))
        done[key] = made
    return provider
