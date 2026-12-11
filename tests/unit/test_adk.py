"""authfi.adk: ADK's own runner, LiteLlm and McpToolset against a real-HTTP stand-in for the gateway."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("google.adk")

from google.adk.events import Event
from google.adk.runners import InMemoryRunner
from google.genai import types

from authfi import AgentKey, ApprovalUnavailable, AsyncAuthFI, ConfigurationError, GatewayTokenRefused, IntegrationError
from authfi.adk import ADKIntegration, _no_google_mtls
from authfi.gateway import APPROVAL_ARGUMENT, HOLD_MESSAGE
from tests.fake_gateway import ALLOWED, NEVER, STEP_UP, UNGRANTED, FakeGateway

AGENT = "agt_adk1"
ARGS = {"repoName": "pallets/flask"}


@pytest.fixture(scope="module")
def key() -> AgentKey:
    return AgentKey.generate(kid="k1")


@pytest.fixture
def fake() -> Iterator[FakeGateway]:
    with FakeGateway() as gateway:
        yield gateway


@pytest.fixture
async def adk(fake: FakeGateway, key: AgentKey) -> AsyncIterator[ADKIntegration]:
    async with AsyncAuthFI(fake.issuer) as af:
        yield ADKIntegration(af.agent(AGENT, key))


class Run:
    def __init__(self, adk: ADKIntegration, sessions: Any = None) -> None:
        self.adk = adk
        agent = adk.agent(name="research", instruction="Answer briefly.", model="claude-haiku-5-5")
        self.runner = InMemoryRunner(agent=agent, app_name="authfi-test")
        if sessions is not None:
            self.runner.session_service = sessions
        self.session_id = ""

    async def send(self, message: types.Content) -> list[Event]:
        if not self.session_id:
            session = await self.runner.session_service.create_session(app_name="authfi-test", user_id="u")
            self.session_id = session.id
        return [
            event async for event in self.runner.run_async(user_id="u", session_id=self.session_id, new_message=message)
        ]

    async def ask(self, text: str) -> list[Event]:
        return await self.send(types.Content(role="user", parts=[types.Part(text=text)]))


def _use(tool: str, **args: Any) -> list[dict[str, Any]]:
    return [{"type": "tool_use", "name": tool, "input": {**ARGS, **args}}]


def _final(events: list[Event]) -> str:
    texts = [p.text for e in events if e.content and e.content.parts for p in e.content.parts if p.text]
    return texts[-1] if texts else ""


def _responses(events: list[Event]) -> list[dict[str, Any]]:
    return [
        dict(r.response or {})
        for e in events
        for r in e.get_function_responses()
        if r.name != "adk_request_confirmation"
    ]


def _everything_the_model_read(fake: FakeGateway) -> str:
    return json.dumps([r["json"] for r in fake.model_requests()])


# --- model and tools --------------------------------------------------------------------------------


async def test_the_model_and_an_allowed_tool_carry_the_agents_token(fake: FakeGateway, adk: ADKIntegration) -> None:
    fake.model_script += [_use(ALLOWED), [{"type": "text", "text": "It has an overview."}]]

    events = await Run(adk).ask("Describe the wiki")

    assert _final(events) == "It has an overview."
    assert fake.tool_calls == [(ALLOWED, ARGS)]
    for request in fake.model_requests():
        assert request["headers"]["authorization"].startswith("Bearer tok-minted-")
    for headers, _ in fake.tool_requests():
        assert headers["authorization"].startswith("Bearer tok-minted-")


async def test_never_allowed_tools_are_not_offered(fake: FakeGateway, adk: ADKIntegration) -> None:
    offered = {tool.name for tool in await adk.toolset().get_tools()}
    assert offered == {ALLOWED, UNGRANTED, STEP_UP}
    assert NEVER in [tool.name for tool in await adk.toolset(include_never_allowed=True).get_tools()]
    assert [tool.name for tool in await adk.toolset(tool_filter=[ALLOWED]).get_tools()] == [ALLOWED]

    def step_up_only(tool: Any, readonly_context: Any = None) -> bool:
        return bool(tool.name == STEP_UP)

    only_step_up = adk.toolset(tool_filter=step_up_only)
    assert [tool.name for tool in await only_step_up.get_tools()] == [STEP_UP]


async def test_a_refusal_reaches_the_model_naming_why(fake: FakeGateway, adk: ADKIntegration) -> None:
    fake.model_script += [_use(UNGRANTED), [{"type": "text", "text": "I cannot."}]]

    events = await Run(adk).ask("Ask the wiki")

    (response,) = _responses(events)
    assert "ETOOL003" in response["error"]
    assert response["error"].startswith("Refused by AuthFI"), "the model is told in the adapter's words"
    assert "ToolRefused" not in response["error"], "never the outcome object's own text"
    assert _final(events) == "I cannot."


async def test_a_refused_token_on_the_model_ends_the_run(fake: FakeGateway, adk: ADKIntegration) -> None:
    fake.revoked = True
    with pytest.raises(GatewayTokenRefused):
        await Run(adk).ask("Describe the wiki")


async def test_a_refused_token_on_a_tool_ends_the_run(fake: FakeGateway, adk: ADKIntegration) -> None:
    fake.model_script += [_use(ALLOWED), [{"type": "text", "text": "Should not get here."}]]
    run = Run(adk)
    agent: Any = run.runner.agent
    await agent.tools[0].get_tools()
    fake.tools_revoked = True
    with pytest.raises(GatewayTokenRefused):
        await run.ask("Describe the wiki")


# --- approvals --------------------------------------------------------------------------------------


async def test_a_held_call_runs_once_the_person_has_decided(fake: FakeGateway, adk: ADKIntegration) -> None:
    fake.model_script += [_use(STEP_UP), [{"type": "text", "text": "Read it."}]]
    run = Run(adk)

    events = await run.ask("Read the wiki")
    (pending,) = adk.held_approvals(events)
    assert pending.tool == STEP_UP
    assert pending.args == ARGS
    assert fake.pending() == [pending.approval_id]

    fake.decide(pending.approval_id, "approved")
    events = await run.send(adk.answer(pending, confirmed=True))

    assert _final(events) == "Read it."
    assert fake.tool_calls == [(STEP_UP, ARGS)]
    assert pending.approval_id not in _everything_the_model_read(fake)
    assert "Waiting for approval" not in _everything_the_model_read(fake)


async def test_a_call_confirmed_too_early_asks_again_under_the_same_approval(
    fake: FakeGateway, adk: ADKIntegration
) -> None:
    fake.model_script += [_use(STEP_UP), [{"type": "text", "text": "Still waiting."}], _use(STEP_UP)]
    run = Run(adk)
    (first,) = adk.held_approvals(await run.ask("Read the wiki"))

    events = await run.send(adk.answer(first, confirmed=True))  # nobody decided yet
    assert HOLD_MESSAGE in json.dumps(_responses(events))
    events = await run.ask("Try again")

    (again,) = adk.held_approvals(events)
    assert again.approval_id == first.approval_id
    assert fake.pending() == [first.approval_id]  # no second approval
    assert fake.tool_calls == []


async def test_a_call_that_went_through_does_not_reuse_its_spent_approval(
    fake: FakeGateway, adk: ADKIntegration
) -> None:
    """After a held call ran, the same call a second time is held again under a new approval."""
    fake.model_script += [_use(STEP_UP), [{"type": "text", "text": "Read it."}], _use(STEP_UP)]
    run = Run(adk)
    (first,) = adk.held_approvals(await run.ask("Read the wiki"))
    fake.decide(first.approval_id, "approved")
    await run.send(adk.answer(first, confirmed=True))
    assert fake.tool_calls == [(STEP_UP, ARGS)]

    (second,) = adk.held_approvals(await run.ask("Read it again"))

    assert second.approval_id != first.approval_id
    assert fake.tool_calls == [(STEP_UP, ARGS)], "the second call waits for its own approval"


async def test_a_declined_call_is_not_sent(fake: FakeGateway, adk: ADKIntegration) -> None:
    fake.model_script += [_use(STEP_UP), [{"type": "text", "text": "Not done."}]]
    run = Run(adk)
    (pending,) = adk.held_approvals(await run.ask("Read the wiki"))
    sent = len(fake.tool_requests())

    events = await run.send(adk.answer(pending, confirmed=False))

    assert len(fake.tool_requests()) == sent
    assert "Not run" in json.dumps(_responses(events))


async def test_a_model_written_approval_is_removed(fake: FakeGateway, adk: ADKIntegration) -> None:
    fake.model_script += [_use(STEP_UP, **{APPROVAL_ARGUMENT: "stolen"})]
    await Run(adk).ask("Read the wiki")
    for _, params in fake.tool_requests():
        assert APPROVAL_ARGUMENT not in params["arguments"]


def test_held_approvals_ignores_other_calls() -> None:
    call = types.FunctionCall(id="c1", name="adk_request_confirmation", args={"toolConfirmation": {"payload": "x"}})
    other = types.FunctionCall(id="c2", name="lookup", args={})
    event = Event(
        author="a",
        content=types.Content(role="model", parts=[types.Part(function_call=call), types.Part(function_call=other)]),
    )
    assert ADKIntegration.held_approvals([event]) == []


# --- what the integration guards ------------------------------------------------------------------------


async def test_google_mtls_is_kept_off_the_gateway(adk: ADKIntegration, monkeypatch: pytest.MonkeyPatch) -> None:
    import google.auth

    def probed(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Google credentials were probed for the AuthFI gateway")

    monkeypatch.setattr(google.auth, "default", probed)
    toolset = adk.toolset()
    assert await toolset._mcp_session_manager._get_mtls_transport() is None
    assert len(await toolset.get_tools()) == 3


def test_a_moved_mtls_seam_fails_loudly() -> None:
    with pytest.raises(IntegrationError, match="tested with"):
        _no_google_mtls(SimpleNamespace())  # type: ignore[arg-type]
    with pytest.raises(IntegrationError):
        _no_google_mtls(SimpleNamespace(_mcp_session_manager=SimpleNamespace()))  # type: ignore[arg-type]


def test_tracing_has_no_content_unless_asked(adk: ADKIntegration, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "service.name=x,authfi.agent_id=old")
    adk.configure_tracing()
    import os

    assert os.environ["ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS"] == "false"
    assert os.environ["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] == "NO_CONTENT"
    assert (
        os.environ["OTEL_RESOURCE_ATTRIBUTES"] == f"service.name=x,authfi.agent_id={AGENT},authfi.run_id={adk.run_id}"
    )
    adk.configure_tracing(capture_content=True)
    assert os.environ["ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS"] == "true"
    assert os.environ["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] == "SPAN_ONLY"
    monkeypatch.delenv("ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS")
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT")


@pytest.fixture(scope="module")
def spans() -> Iterator[Any]:
    """An in-memory exporter on the global provider, which is put back after the module: a global provider left set
    makes every later client in the process (the Anthropic SDK's, for one) trace and send its own traceparent."""
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.util._once import Once

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trace, "_TRACER_PROVIDER", None)
        patch.setattr(trace, "_TRACER_PROVIDER_SET_ONCE", Once())
        trace.set_tracer_provider(provider)
        yield exporter


@pytest.mark.parametrize("capture_content", [False, True])
async def test_spans_carry_no_token_and_content_only_when_asked(
    fake: FakeGateway, adk: ADKIntegration, spans: Any, monkeypatch: pytest.MonkeyPatch, capture_content: bool
) -> None:
    for name in ("ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS", "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"):
        monkeypatch.delenv(name, raising=False)
    adk.configure_tracing(capture_content=capture_content)
    spans.clear()
    fake.model_script += [_use(ALLOWED), [{"type": "text", "text": "Done."}]]

    await Run(adk).ask("my email is ada@example.com")
    exported = json.dumps([dict(span.attributes or {}) for span in spans.get_finished_spans()], default=str)

    assert "claude-haiku-5-5" in exported  # the model call was traced
    for token in fake.minted:
        assert token not in exported
    assert ("ada@example.com" in exported) is capture_content


async def test_a_blocking_credential_is_refused(fake: FakeGateway, key: AgentKey) -> None:
    from authfi import AuthFI

    with AuthFI(fake.issuer) as af, pytest.raises(ConfigurationError, match="asyncio"):
        ADKIntegration(af.agent(AGENT, key))  # type: ignore[arg-type]


def test_the_credential_arguments_are_the_integrations(adk: ADKIntegration) -> None:
    with pytest.raises(ConfigurationError, match="api_key"):
        adk.model("m", api_key="x")


async def test_your_callbacks_run_after_these(adk: ADKIntegration) -> None:
    async def mine(*args: Any) -> None:
        return None

    agent = adk.agent(name="a", instruction="i", model="m", before_tool_callback=mine, after_tool_callback=[mine])
    assert agent.before_tool_callback == [adk.before_tool_callback, mine]
    assert agent.after_tool_callback == [adk.after_tool_callback, mine]


async def test_with_google_credentials_present_the_gateway_still_gets_the_agents_token(
    fake: FakeGateway, adk: ADKIntegration, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With Application Default Credentials ADK swaps in Google's mTLS client, which sends no AuthFI token."""
    import google.auth
    import httpx
    from google.adk.tools.mcp_tool import mcp_session_manager as manager

    through_google: list[httpx.Request] = []

    class GoogleTransport(httpx.AsyncBaseTransport):
        def __init__(self, auth_session: Any) -> None:
            pass

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            through_google.append(request)
            return httpx.Response(500, request=request)

    class MtlsSession:
        is_mtls = True

        def __init__(self, credentials: Any) -> None:
            pass

        async def configure_mtls_channel(self) -> None:
            pass

    def default_credentials(**_: Any) -> tuple[object, str]:
        return object(), "a-project"

    def refreshable(*_: Any, **__: Any) -> object:
        return object()

    monkeypatch.setattr(google.auth, "default", default_credentials)
    monkeypatch.setattr(manager, "_AIO_SUPPORTED", True)
    monkeypatch.setattr(manager, "AsyncAuthorizedSession", MtlsSession)
    monkeypatch.setattr(manager, "_RefreshableAsyncCredentials", refreshable)
    monkeypatch.setattr(manager, "_GoogleAuthAsyncTransport", GoogleTransport)
    monkeypatch.setenv("GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")

    tools = await adk.toolset().get_tools()

    assert len(tools) == 3
    assert through_google == []  # nothing went through Google's client
    listed = [r for r in fake.requests if r["path"].endswith("/gateway/mcp")]
    assert listed
    assert all(r["headers"]["authorization"].startswith("Bearer tok-minted-") for r in listed)


REFUSED = "MCP tool execution failed: The AuthFI gateway refused this credential"


async def test_a_refused_token_is_read_from_the_calls_own_response_not_from_shared_state(
    adk: ADKIntegration,
) -> None:
    """ADK may run tool calls in parallel: call B's success clears the gateway's field before A's callback runs."""
    adk.gateway.token_refused = None  # what a parallel success leaves behind
    tool = SimpleNamespace(name=ALLOWED)
    context = SimpleNamespace(tool_confirmation=None)
    with pytest.raises(GatewayTokenRefused):
        await adk.after_tool_callback(tool, dict(ARGS), context, {"error": REFUSED})  # type: ignore[arg-type]


async def test_an_unrelated_tool_error_does_not_raise_a_stale_refusal(adk: ADKIntegration) -> None:
    adk.gateway.token_refused = GatewayTokenRefused(adk.gateway.mcp_url, None)  # left by another call
    tool = SimpleNamespace(name=ALLOWED)
    context = SimpleNamespace(tool_confirmation=None)
    assert await adk.after_tool_callback(tool, dict(ARGS), context, {"error": "repo not found"}) is None  # type: ignore[arg-type]


def test_the_pending_approval_extends_the_one_vocabulary() -> None:
    from authfi.adk import PendingApproval
    from authfi.gateway import PendingApproval as Base

    assert issubclass(PendingApproval, Base)
    assert list(PendingApproval.__dataclass_fields__) == ["approval_id", "tool", "args", "call_id"]


async def test_export_steps_sends_adks_spans_to_authfi_with_no_content(
    fake: FakeGateway, adk: ADKIntegration, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("opentelemetry.sdk")
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http")
    import asyncio
    import os

    from opentelemetry.sdk.trace import TracerProvider

    for name in ("ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS", "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "")
    provider = TracerProvider()
    assert adk.export_steps(tracer_provider=provider) is provider
    assert os.environ["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] == "NO_CONTENT"
    assert f"authfi.run_id={adk.run_id}" in os.environ["OTEL_RESOURCE_ATTRIBUTES"]
    await adk.gateway.source.token()  # the credential's loop is known once it has been used

    with provider.get_tracer("adk").start_as_current_span(
        "invoke_agent research", attributes={"gen_ai.input.messages": "ada@example.com"}
    ):
        pass
    await asyncio.to_thread(provider.force_flush)
    await asyncio.to_thread(provider.shutdown)

    (step,) = fake.exported_spans()
    assert step["attributes"]["authfi.agent_id"] == AGENT
    assert step["attributes"]["authfi.run_id"] == adk.run_id
    assert "gen_ai.input.messages" not in step["attributes"]
    assert step["headers"]["authorization"].startswith("Bearer tok-minted-")


# --- every gateway call names the step that made it -------------------------------------------------------


@pytest.fixture
def global_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    """ADK traces through the global OpenTelemetry provider: give this test a fresh one."""
    from google.adk.telemetry import tracing
    from opentelemetry import trace
    from opentelemetry.util._once import Once

    monkeypatch.setattr(trace, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(trace, "_TRACER_PROVIDER_SET_ONCE", Once())
    if hasattr(tracing.tracer, "_real_tracer"):  # a proxy that an earlier test may have bound to its provider
        monkeypatch.setattr(tracing.tracer, "_real_tracer", None)


def _step_of(headers: dict[str, str]) -> tuple[str, str, str]:
    """``(trace id, span id, flags)`` of a request's ``traceparent``."""
    _, trace_id, span_id, flags = headers["traceparent"].split("-")
    return trace_id, span_id, flags


async def test_a_model_call_and_a_tool_call_name_the_step_that_made_them(
    fake: FakeGateway, adk: ADKIntegration, global_tracing: None
) -> None:
    pytest.importorskip("opentelemetry.sdk")
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http")
    import asyncio

    provider = adk.export_steps()
    fake.model_script += [_use(ALLOWED), [{"type": "text", "text": "It has an overview."}]]

    await Run(adk).ask("Describe the wiki")
    await asyncio.to_thread(provider.force_flush)

    exported = {(s["trace_id"], s["span_id"]): s["name"] for s in fake.exported_spans()}
    models = [_step_of(r["headers"]) for r in fake.model_requests()]
    calls = [_step_of(headers) for headers, _ in fake.tool_requests()]
    assert len(models) == 2 and len(calls) == 1
    for trace_id, span_id, _ in models:
        assert exported[(trace_id, span_id)].startswith("generate_content ")
    assert models[0][1] != models[1][1]
    # The MCP session was opened inside the agent's step; the call names the tool's own.
    assert exported[calls[0][:2]] == f"execute_tool {ALLOWED}"
    provider.shutdown()


# --- approval_poll, and a restart --------------------------------------------------------------------


@pytest.fixture
def readable() -> Iterator[FakeGateway]:
    with FakeGateway(approvals_readable=True) as gateway:
        yield gateway


async def test_the_person_decides_and_the_run_continues_by_itself(readable: FakeGateway, key: AgentKey) -> None:
    async with AsyncAuthFI(readable.issuer) as af:
        adk = ADKIntegration(af.agent(AGENT, key), poll_interval=0.01)
        readable.model_script += [_use(STEP_UP), [{"type": "text", "text": "Read it."}]]
        run = Run(adk)
        (pending,) = adk.held_approvals(await run.ask("Read the wiki"))

        waiting = asyncio.ensure_future(adk.await_decision(pending))
        await asyncio.sleep(0.1)
        assert not waiting.done()
        readable.decide(pending.approval_id, "approved")
        answer = await asyncio.wait_for(waiting, 10)
        assert answer is not None
        events = await run.send(answer)

    assert _final(events) == "Read it."
    assert readable.tool_calls == [(STEP_UP, ARGS)]
    assert pending.approval_id not in _everything_the_model_read(readable)


@pytest.mark.parametrize("status", ["denied", "expired", "cancelled"])
async def test_a_decision_against_the_call_reaches_the_model_as_not_run(
    readable: FakeGateway, key: AgentKey, status: str
) -> None:
    async with AsyncAuthFI(readable.issuer) as af:
        adk = ADKIntegration(af.agent(AGENT, key), poll_interval=0.01)
        readable.model_script += [_use(STEP_UP), [{"type": "text", "text": "Not done."}]]
        run = Run(adk)
        (pending,) = adk.held_approvals(await run.ask("Read the wiki"))
        readable.decide(pending.approval_id, status)
        answer = await adk.await_decision(pending)
        assert answer is not None
        events = await run.send(answer)

    assert _final(events) == "Not done."
    assert readable.tool_calls == []
    assert "Not run" in _everything_the_model_read(readable)


async def test_no_decision_in_time_is_none_and_the_approval_stays_open(readable: FakeGateway, key: AgentKey) -> None:
    async with AsyncAuthFI(readable.issuer) as af:
        adk = ADKIntegration(af.agent(AGENT, key), poll_interval=0.01, approval_timeout=0.05)
        readable.model_script += [_use(STEP_UP)]
        (pending,) = adk.held_approvals(await Run(adk).ask("Read the wiki"))
        assert await adk.await_decision(pending) is None
    assert readable.pending() == [pending.approval_id]


async def test_an_agent_revoked_while_waiting_raises(readable: FakeGateway, key: AgentKey) -> None:
    async with AsyncAuthFI(readable.issuer) as af:
        adk = ADKIntegration(af.agent(AGENT, key), poll_interval=0.01)
        readable.model_script += [_use(STEP_UP)]
        (pending,) = adk.held_approvals(await Run(adk).ask("Read the wiki"))
        readable.revoked = True
        with pytest.raises(ApprovalUnavailable):
            await adk.await_decision(pending)


async def test_a_restarted_process_resumes_the_session_with_the_approval(readable: FakeGateway, key: AgentKey) -> None:
    async with AsyncAuthFI(readable.issuer) as af:
        first = Run(ADKIntegration(af.agent(AGENT, key)))
        readable.model_script += [_use(STEP_UP), [{"type": "text", "text": "Read it."}]]
        (pending,) = ADKIntegration.held_approvals(await first.ask("Read the wiki"))
    readable.decide(pending.approval_id, "approved")

    async with AsyncAuthFI(readable.issuer) as af2:  # a new process: a new integration; only the session carries over
        second = Run(ADKIntegration(af2.agent(AGENT, key)), sessions=first.runner.session_service)
        second.session_id = first.session_id
        events = await second.send(ADKIntegration.answer(pending, confirmed=True))

    assert _final(events) == "Read it."
    assert readable.tool_calls == [(STEP_UP, ARGS)]
    assert len(readable.approvals) == 1
    assert pending.approval_id not in _everything_the_model_read(readable)


# --- where the content of a model request came from (AuthFI-Input-Source) --------------------------------------------

ODD_REQUEST = '{"messages": [{"role": "user", "content": [{"type": "video"}]}], "max_tokens": 1}'


async def test_a_tool_result_in_the_next_model_request_is_marked_and_the_persons_own_first_turn_is_not(
    fake: FakeGateway,
    adk: ADKIntegration,
) -> None:
    fake.model_script += [_use(ALLOWED), [{"type": "text", "text": "Read it."}]]

    await Run(adk).ask("Describe the wiki")

    assert fake.input_sources() == [None, "untrusted"]


async def test_a_run_of_only_what_the_person_said_sends_no_mark(fake: FakeGateway, adk: ADKIntegration) -> None:
    fake.model_script += [[{"type": "text", "text": "Hello."}]]

    await Run(adk).ask("Hello")

    assert fake.input_sources() == [None]


async def test_a_model_request_whose_shape_the_sdk_cannot_read_is_marked(
    fake: FakeGateway, adk: ADKIntegration
) -> None:
    gateway = adk.gateway
    url = gateway.model_base_url("anthropic") + "/v1/messages"

    await gateway.http_client().post(url, content=ODD_REQUEST, headers={"content-type": "application/json"})

    assert fake.input_sources() == ["untrusted"]
