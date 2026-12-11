"""authfi.openai_agents: the SDK's own Runner, LiteLLM and MCP client against a real-HTTP stand-in for the gateway."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from typing import Any, cast

import pytest

pytest.importorskip("agents")

from agents import Agent, ModelSettings, Runner, RunResult, RunState
from agents.items import ToolCallOutputItem
from agents.models.interface import ModelTracing
from agents.tracing import TracingProcessor
from agents.tracing.spans import Span
from agents.tracing.traces import Trace

from authfi import AgentKey, ApprovalUnavailable, AsyncAuthFI, AuthFI, ConfigurationError, GatewayTokenRefused
from authfi._protocol.ids import step_traceparent
from authfi.gateway import APPROVAL_ARGUMENT, HOLD_MESSAGE
from authfi.openai_agents import AuthFIMCPServer, AuthFITraceProcessor, OpenAIAgentsIntegration
from tests.fake_gateway import ALLOWED, NEVER, STEP_UP, UNGRANTED, FakeGateway

AGENT = "agt_openai1"
PROMPT = "Look up the wiki; my email is ada@example.com"


@pytest.fixture(scope="module")
def key() -> AgentKey:
    return AgentKey.generate(kid="k1")


@pytest.fixture
def fake() -> Iterator[FakeGateway]:
    with FakeGateway() as gateway:
        yield gateway


@pytest.fixture
async def integration(fake: FakeGateway, key: AgentKey) -> AsyncIterator[OpenAIAgentsIntegration]:
    async with AsyncAuthFI(fake.issuer) as af:
        integration = OpenAIAgentsIntegration(af.agent(AGENT, key))
        integration.configure_tracing()
        yield integration


@pytest.fixture
async def tools(integration: OpenAIAgentsIntegration) -> AsyncIterator[AuthFIMCPServer]:
    async with integration.mcp_server() as server:
        yield server


def _agent(integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer | None = None) -> Agent[Any]:
    return Agent(
        name="research",
        model=integration.model("claude-haiku-5-5"),
        mcp_servers=[tools] if tools else [],
    )


def _use(name: str, **args: Any) -> list[dict[str, Any]]:
    return [{"type": "tool_use", "name": name, "input": {"repoName": "pallets/flask", **args}}]


def _outputs(result: RunResult) -> list[str]:
    return [json.dumps(item.output, default=str) for item in result.new_items if isinstance(item, ToolCallOutputItem)]


def _everything_the_model_read(fake: FakeGateway) -> str:
    return json.dumps([r["json"] for r in fake.model_requests()])


# --- the model --------------------------------------------------------------------------------------


async def test_the_model_carries_the_agents_token_and_no_openai_key(
    fake: FakeGateway, integration: OpenAIAgentsIntegration
) -> None:
    result = await Runner.run(_agent(integration), PROMPT, run_config=integration.run_config())

    assert result.final_output == "Done."
    (request,) = fake.model_requests()
    assert request["path"] == "/gateway/llm/v1/messages"
    assert request["headers"]["authorization"] == "Bearer tok-minted-1"
    assert request["headers"].get("x-api-key") in (None, "authfi-sets-the-token-per-request")


async def test_an_openai_compatible_model_uses_the_gateways_client(
    fake: FakeGateway, integration: OpenAIAgentsIntegration
) -> None:
    agent = Agent(name="research", model=integration.model("gpt-5-mini", api="openai"))
    result = await Runner.run(agent, PROMPT, run_config=integration.run_config())

    assert result.final_output == "Done."
    chat = [r for r in fake.requests if r["path"].endswith("/v1/chat/completions")]
    assert chat[0]["path"] == "/gateway/llm/v1/chat/completions"
    assert chat[0]["headers"]["authorization"] == "Bearer tok-minted-1"


async def test_a_streamed_run_carries_the_token_too(fake: FakeGateway, integration: OpenAIAgentsIntegration) -> None:
    result = Runner.run_streamed(_agent(integration), PROMPT, run_config=integration.run_config())
    async for _ in result.stream_events():
        pass
    assert result.final_output == "Done."
    assert fake.model_requests()[0]["headers"]["authorization"] == "Bearer tok-minted-1"
    assert fake.model_requests()[0]["json"]["stream"] is True


async def test_a_refused_token_ends_a_streamed_run(fake: FakeGateway, integration: OpenAIAgentsIntegration) -> None:
    fake.revoked = True
    result = Runner.run_streamed(_agent(integration), PROMPT, run_config=integration.run_config())
    with pytest.raises(GatewayTokenRefused):
        async for _ in result.stream_events():
            pass


def test_only_the_gateways_apis(integration: OpenAIAgentsIntegration) -> None:
    with pytest.raises(ConfigurationError, match="gemini"):
        integration.model("x", api="gemini")  # type: ignore[arg-type]


async def test_a_refused_token_ends_the_run(fake: FakeGateway, integration: OpenAIAgentsIntegration) -> None:
    fake.revoked = True
    with pytest.raises(GatewayTokenRefused):
        await Runner.run(_agent(integration), PROMPT, run_config=integration.run_config())


# --- tools ------------------------------------------------------------------------------------------


async def test_tools_keep_the_gateways_names_and_leave_out_never_allowed(tools: AuthFIMCPServer) -> None:
    names = [tool.name for tool in await tools.list_tools()]
    assert names == [ALLOWED, UNGRANTED, STEP_UP]
    assert NEVER not in names


async def test_never_allowed_tools_on_request(integration: OpenAIAgentsIntegration) -> None:
    async with integration.mcp_server(include_never_allowed=True) as server:
        assert NEVER in [tool.name for tool in await server.list_tools()]


async def test_an_allowed_call(fake: FakeGateway, integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer) -> None:
    fake.model_script += [_use(ALLOWED), [{"type": "text", "text": "Read it."}]]

    result = await Runner.run(_agent(integration, tools), PROMPT, run_config=integration.run_config())

    assert result.final_output == "Read it."
    assert fake.tool_calls == [(ALLOWED, {"repoName": "pallets/flask"})]
    for headers, _ in fake.tool_requests():
        assert headers["authorization"].startswith("Bearer tok-minted-")


async def test_a_refusal_reaches_the_model_naming_why(
    fake: FakeGateway, integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer
) -> None:
    fake.model_script += [_use(UNGRANTED), [{"type": "text", "text": "I cannot."}]]

    result = await Runner.run(_agent(integration, tools), PROMPT, run_config=integration.run_config())

    (output,) = _outputs(result)
    assert "ETOOL003" in output
    assert "mcp:deepwiki.ask_question" in output
    assert "An error occurred" not in output
    assert result.final_output == "I cannot."


# --- approvals --------------------------------------------------------------------------------------


async def _paused(fake: FakeGateway, integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer, **args: Any) -> Any:
    fake.model_script += [_use(STEP_UP, **args), [{"type": "text", "text": "Finished."}]]
    agent = _agent(integration, tools)
    result = await Runner.run(agent, PROMPT, run_config=integration.run_config())
    assert result.interruptions
    assert fake.tool_requests() == []  # paused before the call
    return agent, result


async def test_a_call_that_may_need_approval_pauses_and_runs_once_approved(
    fake: FakeGateway, integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer
) -> None:
    agent, result = await _paused(fake, integration, tools)
    state = result.to_state()

    (waiting,) = await tools.resolve(state, result.interruptions)
    assert waiting.tool == STEP_UP
    assert waiting.args == {"repoName": "pallets/flask"}
    assert fake.pending() == [waiting.approval_id]
    assert await tools.resolve(state, result.interruptions) != []  # nobody decided: still waiting

    fake.decide(waiting.approval_id, "approved")
    assert await tools.resolve(state, result.interruptions) == []
    result = await Runner.run(agent, state, run_config=integration.run_config())

    assert result.final_output == "Finished."
    assert fake.tool_calls == [(STEP_UP, {"repoName": "pallets/flask"})]  # once
    assert "answered for pallets/flask" in _outputs(result)[0]
    assert waiting.approval_id not in _everything_the_model_read(fake)
    assert "Waiting for approval" not in _everything_the_model_read(fake)


async def test_a_denied_call_reaches_the_model_as_refused(
    fake: FakeGateway, integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer
) -> None:
    agent, result = await _paused(fake, integration, tools)
    state = result.to_state()
    (waiting,) = await tools.resolve(state, result.interruptions)
    fake.decide(waiting.approval_id, "denied")

    assert await tools.resolve(state, result.interruptions) == []
    result = await Runner.run(agent, state, run_config=integration.run_config())

    assert "approval_denied" in _outputs(result)[0]
    assert fake.tool_calls == []


async def test_a_model_written_approval_is_removed(
    fake: FakeGateway, integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer
) -> None:
    _, result = await _paused(fake, integration, tools, **{APPROVAL_ARGUMENT: "stolen"})
    await tools.resolve(result.to_state(), result.interruptions)
    for _, params in fake.tool_requests():
        assert APPROVAL_ARGUMENT not in params["arguments"]


async def test_a_hold_the_tool_did_not_announce(fake: FakeGateway, tools: AuthFIMCPServer) -> None:
    await tools.list_tools()
    held = await tools.call_tool(STEP_UP, {"repoName": "x"})
    assert held.isError
    assert held.content[0].text == HOLD_MESSAGE  # type: ignore[union-attr]

    # The tool now pauses the run before its next call, and a resolve carries the approval.
    unannounced = (await tools.list_tools())[0].model_copy(update={"name": STEP_UP, "annotations": None})
    assert tools._needs_approval(None, None, unannounced)  # type: ignore[arg-type]
    (approval_id,) = fake.pending()
    fake.decide(approval_id, "approved")
    answered = await tools.call_tool(STEP_UP, {"repoName": "x"})
    assert not answered.isError
    assert fake.tool_calls == [(STEP_UP, {"repoName": "x"})]


async def test_resolve_ignores_what_is_not_its_own(tools: AuthFIMCPServer) -> None:
    from agents.items import ToolApprovalItem

    other = ToolApprovalItem(agent=Agent(name="a"), raw_item={"name": "lookup", "arguments": "{}"})
    assert await tools.resolve(None, [other, "not an item"]) == []  # type: ignore[arg-type]


async def test_resolve_skips_calls_it_cannot_read(tools: AuthFIMCPServer) -> None:
    from agents.items import ToolApprovalItem

    await tools.list_tools()
    broken = [
        ToolApprovalItem(agent=Agent(name="a"), raw_item={"name": ALLOWED, "arguments": "{not json"}),
        ToolApprovalItem(agent=Agent(name="a"), raw_item={"name": ALLOWED, "arguments": "[1]"}),
        ToolApprovalItem(agent=Agent(name="a"), raw_item={"name": ALLOWED}),
    ]
    assert await tools.resolve(None, broken) == []  # type: ignore[arg-type]


async def test_a_refused_token_on_a_tool_call(fake: FakeGateway, tools: AuthFIMCPServer) -> None:
    await tools.list_tools()
    fake.revoked = True
    with pytest.raises(GatewayTokenRefused):
        await tools.call_tool(ALLOWED, {"repoName": "x"})


def test_the_integration_sets_the_servers_approval_and_address(integration: OpenAIAgentsIntegration) -> None:
    for argument in ("params", "require_approval"):
        given: dict[str, Any] = {argument: "x"}
        with pytest.raises(ConfigurationError, match=argument):
            integration.mcp_server(**given)


# --- tracing ----------------------------------------------------------------------------------------


class Capture(TracingProcessor):
    def __init__(self) -> None:
        self.exported: list[str] = []

    def on_trace_start(self, trace: Trace) -> None:
        self.exported.append(json.dumps(trace.export(), default=str))

    def on_trace_end(self, trace: Trace) -> None:
        pass

    def on_span_start(self, span: Span[Any]) -> None:
        pass

    def on_span_end(self, span: Span[Any]) -> None:
        self.exported.append(json.dumps(span.export(), default=str))

    def shutdown(self) -> None:
        pass

    def force_flush(self) -> None:
        pass


def test_the_trace_processor_hands_everything_on() -> None:
    calls: list[str] = []

    class Inner(Capture):
        def on_trace_end(self, trace: Trace) -> None:
            calls.append("trace_end")

        def on_span_start(self, span: Span[Any]) -> None:
            calls.append("span_start")

        def shutdown(self) -> None:
            calls.append("shutdown")

        def force_flush(self) -> None:
            calls.append("flush")

    wrapped = AuthFITraceProcessor(Inner())
    wrapped.on_trace_end(None)  # type: ignore[arg-type]
    wrapped.on_span_start(None)  # type: ignore[arg-type]
    wrapped.force_flush()
    wrapped.shutdown()
    assert calls == ["trace_end", "span_start", "flush", "shutdown"]


@pytest.mark.parametrize("capture_content", [False, True])
async def test_traces_carry_no_token_and_content_only_when_asked(
    fake: FakeGateway, integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer, capture_content: bool
) -> None:
    capture = Capture()
    integration.configure_tracing([capture], capture_content=capture_content)
    fake.model_script += [_use(ALLOWED), [{"type": "text", "text": "Read it."}]]

    await Runner.run(
        _agent(integration, tools), PROMPT, run_config=integration.run_config(capture_content=capture_content)
    )
    integration.configure_tracing()
    exported = "\n".join(capture.exported)

    assert AGENT in exported  # the trace was recorded, naming the agent
    for token in fake.minted:
        assert token not in exported
    assert ("ada@example.com" in exported) is capture_content


def test_tracing_off_without_processors_and_a_jwt_key_is_named(
    integration: OpenAIAgentsIntegration, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "eyJhbGciOi.x.y")
    assert integration.configure_tracing() == []
    assert "OPENAI_API_KEY holds a JWT" in caplog.text
    wrapped = AuthFITraceProcessor(Capture())
    assert integration.configure_tracing([wrapped]) == [wrapped]
    integration.configure_tracing()


def test_a_blocking_credential_is_refused(fake: FakeGateway, key: AgentKey) -> None:
    with AuthFI(fake.issuer) as af, pytest.raises(ConfigurationError, match="asyncio"):
        OpenAIAgentsIntegration(af.agent(AGENT, key))  # type: ignore[arg-type]


def test_run_config_names_the_agent(integration: OpenAIAgentsIntegration) -> None:
    config = integration.run_config(trace_metadata={"case": "1"})
    assert config.trace_metadata == {"case": "1", "authfi_agent_id": AGENT, "authfi_run_id": integration.run_id}
    assert config.trace_include_sensitive_data is False


# --- the processor is the net for a run started without run_config() -----------------------------------

MARKER = "PRIVATE-CONTENT-4411"
SECRET = "Bearer SECRET-TOKEN-4411"


class _Answer:
    id = "resp_42"

    def __init__(self) -> None:
        self.output = [MARKER]


def _spans() -> list[Any]:
    from agents.tracing.span_data import (
        CustomSpanData,
        FunctionSpanData,
        GenerationSpanData,
        ResponseSpanData,
        SpeechGroupSpanData,
        SpeechSpanData,
        TranscriptionSpanData,
    )

    config = {
        "temperature": 0.2,
        "extra_headers": {"Authorization": SECRET},
        "extra_args": {"note": SECRET},
        "extra_query": {"q": SECRET},
    }
    return [
        GenerationSpanData(
            input=[{"content": MARKER}], output=[{"content": MARKER}], model="m", model_config=dict(config)
        ),
        FunctionSpanData(name="f", input=MARKER, output=MARKER),
        ResponseSpanData(response=_Answer(), input=MARKER),  # type: ignore[arg-type]
        CustomSpanData(name="c", data={"note": MARKER}),
        SpeechSpanData(input=MARKER, output=MARKER, model="m", model_config=dict(config)),
        SpeechGroupSpanData(input=MARKER),
        TranscriptionSpanData(input=MARKER, output=MARKER, model="m", model_config=dict(config)),
    ]


class _Seen(Capture):
    """Records the attributes of every span it is handed, as a processor reading them would see them."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[str] = []

    def on_span_end(self, span: Span[Any]) -> None:
        data = span.span_data
        names = cast(tuple[str, ...], type(data).__slots__)  # pyright: ignore[reportUnknownMemberType]
        attributes = {name: getattr(data, name, None) for name in names}
        self.seen.append(json.dumps(attributes, default=_describe))


def _describe(value: object) -> str:
    return f"<{type(value).__name__} {vars(value) if hasattr(value, '__dict__') else ''}>"


class _Stub:
    def __init__(self, data: Any) -> None:
        self.span_data = data


@pytest.mark.parametrize("capture_content", [False, True])
def test_the_processor_removes_content_from_every_kind_of_span(capture_content: bool) -> None:
    inner = _Seen()
    processor = AuthFITraceProcessor(inner, capture_content=capture_content)
    for data in _spans():
        processor.on_span_end(_Stub(data))  # type: ignore[arg-type]
    text = "\n".join(inner.seen)
    assert len(inner.seen) == 7
    assert (MARKER in text) is capture_content
    assert SECRET not in text  # a header is never content, so it comes off either way
    assert "SECRET-TOKEN" not in text
    assert "temperature" in text  # the other settings are metadata, and stay


def test_a_response_span_keeps_its_id_and_loses_its_answer() -> None:
    from agents.tracing.span_data import ResponseSpanData

    data = ResponseSpanData(response=_Answer(), input=MARKER)  # type: ignore[arg-type]
    AuthFITraceProcessor(_Seen()).on_span_end(_Stub(data))  # type: ignore[arg-type]
    assert data.response is None
    assert data.input is None
    assert data.export()["response_id"] == "resp_42"


async def test_a_run_without_run_config_reaches_the_processor_without_content(
    fake: FakeGateway, integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer
) -> None:
    capture = Capture()
    integration.configure_tracing([capture])
    fake.model_script += [_use(ALLOWED), [{"type": "text", "text": "Read it."}]]
    await Runner.run(_agent(integration, tools), PROMPT)  # the SDK's own default: content on
    integration.configure_tracing()
    exported = "\n".join(capture.exported)
    assert AGENT not in exported  # no run_config(), so no metadata; the run was still recorded
    assert "generation" in exported or "function" in exported
    assert "ada@example.com" not in exported
    for token in fake.minted:
        assert token not in exported


async def test_the_sdk_itself_records_no_token_in_a_generation_spans_model_config(
    fake: FakeGateway, integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer
) -> None:
    """The token rides in ``extra_headers``; this fails if a later SDK starts recording that setting."""
    from agents.tracing import set_trace_processors, set_tracing_disabled
    from agents.tracing.span_data import GenerationSpanData

    configs: list[str] = []

    class Raw(_Seen):
        def on_span_end(self, span: Span[Any]) -> None:
            if isinstance(span.span_data, GenerationSpanData):
                configs.append(json.dumps(span.span_data.model_config, default=str))

    set_trace_processors([Raw()])
    set_tracing_disabled(False)
    try:
        fake.model_script += [_use(ALLOWED), [{"type": "text", "text": "Read it."}]]
        await Runner.run(_agent(integration, tools), PROMPT, run_config=integration.run_config())
    finally:
        integration.configure_tracing()
    assert configs, "no generation span was recorded"
    for token in fake.minted:
        assert token not in "".join(configs)


async def test_no_processors_means_no_tracing_even_for_one_added_afterwards(
    fake: FakeGateway, integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer
) -> None:
    from agents.tracing import add_trace_processor, set_trace_processors

    integration.configure_tracing()
    late = Capture()
    add_trace_processor(late)
    try:
        fake.model_script += [_use(ALLOWED), [{"type": "text", "text": "Read it."}]]
        await Runner.run(_agent(integration, tools), PROMPT, run_config=integration.run_config())
    finally:
        set_trace_processors([])
        integration.configure_tracing()
    assert late.exported == []


def test_configure_tracing_does_not_write_the_environment(
    integration: OpenAIAgentsIntegration, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    monkeypatch.delenv("OPENAI_AGENTS_TRACE_INCLUDE_SENSITIVE_DATA", raising=False)
    integration.configure_tracing([Capture()], capture_content=True)
    integration.configure_tracing()
    assert "OPENAI_AGENTS_TRACE_INCLUDE_SENSITIVE_DATA" not in os.environ


def test_there_is_one_pending_approval_vocabulary() -> None:
    from authfi.gateway import PendingApproval as Base
    from authfi.openai_agents import PendingApproval

    assert issubclass(PendingApproval, Base)
    assert [f for f in PendingApproval.__dataclass_fields__] == ["approval_id", "tool", "args", "item"]


async def test_export_steps_sends_the_agents_steps_to_authfi_without_the_words(
    fake: FakeGateway, integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer
) -> None:
    pytest.importorskip("opentelemetry.sdk")
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http")
    from opentelemetry.sdk.trace import TracerProvider

    provider = TracerProvider()
    integration.export_steps(tracer_provider=provider)
    fake.model_script += [_use(ALLOWED), [{"type": "text", "text": "Read it."}]]

    await Runner.run(_agent(integration, tools), PROMPT, run_config=integration.run_config(capture_content=True))
    integration.configure_tracing()
    await asyncio.to_thread(provider.force_flush)
    await asyncio.to_thread(provider.shutdown)

    steps = fake.exported_spans()
    names = [s["name"] for s in steps]
    assert any(n.startswith("workflow ") for n in names)
    assert any(n.startswith("invoke_agent ") for n in names)
    assert any(n.startswith("execute_tool ") for n in names)
    assert any(n.startswith("chat ") for n in names)
    for step in steps:
        assert step["attributes"]["authfi.agent_id"] == AGENT
        assert step["attributes"]["authfi.run_id"] == integration.run_id
        assert step["headers"]["authorization"].startswith("Bearer tok-minted-")
    posted = b"".join(r["body"] for r in fake.requests if r["path"] == "/gateway/otlp/v1/traces")
    assert b"ada@example.com" not in posted  # the bridge never reads the words
    assert not any(t.encode() in posted for t in fake.minted)
    execute = next(s for s in steps if s["name"].startswith("execute_tool "))
    chat = next(s for s in steps if s["name"].startswith("chat "))
    assert execute["attributes"]["gen_ai.operation.name"] == "execute_tool"
    assert execute["name"] == f"execute_tool {execute['attributes']['gen_ai.tool.name']}"
    assert execute["attributes"]["gen_ai.tool.name"] == ALLOWED
    assert chat["attributes"]["gen_ai.operation.name"] == "chat"


def test_the_steps_processor_names_every_kind_of_step() -> None:
    from agents.tracing.span_data import (
        AgentSpanData,
        FunctionSpanData,
        GenerationSpanData,
        GuardrailSpanData,
        HandoffSpanData,
        MCPListToolsSpanData,
    )

    from authfi.openai_agents import _step  # pyright: ignore[reportPrivateUsage]

    name, attrs = _step(AgentSpanData(name="a"))
    assert name == "invoke_agent a"
    assert {k: v for k, v in attrs.items() if not k.startswith("authfi.")} == {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": "a",
    }
    assert _step(FunctionSpanData(name="t", input="secret", output="secret"))[0] == "execute_tool t"
    name, attrs = _step(GenerationSpanData(model="m", usage={"input_tokens": 3, "output_tokens": 4, "other": 1}))
    assert name == "chat m"
    assert {k: v for k, v in attrs.items() if not k.startswith("authfi.")} == {
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": "m",
        "gen_ai.usage.input_tokens": 3,
        "gen_ai.usage.output_tokens": 4,
    }
    assert _step(HandoffSpanData("a", "b"))[0] == "handoff a to b"
    assert _step(HandoffSpanData(None, None))[0] == "handoff ? to ?"
    name, attrs = _step(GuardrailSpanData(name="g", triggered=True))
    assert name == "guardrail g" and attrs["authfi.step.kind"] == "guardrail"  # its outcome is set when the span ends
    assert _step(MCPListToolsSpanData(server="s"))[0] == "mcp_tools"


def test_the_steps_processor_survives_spans_it_never_saw_start() -> None:
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider

    from authfi.openai_agents import AuthFIStepsProcessor, _nanos  # pyright: ignore[reportPrivateUsage]

    processor = AuthFIStepsProcessor(TracerProvider())
    processor._end("never-started", None)  # pyright: ignore[reportPrivateUsage]
    processor.force_flush()
    processor.shutdown()
    assert _nanos(None) is None
    assert _nanos("not a time") is None
    assert _nanos("2026-10-29T10:00:00+00:00") == 1_793_268_000_000_000_000


# --- every gateway call names the step that made it -------------------------------------------------------


def _step_of(headers: dict[str, str]) -> tuple[str, str, str]:
    """``(trace id, span id, flags)`` of a request's ``traceparent``."""
    _, trace_id, span_id, flags = headers["traceparent"].split("-")
    return trace_id, span_id, flags


async def _flushed(integration: OpenAIAgentsIntegration, provider: Any) -> None:
    integration.configure_tracing()
    await asyncio.to_thread(provider.force_flush)
    await asyncio.to_thread(provider.shutdown)


async def test_a_model_call_and_a_tool_call_name_the_step_that_made_them(
    fake: FakeGateway, integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer
) -> None:
    pytest.importorskip("opentelemetry.sdk")
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http")
    from opentelemetry.sdk.trace import TracerProvider

    provider = TracerProvider()
    integration.export_steps(tracer_provider=provider)
    fake.model_script += [_use(ALLOWED), [{"type": "text", "text": "Read it."}]]

    await Runner.run(_agent(integration, tools), PROMPT, run_config=integration.run_config())
    await _flushed(integration, provider)

    exported = {(s["trace_id"], s["span_id"]): s["name"] for s in fake.exported_spans()}
    models = [_step_of(r["headers"]) for r in fake.model_requests()]
    calls = [_step_of(headers) for headers, _ in fake.tool_requests()]
    assert len(models) == 2 and len(calls) == 1
    for trace_id, span_id, flags in models:
        assert exported[(trace_id, span_id)].startswith("chat ") and flags == "01"
    assert models[0][1] != models[1][1]  # each model call is its own step
    trace_id, span_id, flags = calls[0]
    assert exported[(trace_id, span_id)] == f"execute_tool {ALLOWED}" and flags == "01"


async def test_a_call_made_when_steps_are_not_exported_names_no_step(
    fake: FakeGateway, integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer
) -> None:
    fake.model_script += [_use(ALLOWED), [{"type": "text", "text": "Read it."}]]

    await Runner.run(_agent(integration, tools), PROMPT, run_config=integration.run_config())

    assert step_traceparent(integration.source) is None  # nothing is exported, so there is no step to name
    for headers in [r["headers"] for r in fake.model_requests()] + [h for h, _ in fake.tool_requests()]:
        assert "traceparent" not in headers


async def test_a_model_call_outside_any_step_carries_no_traceparent(
    fake: FakeGateway, integration: OpenAIAgentsIntegration
) -> None:
    pytest.importorskip("opentelemetry.sdk")
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http")
    from opentelemetry.sdk.trace import TracerProvider

    provider = TracerProvider()
    steps = integration.export_steps(tracer_provider=provider)
    assert steps is provider
    fake.model_script += [[{"type": "text", "text": "Hi."}]]

    await integration.model("claude-haiku-5-5").get_response(  # not run by the Runner: no SDK span is current
        system_instructions=None,
        input="hi",
        model_settings=ModelSettings(),
        tools=[],
        output_schema=None,
        handoffs=[],
        tracing=ModelTracing.DISABLED,
        previous_response_id=None,
        conversation_id=None,
        prompt=None,
    )
    await _flushed(integration, provider)

    assert "traceparent" not in fake.model_requests()[0]["headers"]  # no step and no span: none is made up


# --- approval_poll, and a restart --------------------------------------------------------------------


@pytest.fixture
def readable() -> Iterator[FakeGateway]:
    with FakeGateway(approvals_readable=True) as gateway:
        yield gateway


async def test_resolve_waits_for_the_person_and_the_run_continues(readable: FakeGateway, key: AgentKey) -> None:
    async with AsyncAuthFI(readable.issuer) as af:
        integration = OpenAIAgentsIntegration(af.agent(AGENT, key))
        integration.configure_tracing()
        async with integration.mcp_server(approval_poll=True, poll_interval=0.01) as tools:
            agent, result = await _paused(readable, integration, tools)
            state = result.to_state()

            resolving = asyncio.ensure_future(tools.resolve(state, result.interruptions))
            for _ in range(500):
                if readable.pending():
                    break
                await asyncio.sleep(0.01)
            (approval_id,) = readable.pending()
            assert not resolving.done()
            readable.decide(approval_id, "approved")
            assert await asyncio.wait_for(resolving, 10) == []
            result = await Runner.run(agent, state, run_config=integration.run_config())

    assert result.final_output == "Finished."
    assert readable.tool_calls == [(STEP_UP, {"repoName": "pallets/flask"})]
    assert approval_id not in _everything_the_model_read(readable)


async def test_resolve_returns_a_call_nobody_decided_in_time(readable: FakeGateway, key: AgentKey) -> None:
    async with AsyncAuthFI(readable.issuer) as af:
        integration = OpenAIAgentsIntegration(af.agent(AGENT, key))
        integration.configure_tracing()
        async with integration.mcp_server(approval_poll=True, poll_interval=0.01, approval_timeout=0.05) as tools:
            _, result = await _paused(readable, integration, tools)
            before = len(readable.tool_requests())
            (waiting,) = await tools.resolve(result.to_state(), result.interruptions)
    assert readable.pending() == [waiting.approval_id]
    assert len(readable.tool_requests()) == before + 1  # sent again once, not again after a poll that ended pending


async def test_an_agent_revoked_while_resolve_waits_raises(readable: FakeGateway, key: AgentKey) -> None:
    async with AsyncAuthFI(readable.issuer) as af:
        integration = OpenAIAgentsIntegration(af.agent(AGENT, key))
        integration.configure_tracing()
        async with integration.mcp_server(approval_poll=True, poll_interval=0.01) as tools:
            _, result = await _paused(readable, integration, tools)
            resolving = asyncio.ensure_future(tools.resolve(result.to_state(), result.interruptions))
            for _ in range(500):
                if readable.pending():
                    break
                await asyncio.sleep(0.01)
            readable.revoked = True
            with pytest.raises(ApprovalUnavailable):
                await asyncio.wait_for(resolving, 10)


async def test_a_restarted_process_resumes_a_saved_run_with_the_approval(readable: FakeGateway, key: AgentKey) -> None:
    async with AsyncAuthFI(readable.issuer) as af:
        integration = OpenAIAgentsIntegration(af.agent(AGENT, key))
        integration.configure_tracing()
        async with integration.mcp_server() as tools:
            _, result = await _paused(readable, integration, tools)
            (waiting,) = await tools.resolve(result.to_state(), result.interruptions)
            saved = json.dumps({"state": result.to_state().to_json(), "held": tools.held()})
    assert waiting.approval_id in saved
    readable.decide(waiting.approval_id, "approved")

    async with AsyncAuthFI(readable.issuer) as af2:  # a new process: nothing but the saved text carries over
        integration = OpenAIAgentsIntegration(af2.agent(AGENT, key))
        integration.configure_tracing()
        async with integration.mcp_server() as tools:
            agent = _agent(integration, tools)
            loaded = json.loads(saved)
            state = await RunState.from_json(agent, loaded["state"])
            tools.adopt(loaded["held"])
            assert await tools.resolve(state, state.get_interruptions()) == []
            result = await Runner.run(agent, state, run_config=integration.run_config())

    assert result.final_output == "Finished."
    assert readable.tool_calls == [(STEP_UP, {"repoName": "pallets/flask"})]
    assert len(readable.approvals) == 1  # the saved approval was used; no second one was raised
    assert waiting.approval_id not in _everything_the_model_read(readable)


# --- where the content of a model request came from (AuthFI-Input-Source) --------------------------------------------

ODD_REQUEST = '{"messages": [{"role": "user", "content": [{"type": "video"}]}], "max_tokens": 1}'


async def test_a_tool_result_in_the_next_model_request_is_marked_and_the_persons_own_first_turn_is_not(
    fake: FakeGateway,
    integration: OpenAIAgentsIntegration,
    tools: AuthFIMCPServer,
) -> None:
    fake.model_script += [_use(ALLOWED), [{"type": "text", "text": "Read it."}]]

    await Runner.run(_agent(integration, tools), PROMPT, run_config=integration.run_config())

    assert fake.input_sources() == [None, "untrusted"]


async def test_a_run_of_only_what_the_person_said_sends_no_mark(
    fake: FakeGateway, integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer
) -> None:
    fake.model_script += [[{"type": "text", "text": "Hello."}]]

    await Runner.run(_agent(integration), PROMPT, run_config=integration.run_config())

    assert fake.input_sources() == [None]


async def test_a_model_request_whose_shape_the_sdk_cannot_read_is_marked(
    fake: FakeGateway, integration: OpenAIAgentsIntegration, tools: AuthFIMCPServer
) -> None:
    gateway = integration.gateway
    url = gateway.model_base_url("anthropic") + "/v1/messages"

    await gateway.http_client().post(url, content=ODD_REQUEST, headers={"content-type": "application/json"})

    assert fake.input_sources() == ["untrusted"]
