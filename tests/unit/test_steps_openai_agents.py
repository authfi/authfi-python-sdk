"""OpenAI Agents steps: kinds, handoffs, guardrail outcomes, and reasoning only under content capture."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("agents")
pytest.importorskip("opentelemetry.sdk")
pytest.importorskip("opentelemetry.exporter.otlp.proto.http")

from agents import Agent, GuardrailFunctionOutput, InputGuardrail, Runner
from agents.exceptions import InputGuardrailTripwireTriggered
from agents.tracing.span_data import GuardrailSpanData, HandoffSpanData, ResponseSpanData
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from authfi import AgentKey, AsyncAuthFI, _steps
from authfi.openai_agents import AuthFIStepsProcessor, OpenAIAgentsIntegration, _step  # pyright: ignore
from tests.fake_gateway import ALLOWED, FakeGateway

AGENT = "agt_oa_steps"
SECRET = "ada@example.com wants a refund"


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
        yield OpenAIAgentsIntegration(af.agent(AGENT, key))


async def sent(
    fake: FakeGateway, integration: OpenAIAgentsIntegration, run: Any, *, capture: bool = False
) -> list[Any]:
    provider = integration.export_steps(tracer_provider=TracerProvider(), capture_content=capture)
    await integration.gateway.source.token()  # the credential's loop is known once it has been used
    try:
        await run()
    finally:
        integration.configure_tracing()
        await asyncio.to_thread(provider.force_flush)
        await asyncio.to_thread(provider.shutdown)
    return fake.exported_spans()


def by_prefix(spans: list[Any], prefix: str) -> list[dict[str, Any]]:
    return [s["attributes"] for s in spans if s["name"].startswith(prefix)]


def test_every_kind_of_sdk_span_says_its_step() -> None:
    from agents.tracing.span_data import AgentSpanData, FunctionSpanData, GenerationSpanData

    assert _step(AgentSpanData(name="triage"))[1]["authfi.step.kind"] == "agent"
    name, attrs = _step(FunctionSpanData(name="orders.read", input=SECRET, output=SECRET))
    assert (attrs["authfi.step.kind"], attrs["authfi.step.summary"]) == ("tool", "Called orders.read")
    assert _step(GenerationSpanData(model="claude-haiku-5-5"))[1]["authfi.step.kind"] == "llm"
    name, attrs = _step(HandoffSpanData("triage", "billing"))
    assert name == "handoff triage to billing"
    assert (attrs["authfi.step.kind"], attrs["authfi.step.summary"]) == ("handoff", "Handed off from triage to billing")
    assert _step(GuardrailSpanData(name="pii"))[1]["authfi.step.kind"] == "guardrail"
    assert SECRET not in json.dumps([_step(FunctionSpanData(name="t", input=SECRET, output=SECRET))])


async def test_a_run_sends_agent_llm_and_tool_steps(fake: FakeGateway, integration: OpenAIAgentsIntegration) -> None:
    async with integration.mcp_server() as tools:
        agent = Agent(name="research", model=integration.model("claude-haiku-5-5"), mcp_servers=[tools])
        fake.model_script += [
            [{"type": "tool_use", "name": ALLOWED, "input": {"repoName": "pallets/flask"}}],
            [{"type": "text", "text": "Read it."}],
        ]

        spans = await sent(fake, integration, lambda: Runner.run(agent, "hi", run_config=integration.run_config()))

    assert by_prefix(spans, "invoke_agent ")[0]["authfi.step.kind"] == "agent"
    assert {a["authfi.step.kind"] for a in by_prefix(spans, "chat")} == {"llm"}
    (tool,) = by_prefix(spans, "execute_tool ")
    assert tool["authfi.step.kind"] == "tool" and tool["authfi.step.summary"] == f"Called {ALLOWED}"


async def test_a_handoff_is_a_handoff_step_naming_both_agents(
    fake: FakeGateway, integration: OpenAIAgentsIntegration, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    monkeypatch.setattr(litellm, "modify_params", True)  # the second agent has no tools, but the history has a call
    billing = Agent(name="billing", model=integration.model("claude-haiku-5-5"))
    triage = Agent(name="triage", model=integration.model("claude-haiku-5-5"), handoffs=[billing])
    fake.model_script += [
        [{"type": "tool_use", "name": "transfer_to_billing", "input": {}}],
        [{"type": "text", "text": "Billing here."}],
    ]

    spans = await sent(fake, integration, lambda: Runner.run(triage, "refund", run_config=integration.run_config()))

    (handoff,) = by_prefix(spans, "handoff ")
    assert handoff["authfi.step.kind"] == "handoff"
    assert handoff["authfi.step.summary"] == "Handed off from triage to billing"


async def test_a_guardrail_step_says_whether_it_blocked(
    fake: FakeGateway, integration: OpenAIAgentsIntegration
) -> None:
    async def check(context: Any, agent: Any, text: Any) -> GuardrailFunctionOutput:
        return GuardrailFunctionOutput(output_info=SECRET, tripwire_triggered="refund" in str(text))

    guarded = Agent(
        name="guarded",
        model=integration.model("claude-haiku-5-5"),
        input_guardrails=[InputGuardrail(guardrail_function=check, name="no_refunds")],
    )
    fake.model_script += [[{"type": "text", "text": "ok"}], [{"type": "text", "text": "ok"}]]

    async def passes() -> None:
        await Runner.run(guarded, "hello", run_config=integration.run_config())

    async def trips() -> None:
        with pytest.raises(InputGuardrailTripwireTriggered):
            await Runner.run(guarded, "a refund please", run_config=integration.run_config())

    first = await sent(fake, integration, passes)
    both = await sent(fake, integration, trips)

    assert [a["authfi.step.outcome"] for a in by_prefix(first, "guardrail ")] == ["passed"]
    assert [a["authfi.step.outcome"] for a in by_prefix(both[len(first) :], "guardrail ")] == ["blocked"]
    assert {a["authfi.step.kind"] for a in by_prefix(both, "guardrail ")} == {"guardrail"}
    assert SECRET not in json.dumps(both)


def response_with_reasoning(text: str) -> Any:
    item = SimpleNamespace(type="reasoning", summary=[SimpleNamespace(text=text)])
    return SimpleNamespace(id="resp_1", output=[item])


@pytest.mark.parametrize("capture", [False, True])
def test_reasoning_is_attached_only_when_capture_is_on(capture: bool) -> None:
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    processor = AuthFIStepsProcessor(provider, capture_content=capture)
    data = ResponseSpanData(response=response_with_reasoning("Weighed the refund policy."))
    span = SimpleNamespace(
        span_id="s1", parent_id=None, trace_id="t1", span_data=data, started_at=None, ended_at=None, error=None
    )

    processor.on_span_start(span)  # type: ignore[arg-type]
    processor.on_span_end(span)  # type: ignore[arg-type]

    (done,) = memory.get_finished_spans()
    attrs = dict(done.attributes or {})
    assert (attrs.get(_steps.REASONING) == "Weighed the refund policy.") is capture
    assert not [k for k in attrs if k.startswith("authfi.step.") and "refund" in str(attrs[k])]
