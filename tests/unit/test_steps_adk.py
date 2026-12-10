"""Google ADK steps: the shape of a workflow, callbacks and guardrails, state changes, and reasoning only when asked.

Real ADK workflow agents run under ADK's own runner, and what is checked is what reached the AuthFI intake.
"""

from __future__ import annotations

# pyright: reportDeprecated=false
import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from typing import Any

import pytest

pytest.importorskip("google.adk")
pytest.importorskip("opentelemetry.sdk")
pytest.importorskip("opentelemetry.exporter.otlp.proto.http")

from google.adk.agents import LoopAgent, ParallelAgent, SequentialAgent
from google.adk.agents.base_agent import BaseAgent
from google.adk.events import Event
from google.adk.events.event_actions import EventActions
from google.adk.runners import InMemoryRunner
from google.genai import types

from authfi import AgentKey, AsyncAuthFI, _steps
from authfi.adk import ADKIntegration
from tests.fake_gateway import FakeGateway

AGENT = "agt_adk_steps"
SECRET = "SECRET-STATE-VALUE-ada@example.com"


class Leaf(BaseAgent):
    """An agent that makes no model call: it writes one state key, and may end its loop on its second round."""

    stop_on_round: int = 0
    thought: str = ""
    runs: int = 0

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        self.runs += 1
        if self.thought:
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                content=types.Content(role="model", parts=[types.Part(text=self.thought, thought=True)]),
            )
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            actions=EventActions(
                state_delta={f"{self.name}_note": SECRET},
                escalate=bool(self.stop_on_round and self.runs >= self.stop_on_round),
            ),
        )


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


@pytest.fixture(autouse=True)
def fresh_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    """ADK traces through the global OpenTelemetry provider, and the step registry is process wide."""
    from google.adk.telemetry import tracing
    from opentelemetry import trace
    from opentelemetry.util._once import Once

    monkeypatch.setattr(trace, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(trace, "_TRACER_PROVIDER_SET_ONCE", Once())
    if hasattr(tracing.tracer, "_real_tracer"):
        monkeypatch.setattr(tracing.tracer, "_real_tracer", None)
    _steps.forget_structure()
    _steps.tracker.__init__()  # type: ignore[misc]


async def run_and_send(adk: ADKIntegration, fake: FakeGateway, root: BaseAgent, *, capture: bool = False) -> list[Any]:
    provider = adk.export_steps(capture_content=capture)
    await adk.gateway.source.token()  # the credential's loop is known once it has been used
    runner = InMemoryRunner(agent=root, app_name="steps", plugins=[adk.steps_plugin(capture_content=capture)])
    session = await runner.session_service.create_session(app_name="steps", user_id="u")
    message = types.Content(role="user", parts=[types.Part(text="go")])
    async for _ in runner.run_async(user_id="u", session_id=session.id, new_message=message):
        pass
    await asyncio.to_thread(provider.force_flush)
    await asyncio.to_thread(provider.shutdown)
    return fake.exported_spans()


def by_name(spans: list[Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for span in spans:
        out.setdefault(span["name"], []).append(span["attributes"])
    return out


def workflow() -> SequentialAgent:
    fan = ParallelAgent(name="gather", sub_agents=[Leaf(name="orders"), Leaf(name="billing")])
    loop = LoopAgent(
        name="refine", max_iterations=3, sub_agents=[Leaf(name="draft"), Leaf(name="review", stop_on_round=2)]
    )
    return SequentialAgent(name="support", sub_agents=[fan, loop])


async def test_sequential_parallel_and_loop_agents_say_what_they_are(adk: ADKIntegration, fake: FakeGateway) -> None:
    root = adk.mark_steps(workflow())

    named = by_name(await run_and_send(adk, fake, root))

    assert named["invoke_agent support"][0]["authfi.step.kind"] == "sequential"
    assert named["invoke_agent support"][0]["authfi.step.group"] == "support"
    assert named["invoke_agent gather"][0]["authfi.step.kind"] == "parallel"
    assert named["invoke_agent gather"][0]["authfi.step.summary"] == "Ran gather together"
    for member in ("orders", "billing"):
        (span,) = named[f"invoke_agent {member}"]
        assert span["authfi.step.kind"] == "agent"
        assert span["authfi.step.group"] == "gather"
        assert "authfi.loop.round" not in span
    loop = named["invoke_agent refine"][0]
    assert (loop["authfi.step.kind"], loop["authfi.step.group"], loop["authfi.loop.max"]) == ("loop", "refine", 3)
    assert "authfi.loop.round" not in loop
    drafts = named["invoke_agent draft"]
    reviews = named["invoke_agent review"]
    assert sorted(s["authfi.loop.round"] for s in drafts) == [1, 2]
    assert sorted(s["authfi.loop.round"] for s in reviews) == [1, 2]
    assert {s["authfi.loop.max"] for s in drafts + reviews} == {3}
    assert {s["authfi.step.group"] for s in drafts + reviews} == {"refine"}
    assert any(s["authfi.step.summary"] == "Ran agent draft, round 2 of at most 3" for s in drafts)


async def test_an_agent_with_no_marking_is_a_plain_agent_step(adk: ADKIntegration, fake: FakeGateway) -> None:
    named = by_name(await run_and_send(adk, fake, Leaf(name="solo")))

    (span,) = named["invoke_agent solo"]
    assert span["authfi.step.kind"] == "agent"
    assert not [k for k in span if k in ("authfi.step.group", "authfi.loop.round", "authfi.loop.max")]


async def test_state_changes_name_the_keys_and_never_the_values(adk: ADKIntegration, fake: FakeGateway) -> None:
    spans = await run_and_send(adk, fake, adk.mark_steps(workflow()))

    states = [s["attributes"] for s in spans if s["attributes"].get("authfi.step.kind") == "state"]
    assert {s["authfi.step.keys"] for s in states} >= {"orders_note", "billing_note", "draft_note", "review_note"}
    assert all(s["authfi.step.outcome"] == "changed" for s in states)
    assert any(s["authfi.step.summary"] == "Changed state: orders_note" for s in states)
    assert SECRET not in json.dumps(spans) and "ada@example.com" not in json.dumps(spans)


async def test_a_callback_is_a_step_with_its_name_and_outcome(adk: ADKIntegration, fake: FakeGateway) -> None:
    seen: list[str] = []

    def audit(callback_context: Any) -> None:
        seen.append("audit")

    async def refuse(callback_context: Any) -> types.Content:
        return types.Content(role="model", parts=[types.Part(text="refused: " + SECRET)])

    ok = Leaf(name="ok", before_agent_callback=audit)
    stopped = Leaf(name="stopped", before_agent_callback=[refuse])
    root = adk.mark_steps(SequentialAgent(name="gates", sub_agents=[ok, stopped]))

    spans = await run_and_send(adk, fake, root)

    callbacks = {
        s["attributes"]["authfi.step.name"]: s["attributes"]
        for s in spans
        if s["attributes"].get("authfi.step.kind") == "callback"
    }
    assert seen == ["audit"]
    assert callbacks["audit"]["authfi.step.outcome"] == "passed"
    assert callbacks["audit"]["authfi.step.summary"] == "Ran callback audit: passed"
    assert callbacks["refuse"]["authfi.step.outcome"] == "blocked"
    assert SECRET not in json.dumps(spans)


async def test_a_model_or_tool_callback_is_a_guardrail_and_its_outcome_is_recorded(adk: ADKIntegration) -> None:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    from opentelemetry import trace

    trace.set_tracer_provider(provider)

    def screen(callback_context: Any, llm_request: Any) -> None:
        return None

    def block(tool: Any, args: Any, tool_context: Any) -> dict[str, str]:
        return {"error": SECRET}

    from google.adk.agents import LlmAgent

    agent = LlmAgent(name="g", model="gemini-2.0-flash", before_model_callback=screen, before_tool_callback=block)
    adk.mark_steps(agent)
    assert agent.before_model_callback is not None
    before_model: Any = agent.before_model_callback
    await before_model(callback_context=None, llm_request=None)
    assert agent.before_tool_callback is not None
    before_tool: Any = agent.before_tool_callback
    await before_tool(tool=None, args={"q": SECRET}, tool_context=None)

    got = {s.attributes["authfi.step.name"]: dict(s.attributes) for s in memory.get_finished_spans() if s.attributes}
    assert (got["screen"]["authfi.step.kind"], got["screen"]["authfi.step.outcome"]) == ("guardrail", "passed")
    assert (got["block"]["authfi.step.kind"], got["block"]["authfi.step.outcome"]) == ("guardrail", "blocked")
    assert SECRET not in json.dumps([dict(s.attributes or {}) for s in memory.get_finished_spans()])


async def test_reasoning_is_sent_only_when_capture_is_on_and_never_as_a_step_attribute(
    adk: ADKIntegration, fake: FakeGateway
) -> None:
    thinker = Leaf(name="thinker", thought="I weighed the refund policy first.")

    off = await run_and_send(adk, fake, adk.mark_steps(thinker), capture=False)

    assert "refund policy" not in json.dumps(off)
    assert not [s for s in off if "gen_ai.reasoning.summary" in s["attributes"]]


async def test_reasoning_with_capture_on_is_the_content_attribute_only(fake: FakeGateway, key: AgentKey) -> None:
    async with AsyncAuthFI(fake.issuer) as af:
        adk = ADKIntegration(af.agent(AGENT, key))
        thinker = Leaf(name="thinker", thought="I weighed the refund policy first.")

        on = await run_and_send(adk, fake, adk.mark_steps(thinker), capture=True)

    carriers = [s["attributes"] for s in on if "gen_ai.reasoning.summary" in s["attributes"]]
    assert len(carriers) == 1
    assert carriers[0]["gen_ai.reasoning.summary"] == "I weighed the refund policy first."
    assert not [k for k, v in carriers[0].items() if k.startswith("authfi.step.") and "refund policy" in str(v)]


def memory_provider() -> tuple[Any, Any]:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    trace.set_tracer_provider(provider)
    return provider, memory


async def test_a_callback_that_raises_is_recorded_as_blocked_and_still_raises() -> None:
    from authfi.adk import _watched  # pyright: ignore[reportPrivateUsage]

    _, memory = memory_provider()

    def explode(*args: Any) -> None:
        raise RuntimeError(SECRET)

    wrapped = _watched(explode, "callback", "blocked")
    with pytest.raises(RuntimeError):
        await wrapped()

    (span,) = memory.get_finished_spans()
    assert dict(span.attributes or {})["authfi.step.outcome"] == "blocked"
    assert SECRET not in json.dumps(dict(span.attributes or {}))


@pytest.mark.parametrize("capture", [False, True])
async def test_the_plugin_makes_a_reasoning_step_only_when_it_is_told_to_capture(capture: bool) -> None:
    from authfi.adk import AuthFIStepsPlugin

    _, memory = memory_provider()
    event = Event(
        author="a", content=types.Content(role="model", parts=[types.Part(text="weighed the policy", thought=True)])
    )

    await AuthFIStepsPlugin(capture_content=capture).on_event_callback(invocation_context=None, event=event)

    spans = memory.get_finished_spans()
    assert len(spans) == (1 if capture else 0)
    assert all(dict(s.attributes or {}).get("gen_ai.reasoning.summary") == "weighed the policy" for s in spans)
