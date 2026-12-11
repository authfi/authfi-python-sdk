"""CrewAI steps: the crew's process, its agents' group, and a task that runs asynchronously."""

# CrewAI cannot share an environment with the type checkers (see [tool.uv] conflicts), so mypy and pyright
# skip this file; the crewai CI job checks it with CrewAI installed.
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Iterator
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("crewai")
pytest.importorskip("opentelemetry.sdk")
pytest.importorskip("opentelemetry.exporter.otlp.proto.http")

from crewai import Agent, Crew, Process, Task

import authfi.crewai as crewai_module
from authfi import AgentKey, AsyncAuthFI
from authfi.crewai import AuthFIStepsListener, CrewAIIntegration, _crew_step
from tests.fake_gateway import ALLOWED, FakeGateway

AGENT = "agt_crew_steps"
SECRET = "ada@example.com wants a refund"


@pytest.fixture(scope="module")
def key() -> AgentKey:
    return AgentKey.generate(kid="k1")


@pytest.fixture
def fake() -> Iterator[FakeGateway]:
    with FakeGateway() as gateway:
        yield gateway


@pytest.fixture
async def integration(fake: FakeGateway, key: AgentKey) -> AsyncIterator[CrewAIIntegration]:
    async with AsyncAuthFI(fake.issuer) as af:
        yield CrewAIIntegration(af.agent(AGENT, key))


async def kickoff(fake: FakeGateway, integration: CrewAIIntegration, crew: Crew) -> list[Any]:
    from opentelemetry.sdk.trace import TracerProvider

    provider = TracerProvider()
    integration.export_steps(tracer_provider=provider)
    await integration.gateway.source.token()  # the credential's loop is known once it has been used
    try:
        await crew.akickoff()
        await asyncio.sleep(0.5)  # CrewAI delivers events from its own threads
    finally:
        AuthFIStepsListener.attach(provider).detach()
    await asyncio.to_thread(provider.force_flush)
    await asyncio.to_thread(provider.shutdown)
    return fake.exported_spans()


def crew_of(integration: CrewAIIntegration, *, asynchronous: bool = False) -> Crew:
    agent = Agent(
        role="Researcher",
        goal="Describe a wiki",
        backstory="You read documentation.",
        llm=integration.llm("claude-haiku-5-5"),
        allow_delegation=False,
    )
    task = Task(description=SECRET, expected_output="A summary", agent=agent, async_execution=asynchronous)
    return Crew(name="support", agents=[agent], tasks=[task])


async def test_a_sequential_crew_is_a_sequential_step_and_its_agents_carry_its_group(
    fake: FakeGateway, integration: CrewAIIntegration
) -> None:
    spans = await kickoff(fake, integration, crew_of(integration))

    (crew,) = [s["attributes"] for s in spans if s["name"].startswith("workflow ")]
    assert (crew["authfi.step.kind"], crew["authfi.step.group"]) == ("sequential", "support")
    (agent,) = [s["attributes"] for s in spans if s["name"].startswith("invoke_agent ")]
    assert (agent["authfi.step.kind"], agent["authfi.step.group"]) == ("agent", "support")
    chats = [s["attributes"] for s in spans if s["name"].startswith("chat")]
    assert chats and {c["authfi.step.kind"] for c in chats} == {"llm"}
    assert SECRET not in json.dumps(spans)


async def test_an_asynchronous_task_runs_in_a_parallel_group(fake: FakeGateway, integration: CrewAIIntegration) -> None:
    spans = await kickoff(fake, integration, crew_of(integration, asynchronous=True))

    (agent,) = [s["attributes"] for s in spans if s["name"].startswith("invoke_agent ")]
    assert agent["authfi.step.group"] == "parallel:support"


def test_a_hierarchical_crew_is_an_agent_step_that_says_a_manager_runs_it() -> None:
    event = SimpleNamespace(crew_name="support", crew=SimpleNamespace(process=Process.hierarchical))

    name, attrs = _crew_step(event)

    assert name == "workflow support"
    assert (attrs["authfi.step.kind"], attrs["authfi.step.summary"]) == (
        "agent",
        "Ran crew support under a manager agent",
    )


def test_a_tool_step_names_the_tool() -> None:
    from authfi.crewai import _tool_step

    _, attrs = _tool_step(SimpleNamespace(tool_name=ALLOWED))

    assert (attrs["authfi.step.kind"], attrs["authfi.step.summary"]) == ("tool", f"Called {ALLOWED}")


def _step_of(headers: dict[str, str]) -> tuple[str, str]:
    """``(trace id, span id)`` of a request's ``traceparent``."""
    _, trace_id, span_id, _ = headers["traceparent"].split("-")
    return trace_id, span_id


async def test_a_tool_call_and_a_model_call_name_the_step_that_made_them(
    fake: FakeGateway, integration: CrewAIIntegration
) -> None:
    tools = await integration.tools()
    fake.model_script += [
        [{"type": "tool_use", "name": ALLOWED, "input": {"repoName": "pallets/flask"}}],
        [{"type": "text", "text": "Read it."}],
    ]
    crew = crew_of(integration)
    crew.agents[0].tools = list(tools)

    spans = await kickoff(fake, integration, crew)

    exported = {(s["trace_id"], s["span_id"]): s["name"] for s in spans}
    (call,) = [_step_of(headers) for headers, _ in fake.tool_requests()]
    assert exported[call].startswith("execute_tool ")  # CrewAI cleans the tool's name in its event
    models = [_step_of(r["headers"]) for r in fake.model_requests()]
    assert len(models) == 2 and models[0] != models[1]
    assert all(exported[m].startswith("chat ") for m in models)


# --- which step a call names ----------------------------------------------------------------------------


def _listener_with(*open_ids: str) -> tuple[AuthFIStepsListener, dict[str, tuple[str, str]]]:
    """A listener holding a span for each id, and the (trace id, span id) each one has."""
    from opentelemetry.sdk.trace import TracerProvider

    listener = AuthFIStepsListener(TracerProvider())
    ids: dict[str, tuple[str, str]] = {}
    for event_id in open_ids:
        span = listener._tracer.start_span(f"execute_tool {event_id}")  # pyright: ignore[reportPrivateUsage]
        listener._open[event_id] = span  # pyright: ignore[reportPrivateUsage]
        context = span.get_span_context()
        ids[event_id] = (format(context.trace_id, "032x"), format(context.span_id, "016x"))
    return listener, ids


def test_the_step_is_the_nearest_event_the_listener_makes_a_span_of() -> None:
    import contextvars

    from crewai.events.event_context import push_event_scope

    listener, ids = _listener_with("tool-1")
    already_there: list[bool] = []
    guard = listener._guard  # pyright: ignore[reportPrivateUsage]
    real = guard.wait_for
    guard.wait_for = lambda predicate, timeout=None: already_there.append(predicate()) or real(predicate, timeout)  # type: ignore[method-assign]

    def here() -> Any:
        push_event_scope("tool-1", "tool_usage_started")
        push_event_scope("mcp-1", "mcp_connection_started")  # an event that is not a span: look outward
        return listener.current_step()

    assert contextvars.copy_context().run(here) == ids["tool-1"]
    assert already_there == [True]  # it waited for no span that will never come


async def test_on_an_event_loop_a_span_that_is_not_there_is_not_waited_for(monkeypatch: pytest.MonkeyPatch) -> None:
    from crewai.events.event_context import push_event_scope

    listener, _ = _listener_with()
    monkeypatch.setattr(crewai_module, "_SPAN_WAIT", 30.0)
    push_event_scope("tool-2", "tool_usage_started")

    started = time.monotonic()
    assert listener.current_step() is None
    assert time.monotonic() - started < 10.0  # a wait here would stall the credential's loop for 30 s


def test_a_worker_thread_waits_for_the_span_the_listener_is_about_to_make(monkeypatch: pytest.MonkeyPatch) -> None:
    import contextvars
    import threading

    from crewai.events.event_context import push_event_scope

    monkeypatch.setattr(crewai_module, "_SPAN_WAIT", 30.0)
    listener, _ = _listener_with()
    start = listener._starter(lambda event: ("execute_tool tool-3", {}))  # pyright: ignore[reportPrivateUsage]
    event = SimpleNamespace(event_id="tool-3", parent_event_id=None, timestamp=None)

    def listener_thread() -> None:
        start(None, event)  # the listener's own handler: it makes the span and wakes the waiting worker

    def worker() -> Any:
        push_event_scope("tool-3", "tool_usage_started")
        threading.Timer(0.05, listener_thread).start()
        return listener.current_step()

    started = time.monotonic()
    made = listener._open  # pyright: ignore[reportPrivateUsage]
    step = contextvars.copy_context().run(worker)
    context = made["tool-3"].get_span_context()
    assert step == (format(context.trace_id, "032x"), format(context.span_id, "016x"))
    assert time.monotonic() - started < 10.0  # woken by the span arriving, not by the 30 s timeout running out


@pytest.mark.parametrize("stack", [None, [("only-one-thing",)], 7])
def test_a_changed_event_stack_names_no_step_and_never_raises(monkeypatch: pytest.MonkeyPatch, stack: Any) -> None:
    from contextvars import ContextVar

    listener, _ = _listener_with("tool-4")
    monkeypatch.setattr(crewai_module, "_EVENT_STACK", None if stack is None else ContextVar("s", default=stack))

    assert listener.current_step() is None
