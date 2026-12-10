"""LangGraph steps: fan-outs and loops from the compiled graph's shape, kinds, and retries, from real graph runs."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any, TypedDict

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("opentelemetry.sdk")
pytest.importorskip("opentelemetry.exporter.otlp.proto.http")

from langgraph.graph import END, START, StateGraph  # pyright: ignore[reportMissingTypeStubs]
from langgraph.types import RetryPolicy

from authfi import AgentKey, AsyncAuthFI, _steps
from authfi.langgraph import LangGraphIntegration, ask
from tests.fake_gateway import ALLOWED, FakeGateway

AGENT = "agt_lg_steps"
SECRET = "ada@example.com wants a refund"


@pytest.fixture(scope="module")
def key() -> AgentKey:
    return AgentKey.generate(kid="k1")


@pytest.fixture
def fake() -> Iterator[FakeGateway]:
    with FakeGateway() as gateway:
        yield gateway


@pytest.fixture
async def langgraph(fake: FakeGateway, key: AgentKey) -> AsyncIterator[LangGraphIntegration]:
    async with AsyncAuthFI(fake.issuer) as af:
        yield LangGraphIntegration(af.agent(AGENT, key))


@pytest.fixture(autouse=True)
def fresh() -> None:
    _steps.forget_structure()
    _steps.tracker.__init__()  # type: ignore[misc]


async def exported(fake: FakeGateway, langgraph: LangGraphIntegration, run: Callable[[], Awaitable[Any]]) -> list[Any]:
    import langsmith
    from langsmith import run_trees
    from opentelemetry.sdk.trace import TracerProvider

    provider = TracerProvider()
    try:
        langgraph.export_steps(tracer_provider=provider)
        await langgraph.gateway.source.token()  # the credential's loop is known once it has been used
        await run()
        await asyncio.to_thread(run_trees.get_cached_client().flush)
        await asyncio.to_thread(provider.force_flush)
        return fake.exported_spans()
    finally:
        langsmith.configure(client=None, enabled=None)
        provider.shutdown()


def named(spans: list[Any], name: str) -> list[dict[str, Any]]:
    return [s["attributes"] for s in spans if s["name"] == name]


class State(TypedDict, total=False):
    note: str


def fan_out_graph() -> Any:
    def start(state: State) -> State:
        return {"note": SECRET}

    def branch_a(state: State) -> State:
        return {}

    def branch_b(state: State) -> State:
        return {}

    def join(state: State) -> State:
        return {}

    builder: Any = StateGraph(State)
    for name, fn in (("triage", start), ("orders", branch_a), ("billing", branch_b), ("reply", join)):
        builder.add_node(name, fn)
    builder.add_edge(START, "triage")
    builder.add_edge("triage", "orders")
    builder.add_edge("triage", "billing")
    builder.add_edge("orders", "reply")
    builder.add_edge("billing", "reply")
    builder.add_edge("reply", END)
    return builder.compile(name="support")


async def test_nodes_a_node_fans_out_to_share_a_parallel_group(
    fake: FakeGateway, langgraph: LangGraphIntegration
) -> None:
    graph = langgraph.mark_steps(fan_out_graph())

    spans = await exported(fake, langgraph, lambda: graph.ainvoke({"note": ""}))

    for node in ("orders", "billing"):
        (attrs,) = named(spans, node)
        assert attrs["authfi.step.group"] == "parallel:triage"
    assert "authfi.step.group" not in named(spans, "reply")[0]
    assert "authfi.step.group" not in named(spans, "triage")[0]
    assert named(spans, "support")[0]["authfi.step.kind"] == "agent"
    assert SECRET not in json.dumps(spans)


async def test_a_react_agents_loop_counts_its_rounds(fake: FakeGateway, langgraph: LangGraphIntegration) -> None:
    tools = await langgraph.tools()
    model = langgraph.chat_model("claude-haiku-5-5", max_tokens=64)
    graph = langgraph.mark_steps(langgraph.agent_graph(model, tools, name="support"), max_rounds=5)
    fake.model_script += [
        [{"type": "tool_use", "name": ALLOWED, "input": {"repoName": "pallets/flask"}}],
        [{"type": "text", "text": "Done."}],
    ]

    spans = await exported(fake, langgraph, lambda: graph.ainvoke(ask("Read the wiki")))

    agent = named(spans, "agent")
    assert sorted(a["authfi.loop.round"] for a in agent) == [1, 2]
    assert [a["authfi.loop.round"] for a in named(spans, "tools")] == [1]
    for a in agent + named(spans, "tools"):
        assert a["authfi.step.group"] == "loop:agent+authfi_approval+tools"
        assert a["authfi.loop.max"] == 5
    assert named(spans, "AuthFIChatAnthropic")[0]["authfi.step.kind"] == "llm"
    assert named(spans, ALLOWED)[0]["authfi.step.kind"] == "tool"
    assert named(spans, ALLOWED)[0]["authfi.step.summary"] == f"Called {ALLOWED}"


async def test_an_unmarked_graph_has_kinds_and_no_invented_structure(
    fake: FakeGateway, langgraph: LangGraphIntegration
) -> None:
    graph = fan_out_graph()

    spans = await exported(fake, langgraph, lambda: graph.ainvoke({"note": ""}))

    assert named(spans, "support")[0]["authfi.step.kind"] == "agent"
    for s in spans:
        assert "authfi.step.group" not in s["attributes"] and "authfi.loop.round" not in s["attributes"]


async def test_a_retried_node_marks_each_retry(fake: FakeGateway, langgraph: LangGraphIntegration) -> None:
    calls = {"n": 0}

    def flaky(state: State) -> State:
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("the orders service did not answer: " + SECRET)
        return {}

    builder: Any = StateGraph(State)
    builder.add_node("flaky", flaky, retry_policy=RetryPolicy(initial_interval=0.01, max_attempts=3, jitter=False))
    builder.add_edge(START, "flaky")
    builder.add_edge("flaky", END)
    graph = builder.compile(name="retrying")

    spans = await exported(fake, langgraph, lambda: graph.ainvoke({"note": ""}))

    attempts = sorted(a.get("authfi.retry.attempt", 1) for a in named(spans, "flaky"))
    assert attempts == [1, 2, 3]
    assert SECRET not in json.dumps(spans)


async def test_a_choice_between_nodes_is_not_a_fan_out(fake: FakeGateway, langgraph: LangGraphIntegration) -> None:
    def triage(state: State) -> State:
        return {}

    def pick(state: State) -> str:
        return "orders"

    builder: Any = StateGraph(State)
    for name in ("triage", "orders", "billing"):
        builder.add_node(name, triage)
    builder.add_edge(START, "triage")
    builder.add_conditional_edges("triage", pick, {"orders": "orders", "billing": "billing"})
    builder.add_edge("orders", END)
    builder.add_edge("billing", END)
    graph = langgraph.mark_steps(builder.compile(name="choosing"))

    spans = await exported(fake, langgraph, lambda: graph.ainvoke({"note": ""}))

    assert [
        s["authfi.step.group"] for s in [*named(spans, "orders"), *named(spans, "billing")] if "authfi.step.group" in s
    ] == []
