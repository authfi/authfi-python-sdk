"""The step vocabulary: what the intake accepts, how labels are built from names, and how rounds and retries count."""

from __future__ import annotations

import json
from typing import Any

import pytest

from authfi import _steps

SECRET = "ada@example.com wants a refund"


def test_the_kinds_are_the_designs_eleven() -> None:
    kinds = "agent llm tool retriever handoff guardrail parallel sequential loop callback state"
    assert _steps.KINDS == tuple(kinds.split())


def test_an_unknown_attribute_in_the_vocabulary_is_dropped_and_others_pass_through() -> None:
    kept = _steps.clean(
        {
            "authfi.step.kind": "tool",
            "authfi.step.payload": SECRET,
            "authfi.loop.state": SECRET,
            "authfi.retry.reason": SECRET,
            "gen_ai.tool.name": "orders.read",
        }
    )

    assert kept == {"authfi.step.kind": "tool", "gen_ai.tool.name": "orders.read"}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("authfi.step.kind", "thinking"),
        ("authfi.step.kind", 3),
        ("authfi.step.outcome", "failed"),
        ("authfi.loop.round", 0),
        ("authfi.loop.round", 1001),
        ("authfi.loop.max", "3"),
        ("authfi.retry.attempt", True),
        ("authfi.retry.attempt", 101),
        ("authfi.step.name", "   "),
        ("authfi.step.name", 7),
    ],
)
def test_a_value_outside_its_contract_is_dropped(key: str, value: Any) -> None:
    assert _steps.clean({key: value}) == {}


def test_labels_are_cut_to_their_limits_and_to_a_safe_alphabet() -> None:
    kept = _steps.clean(
        {
            "authfi.step.name": "n" * 500,
            "authfi.step.group": "g" * 500,
            "authfi.step.summary": "s" * 500,
            "authfi.step.keys": ",".join(f"key{i}" for i in range(100)),
        }
    )

    assert len(kept["authfi.step.name"]) == 80
    assert len(kept["authfi.step.group"]) == 64
    assert len(kept["authfi.step.summary"]) == 160
    assert kept["authfi.step.keys"].count(",") == 15  # sixteen keys at most
    assert (
        _steps.clean({"authfi.step.name": 'a "quoted"\n{json: <x>} name'})["authfi.step.name"]
        == "a _quoted_ _json: _x__ name"
    )


def test_attributes_build_a_summary_from_names_only() -> None:
    assert _steps.attributes("tool", "orders.read")["authfi.step.summary"] == "Called orders.read"
    assert _steps.attributes("llm", "claude-haiku-5-5")["authfi.step.summary"] == "Asked model claude-haiku-5-5"
    assert _steps.attributes("loop", "refine", max=3)["authfi.loop.max"] == 3
    looped = _steps.attributes("agent", "draft", round=2, max=3)
    assert looped["authfi.step.summary"] == "Ran agent draft, round 2 of at most 3"
    assert _steps.attributes("guardrail", "pii", outcome="blocked")["authfi.step.summary"] == "Checked pii: blocked"
    state = _steps.attributes("state", None, keys=["cart", "plan"], outcome="changed")
    assert (state["authfi.step.keys"], state["authfi.step.summary"]) == ("cart,plan", "Changed state: cart, plan")


def test_a_value_passed_as_a_name_cannot_carry_markup_or_secrets_further_than_a_short_label() -> None:
    attrs = _steps.attributes("callback", "audit\n" + SECRET * 5, outcome="passed")

    assert len(str(attrs["authfi.step.name"])) <= 80 and "\n" not in json.dumps(attrs).replace("\\n", "")
    assert attrs["authfi.step.outcome"] == "passed"


def test_the_round_counts_each_start_under_a_parent_and_a_retry_follows_a_failure() -> None:
    t = _steps.Tracker()

    assert [t.round("t", "p", "draft") for _ in range(3)] == [1, 2, 3]
    assert t.round("t", "other", "draft") == 1 and t.round("u", "p", "draft") == 1

    assert t.attempt("t", "p", "call") == 1
    t.ended("t", "p", "call", failed=True)
    assert t.attempt("t", "p", "call") == 2
    t.ended("t", "p", "call", failed=True)
    assert t.attempt("t", "p", "call") == 3
    t.ended("t", "p", "call", failed=False)
    assert t.attempt("t", "p", "call") == 1  # it worked: the next call is a new one


def test_the_trackers_memory_is_bounded() -> None:
    t = _steps.Tracker(limit=4)
    for i in range(50):
        t.round("t", "p", f"n{i}")
        t.attempt("t", "p", f"n{i}")

    assert t.round("t", "p", "n0") == 1  # the oldest were forgotten


def test_reasoning_is_not_made_without_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry import trace
    from opentelemetry.util._once import Once

    monkeypatch.setattr(trace, "_TRACER_PROVIDER", None)  # a provider an earlier test set is not this test's
    monkeypatch.setattr(trace, "_TRACER_PROVIDER_SET_ONCE", Once())
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    trace.set_tracer_provider(provider)

    _steps.reasoning_step("weighed the refund policy", capture_content=False)
    assert memory.get_finished_spans() == ()
    _steps.reasoning_step("weighed the refund policy", capture_content=True)
    (span,) = memory.get_finished_spans()
    assert dict(span.attributes or {})[_steps.REASONING] == "weighed the refund policy"


# --- the span processor and the exporter ------------------------------------------------------------------


def _processor_run() -> Any:
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from authfi.otel import StepStructure

    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(StepStructure())
    provider.add_span_processor(SimpleSpanProcessor(memory))
    return provider, memory


def test_a_tool_call_that_follows_a_failed_one_is_marked_as_a_retry() -> None:
    from opentelemetry.trace import Status, StatusCode

    _steps.tracker.__init__()  # type: ignore[misc]
    provider, memory = _processor_run()
    tracer = provider.get_tracer("t")
    with tracer.start_as_current_span("invoke_agent triage"):
        for failing in (True, True, False):
            with tracer.start_as_current_span("execute_tool orders.read") as call:
                if failing:
                    call.set_status(Status(StatusCode.ERROR))

    calls = [s for s in memory.get_finished_spans() if s.name == "execute_tool orders.read"]
    assert [dict(c.attributes or {}).get("authfi.retry.attempt") for c in calls] == [None, 2, 3]
    assert {dict(c.attributes or {})["authfi.step.kind"] for c in calls} == {"tool"}


def test_a_repeated_call_after_a_success_is_not_a_retry() -> None:
    _steps.tracker.__init__()  # type: ignore[misc]
    provider, memory = _processor_run()
    tracer = provider.get_tracer("t")
    with tracer.start_as_current_span("invoke_agent triage"):
        for _ in range(3):
            with tracer.start_as_current_span("execute_tool orders.read"):
                pass

    assert not [s for s in memory.get_finished_spans() if "authfi.retry.attempt" in (s.attributes or {})]


def test_a_span_the_framework_already_marked_keeps_its_own_marks() -> None:
    _steps.tracker.__init__()  # type: ignore[misc]
    provider, memory = _processor_run()
    with provider.get_tracer("t").start_as_current_span(
        "invoke_agent triage", attributes={"authfi.step.kind": "handoff", "authfi.step.summary": "mine"}
    ):
        pass

    (span,) = memory.get_finished_spans()
    assert dict(span.attributes or {})["authfi.step.kind"] == "handoff"
    assert dict(span.attributes or {})["authfi.step.summary"] == "mine"


def _span(attributes: dict[str, Any]) -> Any:
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.trace import SpanContext, TraceFlags

    context = SpanContext(1, 2, False, TraceFlags(1))
    return ReadableSpan(name="invoke_agent x", context=context, attributes=attributes)


def test_the_exporter_holds_every_span_to_the_contract_and_drops_reasoning_unless_capture_is_on() -> None:
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http")
    from authfi.otel import _within_contract, _without_content  # pyright: ignore[reportPrivateUsage]

    span = _span(
        {
            "authfi.step.kind": "agent",
            "authfi.step.free_text": SECRET,
            "authfi.step.name": "triage",
            "gen_ai.reasoning.summary": "weighed the policy",
            "gen_ai.input.messages": SECRET,
        }
    )

    off = dict(_within_contract(_without_content(span)).attributes or {})
    on = dict(_within_contract(span).attributes or {})

    assert off == {"authfi.step.kind": "agent", "authfi.step.name": "triage"}
    assert on["gen_ai.reasoning.summary"] == "weighed the policy"
    assert "authfi.step.free_text" not in on


def test_a_state_step_lists_each_key_once_and_a_reasoning_step_is_capped() -> None:
    assert _steps.attributes("state", None, keys=["cart", "cart", "plan"])["authfi.step.keys"] == "cart,plan"
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.util._once import Once

    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trace, "_TRACER_PROVIDER", None)
        patch.setattr(trace, "_TRACER_PROVIDER_SET_ONCE", Once())
        trace.set_tracer_provider(provider)
        _steps.emit("llm", "reasoning", reasoning="r" * 5000)

    (span,) = memory.get_finished_spans()
    assert len(str(dict(span.attributes or {})[_steps.REASONING])) == _steps.REASONING_LIMIT


def test_a_loop_member_that_failed_in_one_round_is_not_a_retry_in_the_next() -> None:
    from opentelemetry.trace import Status, StatusCode

    _steps.tracker.__init__()  # type: ignore[misc]
    _steps.forget_structure()
    _steps.register_structure("invoke_agent draft", _steps.Structure(group="refine", loop=True, max=3, name="draft"))
    provider, memory = _processor_run()
    tracer = provider.get_tracer("t")
    with tracer.start_as_current_span("invoke_agent refine"):
        for _ in range(2):
            with tracer.start_as_current_span("invoke_agent draft") as draft:
                draft.set_status(Status(StatusCode.ERROR))

    drafts = [dict(s.attributes or {}) for s in memory.get_finished_spans() if s.name == "invoke_agent draft"]
    assert [d["authfi.loop.round"] for d in drafts] == [1, 2]
    assert not [d for d in drafts if "authfi.retry.attempt" in d]
    _steps.forget_structure()


class _Inner:
    def __init__(self) -> None:
        self.sent: list[Any] = []

    def export(self, spans: Any) -> Any:
        self.sent.extend(spans)
        return 0


def test_what_the_exporter_sends_is_inside_the_contract() -> None:
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http")
    from authfi.otel import AuthFISpanExporter

    exporter = AuthFISpanExporter(object(), endpoint="http://127.0.0.1:9/gateway/otlp/v1/traces")  # type: ignore[arg-type]
    inner = _Inner()
    exporter._inner = inner  # type: ignore[assignment]  # pyright: ignore[reportPrivateUsage]
    span = _span(
        {
            "authfi.step.kind": "tool",
            "authfi.step.free_text": SECRET,
            "authfi.loop.round": 9999,
            "gen_ai.reasoning.summary": SECRET,
        }
    )

    exporter.export([span])

    (sent,) = inner.sent
    assert dict(sent.attributes) == {"authfi.step.kind": "tool"}


# --- LangGraph retries are counted where the node runs, not where the bridge thread gets to it ----------------


def _node_runs(count: int, *, failing: tuple[type[BaseException], ...]) -> list[Any]:
    """``count`` runs of one LangGraph node's task, in order; each ends with the matching error of ``failing``."""
    import uuid

    from authfi import _langsmith_steps as ls

    ls._node_attempts.clear()  # pyright: ignore[reportPrivateUsage]
    ls._attempts.clear()  # pyright: ignore[reportPrivateUsage]
    ids = [uuid.uuid4() for _ in range(count)]
    meta = {"langgraph_node": "flaky", "langgraph_checkpoint_ns": "flaky:task-1"}
    for index, run_id in enumerate(ids):
        ls._chain_started(run_id, None, "flaky", meta)  # pyright: ignore[reportPrivateUsage]
        if index < len(failing):
            ls._chain_ended(run_id, failing[index]())  # pyright: ignore[reportPrivateUsage]
        else:
            ls._chain_ended(run_id)  # pyright: ignore[reportPrivateUsage]
    return ids


def _spans_made_in_order(run_ids: list[Any], order: list[int]) -> dict[int, dict[str, Any]]:
    """Make a span per run, with its run's span id, in ``order``; the attributes by position in ``run_ids``."""
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
    from opentelemetry.trace import Status, StatusCode

    from authfi import _langsmith_steps as ls
    from authfi.otel import StepStructure

    class Announced(RandomIdGenerator):
        """The span id of the run whose span is being made, as the bridge announces it."""

        next_id = 0

        def generate_span_id(self) -> int:
            return Announced.next_id

    memory = InMemorySpanExporter()
    provider = TracerProvider(id_generator=Announced())
    provider.add_span_processor(StepStructure())
    provider.add_span_processor(SimpleSpanProcessor(memory))
    tracer = provider.get_tracer("t")
    made: dict[int, Any] = {}
    for position in order:  # every span starts before any ends: the bridge thread's worst order
        Announced.next_id = ls.span_id_of(run_ids[position])
        made[position] = tracer.start_span("flaky")
    for position in order:
        made[position].set_status(Status(StatusCode.ERROR))
        made[position].end()
    by_id = {ls.span_id_of(run_id): position for position, run_id in enumerate(run_ids)}
    finished = memory.get_finished_spans()
    contexts = [s.get_span_context() for s in finished]
    assert all(c is not None for c in contexts)
    return {
        by_id[c.span_id]: dict(s.attributes or {}) for s, c in zip(finished, contexts, strict=True) if c is not None
    }


@pytest.mark.parametrize("order", [[0, 1, 2], [2, 1, 0], [1, 2, 0], [2, 0, 1]])
def test_a_retried_nodes_attempts_do_not_depend_on_the_order_its_spans_are_made(order: list[int]) -> None:
    _steps.tracker.__init__()  # type: ignore[misc]
    runs = _node_runs(3, failing=(ConnectionError, ConnectionError))

    attributes = _spans_made_in_order(runs, order)

    assert [attributes[i].get("authfi.retry.attempt") for i in range(3)] == [None, 2, 3]


def test_a_node_that_paused_for_a_person_and_ran_again_is_not_a_retry() -> None:
    _steps.tracker.__init__()  # type: ignore[misc]

    class GraphInterrupt(Exception):
        """Named as LangGraph's pause is: a name, not an import, is what the counting reads."""

    runs = _node_runs(2, failing=(GraphInterrupt,))

    attributes = _spans_made_in_order(runs, [0, 1])

    assert [attributes[i].get("authfi.retry.attempt") for i in range(2)] == [None, None]
