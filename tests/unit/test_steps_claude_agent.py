"""Claude Agent SDK steps: Claude Code's own spans, as AuthFI's proxy forwards them, say what step each is."""

from __future__ import annotations

import json
from typing import Any

import pytest

pytest.importorskip("claude_agent_sdk")
pytest.importorskip("opentelemetry.proto")

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue

from authfi._claude_steps import AgentNames

SECRET = "ada@example.com asked for a refund"


def export(*spans: tuple[str, dict[str, str | int]]) -> bytes:
    """An OTLP export shaped like the one Claude Code sends: its span names, its attributes."""
    request = ExportTraceServiceRequest()
    scope = request.resource_spans.add().scope_spans.add()
    for number, (name, attributes) in enumerate(spans, start=1):
        span = scope.spans.add(name=name, span_id=number.to_bytes(8, "big"))
        span.trace_id = b"\x01" * 16
        for key, value in attributes.items():
            any_value = AnyValue(int_value=value) if isinstance(value, int) else AnyValue(string_value=value)
            span.attributes.append(KeyValue(key=key, value=any_value))
    return bytes(request.SerializeToString())


def rewritten(names: AgentNames, *spans: tuple[str, dict[str, str | int]]) -> list[dict[str, object]]:
    request = ExportTraceServiceRequest()
    request.ParseFromString(names.rewrite(export(*spans)))
    out: list[dict[str, Any]] = []
    for resource in request.resource_spans:
        for scope in resource.scope_spans:
            for span in scope.spans:
                out.append(
                    {kv.key: kv.value.string_value or kv.value.int_value for kv in span.attributes} | {"_": span.name}
                )
    return out


MAIN = {"session.id": "s1", "gen_ai.conversation.id": "s1"}


def test_claude_codes_spans_say_what_step_they_are() -> None:
    names = AgentNames("support")
    spans = rewritten(
        names,
        ("claude_code.interaction", dict(MAIN)),
        ("claude_code.llm_request", {**MAIN, "model": "claude-haiku-5-5", "prompt": SECRET}),
        ("claude_code.tool", {**MAIN, "tool_name": "Read"}),
        ("claude_code.tool.blocked_on_user", {**MAIN, "tool_name": "Bash"}),
        ("claude_code.hook", {**MAIN, "hook_name": "PreToolUse"}),
        ("claude_code.tool.execution", dict(MAIN)),
    )

    got = {s["_"]: s for s in spans}
    assert got["claude_code.interaction"]["authfi.step.kind"] == "agent"
    assert got["claude_code.interaction"]["authfi.step.summary"] == "Ran agent support"
    assert got["claude_code.llm_request"]["authfi.step.kind"] == "llm"
    assert got["claude_code.llm_request"]["authfi.step.summary"] == "Asked model claude-haiku-5-5"
    assert got["claude_code.tool"]["authfi.step.summary"] == "Called Read"
    assert got["claude_code.tool.blocked_on_user"]["authfi.step.kind"] == "guardrail"
    assert got["claude_code.hook"]["authfi.step.kind"] == "callback"
    assert "authfi.step.kind" not in got["claude_code.tool.execution"]
    assert SECRET not in json.dumps({k: v for s in spans for k, v in s.items() if k.startswith("authfi.")})


def test_a_sub_agents_interaction_carries_the_sub_agents_name() -> None:
    names = AgentNames("support")
    names.learn("a1", "wiki")

    (span,) = rewritten(
        names,
        ("claude_code.interaction", {"session.id": "s1", "agent_id": "a1", "gen_ai.conversation.id": "a1"}),
    )

    assert span["authfi.step.summary"] == "Ran agent wiki"


def test_a_model_request_that_took_a_second_attempt_says_so() -> None:
    first, second, third = rewritten(
        AgentNames(),
        ("claude_code.llm_request", {**MAIN, "attempt": 1}),
        ("claude_code.llm_request", {**MAIN, "attempt": 2}),
        ("claude_code.llm_request", {**MAIN, "attempt": 3}),
    )

    assert "authfi.retry.attempt" not in first
    assert (second["authfi.retry.attempt"], third["authfi.retry.attempt"]) == (2, 3)
