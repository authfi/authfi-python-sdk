"""authfi._holds.HeldCalls: what is saved beside a run's state and what is adopted back from it."""

from __future__ import annotations

from typing import Any, cast

from authfi._holds import Decided, Held, HeldCalls
from authfi.gateway import AsyncGateway


def _calls() -> HeldCalls:
    return HeldCalls(cast("AsyncGateway", None))


def test_only_a_held_call_is_saved_and_a_decided_one_is_not() -> None:
    calls = _calls()
    calls.remember("step_up", {"repo": "a"}, Held("apr-1"))
    calls.remember("step_up", {"repo": "b"}, Decided(result="done"))
    assert calls.saved() == [{"approval_id": "apr-1", "tool": "step_up", "args": {"repo": "a"}}]


def test_adopt_keeps_a_whole_call_and_ignores_one_with_args_that_are_not_a_mapping() -> None:
    calls = _calls()
    bad: list[dict[str, Any]] = [
        {"approval_id": "apr-2", "tool": "step_up", "args": "x"},
        {"approval_id": "apr-3", "tool": "step_up", "args": [1]},
        {"approval_id": 4, "tool": "step_up", "args": {}},
        {"approval_id": "apr-5", "tool": None, "args": {}},
    ]
    calls.adopt(bad)
    assert calls.saved() == []
    calls.adopt([{"approval_id": "apr-6", "tool": "step_up", "args": {"repo": "a"}}])
    assert calls.get("step_up", {"repo": "a"}) == Held("apr-6")
