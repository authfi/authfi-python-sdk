"""What a step is, in one vocabulary for every framework: the attributes AuthFI's intake accepts, and who sets them.

A framework's own spans say little about the shape of a run: a Google ADK ``SequentialAgent``, ``ParallelAgent`` and
``LoopAgent`` all arrive as ``invoke_agent``, a LangGraph fan-out as spans that overlap in time, a CrewAI process as
a crew name. These attributes say it outright, so the console does not guess from timings:

========================  =====================================================================================
``authfi.step.kind``      ``agent`` ``llm`` ``tool`` ``retriever`` ``handoff`` ``guardrail`` ``parallel``
                          ``sequential`` ``loop`` ``callback`` ``state``
``authfi.step.name``      the name of the agent, tool, callback or guardrail (at most 80 characters)
``authfi.step.group``     the id of the parallel, sequential or loop container the step belongs to (at most 64)
``authfi.step.summary``   a short plain-words label built from names only (at most 160)
``authfi.step.outcome``   ``passed``, ``blocked`` or ``changed``: what a callback, guardrail or state change did
``authfi.step.keys``      the names of the state keys a ``state`` step changed, comma separated, never values
``authfi.loop.round``     which round of its loop a step ran in, from 1
``authfi.loop.max``       the most rounds the loop may run, when it has a limit
``authfi.retry.attempt``  2 for the first retry of a failed model or tool call, 3 for the next; absent on a first try
========================  =====================================================================================

Everything here is a name or a count. A label is cut to a short run of letters, digits and ``_ . , : / @ + ( ) -``,
so it is a name and not a place for text; nothing reads a prompt, an argument, a state value or a return value.
The reasoning a model gave is not one of these: it is :data:`REASONING`, a content attribute, which leaves the
process only when content capture is on and is sealed by AuthFI, never stored as an attribute.

:func:`clean` is the contract applied to a span's attributes; the exporter runs every span through it, so what
reaches AuthFI is inside the allow-list whatever an adapter or the application set.
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, cast

__all__ = [
    "ALLOWED",
    "KINDS",
    "LIMITS",
    "OUTCOMES",
    "REASONING",
    "REASONING_LIMIT",
    "Structure",
    "Tracker",
    "attributes",
    "baseline_kind",
    "clean",
    "emit",
    "forget_structure",
    "label",
    "reasoning_step",
    "register_structure",
    "stamp",
    "structure_of",
    "summarize",
    "tracker",
]

KINDS: tuple[str, ...] = (
    "agent",
    "llm",
    "tool",
    "retriever",
    "handoff",
    "guardrail",
    "parallel",
    "sequential",
    "loop",
    "callback",
    "state",
)
OUTCOMES: tuple[str, ...] = ("passed", "blocked", "changed")

KIND = "authfi.step.kind"
NAME = "authfi.step.name"
GROUP = "authfi.step.group"
SUMMARY = "authfi.step.summary"
OUTCOME = "authfi.step.outcome"
KEYS = "authfi.step.keys"
ROUND = "authfi.loop.round"
MAX = "authfi.loop.max"
ATTEMPT = "authfi.retry.attempt"

#: The reasoning a model gave. A content attribute: only with content capture on, and AuthFI seals it.
REASONING = "gen_ai.reasoning.summary"
REASONING_LIMIT = 2000

#: Every attribute AuthFI's intake accepts from this vocabulary, and its limit (characters, or the largest integer).
LIMITS: dict[str, int] = {
    NAME: 80,
    GROUP: 64,
    SUMMARY: 160,
    KEYS: 512,
    ROUND: 1000,
    MAX: 1000,
    ATTEMPT: 100,
}
ALLOWED: frozenset[str] = frozenset({KIND, OUTCOME, *LIMITS})
#: The namespaces this vocabulary owns: a key in one that is not :data:`ALLOWED` is dropped.
_OWNED = ("authfi.step.", "authfi.loop.", "authfi.retry.")

_MAX_KEYS = 16
_KEY_LIMIT = 64
_UNSAFE = re.compile(r"[^\w .,:/@+()-]")
_SPACES = re.compile(r"\s+")


def label(value: object, limit: int) -> str | None:
    """``value`` as a short label of letters, digits and ``_ . , : / @ + ( ) -``, or ``None`` when nothing is left."""
    if not isinstance(value, str):
        return None
    text = _UNSAFE.sub("_", _SPACES.sub(" ", value)).strip()[:limit].strip()
    return text or None


def _count(value: object, limit: int) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 1 <= value <= limit else None


def _keys(value: object) -> str | None:
    if isinstance(value, str):
        names: list[object] = list(value.split(","))
    elif isinstance(value, list | tuple | set | frozenset):
        names = list(cast("Iterable[object]", value))
    else:
        return None
    kept: list[str] = []
    for item in names:
        name = label(item.replace(",", "_") if isinstance(item, str) else item, _KEY_LIMIT)
        if name and name not in kept:
            kept.append(name)
        if len(kept) == _MAX_KEYS:
            break
    joined = ",".join(kept)[: LIMITS[KEYS]]
    return joined or None


def clean(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """``attrs`` with this vocabulary held to its contract; every other attribute is passed through unchanged.

    A key in the vocabulary's namespaces that is not in the allow-list is dropped; a kind or outcome that is not one
    of the values is dropped; a label is cut to its limit and its characters; a count outside its range is dropped.
    """
    out: dict[str, Any] = {}
    for key, value in attrs.items():
        if not key.startswith(_OWNED):
            out[key] = value
            continue
        if key not in ALLOWED:
            continue
        kept: object
        if key == KIND:
            kept = value if value in KINDS else None
        elif key == OUTCOME:
            kept = value if value in OUTCOMES else None
        elif key == KEYS:
            kept = _keys(value)
        elif key in (ROUND, MAX, ATTEMPT):
            kept = _count(value, LIMITS[key])
        else:
            kept = label(value, LIMITS[key])
        if kept is not None:
            out[key] = kept
    return out


def summarize(
    kind: str,
    name: str | None = None,
    *,
    outcome: str | None = None,
    round: int | None = None,
    max: int | None = None,
    keys: str | None = None,
    target: str | None = None,
) -> str | None:
    """A short plain-words label for a step, from the names (and counts) only."""
    who = label(name, 60) if name else None
    named = f" {who}" if who else ""
    if kind == "agent":
        text = f"Ran agent{named}"
    elif kind == "llm":
        text = f"Asked model{named}"
    elif kind == "tool":
        text = f"Called{named or ' a tool'}"
    elif kind == "retriever":
        text = f"Looked something up{' in ' + who if who else ''}"
    elif kind == "handoff":
        to = label(target, 60) if target else None
        text = f"Handed off{' from ' + who if who else ''}{' to ' + to if to else ''}"
    elif kind == "guardrail":
        text = f"Checked{named or ' a guardrail'}"
    elif kind == "parallel":
        text = f"Ran{named or ' these steps'} together"
    elif kind == "sequential":
        text = f"Ran{named or ' these steps'} in order"
    elif kind == "loop":
        text = f"Repeated{named or ' these steps'}"
    elif kind == "callback":
        text = f"Ran callback{named}"
    elif kind == "state":
        text = f"Changed state{' ' + who if who else ''}"
        if keys:
            text += f": {keys.replace(',', ', ')}"
    else:
        return None
    if outcome in OUTCOMES and kind in ("guardrail", "callback"):
        text += f": {outcome}"
    if round is not None:
        text += f", round {round}" + (f" of at most {max}" if max is not None else "")
    return label(text, LIMITS[SUMMARY])


def attributes(
    kind: str,
    name: str | None = None,
    *,
    group: str | None = None,
    round: int | None = None,
    max: int | None = None,
    outcome: str | None = None,
    keys: Iterable[str] | str | None = None,
    retry: int | None = None,
    summary: str | None = None,
    target: str | None = None,
) -> dict[str, str | int]:
    """The step attributes for a step, already inside the contract. ``summary`` is built from the names unless given."""
    key_text = _keys(list(keys) if keys is not None and not isinstance(keys, str) else keys)
    raw: dict[str, Any] = {KIND: kind, NAME: name, GROUP: group, OUTCOME: outcome, KEYS: key_text}
    raw[ROUND], raw[MAX], raw[ATTEMPT] = round, max, retry
    raw[SUMMARY] = summary or summarize(kind, name, outcome=outcome, round=round, max=max, keys=key_text, target=target)
    return clean({k: v for k, v in raw.items() if v is not None})


#: ``gen_ai.operation.name`` and the step kind it is.
_OPERATION_KINDS = {
    "invoke_agent": "agent",
    "create_agent": "agent",
    "invoke_workflow": "sequential",
    "chat": "llm",
    "generate_content": "llm",
    "text_completion": "llm",
    "execute_tool": "tool",
    "retrieval": "retriever",
    "handoff": "handoff",
}
#: ``langsmith.span.kind`` values that are a kind of step. ``chain`` is framework plumbing, so it is none.
_RUN_KINDS = {"llm": "llm", "tool": "tool", "retriever": "retriever"}


def baseline_kind(attrs: Mapping[str, Any], span_name: str = "") -> str | None:
    """The step kind a span is, or ``None`` for framework plumbing.

    Read from its GenAI attributes or, where a framework sets them after the span starts, from the verb that begins
    its name, as in ``invoke_agent triage``.
    """
    if attrs.get("langsmith.span.kind") == "prompt":
        return None  # a template fills text in; LangSmith's bridge names its operation "chat"
    operation = attrs.get("gen_ai.operation.name") or span_name.partition(" ")[0]
    if isinstance(operation, str) and operation in _OPERATION_KINDS:
        return _OPERATION_KINDS[operation]
    run = attrs.get("langsmith.span.kind")
    if isinstance(run, str) and run in _RUN_KINDS:
        return _RUN_KINDS[run]
    return "tool" if "gen_ai.tool.name" in attrs else None


def stamp(span: Any) -> None:
    """Set ``authfi.step.kind``, the name and a summary on a live span, from the GenAI attributes it carries now.

    For a framework that sets those attributes after the span starts. Never overrides an attribute already set, and a
    span that is framework plumbing (no kind to say) is left as it is.
    """
    current: Mapping[str, Any] = span.attributes or {}
    kind = baseline_kind(current, "")
    if kind is None:
        return
    name = None
    for key in ("gen_ai.agent.name", "gen_ai.tool.name", "gen_ai.request.model"):
        value = current.get(key)
        if isinstance(value, str) and value:
            name = value
            break
    for key, value in attributes(kind, name or getattr(span, "name", None)).items():
        if key not in current:
            span.set_attribute(key, value)


# --- the shape of a workflow, by the name its span carries -----------------------------------------------


@dataclass(frozen=True, slots=True)
class Structure:
    """What the application's framework says a span of this name is, beyond its GenAI attributes.

    ``kind`` is set for a workflow container (``parallel``, ``sequential``, ``loop``); ``group`` is the container's
    id, on the container and on each member; ``loop`` marks a member that runs once per round, and ``max`` is the
    loop's limit, where it has one.
    """

    kind: str | None = None
    group: str | None = None
    loop: bool = False
    max: int | None = None
    name: str | None = None


_MAX_ENTRIES = 4096
_structure_lock = threading.Lock()
_structures: OrderedDict[str, Structure] = OrderedDict()


def register_structure(span_name: str, structure: Structure) -> None:
    """Say what the span named ``span_name`` is: read by the span processor of :mod:`authfi.otel`."""
    with _structure_lock:
        _structures[span_name] = structure
        _structures.move_to_end(span_name)
        while len(_structures) > _MAX_ENTRIES:
            _structures.popitem(last=False)


def structure_of(span_name: str) -> Structure | None:
    """What was registered for ``span_name``."""
    with _structure_lock:
        return _structures.get(span_name)


def forget_structure() -> None:
    """Forget every registered structure (for tests)."""
    with _structure_lock:
        _structures.clear()


# --- rounds and retries, counted as spans start and end ---------------------------------------------------


class Tracker:
    """Counts the rounds of a loop and the retries of a failed call, from the order spans start and end.

    A round is the number of times a loop member has started under the same parent in the same trace. A retry is a
    start of a model, tool or retriever step of the same name under the same parent right after one that failed.
    """

    def __init__(self, limit: int = 8192) -> None:
        self._limit = limit
        self._lock = threading.Lock()
        self._rounds: OrderedDict[tuple[str, str, str], int] = OrderedDict()
        #: (trace, parent, name) -> (attempt of the latest start, whether it failed)
        self._attempts: OrderedDict[tuple[str, str, str], tuple[int, bool]] = OrderedDict()

    def _bound(self, table: OrderedDict[Any, Any]) -> None:
        while len(table) > self._limit:
            table.popitem(last=False)

    def round(self, trace: str, parent: str, name: str) -> int:
        """The round a loop member that is starting now runs in."""
        key = (trace, parent, name)
        with self._lock:
            n = self._rounds.get(key, 0) + 1
            self._rounds[key] = n
            self._rounds.move_to_end(key)
            self._bound(self._rounds)
            return n

    def attempt(self, trace: str, parent: str, name: str) -> int:
        """The attempt a call that is starting now is: 1 for a first try, one more after each failed one."""
        key = (trace, parent, name)
        with self._lock:
            seen = self._attempts.get(key)
            n = seen[0] + 1 if seen is not None and seen[1] else 1
            self._attempts[key] = (n, False)
            self._attempts.move_to_end(key)
            self._bound(self._attempts)
            return n

    def ended(self, trace: str, parent: str, name: str, failed: bool) -> None:
        """Record how the latest call of this name under this parent ended."""
        key = (trace, parent, name)
        with self._lock:
            seen = self._attempts.get(key)
            if seen is not None:
                self._attempts[key] = (seen[0], failed)


#: The tracker the span processor uses.
tracker = Tracker()


# --- steps that are not spans of the framework's own --------------------------------------------------------


def emit(
    kind: str,
    name: str | None = None,
    *,
    group: str | None = None,
    outcome: str | None = None,
    keys: Iterable[str] | str | None = None,
    reasoning: str | None = None,
) -> None:
    """Make a finished child span of the current one for a step the framework does not make a span of.

    A callback, a guardrail or a state change: its name and its outcome (passed, blocked, or the names of the state
    keys changed), never a value. ``reasoning`` is a content attribute: it is set here only because the caller
    decided to capture it, and the exporter removes it unless content capture is on. Without OpenTelemetry installed it
    does nothing.
    """
    try:
        from opentelemetry import trace
    except ImportError:
        return
    attrs: dict[str, Any] = dict(attributes(kind, name, group=group, outcome=outcome, keys=keys))
    if reasoning:
        attrs[REASONING] = reasoning[:REASONING_LIMIT]
    span_name = f"authfi.step {kind}" + (f" {attrs[NAME]}" if NAME in attrs else "")
    with trace.get_tracer("authfi").start_as_current_span(span_name, attributes=attrs):
        pass


def reasoning_step(text: str | None, *, capture_content: bool, name: str | None = None) -> None:
    """The reasoning summary a model gave, as a content attribute of an ``llm`` step, only when capture is on.

    With capture off nothing is made and ``text`` is not read again. With it on, the text leaves the process as
    :data:`REASONING`, which AuthFI seals; it is never one of the allowed step attributes.
    """
    if not capture_content or not text or not text.strip():
        return
    emit("llm", name or "reasoning", reasoning=text)
