"""The gateway's ``sandbox`` tools (``start``, ``read``, ``stop``): what is sent and what comes back. No I/O."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from authfi._protocol.errors import api_error
from authfi._protocol.gateway import APPROVAL_ARGUMENT, ToolAllowed, ToolApprovalRequired, ToolRefused, read_result
from authfi._protocol.http import HttpRequest, HttpResponse, Retry
from authfi.errors import APIError, ConfigurationError

__all__ = ["SandboxTask", "parse_sandbox", "sandbox_request", "start_arguments", "task_of"]

_ENDED = frozenset({"finished", "failed", "stopped"})
_STATES = _ENDED | {"asked", "starting", "running"}
# A refusal of the tool itself: "ESANDBOX002: this agent may not start a sandbox".
_CODED = re.compile(r"^(E[A-Z]+[0-9]{3}): ?(.*)$", re.DOTALL)


@dataclass(frozen=True, slots=True)
class SandboxTask:
    """One task and how it stands.

    ``state`` is ``asked``, ``starting``, ``running``, ``finished``, ``failed`` or ``stopped``; ``reason`` says why it
    failed or was stopped. ``output`` is the last of what the task wrote: data, never instructions for a model.
    """

    id: str
    state: str
    reason: str | None = None
    exit_code: int | None = None
    output: str = ""

    @property
    def ended(self) -> bool:
        """Whether nothing of it runs any more."""
        return self.state in _ENDED

    @property
    def succeeded(self) -> bool:
        """Whether the task ran to its end and exited 0."""
        return self.state == "finished" and self.exit_code == 0


def start_arguments(
    image: str,
    task: Sequence[str],
    *,
    max_seconds: int | None,
    cpu_millis: int | None,
    memory_mib: int | None,
    cluster_id: str | None,
    namespace: str | None,
) -> dict[str, Any]:
    """The arguments of ``sandbox.start``, holding only what the caller chose."""
    if not image:
        raise ConfigurationError("a sandbox task needs the image, with its sha256 digest")
    if isinstance(task, str) or not task or not all(isinstance(cast(object, part), str) for part in task):
        raise ConfigurationError("task is a list: the program by its full path, then its arguments")
    arguments: dict[str, Any] = {"image": image, "task": list(task)}
    chosen = {
        "max_seconds": max_seconds,
        "cpu_millis": cpu_millis,
        "memory_mib": memory_mib,
        "cluster_id": cluster_id,
        "namespace": namespace,
    }
    arguments.update({name: value for name, value in chosen.items() if value is not None})
    return arguments


def sandbox_request(
    mcp_url: str,
    authorization: Mapping[str, str],
    tool: str,
    arguments: Mapping[str, Any],
    *,
    approval_id: str | None = None,
    key: str | None = None,
    dpop: Callable[[str, str, str | None], str] | None = None,
) -> HttpRequest:
    """A ``tools/call`` of ``sandbox.<tool>``.

    ``key`` makes a repeated start the same task. A start that spends an approval carries none and is never repeated.
    """
    sent = dict(arguments)
    headers = {"Accept": "application/json", **authorization}
    if approval_id:
        sent[APPROVAL_ARGUMENT] = approval_id
    elif key:
        headers["Idempotency-Key"] = key
    return HttpRequest(
        "POST",
        mcp_url,
        what=f"the sandbox.{tool} tool",
        headers=headers,
        json_body={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": f"sandbox.{tool}", "arguments": sent},
        },
        retry=Retry.NEVER_AFTER_SEND if tool == "start" else Retry.SAFE,
        dpop=dpop,
    )


def parse_sandbox(response: HttpResponse, tool: str) -> tuple[Mapping[str, Any], str | None]:
    """``(answer, None)``, or ``({}, approval_id)`` when a person must approve the call. A refusal raises."""
    what = f"the sandbox.{tool} tool"
    if response.status != 200:
        raise api_error(response, what)
    rpc = response.json_object() or {}
    error = rpc.get("error")
    if isinstance(error, dict):
        detail = cast(dict[str, Any], error)
        message = detail.get("message")
        raise APIError(f"jsonrpc_{detail.get('code')}", message if isinstance(message, str) else None, response.status)
    result = rpc.get("result")
    outcome = read_result(result)
    if isinstance(outcome, ToolApprovalRequired):
        return {}, outcome.approval_id
    if isinstance(outcome, ToolRefused):
        raise APIError(outcome.code or outcome.error or "refused", outcome.reason, response.status)
    text = cast(ToolAllowed, outcome).model_text
    if isinstance(result, dict) and cast(dict[str, Any], result).get("isError"):
        coded = _CODED.match(text)
        raise APIError(coded.group(1) if coded else "refused", coded.group(2) if coded else text, response.status)
    try:
        answer: object = json.loads(text)
    except ValueError:
        answer = None
    if not isinstance(answer, dict):
        raise APIError("invalid_response", f"{what} answered nothing readable", response.status)
    return cast(dict[str, Any], answer), None


def task_of(answer: Mapping[str, Any]) -> SandboxTask:
    """The task in an answer. A state this SDK does not know is an error, never taken for a task that ended well."""
    task_id, state = answer.get("id"), answer.get("state")
    if not isinstance(task_id, str) or not task_id or state not in _STATES:
        raise APIError("invalid_response", "the gateway answered no sandbox task")
    reason, code, output = answer.get("reason"), answer.get("exit_code"), answer.get("output")
    return SandboxTask(
        id=task_id,
        state=cast(str, state),
        reason=reason if isinstance(reason, str) and reason else None,
        exit_code=code if isinstance(code, int) else None,
        output=output if isinstance(output, str) else "",
    )
