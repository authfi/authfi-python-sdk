"""Run one task in a sandbox of its own, in your cluster.

For example::

    outcome = agent.sandbox.run(
        "registry.example.com/tools@sha256:...",
        ["/usr/bin/python3", "/app/report.py", "--month", "2027-01"],
        max_seconds=120,
    )
    if outcome.task is not None and outcome.task.succeeded:
        print(outcome.task.output)

The task runs once, in a pod made for it, and its folder is removed when it ends. It starts only after the server has
shown that it refuses what the agent may not do; otherwise it ends as ``failed`` and nothing of it ran. An agent may ask
for less than the limits set for it in AuthFI, never more, and holds no cluster credential.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from authfi._protocol.ids import idempotency_key
from authfi._protocol.sandbox import SandboxTask, start_arguments, task_of
from authfi.errors import AuthFIError, WaitTimeout

if TYPE_CHECKING:
    from authfi.gateway import AsyncGateway, Gateway

__all__ = ["AsyncSandbox", "Sandbox", "SandboxOutcome", "SandboxTask"]


@dataclass(frozen=True, slots=True)
class SandboxOutcome:
    """``accepted`` with the ``task``, or ``approval_required`` with the ``approval_id`` to ask again with."""

    kind: Literal["accepted", "approval_required"]
    task: SandboxTask | None = None
    approval_id: str | None = None


def _too_long(task: SandboxTask, timeout: float) -> WaitTimeout:
    return WaitTimeout(f"sandbox task {task.id} was still {task.state} after {timeout:g} s and was asked to stop")


class Sandbox:
    """The agent's sandbox tasks: ``agent.sandbox.run(image, task)``."""

    def __init__(self, gateway: Gateway) -> None:
        self._gateway = gateway

    def run(
        self,
        image: str,
        task: Sequence[str],
        *,
        max_seconds: int | None = None,
        cpu_millis: int | None = None,
        memory_mib: int | None = None,
        cluster_id: str | None = None,
        namespace: str | None = None,
        approval_id: str | None = None,
        timeout: float | None = None,
        poll_interval: float = 2.0,
    ) -> SandboxOutcome:
        """Start the task and wait for it to end.

        Leaving early (``timeout``, an error, an interrupt) asks for the task to be stopped. Raises
        :class:`~authfi.APIError` with the code of a refusal and :class:`~authfi.WaitTimeout` after ``timeout`` seconds.
        """
        started = self.start(
            image,
            task,
            max_seconds=max_seconds,
            cpu_millis=cpu_millis,
            memory_mib=memory_mib,
            cluster_id=cluster_id,
            namespace=namespace,
            approval_id=approval_id,
        )
        now = started.task
        if now is None:
            return started
        clock = self._gateway.project._clock  # pyright: ignore[reportPrivateUsage]
        begun = clock.monotonic()
        try:
            while not now.ended:
                if timeout is not None and clock.monotonic() - begun >= timeout:
                    raise _too_long(now, timeout)
                clock.sleep(poll_interval)
                now = self.read(now.id)
        except BaseException:
            with contextlib.suppress(AuthFIError):
                self.stop(now.id)
            raise
        return SandboxOutcome("accepted", task=now)

    def start(
        self,
        image: str,
        task: Sequence[str],
        *,
        max_seconds: int | None = None,
        cpu_millis: int | None = None,
        memory_mib: int | None = None,
        cluster_id: str | None = None,
        namespace: str | None = None,
        approval_id: str | None = None,
    ) -> SandboxOutcome:
        """Ask for the task and return at once. A limit left out is the agent's own."""
        arguments = start_arguments(
            image,
            task,
            max_seconds=max_seconds,
            cpu_millis=cpu_millis,
            memory_mib=memory_mib,
            cluster_id=cluster_id,
            namespace=namespace,
        )
        answer, held = self._gateway._sandbox(  # pyright: ignore[reportPrivateUsage]
            "start", arguments, approval_id=approval_id, key=idempotency_key()
        )
        if held is not None:
            return SandboxOutcome("approval_required", approval_id=held)
        return SandboxOutcome("accepted", task=task_of(answer))

    def read(self, task_id: str) -> SandboxTask:
        """How the task stands, with its output once it has ended."""
        answer, held = self._gateway._sandbox("read", {"id": task_id})  # pyright: ignore[reportPrivateUsage]
        if held is not None:
            raise _held("read", held)
        return task_of(answer)

    def stop(self, task_id: str) -> None:
        """Ask for the task to be stopped. One that has ended is left as it is."""
        _, held = self._gateway._sandbox("stop", {"id": task_id})  # pyright: ignore[reportPrivateUsage]
        if held is not None:
            raise _held("stop", held)


class AsyncSandbox:
    """See :class:`Sandbox`; for asyncio code."""

    def __init__(self, gateway: AsyncGateway) -> None:
        self._gateway = gateway

    async def run(
        self,
        image: str,
        task: Sequence[str],
        *,
        max_seconds: int | None = None,
        cpu_millis: int | None = None,
        memory_mib: int | None = None,
        cluster_id: str | None = None,
        namespace: str | None = None,
        approval_id: str | None = None,
        timeout: float | None = None,
        poll_interval: float = 2.0,
    ) -> SandboxOutcome:
        """See :meth:`Sandbox.run`."""
        started = await self.start(
            image,
            task,
            max_seconds=max_seconds,
            cpu_millis=cpu_millis,
            memory_mib=memory_mib,
            cluster_id=cluster_id,
            namespace=namespace,
            approval_id=approval_id,
        )
        now = started.task
        if now is None:
            return started
        clock = self._gateway.project._clock  # pyright: ignore[reportPrivateUsage]
        begun = clock.monotonic()
        try:
            while not now.ended:
                if timeout is not None and clock.monotonic() - begun >= timeout:
                    raise _too_long(now, timeout)
                await clock.asleep(poll_interval)
                now = await self.read(now.id)
        except BaseException:
            with contextlib.suppress(AuthFIError):
                await self.stop(now.id)
            raise
        return SandboxOutcome("accepted", task=now)

    async def start(
        self,
        image: str,
        task: Sequence[str],
        *,
        max_seconds: int | None = None,
        cpu_millis: int | None = None,
        memory_mib: int | None = None,
        cluster_id: str | None = None,
        namespace: str | None = None,
        approval_id: str | None = None,
    ) -> SandboxOutcome:
        """See :meth:`Sandbox.start`."""
        arguments = start_arguments(
            image,
            task,
            max_seconds=max_seconds,
            cpu_millis=cpu_millis,
            memory_mib=memory_mib,
            cluster_id=cluster_id,
            namespace=namespace,
        )
        answer, held = await self._gateway._sandbox(  # pyright: ignore[reportPrivateUsage]
            "start", arguments, approval_id=approval_id, key=idempotency_key()
        )
        if held is not None:
            return SandboxOutcome("approval_required", approval_id=held)
        return SandboxOutcome("accepted", task=task_of(answer))

    async def read(self, task_id: str) -> SandboxTask:
        """See :meth:`Sandbox.read`."""
        answer, held = await self._gateway._sandbox("read", {"id": task_id})  # pyright: ignore[reportPrivateUsage]
        if held is not None:
            raise _held("read", held)
        return task_of(answer)

    async def stop(self, task_id: str) -> None:
        """See :meth:`Sandbox.stop`."""
        _, held = await self._gateway._sandbox("stop", {"id": task_id})  # pyright: ignore[reportPrivateUsage]
        if held is not None:
            raise _held("stop", held)


def _held(tool: str, approval_id: str) -> AuthFIError:
    return AuthFIError(f"sandbox.{tool} waits for approval {approval_id}", None, code="approval_required")
