"""Run one task in a sandbox of its own, in your cluster.

For example::

    outcome = agent.sandbox.run(
        "registry.example.com/tools@sha256:...",
        ["/usr/bin/python3", "/app/report.py", "--month", "2027-01"],
        max_seconds=120,
    )
    if outcome.task is not None and outcome.task.succeeded:
        print(outcome.task.output)

The task runs at most once, in a pod made for it, and its folder is removed when it ends. It starts only after the
server has shown that it refuses what the agent may not do; otherwise it ends as ``failed`` and nothing of it ran. An
agent may ask for less than the limits set for it in AuthFI, never more, and holds no cluster credential.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from authfi._protocol.sandbox import SandboxTask, start_arguments, task_key, task_of
from authfi.errors import AuthFIError, TransportError, WaitTimeout

if TYPE_CHECKING:
    from authfi.gateway import AsyncGateway, Gateway

__all__ = ["AsyncSandbox", "Sandbox", "SandboxOutcome", "SandboxTask"]


@dataclass(frozen=True, slots=True)
class SandboxOutcome:
    """``accepted`` with the ``task``, or ``approval_required`` with the ``approval_id`` to ask again with."""

    kind: Literal["accepted", "approval_required"]
    task: SandboxTask | None = None
    approval_id: str | None = None


def _goes_on(left: BaseException, *, own_key: bool) -> bool:
    """Whether the task is left running: the connection failed, and the caller's own key gets the task back."""
    return own_key and isinstance(left, TransportError)


def _answer_lost(left: BaseException) -> bool:
    """Whether a start ended with no answer: the connection failed, or the caller stopped waiting."""
    return isinstance(left, TransportError) or not isinstance(left, Exception)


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
        idempotency_key: str | None = None,
        timeout: float | None = None,
        poll_interval: float = 2.0,
    ) -> SandboxOutcome:
        """Start the task and wait for it to end.

        One ``idempotency_key`` is one task: running again with the same key and the same arguments waits for the task
        that is there, or returns how it ended, and never runs it twice. After a :class:`~authfi.TransportError` the
        task goes on, so run again with the key. Left out, each call is a task of its own.

        Leaving early otherwise (``timeout``, another error, an interrupt) asks for the task to be stopped. Raises
        :class:`~authfi.APIError` with the code of a refusal and :class:`~authfi.WaitTimeout` after ``timeout`` seconds.
        ``timeout`` counts from the start of the task, not while the credential waits for a person.
        """
        key = task_key(idempotency_key, approval_id)

        def ask() -> SandboxOutcome:
            return self.start(
                image,
                task,
                max_seconds=max_seconds,
                cpu_millis=cpu_millis,
                memory_mib=memory_mib,
                cluster_id=cluster_id,
                namespace=namespace,
                approval_id=approval_id,
                idempotency_key=key,
            )

        start_arguments(
            image,
            task,
            max_seconds=max_seconds,
            cpu_millis=cpu_millis,
            memory_mib=memory_mib,
            cluster_id=cluster_id,
            namespace=namespace,
        )
        # The credential first: it may wait for a person, and leaving before anything was sent leaves no task to stop.
        self._gateway.source.headers("POST", self._gateway.mcp_url)
        try:
            started = ask()
        except BaseException as left:
            # The task may have started and its answer been lost. The same key names it, so it can be stopped.
            own_key = idempotency_key is not None
            if key is not None and _answer_lost(left) and not _goes_on(left, own_key=own_key):
                with contextlib.suppress(AuthFIError):
                    known = ask().task
                    if known is not None and not known.ended:
                        self.stop(known.id)
            raise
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
        except BaseException as left:
            if _goes_on(left, own_key=idempotency_key is not None):
                raise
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
        idempotency_key: str | None = None,
    ) -> SandboxOutcome:
        """Ask for the task and return at once. A limit left out is the agent's own.

        With an ``idempotency_key`` a start whose answer was lost can be asked again, also by another process: it
        returns the task the key started first. The same key with other arguments is refused.
        """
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
            "start", arguments, approval_id=approval_id, key=task_key(idempotency_key, approval_id)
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
        idempotency_key: str | None = None,
        timeout: float | None = None,
        poll_interval: float = 2.0,
    ) -> SandboxOutcome:
        """See :meth:`Sandbox.run`."""
        key = task_key(idempotency_key, approval_id)

        async def ask() -> SandboxOutcome:
            return await self.start(
                image,
                task,
                max_seconds=max_seconds,
                cpu_millis=cpu_millis,
                memory_mib=memory_mib,
                cluster_id=cluster_id,
                namespace=namespace,
                approval_id=approval_id,
                idempotency_key=key,
            )

        start_arguments(
            image,
            task,
            max_seconds=max_seconds,
            cpu_millis=cpu_millis,
            memory_mib=memory_mib,
            cluster_id=cluster_id,
            namespace=namespace,
        )
        # The credential first: it may wait for a person, and leaving before anything was sent leaves no task to stop.
        await self._gateway.source.headers("POST", self._gateway.mcp_url)
        try:
            started = await ask()
        except BaseException as left:
            # The task may have started and its answer been lost. The same key names it, so it can be stopped.
            own_key = idempotency_key is not None
            if key is not None and _answer_lost(left) and not _goes_on(left, own_key=own_key):
                with contextlib.suppress(AuthFIError):
                    known = (await ask()).task
                    if known is not None and not known.ended:
                        await self.stop(known.id)
            raise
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
        except BaseException as left:
            if _goes_on(left, own_key=idempotency_key is not None):
                raise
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
        idempotency_key: str | None = None,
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
            "start", arguments, approval_id=approval_id, key=task_key(idempotency_key, approval_id)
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
