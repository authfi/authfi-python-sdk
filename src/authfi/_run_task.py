"""One task for a framework run, opened by the helper on the run's first call."""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING, Any

from authfi._protocol.ids import link_step_owner
from authfi.errors import ConfigurationError, OAuthError, TemporarilyUnavailable, WaitTimeout
from authfi.gateway import AsyncGateway
from authfi.tokens import AsyncTokenSource

if TYPE_CHECKING:
    from authfi._protocol.agent import TaskPending
    from authfi.agents.task import AsyncTask
    from authfi.instance import AsyncInstanceAuth

__all__ = ["RunTask", "for_run"]

#: How long one wait for a group member's answer lasts. The next one continues the same request.
APPROVAL_WAIT = 900.0
#: The first and the longest pause while the platform says too many approvals are open (``slow_down``).
SLOW_DOWN_PAUSE, SLOW_DOWN_LONGEST = 30.0, 600.0
_sleep = asyncio.sleep


def for_run(source: Any, template: str | None = None) -> Any:
    """``source``, or the same agent working under the run's task when one is named.

    The template is ``template``, else ``AUTHFI_TASK``. Only an autonomous agent's asyncio workload-bound
    credential can ask for one, and it has one task. Another agent credential named for a task is refused, never
    run on its own token. An instance being observed keeps its own token: it can ask nobody until a version is
    approved. A token held for a person, or a task, is what it already is.
    """
    from authfi.agents import AgentAuth, AsyncAgentAuth
    from authfi.agents.agent import _AgentResource, _AsyncAgentResource  # pyright: ignore[reportPrivateUsage]
    from authfi.instance import AsyncInstanceAuth, InstanceAuth

    name = (template if template is not None else os.environ.get("AUTHFI_TASK", "")).strip()
    if isinstance(source, AsyncInstanceAuth):
        held: RunTask | None = vars(source).get("_run_task")
        if not name:
            return held if held is not None else source
        if source.observing:
            return source
        # One run, one task: every helper built on this agent shares it.
        if held is None:
            held = vars(source)["_run_task"] = RunTask(source, name)
        elif held.template != name:
            raise ConfigurationError(f"this run already works under the task {held.template}: a run has one task")
        return held
    if not name:
        return source
    # A token of the agent for one resource is the agent's own token.
    agent = source
    if isinstance(source, _AgentResource | _AsyncAgentResource):
        agent = source._agent  # pyright: ignore[reportPrivateUsage]
    if isinstance(agent, InstanceAuth | AsyncInstanceAuth) and agent.observing:
        return source
    if template is None and not isinstance(agent, AgentAuth | AsyncAgentAuth):
        return source
    raise ConfigurationError(
        "a task needs the agent's own workload-bound asyncio credential (authfi.connect_async()). "
        "Use it, or unset AUTHFI_TASK"
    )


class RunTask(AsyncTokenSource):
    """The credential of a run: the root of the task asked for on the first call."""

    def __init__(self, agent: AsyncInstanceAuth, template: str) -> None:
        self._agent = agent
        self.template = template
        self.project = agent.project
        self.agent_id: str = agent.agent_id
        #: The one start. Kept whatever happens to it: a request that may have been sent is never sent again.
        self._asking: asyncio.Task[TaskPending] | None = None
        self._task: AsyncTask | None = None
        #: The refusal, or the running out, that ended the asking. It is raised again, never asked again.
        self._ended: OAuthError | None = None
        self._lock = asyncio.Lock()
        self._gateway: AsyncGateway | None = None
        link_step_owner(self, agent)

    @property
    def steps_source(self) -> AsyncInstanceAuth:
        """The credential the run's steps are exported with: the agent's own."""
        return self._agent

    @property
    def run_id(self) -> str:
        return str(getattr(self._agent, "run_id", "") or "")

    @property
    def send_to(self) -> tuple[str, ...]:
        return self._agent.send_to

    async def _open(self) -> AsyncTask:
        async with self._lock:
            if self._ended is not None:
                raise self._ended
            if self._task is None:
                if self._asking is None:
                    await self._agent.token()  # nothing is asked yet, so the next call may try again
                    self._asking = asyncio.ensure_future(self._ask())
                # Shielded: a caller that gives up does not lose the request, and the next one waits on it.
                pending = await asyncio.shield(self._asking)
                try:
                    self._task = await self._decision(pending)
                except TemporarilyUnavailable:
                    raise  # the same request is waited on again by the next call
                except OAuthError as error:
                    self._ended = error
                    self.project.logger.error(
                        "no task from %s (%s): this run asks no second time. A restart of the program asks again",
                        self.template,
                        error.code,
                    )
                    raise
            return self._task

    async def _ask(self) -> TaskPending:
        """Ask once. While too many approvals are open, wait and try again: an exit would only ask again."""
        pause = SLOW_DOWN_PAUSE
        while True:
            try:
                pending = await self._agent._request_group_task(self.template)  # pyright: ignore[reportPrivateUsage]
            except OAuthError as error:
                if error.code != "slow_down":
                    self.project.logger.error(
                        "no task from %s (%s): this run asks no second time. A restart of the program asks again",
                        self.template,
                        error.code,
                    )
                    raise
                self.project.logger.warning(
                    "waiting: too many approvals are open for this agent; trying again in %.0f s", pause
                )
                await _sleep(pause)
                pause = min(pause * 2, SLOW_DOWN_LONGEST)
                continue
            self.project.logger.warning(
                "waiting for a person to approve task %s (%s)%s",
                pending.mandate_id,
                self.template,
                f": {pending.approval_url}" if pending.approval_url else "",
            )
            return pending

    async def _decision(self, pending: TaskPending) -> AsyncTask:
        while True:
            try:
                return await self._agent.await_task(pending, timeout=APPROVAL_WAIT)
            except WaitTimeout:
                self.project.logger.warning("still waiting for a person to approve task %s", pending.mandate_id)

    async def token(self, *, force: bool = False) -> str:
        return await (await self._open()).token(force=force)

    async def headers(self, method: str, url: str) -> dict[str, str]:
        return await (await self._open()).headers(method, url)

    def bound_key(self) -> Any:
        return self._task.bound_key() if self._task is not None else None

    async def retry_headers(
        self, method: str, url: str, status: int, www_authenticate: str | None, nonce: str | None
    ) -> dict[str, str] | None:
        if self._task is None:
            return None
        return await self._task.retry_headers(method, url, status, www_authenticate, nonce)

    def gateway(self) -> AsyncGateway:
        """Tools and models both under the run's task: one task, one ledger."""
        if self._gateway is None:
            self._gateway = AsyncGateway(self.project, self, llm=self)
        return self._gateway

    def __repr__(self) -> str:
        return f"RunTask(agent={self.agent_id!r}, template={self.template!r})"
