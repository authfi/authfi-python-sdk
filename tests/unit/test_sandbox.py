"""One task in a sandbox: what is sent, how it ends, and that leaving early stops it."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from authfi import (
    APPROVAL_ARGUMENT,
    AgentKey,
    APIError,
    AsyncAuthFI,
    AuthFI,
    AuthFIError,
    ConfigurationError,
    GatewayTokenRefused,
    TransportError,
    WaitTimeout,
)
from authfi.agents import AgentAuth
from tests.agent_platform import AGENT, AgentPlatform
from tests.support import FakeClock, held_result, json_response, refused_result, tool_answer

IMAGE = "registry.example.com/tools@sha256:" + "a" * 64
TASK = ["/usr/bin/python3", "/app/report.py"]


@pytest.fixture(scope="module")
def key() -> AgentKey:
    return AgentKey.generate(kid="k1")


@pytest.fixture
def platform(key: AgentKey) -> AgentPlatform:
    return AgentPlatform(agent_jwk=key.public_jwk())


@pytest.fixture
def agent(platform: AgentPlatform, key: AgentKey, clock: FakeClock) -> Iterator[AgentAuth]:
    with AuthFI(platform.issuer, http_client=platform.client(), clock=clock) as af:
        yield af.agent(AGENT, key)


def text_result(text: str, *, error: bool = False) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": error}


def run_result(state: str, **extra: Any) -> dict[str, Any]:
    return text_result(json.dumps({"id": "sb-1", "state": state, "image": IMAGE, **extra}))


class Door:
    """The gateway's sandbox tools: it answers each call in turn and keeps what was sent."""

    def __init__(self, platform: AgentPlatform, *answers: dict[str, Any] | httpx.Response) -> None:
        self.answers = list(answers)
        self.sent: list[tuple[str, dict[str, Any], str | None]] = []
        platform.route("POST", "/gateway/mcp", self)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        params = json.loads(request.content)["params"]
        self.sent.append((params["name"], params["arguments"], request.headers.get("idempotency-key")))
        if params["name"] == "sandbox.stop":
            return json_response(tool_answer(text_result('{"id":"sb-1","state":"stop asked"}')))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return answer if isinstance(answer, httpx.Response) else json_response(tool_answer(answer))

    @property
    def tools(self) -> list[str]:
        return [name for name, _, _ in self.sent]


def test_run_waits_for_the_end_and_sends_only_what_was_chosen(agent: AgentAuth, platform: AgentPlatform) -> None:
    door = Door(
        platform, run_result("asked"), run_result("running"), run_result("finished", exit_code=0, output="done\n")
    )
    outcome = agent.sandbox.run(IMAGE, TASK, max_seconds=60)
    assert outcome.kind == "accepted"
    assert outcome.task is not None
    assert (outcome.task.succeeded, outcome.task.output) == (True, "done\n")
    assert door.tools == ["sandbox.start", "sandbox.read", "sandbox.read"]
    assert door.sent[0][1] == {"image": IMAGE, "task": TASK, "max_seconds": 60}
    assert door.sent[0][2]  # a repeated start is the same task


@pytest.mark.parametrize(
    ("answer", "succeeded"),
    [
        (run_result("finished", exit_code=3), False),
        (run_result("failed", reason="stop_asked"), False),
        (run_result("stopped", reason="agent_stopped"), False),
        (run_result("finished"), False),
    ],
)
def test_only_a_task_that_ended_with_zero_succeeded(
    agent: AgentAuth, platform: AgentPlatform, answer: dict[str, Any], succeeded: bool
) -> None:
    door = Door(platform, answer)
    task = agent.sandbox.run(IMAGE, TASK).task
    assert task is not None
    assert task.ended
    assert task.succeeded is succeeded
    assert door.tools == ["sandbox.start"]


def test_a_held_start_is_asked_again_with_the_approval_and_never_repeated(
    agent: AgentAuth, platform: AgentPlatform
) -> None:
    Door(platform, held_result("apr-9"))
    outcome = agent.sandbox.run(IMAGE, TASK)
    assert (outcome.kind, outcome.approval_id, outcome.task) == ("approval_required", "apr-9", None)
    door = Door(platform, run_result("finished", exit_code=0))
    agent.sandbox.run(IMAGE, TASK, approval_id="apr-9")
    assert door.sent[0][1][APPROVAL_ARGUMENT] == "apr-9"
    assert door.sent[0][2] is None


def test_a_start_whose_answer_was_lost_is_asked_again_with_the_same_key(
    agent: AgentAuth, platform: AgentPlatform
) -> None:
    door = Door(platform, json_response({}, 502), run_result("finished", exit_code=0))
    task = agent.sandbox.start(IMAGE, TASK).task
    assert task is not None
    assert task.id == "sb-1"
    assert door.tools == ["sandbox.start", "sandbox.start"]
    assert door.sent[0][2]
    assert door.sent[0] == door.sent[1]


def test_one_key_of_the_caller_is_one_task(agent: AgentAuth, platform: AgentPlatform) -> None:
    door = Door(platform, run_result("finished", exit_code=0))
    agent.sandbox.run(IMAGE, TASK, idempotency_key="report-2027-01")
    agent.sandbox.start(IMAGE, TASK, idempotency_key="report-2027-01")
    agent.sandbox.start(IMAGE, TASK)
    agent.sandbox.start(IMAGE, TASK)
    keys = [key for _, _, key in door.sent]
    assert keys[:2] == ["report-2027-01"] * 2
    assert len(set(keys)) == 3
    for bad in ("", " ", "k" * 256, "a\nb", "\u00e9"):
        with pytest.raises(ConfigurationError):
            agent.sandbox.start(IMAGE, TASK, idempotency_key=bad)
    with pytest.raises(ConfigurationError):
        agent.sandbox.run(IMAGE, TASK, idempotency_key="k", approval_id="apr-9")
    assert len(door.sent) == 4


def test_a_start_that_spends_an_approval_is_not_repeated(agent: AgentAuth, platform: AgentPlatform) -> None:
    door = Door(platform, json_response({}, 502))
    with pytest.raises(AuthFIError):
        agent.sandbox.run(IMAGE, TASK, approval_id="apr-9")
    assert door.tools == ["sandbox.start"]


def test_leaving_while_the_start_waits_stops_the_task_the_key_names(
    agent: AgentAuth, platform: AgentPlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    door = Door(platform, run_result("asked"))
    start, calls = type(agent.sandbox).start, 0

    def interrupted(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        answer = start(self, *args, **kwargs)
        if calls == 1:
            raise KeyboardInterrupt  # the request went out and its answer was never read
        return answer

    monkeypatch.setattr(type(agent.sandbox), "start", interrupted)
    with pytest.raises(KeyboardInterrupt):
        agent.sandbox.run(IMAGE, TASK)
    assert door.tools == ["sandbox.start", "sandbox.start", "sandbox.stop"]
    assert door.sent[0][2] == door.sent[1][2]


def test_leaving_while_the_credential_is_waited_for_sends_nothing(
    agent: AgentAuth, platform: AgentPlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    door, waits = Door(platform, run_result("asked")), 0

    def interrupted(method: str, url: str) -> dict[str, str]:
        nonlocal waits
        waits += 1
        raise KeyboardInterrupt

    monkeypatch.setattr(agent.sandbox._gateway.source, "headers", interrupted)
    with pytest.raises(KeyboardInterrupt):
        agent.sandbox.run(IMAGE, TASK)
    assert (waits, door.sent) == (1, [])


async def test_wrong_arguments_ask_for_no_credential(
    agent: AgentAuth, platform: AgentPlatform, key: AgentKey, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    def ask(method: str, url: str) -> dict[str, str]:
        asked.append(url)
        return {}

    monkeypatch.setattr(agent.sandbox._gateway.source, "headers", ask)
    with pytest.raises(ConfigurationError):
        agent.sandbox.run("", TASK)
    async with AsyncAuthFI(platform.issuer, http_client=platform.async_client(), clock=clock) as aaf:
        sandbox = aaf.agent(AGENT, key).sandbox
        monkeypatch.setattr(sandbox._gateway.source, "headers", ask)
        with pytest.raises(ConfigurationError):
            await sandbox.run("", TASK)
    assert asked == []


async def test_a_cancel_while_the_credential_waits_for_a_person_ends_at_once(
    platform: AgentPlatform, key: AgentKey, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with AsyncAuthFI(platform.issuer, http_client=platform.async_client(), clock=clock) as aaf:
        sandbox = aaf.agent(AGENT, key).sandbox
        door = Door(platform, run_result("finished", exit_code=0))
        source, waiting, approved = sandbox._gateway.source, asyncio.Event(), asyncio.Event()
        headers = source.headers

        async def held(method: str, url: str) -> dict[str, str]:
            waiting.set()
            await approved.wait()
            return await headers(method, url)

        monkeypatch.setattr(source, "headers", held)
        run = asyncio.ensure_future(sandbox.run(IMAGE, TASK))
        await waiting.wait()
        run.cancel()
        ended, _ = await asyncio.wait({run}, timeout=2)
        approved.set()
        with pytest.raises(asyncio.CancelledError):
            await run
        assert ended == {run}
        assert door.sent == []


@pytest.mark.parametrize(("own_key", "stops"), [("report-1", 0), (None, 1)])
def test_a_lost_connection_leaves_the_task_to_a_caller_who_can_name_it(
    agent: AgentAuth, platform: AgentPlatform, monkeypatch: pytest.MonkeyPatch, own_key: str | None, stops: int
) -> None:
    door = Door(platform, run_result("asked"))
    start, calls = type(agent.sandbox).start, 0

    def cut(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        answer = start(self, *args, **kwargs)
        if calls == 1:
            raise TransportError("the connection was lost")
        return answer

    monkeypatch.setattr(type(agent.sandbox), "start", cut)
    with pytest.raises(TransportError):
        agent.sandbox.run(IMAGE, TASK, idempotency_key=own_key)
    assert door.tools.count("sandbox.stop") == stops


@pytest.mark.parametrize(("own_key", "stops"), [("report-1", 0), (None, 1)])
async def test_a_connection_lost_while_waiting_follows_the_same_rule(
    agent: AgentAuth,
    platform: AgentPlatform,
    key: AgentKey,
    clock: FakeClock,
    monkeypatch: pytest.MonkeyPatch,
    own_key: str | None,
    stops: int,
) -> None:
    def cut(*_: Any) -> Any:
        raise TransportError("the connection was lost")

    async def async_cut(*_: Any) -> Any:
        raise TransportError("the connection was lost")

    door = Door(platform, run_result("running"))
    monkeypatch.setattr(type(agent.sandbox), "read", cut)
    with pytest.raises(TransportError):
        agent.sandbox.run(IMAGE, TASK, idempotency_key=own_key)
    assert door.tools.count("sandbox.stop") == stops
    async with AsyncAuthFI(platform.issuer, http_client=platform.async_client(), clock=clock) as aaf:
        sandbox = aaf.agent(AGENT, key).sandbox
        door = Door(platform, run_result("running"))
        monkeypatch.setattr(type(sandbox), "read", async_cut)
        with pytest.raises(TransportError):
            await sandbox.run(IMAGE, TASK, idempotency_key=own_key)
        assert door.tools.count("sandbox.stop") == stops


def test_a_refused_start_is_not_asked_again(agent: AgentAuth, platform: AgentPlatform) -> None:
    door = Door(platform, text_result("ESANDBOX002: this agent may not start a sandbox", error=True))
    with pytest.raises(APIError):
        agent.sandbox.run(IMAGE, TASK)
    assert door.tools == ["sandbox.start"]


def test_lost_is_an_end_and_the_output_is_not_in_the_repr(agent: AgentAuth, platform: AgentPlatform) -> None:
    door = Door(platform, run_result("failed", reason="lost", output="card 4111"))
    task = agent.sandbox.run(IMAGE, TASK).task
    assert task is not None
    assert (task.lost, task.ended, task.succeeded) == (True, True, False)
    assert door.tools == ["sandbox.start"]  # it is not run again
    assert "4111" not in repr(task)
    Door(platform, run_result("failed", reason="time_limit"))
    other = agent.sandbox.run(IMAGE, TASK).task
    assert other is not None
    assert not other.lost


def test_leaving_early_asks_for_a_stop(
    agent: AgentAuth, platform: AgentPlatform, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    door = Door(platform, run_result("running"))
    with pytest.raises(WaitTimeout):
        agent.sandbox.run(IMAGE, TASK, timeout=5)
    assert door.tools[-1] == "sandbox.stop"

    def interrupted(_seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(clock, "sleep", interrupted)
    door = Door(platform, run_result("running"))
    with pytest.raises(KeyboardInterrupt):
        agent.sandbox.run(IMAGE, TASK)
    assert door.tools == ["sandbox.start", "sandbox.stop"]


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        (text_result("ESANDBOX002: this agent may not start a sandbox", error=True), "ESANDBOX002"),
        (text_result("something else went wrong", error=True), "refused"),
        (refused_result("no_match"), "no_match"),
        (json_response(tool_answer(rpc_error={"code": -32601, "message": "no such tool"})), "jsonrpc_-32601"),
        (text_result("not json"), "invalid_response"),
        (text_result("[]"), "invalid_response"),
        (run_result("dreaming"), "invalid_response"),
        (json_response({"error": "bad"}, 403), "bad"),
    ],
)
def test_a_refusal_or_an_unreadable_answer_raises(
    agent: AgentAuth, platform: AgentPlatform, answer: dict[str, Any] | httpx.Response, code: str
) -> None:
    Door(platform, answer)
    with pytest.raises(APIError) as caught:
        agent.sandbox.run(IMAGE, TASK)
    assert caught.value.code == code


def test_the_token_being_refused_ends_the_run(agent: AgentAuth, platform: AgentPlatform) -> None:
    Door(platform, json_response({"error": "invalid_token"}, 401))
    with pytest.raises(GatewayTokenRefused):
        agent.sandbox.run(IMAGE, TASK)


def test_reading_and_stopping_can_wait_for_a_person_too(agent: AgentAuth, platform: AgentPlatform) -> None:
    Door(platform, held_result("apr-1"))
    with pytest.raises(AuthFIError, match="apr-1"):
        agent.sandbox.read("sb-1")
    platform.route("POST", "/gateway/mcp", json_response(tool_answer(held_result("apr-2"))))
    with pytest.raises(AuthFIError, match="apr-2"):
        agent.sandbox.stop("sb-1")


@pytest.mark.parametrize(("image", "task"), [("", TASK), (IMAGE, []), (IMAGE, "/bin/ls -l")])
def test_a_task_is_an_image_and_a_list(agent: AgentAuth, image: str, task: Any) -> None:
    with pytest.raises(ConfigurationError):
        agent.sandbox.start(image, task)


async def test_the_asyncio_side(platform: AgentPlatform, key: AgentKey, clock: FakeClock) -> None:
    async with AsyncAuthFI(platform.issuer, http_client=platform.async_client(), clock=clock) as aaf:
        sandbox = aaf.agent(AGENT, key).sandbox
        Door(platform, run_result("asked"), run_result("finished", exit_code=0))
        done = await sandbox.run(IMAGE, TASK)
        assert done.task is not None
        assert done.task.succeeded
        Door(platform, held_result("apr-1"))
        assert (await sandbox.run(IMAGE, TASK)).approval_id == "apr-1"
        door = Door(platform, json_response({}, 502), run_result("finished", exit_code=0))
        again = await sandbox.run(IMAGE, TASK, idempotency_key="k-1")
        assert again.task is not None
        assert again.task.succeeded
        assert [key for _, _, key in door.sent] == ["k-1", "k-1"]
        Door(platform, held_result("apr-1"))
        with pytest.raises(AuthFIError, match="apr-1"):
            await sandbox.read("sb-1")
        door = Door(platform, run_result("running"))
        with pytest.raises(WaitTimeout):
            await sandbox.run(IMAGE, TASK, timeout=3)
        door, asked = Door(platform, run_result("asked")), 0

        def cancelled(request: httpx.Request) -> httpx.Response:
            nonlocal asked
            asked += 1
            answer = door(request)
            if asked == 1:
                raise asyncio.CancelledError  # the request went out and the wait for its answer was cancelled
            return answer

        platform.route("POST", "/gateway/mcp", cancelled)
        with pytest.raises(asyncio.CancelledError):
            await sandbox.run(IMAGE, TASK)
        assert door.sent[0][2] == door.sent[1][2]
        assert door.tools[-1] == "sandbox.stop"
        platform.route("POST", "/gateway/mcp", json_response(tool_answer(held_result("apr-2"))))
        with pytest.raises(AuthFIError, match="apr-2"):
            await sandbox.stop("sb-1")
        platform.route("POST", "/gateway/mcp", json_response({}, 401))
        with pytest.raises(GatewayTokenRefused):
            await sandbox.read("sb-1")
