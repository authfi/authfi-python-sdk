"""An instance whose attestation is refused holds the refusal instead of asking again on every call."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

import authfi
from authfi import ConfigurationError
from authfi._protocol import instance_backoff
from authfi._protocol.instance_backoff import AttestHold, shared_hold
from authfi.errors import APIError, TransportError
from authfi.instance import AsyncInstanceAuth, AttestBackoff, InstanceAuth
from tests.agent_platform import AGENT
from tests.instance_platform import CHALLENGE, CONFIG, InstancePlatform
from tests.support import FakeClock, json_response

NO_JITTER = AttestBackoff(rng=lambda low, high: high)


@pytest.fixture
def platform() -> InstancePlatform:
    return InstancePlatform()


@pytest.fixture
def token_file(tmp_path: Path, platform: InstancePlatform) -> Path:
    path = tmp_path / "token"
    path.write_text(platform.k8s_token())
    return path


def env_for(platform: InstancePlatform, token_file: Path, **extra: str) -> dict[str, str]:
    return {
        "AUTHFI_ISSUER": platform.issuer,
        "AUTHFI_AGENT_ID": AGENT,
        "AUTHFI_SERVICE_ACCOUNT_TOKEN_FILE": str(token_file),
        "AUTHFI_CONFIG_VERSION": str(CONFIG["version"]),
        "AUTHFI_CONFIG_DIGEST": str(CONFIG["digest"]),
        **extra,
    }


def connect(
    platform: InstancePlatform, token_file: Path, clock: FakeClock, backoff: AttestBackoff = NO_JITTER, **extra: str
) -> InstanceAuth:
    credential = authfi.connect(
        env_for(platform, token_file, **extra),
        http_client=platform.client(),
        clock=clock,
        attest_backoff=backoff,
    )
    assert isinstance(credential, InstanceAuth)
    return credential


def refuse(
    code: str = "config_not_approved", status: int = 403, headers: dict[str, str] | None = None
) -> Callable[[], httpx.Response]:
    return lambda: json_response({"error": code, "error_description": "no approved configuration"}, status, headers)


def challenges(platform: InstancePlatform) -> int:
    return sum(1 for r in platform.requests if r.url.path == CHALLENGE)


def rotate(platform: InstancePlatform, token_file: Path) -> None:
    token_file.write_text(platform.k8s_token())


def ask(platform: InstancePlatform, token_file: Path, agent: InstanceAuth) -> None:
    """Call once with a freshly rotated evidence token and expect the refusal."""
    rotate(platform, token_file)
    with pytest.raises(APIError):
        agent.token()


def call_many(agent: InstanceAuth, times: int = 50) -> list[APIError]:
    caught: list[APIError] = []
    for _ in range(times):
        with pytest.raises(APIError) as error:
            agent.headers("GET", "https://acme.authfi.io/x")
        caught.append(error.value)
    return caught


def test_a_refused_configuration_is_asked_once_not_on_every_call(platform: InstancePlatform, token_file: Path) -> None:
    platform.attest_answer = refuse()
    agent = connect(platform, token_file, FakeClock())
    call_many(agent)
    assert len(platform.attests) == 1
    assert challenges(platform) == 1
    agent.project.close()


def test_the_held_refusal_is_the_same_error_and_says_when_to_ask_again(
    platform: InstancePlatform, token_file: Path
) -> None:
    platform.attest_answer = refuse()
    agent = connect(platform, token_file, FakeClock())
    with pytest.raises(APIError) as first:
        agent.token()
    held = call_many(agent, 1)[0]
    assert type(held) is type(first.value)
    assert (held.code, held.status) == ("config_not_approved", 403)
    assert "held refusal" in held.message and "no request was sent" in held.message
    assert "allowed in 5s" in held.message
    assert "held refusal" not in first.value.message
    agent.project.close()


def test_the_wait_doubles_and_one_more_request_goes_out_when_it_ends(
    platform: InstancePlatform, token_file: Path
) -> None:
    clock = FakeClock()
    platform.attest_answer = refuse()
    agent = connect(platform, token_file, clock)
    ask(platform, token_file, agent)
    for wait, expected in ((5, 2), (10, 3), (20, 4)):
        clock.advance(wait - 0.1)
        call_many(agent, 20)
        assert len(platform.attests) == expected - 1
        clock.advance(0.2)
        ask(platform, token_file, agent)
        assert len(platform.attests) == expected
        call_many(agent, 20)
        assert len(platform.attests) == expected
    agent.project.close()


def test_the_wait_stops_growing_at_the_cap(platform: InstancePlatform, token_file: Path) -> None:
    clock = FakeClock()
    platform.attest_answer = refuse()
    agent = connect(platform, token_file, clock)
    for _ in range(12):
        clock.advance(400)
        ask(platform, token_file, agent)
    count = len(platform.attests)
    clock.advance(299.5)
    call_many(agent, 5)
    assert len(platform.attests) == count
    clock.advance(1)
    ask(platform, token_file, agent)
    assert len(platform.attests) == count + 1
    agent.project.close()


def test_the_wait_is_jittered_below_its_ceiling(platform: InstancePlatform, token_file: Path) -> None:
    clock = FakeClock()
    platform.attest_answer = refuse()
    agent = connect(platform, token_file, clock, AttestBackoff(rng=lambda low, high: low))
    ask(platform, token_file, agent)
    clock.advance(2.4)
    call_many(agent, 3)
    assert len(platform.attests) == 1
    clock.advance(0.2)
    ask(platform, token_file, agent)
    assert len(platform.attests) == 2
    agent.project.close()


def test_a_success_clears_the_wait(platform: InstancePlatform, token_file: Path) -> None:
    clock = FakeClock()
    platform.attest_answer = refuse()
    agent = connect(platform, token_file, clock)
    for wait in (5.1, 10.1, 20.1, 40.1):
        ask(platform, token_file, agent)
        clock.advance(wait)
    platform.attest_answer = None
    rotate(platform, token_file)
    agent.token()
    assert agent.instance_id is not None
    clock.advance(900)
    platform.attest_answer = refuse()
    rotate(platform, token_file)
    with pytest.raises(APIError):
        agent.token(force=True)
    before = len(platform.attests)
    clock.advance(5.1)
    rotate(platform, token_file)
    with pytest.raises(APIError):
        agent.token(force=True)
    assert len(platform.attests) == before + 1, "after a success the wait starts again at its base"
    agent.project.close()


def test_a_platform_that_cannot_answer_is_asked_again_sooner(platform: InstancePlatform, token_file: Path) -> None:
    clock = FakeClock()
    platform.attest_answer = lambda: json_response({"error": "temporarily_unavailable"}, status=503)
    agent = connect(platform, token_file, clock)
    for _ in range(10):
        clock.advance(400)
        ask(platform, token_file, agent)
    count = len(platform.attests)
    clock.advance(29)
    call_many(agent, 5)
    assert len(platform.attests) == count
    clock.advance(1.1)
    ask(platform, token_file, agent)
    assert len(platform.attests) == count + 1
    agent.project.close()


def test_a_network_failure_is_held_too(platform: InstancePlatform, token_file: Path) -> None:
    def broken() -> httpx.Response:
        raise httpx.ConnectError("refused")

    platform.attest_answer = broken
    agent = connect(platform, token_file, FakeClock())
    with pytest.raises(TransportError):
        agent.token()
    seen = len(platform.attests)
    for _ in range(20):
        with pytest.raises(TransportError):
            agent.token()
    assert len(platform.attests) == seen
    agent.project.close()


def test_a_429_is_held_for_its_retry_after(platform: InstancePlatform, token_file: Path) -> None:
    clock = FakeClock()
    platform.attest_answer = refuse("rate_limited", 429, {"Retry-After": "90"})
    agent = connect(platform, token_file, clock)
    ask(platform, token_file, agent)
    seen = len(platform.attests)
    clock.advance(89)
    call_many(agent, 10)
    assert len(platform.attests) == seen
    clock.advance(1.5)
    ask(platform, token_file, agent)
    assert len(platform.attests) > seen
    agent.project.close()


def test_a_retry_after_beyond_the_cap_is_capped(platform: InstancePlatform, token_file: Path) -> None:
    clock = FakeClock()
    platform.attest_answer = refuse("rate_limited", 429, {"Retry-After": "86400"})
    agent = connect(platform, token_file, clock)
    ask(platform, token_file, agent)
    seen = len(platform.attests)
    clock.advance(301)
    ask(platform, token_file, agent)
    assert len(platform.attests) > seen
    agent.project.close()


def test_a_429_is_sent_once_and_a_short_retry_after_does_not_shorten_the_wait(
    platform: InstancePlatform, token_file: Path
) -> None:
    clock = FakeClock()
    platform.attest_answer = refuse("slow_down", 429, {"Retry-After": "1"})
    agent = connect(platform, token_file, clock)
    for expected, wait in ((1, 5), (2, 10), (3, 20), (4, 40), (5, 80)):
        ask(platform, token_file, agent)
        assert len(platform.attests) == expected
        clock.advance(wait - 0.1)
        call_many(agent, 5)
        assert len(platform.attests) == expected
        clock.advance(0.2)
    agent.project.close()


def test_the_opaque_401_waits_up_to_the_long_cap(platform: InstancePlatform, token_file: Path) -> None:
    clock = FakeClock()
    platform.attest_answer = refuse("unauthorized", 401)
    agent = connect(platform, token_file, clock)
    for _ in range(8):
        clock.advance(400)
        ask(platform, token_file, agent)
    count = len(platform.attests)
    clock.advance(299)
    call_many(agent, 5)
    assert len(platform.attests) == count
    clock.advance(1.1)
    ask(platform, token_file, agent)
    assert len(platform.attests) == count + 1
    agent.project.close()


def test_connecting_again_does_not_shorten_the_wait(platform: InstancePlatform, token_file: Path) -> None:
    clock = FakeClock()
    platform.attest_answer = refuse("unauthorized", 401)
    start = clock.monotonic()
    while clock.monotonic() - start < 3600:
        agent = connect(platform, token_file, clock)
        ask(platform, token_file, agent)
        agent.project.close()
        clock.advance(20)
    assert len(platform.attests) <= 18, "5, 10, 20, ... 300 s, each rounded up to the program's own 20 s"


def test_many_credentials_of_one_agent_ask_once_when_the_wait_ends(
    platform: InstancePlatform, token_file: Path
) -> None:
    clock = FakeClock()
    platform.attest_answer = refuse("unauthorized", 401)
    agents = [connect(platform, token_file, clock) for _ in range(20)]
    for agent in agents:
        ask(platform, token_file, agent)
    assert len(platform.attests) == 1
    clock.advance(5.1)
    entered = threading.Barrier(20)

    def slow() -> httpx.Response:
        time.sleep(0.05)
        return refuse("unauthorized", 401)()

    platform.attest_answer = slow

    def work(agent: InstanceAuth) -> None:
        entered.wait()
        with pytest.raises(APIError):
            agent.token()

    threads = [threading.Thread(target=work, args=(agent,)) for agent in agents]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(platform.attests) == 2
    platform.attest_answer = None
    clock.advance(10.1)
    rotate(platform, token_file)
    agents[0].token()
    rotate(platform, token_file)
    agents[1].token()
    for agent in agents:
        agent.project.close()


def test_another_configuration_does_not_wait(platform: InstancePlatform, token_file: Path) -> None:
    clock = FakeClock()
    platform.attest_answer = refuse()
    first = connect(platform, token_file, clock)
    ask(platform, token_file, first)
    second = connect(platform, token_file, clock, AUTHFI_CONFIG_VERSION="99")
    ask(platform, token_file, second)
    assert len(platform.attests) == 2
    first.project.close()
    second.project.close()


def test_a_local_error_after_a_refusal_waits_the_base_and_keeps_the_growth(
    platform: InstancePlatform, token_file: Path
) -> None:
    clock = FakeClock()
    platform.attest_answer = refuse("unauthorized", 401)
    agent = connect(platform, token_file, clock)
    ask(platform, token_file, agent)
    clock.advance(5.1)
    with pytest.raises(ConfigurationError):  # the evidence token was used and has not been replaced yet
        agent.token()
    asked = challenges(platform)
    call_many(agent, 5)
    assert challenges(platform) == asked
    clock.advance(5.1)
    ask(platform, token_file, agent)
    assert len(platform.attests) == 2
    clock.advance(9.9)
    call_many(agent, 5)
    assert len(platform.attests) == 2
    agent.project.close()


def test_a_longer_retry_after_on_a_503_is_followed(platform: InstancePlatform, token_file: Path) -> None:
    clock = FakeClock()
    platform.attest_answer = refuse("temporarily_unavailable", 503, {"Retry-After": "120"})
    agent = connect(platform, token_file, clock)
    ask(platform, token_file, agent)
    clock.advance(119)
    call_many(agent, 5)
    assert len(platform.attests) == 1
    clock.advance(1.1)
    ask(platform, token_file, agent)
    assert len(platform.attests) == 2
    agent.project.close()


def test_an_attestation_made_while_waiting_for_a_person_clears_or_lengthens_the_wait(
    platform: InstancePlatform, token_file: Path
) -> None:
    clock = FakeClock()
    platform.attestation_lifetime = 100
    agent = connect(platform, token_file, clock)
    request = agent.request_user_token("priya@acme.com", binding_message="Refund")
    other = connect(platform, token_file, clock)
    platform.attest_answer = refuse("unauthorized", 401)
    ask(platform, token_file, other)
    asked = len(platform.attests)
    clock.advance(5.1)
    rotate(platform, token_file)
    with pytest.raises(APIError):  # the poll finds the attestation too old, asks, and is refused
        agent.await_user_token(request, poll_interval=50)
    assert len(platform.attests) == asked + 1
    clock.advance(9.9)
    call_many(other, 3)
    assert len(platform.attests) == asked + 1, "the refusal at the poll made the wait longer"
    platform.attestation_lifetime = 900
    platform.attest_answer = None
    rotate(platform, token_file)
    agent.await_user_token(request, poll_interval=50)
    rotate(platform, token_file)
    other.token()
    agent.project.close()
    other.project.close()


async def test_a_cancelled_attempt_starts_no_wait_and_holds_nobody(
    platform: InstancePlatform, token_file: Path
) -> None:
    import asyncio

    clock = FakeClock()
    platform.attest_answer = refuse("unauthorized", 401)

    def make() -> AsyncInstanceAuth:
        made = authfi.connect_async(
            env_for(platform, token_file), http_client=platform.async_client(), clock=clock, attest_backoff=NO_JITTER
        )
        assert isinstance(made, AsyncInstanceAuth)
        return made

    first, second = make(), make()
    with pytest.raises(APIError):
        await first.token()
    clock.advance(5.1)
    rotate(platform, token_file)

    def cancelled() -> httpx.Response:
        raise asyncio.CancelledError

    platform.attest_answer = cancelled
    with pytest.raises(asyncio.CancelledError):
        await first.token()
    platform.attest_answer = None
    rotate(platform, token_file)
    await second.token()
    await first.project.aclose()
    await second.project.aclose()


def test_an_attempt_that_ends_before_it_sends_holds_nobody() -> None:
    hold = AttestHold(NO_JITTER)
    hold.failed(APIError("unauthorized", "refused", status=401), 0.0)
    ticket = hold.check(5.0, 0.0)
    with pytest.raises(APIError):
        hold.check(5.0, 0.0)
    hold.failed(ConfigurationError("no evidence file"), 5.0, ticket)
    hold.release(ticket, 5.0)
    late = hold.check(5.0, 0.0)
    assert late != ticket
    hold.failed(APIError("unauthorized", "refused", status=401), 5.0, late)
    hold.release(ticket, 6.0)  # an attempt that is over says nothing about a later one
    with pytest.raises(APIError):
        hold.check(14.9, 0.0)


def test_an_answer_that_comes_after_another_callers_refusal_does_not_change_the_wait() -> None:
    refusal = APIError("unauthorized", "refused", status=401)
    hold = AttestHold(NO_JITTER)
    first, second = hold.check(0.0, 0.0), hold.check(0.0, 0.0)  # both sent before anything was refused
    hold.failed(refusal, 0.0, first)
    hold.failed(refusal, 1.0, second)
    with pytest.raises(APIError) as held:
        hold.check(4.9, 0.0)
    hold.failed(held.value, 5.0)  # a held refusal is no new answer
    assert hold.check(5.0, 0.0) != 0


def test_the_waits_a_process_keeps_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(instance_backoff, "_MAX_HOLDS", 2)
    oldest, kept = shared_hold("a", NO_JITTER), shared_hold("b", NO_JITTER)
    shared_hold("c", NO_JITTER)
    assert shared_hold("b", NO_JITTER) is kept
    assert shared_hold("a", NO_JITTER) is not oldest


def test_the_held_refusal_keeps_no_traceback(platform: InstancePlatform, token_file: Path) -> None:
    platform.attest_answer = refuse("unauthorized", 401)
    agent = connect(platform, token_file, FakeClock())
    ask(platform, token_file, agent)
    held = agent._core.hold._error
    assert held is not None
    assert (held.__traceback__, held.__cause__, held.__context__) == (None, None, None)
    agent.project.close()


def last_minute(platform: InstancePlatform, clock: FakeClock) -> None:
    """Step to 30 s before a token and an attestation made at the start expire."""
    clock.advance(platform.token_lifetime - 30)


@pytest.mark.parametrize(("status", "code", "served"), [(503, "temporarily_unavailable", True), (401, "no", False)])
def test_a_wait_another_credential_was_given_does_not_hide_a_valid_token(
    platform: InstancePlatform, token_file: Path, status: int, code: str, served: bool
) -> None:
    clock = FakeClock()
    has, other = connect(platform, token_file, clock), connect(platform, token_file, clock)
    token = has.token()
    last_minute(platform, clock)
    platform.attest_answer = refuse(code, status, {"Retry-After": "120"})
    ask(platform, token_file, other)
    if served:
        assert has.token() == token
        with pytest.raises(APIError):
            has.token(force=True)
    else:
        call_many(has, 1)
    assert len(platform.attests) == 2, "nothing was asked inside the wait"
    clock.advance(31)
    call_many(has, 1)
    has.project.close()
    other.project.close()


async def test_an_asyncio_credential_serves_a_valid_token_while_the_platform_cannot_answer(
    platform: InstancePlatform, token_file: Path
) -> None:
    clock = FakeClock()
    agent = authfi.connect_async(
        env_for(platform, token_file), http_client=platform.async_client(), clock=clock, attest_backoff=NO_JITTER
    )
    assert isinstance(agent, AsyncInstanceAuth)
    token = await agent.token()
    last_minute(platform, clock)
    platform.attest_answer = refuse("temporarily_unavailable", 503)
    rotate(platform, token_file)
    assert await agent.token() == token
    clock.advance(31)
    rotate(platform, token_file)
    with pytest.raises(APIError):
        await agent.token()
    await agent.project.aclose()


@pytest.mark.parametrize(("status", "served"), [(503, True), (401, False)])
def test_evidence_that_is_not_rotated_yet_hides_a_valid_token_only_after_a_refusal(
    platform: InstancePlatform, token_file: Path, status: int, served: bool
) -> None:
    clock = FakeClock()
    agent = connect(platform, token_file, clock)
    token = agent.token()
    last_minute(platform, clock)
    platform.attest_answer = refuse("no", status)
    rotate(platform, token_file)
    if served:
        assert agent.token() == token
    else:
        call_many(agent, 1)
    clock.advance(6)  # the wait is over and the file still holds the token that attempt used
    if served:
        assert agent.token() == token
    else:
        with pytest.raises(ConfigurationError, match="has not rotated"):
            agent.token()
    assert len(platform.attests) == 2
    clock.advance(30)
    with pytest.raises(ConfigurationError, match="has not rotated"):
        agent.token()
    agent.project.close()


def test_an_observing_instance_refused_with_the_opaque_401_is_held(
    platform: InstancePlatform, token_file: Path, tmp_path: Path
) -> None:
    env = {k: v for k, v in env_for(platform, token_file).items() if "CONFIG" not in k}
    agent = authfi.connect(env, observe=True, http_client=platform.client(), clock=FakeClock())
    assert isinstance(agent, InstanceAuth)
    for _ in range(20):
        ask(platform, token_file, agent)
    assert len(platform.attests) == 1
    agent.project.close()


def test_threads_calling_at_once_make_one_request(platform: InstancePlatform, token_file: Path) -> None:
    def slow() -> httpx.Response:
        time.sleep(0.05)
        return refuse()()

    platform.attest_answer = slow
    agent = connect(platform, token_file, FakeClock())
    outcomes: list[BaseException] = []

    def work(index: int) -> None:
        try:
            agent.token(resource=f"api_{index}")
        except APIError as error:
            outcomes.append(error)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(outcomes) == 16
    assert len(platform.attests) == 1
    agent.project.close()


async def test_the_asyncio_credential_holds_the_refusal_and_shares_one_request(
    platform: InstancePlatform, token_file: Path
) -> None:
    import asyncio

    clock = FakeClock()
    platform.attest_answer = refuse()
    credential = authfi.connect_async(
        env_for(platform, token_file),
        http_client=platform.async_client(),
        clock=clock,
        attest_backoff=NO_JITTER,
    )
    assert isinstance(credential, AsyncInstanceAuth)
    results = await asyncio.gather(*(credential.token(resource=f"api_{i}") for i in range(20)), return_exceptions=True)
    assert all(isinstance(r, APIError) for r in results)
    assert len(platform.attests) == 1
    clock.advance(5.1)
    rotate(platform, token_file)
    with pytest.raises(APIError):
        await credential.token()
    assert len(platform.attests) == 2
    await credential.project.aclose()


def test_a_local_error_is_not_held(platform: InstancePlatform, tmp_path: Path) -> None:
    missing = tmp_path / "gone"
    agent = connect(platform, missing, FakeClock())
    for _ in range(3):
        with pytest.raises(ConfigurationError):
            agent.token()
    missing.write_text(platform.k8s_token())
    agent.token()
    agent.project.close()


@pytest.mark.parametrize(("base", "cap", "unavailable"), [(0.0, 300.0, 30.0), (10.0, 5.0, 30.0), (10.0, 300.0, 5.0)])
def test_a_backoff_that_cannot_work_is_refused(base: float, cap: float, unavailable: float) -> None:
    with pytest.raises(ConfigurationError):
        AttestBackoff(base=base, max=cap, unavailable_max=unavailable)
