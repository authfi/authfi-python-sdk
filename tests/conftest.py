from __future__ import annotations

import os
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from pathlib import Path

import pytest

from authfi import AsyncAuthFI, AuthFI
from authfi._log import reset_warn_once
from authfi._protocol.instance_backoff import forget_holds
from tests.support import FakeClock, Platform


@pytest.fixture(autouse=True)
def _fresh_warnings() -> Iterator[None]:
    reset_warn_once()
    yield
    reset_warn_once()


@pytest.fixture(autouse=True)
def _no_held_refusal() -> None:
    """A refusal is held for the whole process: no test starts inside another's wait."""
    forget_holds()


@pytest.fixture(autouse=True)
def _no_pod_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Whatever runs the tests may be a pod with a service-account token: no test finds it unless it names one."""
    monkeypatch.setattr("authfi.instance.K8S_TOKEN_PATH", str(tmp_path / "no-pod-token"))


@pytest.fixture(autouse=True)
def _no_cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever runs the tests may be a cloud machine: no test asks its metadata server or finds its role."""

    def no_role(env: Mapping[str, str]) -> bool:
        return False

    monkeypatch.setattr("authfi._cloud.aws_present", no_role)
    monkeypatch.setattr("authfi._cloud.google_present", lambda: False)


@pytest.fixture(autouse=True)
def _no_real_tools(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No test finds, runs or writes the settings of a coding tool installed on the machine that runs it."""
    home = tmp_path / ".tools-home"
    home.mkdir(exist_ok=True)
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    for name in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(name, raising=False)

    def _find(name: str) -> str | None:
        return None

    def _run(argv: Sequence[str]) -> tuple[int, str]:
        return 127, "no program is run by a test"

    monkeypatch.setattr("authfi._setup.find", _find)
    monkeypatch.setattr("authfi._setup.run_process", _run)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def platform() -> Platform:
    return Platform()


@pytest.fixture
def af(platform: Platform, clock: FakeClock) -> Iterator[AuthFI]:
    with AuthFI(platform.issuer, http_client=platform.client(), clock=clock) as project:
        yield project


@pytest.fixture
async def aaf(platform: Platform, clock: FakeClock) -> AsyncIterator[AsyncAuthFI]:
    async with AsyncAuthFI(platform.issuer, http_client=platform.async_client(), clock=clock) as project:
        yield project


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip the live suite unless it is pointed at a project."""
    if os.environ.get("AUTHFI_LIVE_ISSUER"):
        return
    skip = pytest.mark.skip(reason="live: set AUTHFI_LIVE_ISSUER (and the client settings) to run")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)
