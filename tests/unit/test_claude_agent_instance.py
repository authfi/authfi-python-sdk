"""An agent that signs in from where it runs uses Claude Code as a key-file agent does, with no helper process."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

pytest.importorskip("claude_agent_sdk")

from authfi import AgentKey, AsyncAuthFI, ConfigurationError
from authfi._model_proxy import TraceRelay
from authfi.claude_agent import ClaudeAgentIntegration
from authfi.instance import AsyncInstanceAuth
from tests.agent_platform import AGENT
from tests.fake_gateway import FakeGateway
from tests.instance_platform import CONFIG, InstancePlatform


def _instance(platform: InstancePlatform, project: AsyncAuthFI, tmp_path: Path) -> AsyncInstanceAuth:
    token = tmp_path / "token"
    token.write_text(platform.k8s_token())
    env = {
        "AUTHFI_AGENT_ID": AGENT,
        "AUTHFI_SERVICE_ACCOUNT_TOKEN_FILE": str(token),
        "AUTHFI_CONFIG_VERSION": str(CONFIG["version"]),
        "AUTHFI_CONFIG_DIGEST": str(CONFIG["digest"]),
    }
    return AsyncInstanceAuth.from_environment(project, env)


async def test_an_instance_is_accepted_and_needs_no_helper(tmp_path: Path) -> None:
    platform = InstancePlatform()
    async with AsyncAuthFI(platform.issuer) as project:
        claude = ClaudeAgentIntegration(_instance(platform, project, tmp_path))
        assert claude.agent_id == AGENT
        assert claude.helper_env() == {}


async def test_an_agent_with_neither_sign_in_is_refused() -> None:
    platform = InstancePlatform()
    async with AsyncAuthFI(platform.issuer) as project:
        with pytest.raises(ConfigurationError, match="signs in from where it runs"):
            ClaudeAgentIntegration(project.agent(AGENT, AgentKey.generate(kid="k2")))


async def test_a_signed_trace_export_carries_the_credential_and_not_what_claude_code_sent(tmp_path: Path) -> None:
    key_file = tmp_path / "agent.key"
    AgentKey.generate(kid="k1").write(key_file)
    with FakeGateway() as fake:
        async with AsyncAuthFI(fake.issuer) as project:
            claude = ClaudeAgentIntegration(project.agent(AGENT, AgentKey.from_file(key_file, kid="k1")))
            proxy = claude._proxy  # pyright: ignore[reportPrivateUsage]
            base = await proxy.start()
            door = proxy.relay_traces(TraceRelay(fake.issuer + "/gateway/otlp/v1/traces", None, signed=True))
            assert door.startswith(base)
            async with httpx.AsyncClient() as client:
                answer = await client.post(
                    door,
                    content=b"spans",
                    headers={"Content-Type": "application/x-protobuf", "Authorization": "Bearer not-the-agents"},
                )
            assert answer.status_code == 200
        (sent,) = [r for r in fake.requests if r["path"] == "/gateway/otlp/v1/traces"]
    headers = {name.lower(): value for name, value in sent["headers"].items()}
    assert "not-the-agents" not in headers["authorization"]
    assert "tok-minted" in headers["authorization"]  # the token this process holds
