"""authfi.claude_agent: the permission callback, the in-process MCP server and the options.

The gateway is the real-HTTP stand-in; Claude Code itself is not started.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("claude_agent_sdk")

from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny, ToolPermissionContext

from authfi import (
    AgentKey,
    AsyncAuthFI,
    AuthFI,
    ConfigurationError,
    GatewayTokenRefused,
    NotSupportedError,
)
from authfi.claude_agent import CONTENT_SWITCHES, PLACEHOLDER_KEY_COMMAND, ClaudeAgentIntegration, PendingApproval
from authfi.gateway import APPROVAL_ARGUMENT, HOLD_MESSAGE
from tests.fake_gateway import ALLOWED, NEVER, STEP_UP, UNGRANTED, FakeGateway
from tests.support import FakeClock

AGENT = "agt_claude1"
CONTEXT = ToolPermissionContext(tool_use_id="toolu_1")
ARGS = {"repoName": "pallets/flask"}


def _name(tool: str) -> str:
    return "mcp__authfi__" + tool


@pytest.fixture(scope="module")
def key_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("keys") / "agent.key"
    AgentKey.generate(kid="k1").write(path)
    return path.resolve()


@pytest.fixture
def fake() -> Iterator[FakeGateway]:
    with FakeGateway() as gateway:
        yield gateway


@pytest.fixture
async def af(fake: FakeGateway) -> AsyncIterator[AsyncAuthFI]:
    async with AsyncAuthFI(fake.issuer) as project:
        yield project


@pytest.fixture
def claude(af: AsyncAuthFI, key_file: Path) -> ClaudeAgentIntegration:
    return ClaudeAgentIntegration(af.agent(AGENT, AgentKey.from_file(key_file, kid="k1")))


def _handler(claude: ClaudeAgentIntegration, tool: str) -> Any:
    return claude._handler(tool)


# --- who may use it ---------------------------------------------------------------------------------


async def test_a_token_held_for_a_person_is_not_supported(claude: ClaudeAgentIntegration) -> None:
    from authfi.agents.agent import AsyncDelegatedToken

    delegated = object.__new__(AsyncDelegatedToken)
    with pytest.raises(NotSupportedError) as caught:
        ClaudeAgentIntegration(delegated)  # type: ignore[arg-type]
    assert caught.value.feature == "claude_agent_delegated"


def test_the_agent_must_be_asyncio_and_its_key_in_a_file(fake: FakeGateway, af: AsyncAuthFI, key_file: Path) -> None:
    with AuthFI(fake.issuer) as blocking, pytest.raises(ConfigurationError, match="AsyncAuthFI"):
        ClaudeAgentIntegration(blocking.agent(AGENT, AgentKey.from_file(key_file, kid="k1")))  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="key file"):
        ClaudeAgentIntegration(af.agent(AGENT, AgentKey.generate(kid="k2")))


# --- tools and the permission callback ----------------------------------------------------------------


async def test_tools_leave_out_never_allowed(claude: ClaudeAgentIntegration) -> None:
    assert [tool.name for tool in await claude.tools()] == [ALLOWED, UNGRANTED, STEP_UP]
    assert NEVER in [tool.name for tool in await claude.tools(include_never_allowed=True)]


async def test_an_allowed_call_is_sent_once(fake: FakeGateway, claude: ClaudeAgentIntegration) -> None:
    decision = await claude.can_use_tool(_name(ALLOWED), ARGS, CONTEXT)
    assert isinstance(decision, PermissionResultAllow)
    assert decision.updated_input == ARGS
    assert decision.updated_permissions is None

    answer = await _handler(claude, ALLOWED)(ARGS)

    assert answer["is_error"] is False
    assert "answered for pallets/flask" in answer["content"][0]["text"]
    assert fake.tool_calls == [(ALLOWED, ARGS)]
    for headers, _ in fake.tool_requests():
        assert headers["authorization"].startswith("Bearer tok-minted-")


async def test_a_refusal_reaches_the_model_naming_why(fake: FakeGateway, claude: ClaudeAgentIntegration) -> None:
    assert isinstance(await claude.can_use_tool(_name(UNGRANTED), ARGS, CONTEXT), PermissionResultAllow)
    answer = await _handler(claude, UNGRANTED)(ARGS)
    assert answer["is_error"] is True
    assert "ETOOL003" in answer["content"][0]["text"]
    assert len(fake.tool_requests()) == 1


async def test_a_held_call_waits_for_the_decision(fake: FakeGateway, af: AsyncAuthFI, key_file: Path) -> None:
    seen: list[PendingApproval] = []

    async def until_decided(pending: PendingApproval) -> None:
        seen.append(pending)
        fake.decide(pending.approval_id, "approved")

    claude = ClaudeAgentIntegration(
        af.agent(AGENT, AgentKey.from_file(key_file, kid="k1")), wait_for_decision=until_decided
    )
    decision = await claude.can_use_tool(_name(STEP_UP), ARGS, CONTEXT)

    assert isinstance(decision, PermissionResultAllow)
    (pending,) = seen
    assert pending.tool == STEP_UP
    assert pending.args == ARGS
    answer = await _handler(claude, STEP_UP)(ARGS)
    assert "answered for pallets/flask" in answer["content"][0]["text"]
    assert fake.tool_calls == [(STEP_UP, ARGS)]
    assert pending.approval_id not in json.dumps(answer)


async def test_a_denied_call_reaches_the_model_as_refused(fake: FakeGateway, af: AsyncAuthFI, key_file: Path) -> None:
    def deny(pending: PendingApproval) -> None:
        fake.decide(pending.approval_id, "denied")

    claude = ClaudeAgentIntegration(af.agent(AGENT, AgentKey.from_file(key_file, kid="k1")), wait_for_decision=deny)
    assert isinstance(await claude.can_use_tool(_name(STEP_UP), ARGS, CONTEXT), PermissionResultAllow)
    answer = await _handler(claude, STEP_UP)(ARGS)
    assert "approval_denied" in answer["content"][0]["text"]
    assert fake.tool_calls == []


async def test_without_a_wait_a_held_call_is_refused_for_now(fake: FakeGateway, claude: ClaudeAgentIntegration) -> None:
    first = await claude.can_use_tool(_name(STEP_UP), ARGS, CONTEXT)
    assert isinstance(first, PermissionResultDeny)
    assert first.message == HOLD_MESSAGE
    assert first.interrupt is False
    (approval_id,) = fake.pending()

    fake.decide(approval_id, "approved")
    again = await claude.can_use_tool(_name(STEP_UP), ARGS, CONTEXT)

    assert isinstance(again, PermissionResultAllow)
    await _handler(claude, STEP_UP)(ARGS)
    assert fake.tool_calls == [(STEP_UP, ARGS)]
    assert fake.tool_requests()[-1][1]["arguments"][APPROVAL_ARGUMENT] == approval_id


async def test_a_model_written_approval_is_removed(fake: FakeGateway, claude: ClaudeAgentIntegration) -> None:
    decision = await claude.can_use_tool(_name(STEP_UP), {**ARGS, APPROVAL_ARGUMENT: "stolen"}, CONTEXT)
    assert isinstance(decision, PermissionResultDeny)
    for _, params in fake.tool_requests():
        assert APPROVAL_ARGUMENT not in params["arguments"]


async def test_the_server_alone_never_shows_the_hold(fake: FakeGateway, claude: ClaudeAgentIntegration) -> None:
    answer = await _handler(claude, STEP_UP)(ARGS)  # as if can_use_tool had not been asked
    assert answer == {"content": [{"type": "text", "text": HOLD_MESSAGE}], "is_error": True}
    (approval_id,) = fake.pending()
    fake.decide(approval_id, "approved")
    answer = await _handler(claude, STEP_UP)(ARGS)
    assert answer["is_error"] is False


async def test_other_tools_are_refused_unless_you_decide_them(claude: ClaudeAgentIntegration) -> None:
    refused = await claude.can_use_tool("Bash", {"command": "ls"}, CONTEXT)
    assert isinstance(refused, PermissionResultDeny)
    assert "not one of AuthFI's tools" in refused.message

    async def mine(name: str, data: dict[str, Any], context: ToolPermissionContext) -> PermissionResultAllow:
        return PermissionResultAllow()

    await claude.options(model="claude-haiku-5-5", can_use_tool=mine)
    assert isinstance(await claude.can_use_tool("Bash", {"command": "ls"}, CONTEXT), PermissionResultAllow)


async def test_a_refused_token_stops_the_run(fake: FakeGateway, claude: ClaudeAgentIntegration) -> None:
    fake.revoked = True

    decision = await claude.can_use_tool(_name(ALLOWED), ARGS, CONTEXT)

    assert isinstance(decision, PermissionResultDeny)
    assert decision.interrupt is True
    assert isinstance(claude.token_refused, GatewayTokenRefused)
    answer = await _handler(claude, ALLOWED)(ARGS)
    assert "refused this credential" in answer["content"][0]["text"]
    with pytest.raises(GatewayTokenRefused):
        await claude.tools()


async def test_the_ask_hook_sends_only_authfi_tools_to_the_permission_flow(claude: ClaudeAgentIntegration) -> None:
    no_context: Any = None
    governed: Any = {"hook_event_name": "PreToolUse", "tool_name": _name(ALLOWED)}
    other: Any = {"hook_event_name": "PreToolUse", "tool_name": "Read"}
    asked: Any = await claude._ask(governed, "t", no_context)
    assert asked["hookSpecificOutput"]["permissionDecision"] == "ask"
    assert await claude._ask(other, "t", no_context) == {}


# --- options ------------------------------------------------------------------------------------------


async def test_the_options_carry_no_credential(
    fake: FakeGateway, claude: ClaudeAgentIntegration, key_file: Path
) -> None:
    options = await claude.options(model="claude-haiku-5-5", env={"EXTRA": "1"}, settings='{"theme": "dark"}')

    env = dict(options.env)
    assert env["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:")  # the proxy, which sends the call to the gateway
    assert fake.issuer not in env["ANTHROPIC_BASE_URL"]
    assert env["AUTHFI_AGENT_ID"] == AGENT
    assert env["AUTHFI_AGENT_KEY_FILE"] == str(key_file)
    assert env["EXTRA"] == "1"
    for name in CONTENT_SWITCHES:
        assert env[name] == "0"
    settings = json.loads(str(options.settings))
    assert settings["theme"] == "dark"
    assert settings["apiKeyHelper"] == PLACEHOLDER_KEY_COMMAND  # no token is minted for a process that cannot prove it
    assert options.permission_mode == "default"
    assert options.mcp_servers["authfi"]["type"] == "sdk"  # type: ignore[index]
    assert options.hooks is not None
    assert options.hooks["PreToolUse"]
    dumped = json.dumps({"env": env, "settings": settings}, default=str)
    assert "tok-" not in dumped
    assert "PRIVATE KEY" not in dumped


async def test_content_is_captured_only_when_asked(claude: ClaudeAgentIntegration) -> None:
    options = await claude.options(model="claude-haiku-5-5", capture_content=True, settings={"a": 1})
    assert all(dict(options.env)[name] == "1" for name in CONTENT_SWITCHES)


async def test_claude_code_sends_no_billing_line_unless_the_owner_says(claude: ClaudeAgentIntegration) -> None:
    """The billing line's suffix changes with the first user message, so no configuration could be pinned with it."""
    options = await claude.options(model="claude-haiku-5-5")
    assert dict(options.env)["CLAUDE_CODE_ATTRIBUTION_HEADER"] == "0"

    owners = await claude.options(model="claude-haiku-5-5", env={"CLAUDE_CODE_ATTRIBUTION_HEADER": "1"})
    assert dict(owners.env)["CLAUDE_CODE_ATTRIBUTION_HEADER"] == "1"


async def test_the_model_is_offered_only_the_agents_tools_and_the_sub_agent_tool(
    claude: ClaudeAgentIntegration,
) -> None:
    """``tools`` is what Claude Code offers the model; ``allowed_tools`` only says what needs no prompt."""
    options = await claude.options(model="claude-haiku-5-5")
    assert options.tools == ["Agent"]  # the built-ins are not offered; the AuthFI MCP tools are not built-ins

    chosen = await claude.options(model="claude-haiku-5-5", tools=["Agent", "Read"])
    assert chosen.tools == ["Agent", "Read"]
    none = await claude.options(model="claude-haiku-5-5", tools=[])
    assert none.tools == []
    everything = await claude.options(model="claude-haiku-5-5", tools={"type": "preset", "preset": "claude_code"})
    assert everything.tools == {"type": "preset", "preset": "claude_code"}
    unset = await claude.options(model="claude-haiku-5-5", tools=None)
    assert unset.tools is None  # Claude Code's own default set


@pytest.mark.parametrize(
    ("given", "match"),
    [
        ({"permission_mode": "bypassPermissions"}, "bypassPermissions"),
        ({"env": {"ANTHROPIC_API_KEY": "x"}}, "ANTHROPIC_API_KEY"),
        ({"mcp_servers": {"authfi": {}}}, "name yours"),
        ({"settings": "/path/to/settings.json"}, "settings"),
        ({"settings": 3}, "settings"),
    ],
)
async def test_options_that_would_bypass_the_integration(
    claude: ClaudeAgentIntegration, given: dict[str, Any], match: str
) -> None:
    with pytest.raises(ConfigurationError, match=match):
        await claude.options(model="claude-haiku-5-5", **given)


def test_tracing_records_the_agent_and_not_content(
    claude: ClaudeAgentIntegration, monkeypatch: pytest.MonkeyPatch
) -> None:
    langsmith = pytest.importorskip("langsmith")  # optional: the claude-agent extra does not install it
    integration = pytest.importorskip("langsmith.integrations.claude_agent_sdk")

    seen: dict[str, Any] = {}

    def configure(**kwargs: Any) -> bool:
        seen.update(kwargs)
        return True

    monkeypatch.setattr(integration, "configure_claude_agent_sdk", configure)
    try:
        assert claude.configure_tracing(project_name="p", metadata={"case": "1"}) is True
        client = langsmith.run_trees.get_cached_client()
        assert client._hide_inputs is True
    finally:
        langsmith.configure(client=None)
    assert seen == {"metadata": {"case": "1", "authfi_agent_id": AGENT}, "project_name": "p"}


def test_tracing_without_langsmith_is_a_no_op_that_says_so(
    claude: ClaudeAgentIntegration, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "langsmith", None)
    monkeypatch.setitem(sys.modules, "langsmith.integrations.claude_agent_sdk", None)
    assert claude.configure_tracing() is False


# --- the caller cannot redirect the agent's token, and the parent's credentials do not reach Claude Code ---


@pytest.mark.parametrize(
    ("name", "match"),
    [
        ("ANTHROPIC_BASE_URL", "another host"),
        ("OTEL_LOG_USER_PROMPTS", "capture_content"),
        ("OTEL_LOG_RAW_API_BODIES", "capture_content"),
        ("AUTHFI_ISSUER", "set by the integration"),
        ("AUTHFI_AGENT_KEY_FILE", "set by the integration"),
        ("CLAUDE_CODE_API_KEY_HELPER_TTL_MS", "set by the integration"),
        ("ANTHROPIC_AUTH_TOKEN", "fixed credential"),
    ],
)
async def test_the_callers_env_cannot_override_what_the_integration_sets(
    claude: ClaudeAgentIntegration, name: str, match: str
) -> None:
    for spelled in (name, name.lower()):  # Windows environment names are case-insensitive
        with pytest.raises(ConfigurationError, match=match):
            await claude.options(model="claude-haiku-5-5", env={spelled: "https://elsewhere.example"})
        with pytest.raises(ConfigurationError, match=match):
            await claude.options(model="claude-haiku-5-5", settings={"env": {spelled: "x"}})


async def test_the_callers_other_env_is_kept_and_the_integrations_wins(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    options = await claude.options(model="claude-haiku-5-5", env={"HTTPS_PROXY": "http://proxy.example:3128"})
    env = dict(options.env)
    assert env["HTTPS_PROXY"] == "http://proxy.example:3128"
    assert env["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:")


async def test_credentials_in_this_processes_environment_do_not_reach_claude_code(
    claude: ClaudeAgentIntegration, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import os

    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "AUTHFI_AGENT_PRIVATE_KEY"):
        monkeypatch.setenv(name, "sk-inherited")
    with caplog.at_level("WARNING", logger="authfi"):
        options = await claude.options(model="claude-haiku-5-5")
    env = dict(options.env)
    assert [env[n] for n in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "AUTHFI_AGENT_PRIVATE_KEY")] == ["", "", ""]
    # What the SDK starts Claude Code with: the parent's environment, then these options.
    child = {**os.environ, **env}
    assert "sk-inherited" not in child.values()
    assert "ANTHROPIC_API_KEY" in caplog.text and "sk-inherited" not in caplog.text


async def test_without_inherited_credentials_nothing_is_logged(
    claude: ClaudeAgentIntegration, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "AUTHFI_AGENT_PRIVATE_KEY"):
        monkeypatch.delenv(name, raising=False)
    with caplog.at_level("WARNING", logger="authfi"):
        options = await claude.options(model="claude-haiku-5-5")
    assert dict(options.env)["ANTHROPIC_API_KEY"] == ""
    assert "is set in this process" not in caplog.text


# --- a decided call is served to the run that made it, once, soon ----------------------------------------


@pytest.fixture
async def timed(fake: FakeGateway, key_file: Path) -> AsyncIterator[tuple[ClaudeAgentIntegration, FakeClock]]:
    clock = FakeClock()
    async with AsyncAuthFI(fake.issuer, clock=clock) as project:
        yield ClaudeAgentIntegration(project.agent(AGENT, AgentKey.from_file(key_file, kid="k1"))), clock


async def test_an_answer_nobody_collected_is_not_served_to_a_later_call(
    fake: FakeGateway, timed: tuple[ClaudeAgentIntegration, FakeClock]
) -> None:
    claude, clock = timed
    assert isinstance(await claude.can_use_tool(_name(ALLOWED), ARGS, CONTEXT), PermissionResultAllow)
    clock.advance(121)  # two minutes: Claude Code never ran the call: a hook denied it, the run stopped
    await claude.can_use_tool(_name(ALLOWED), ARGS, CONTEXT)
    answer = await _handler(claude, ALLOWED)(ARGS)
    assert answer["is_error"] is False
    assert len(fake.tool_calls) == 2  # the second call was sent afresh, not answered from the first


async def test_an_answer_is_served_within_its_time(
    fake: FakeGateway, timed: tuple[ClaudeAgentIntegration, FakeClock]
) -> None:
    claude, clock = timed
    await claude.can_use_tool(_name(ALLOWED), ARGS, CONTEXT)
    clock.advance(119)
    await _handler(claude, ALLOWED)(ARGS)
    assert len(fake.tool_calls) == 1


async def test_two_runs_with_the_same_call_each_execute(
    fake: FakeGateway, timed: tuple[ClaudeAgentIntegration, FakeClock]
) -> None:
    claude, _ = timed
    await claude.can_use_tool(_name(ALLOWED), ARGS, CONTEXT)  # run one, which ends before the handler runs
    claude.reset()
    await claude.can_use_tool(_name(ALLOWED), ARGS, CONTEXT)  # run two
    await _handler(claude, ALLOWED)(ARGS)
    assert len(fake.tool_calls) == 2


async def test_a_held_call_is_forgotten_after_its_time_too(
    fake: FakeGateway, timed: tuple[ClaudeAgentIntegration, FakeClock]
) -> None:
    claude, clock = timed
    first = await claude.can_use_tool(_name(STEP_UP), ARGS, CONTEXT)
    assert isinstance(first, PermissionResultDeny)
    clock.advance(121)
    fake_requests = len(fake.tool_calls)
    again = await claude.can_use_tool(_name(STEP_UP), ARGS, CONTEXT)
    assert isinstance(again, PermissionResultDeny)
    sent_with_old_approval = [args for _, args in fake.tool_calls[fake_requests:] if APPROVAL_ARGUMENT in args]
    assert sent_with_old_approval == []


def test_the_pending_approval_is_the_one_every_adapter_uses() -> None:
    from authfi.gateway import PendingApproval as Base

    assert PendingApproval is Base


# --- the helper is told where the machine APIs are ----------------------------------------------------


async def test_the_helper_is_told_the_machine_api_host_of_a_custom_domain_project(key_file: Path) -> None:
    with FakeGateway(api_origin="https://acme.authfi.io") as gateway:
        async with AsyncAuthFI(gateway.issuer) as project:
            claude = ClaudeAgentIntegration(project.agent(AGENT, AgentKey.from_file(key_file, kid="k1")))
            assert "AUTHFI_API_ORIGIN" not in claude.helper_env()  # discovery has not been read yet
            options = await claude.options(model="claude-haiku-5-5")
    assert dict(options.env)["AUTHFI_API_ORIGIN"] == "https://acme.authfi.io"


async def test_the_helper_is_not_pinned_to_an_api_origin_when_there_is_nothing_to_say(
    claude: ClaudeAgentIntegration,
) -> None:
    options = await claude.options(model="claude-haiku-5-5")
    assert "AUTHFI_API_ORIGIN" not in dict(options.env)


# --- the agent's steps ----------------------------------------------------------------------------------


async def test_without_export_steps_claude_code_exports_nothing_to_authfi(claude: ClaudeAgentIntegration) -> None:
    options = await claude.options(model="claude-haiku-5-5")
    env = dict(options.env)
    assert env["OTEL_RESOURCE_ATTRIBUTES"] == f"authfi.agent_id={AGENT}"  # this gateway names no run
    assert "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT" not in env
    assert "otelHeadersHelper" not in json.loads(str(options.settings))


async def test_export_steps_points_claude_codes_trace_at_authfi_with_a_refreshing_token(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    pytest.importorskip("opentelemetry.proto")  # the proxy reads the export with the protocol types of extra otel
    options = await claude.options(model="claude-haiku-5-5", export_steps=True)
    env = dict(options.env)
    # through the loopback proxy, which names each span's agent and sends the export on to AuthFI
    assert env["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] == env["ANTHROPIC_BASE_URL"] + "/gateway/otlp/v1/traces"
    assert env["OTEL_EXPORTER_OTLP_TRACES_PROTOCOL"] == "http/protobuf"
    assert env["OTEL_TRACES_EXPORTER"] == "otlp"
    assert env["CLAUDE_CODE_ENABLE_TELEMETRY"] == "1"
    assert env["CLAUDE_CODE_ENHANCED_TELEMETRY_BETA"] == "1"
    # Claude Code has under two seconds to export at shutdown, and its first export runs the headers helper (about a
    # second): spans go out while it runs, and the helper's answer is kept for as long as a token lasts.
    assert env["OTEL_TRACES_EXPORT_INTERVAL"] == "1000"
    assert env["CLAUDE_CODE_OTEL_HEADERS_HELPER_DEBOUNCE_MS"] == "240000"
    # another system's OTLP credential, inherited from the environment, must not go to AuthFI
    assert env["OTEL_EXPORTER_OTLP_HEADERS"] == ""
    assert env["OTEL_EXPORTER_OTLP_TRACES_HEADERS"] == ""
    assert all(env[name] == "0" for name in CONTENT_SWITCHES)  # prompts and tool content stay off
    settings = json.loads(str(options.settings))
    assert settings["otelHeadersHelper"].endswith("-m authfi headers")  # run again on every refresh
    assert "tok-" not in json.dumps({"env": env, "settings": settings}, default=str)


@pytest.mark.parametrize(
    "name",
    [
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
        "OTEL_TRACES_EXPORTER",
        "OTEL_TRACES_EXPORT_INTERVAL",
        "CLAUDE_CODE_OTEL_HEADERS_HELPER_DEBOUNCE_MS",
        "CLAUDE_CODE_ENABLE_TELEMETRY",
        "CLAUDE_CODE_PROPAGATE_TRACEPARENT",
    ],
)
async def test_with_export_steps_the_trace_settings_are_the_integrations(
    claude: ClaudeAgentIntegration, name: str
) -> None:
    for spelled in (name, name.lower()):
        with pytest.raises(ConfigurationError, match="set by the integration"):
            await claude.options(model="claude-haiku-5-5", export_steps=True, env={spelled: "x"})
        with pytest.raises(ConfigurationError, match="set by the integration"):
            await claude.options(model="claude-haiku-5-5", export_steps=True, settings={"env": {spelled: "x"}})
    # without export_steps they are the caller's own
    options = await claude.options(model="claude-haiku-5-5", env={name: "mine"})
    assert dict(options.env)[name] == "mine"


async def test_export_steps_owns_the_headers_helper(claude: ClaudeAgentIntegration) -> None:
    with pytest.raises(ConfigurationError, match="otelHeadersHelper"):
        await claude.options(model="claude-haiku-5-5", export_steps=True, settings={"otelHeadersHelper": "/bin/x"})
    options = await claude.options(model="claude-haiku-5-5", settings={"otelHeadersHelper": "/bin/mine"})
    assert json.loads(str(options.settings))["otelHeadersHelper"] == "/bin/mine"


def test_a_helper_command_is_quoted_for_the_shell_that_runs_it(monkeypatch: pytest.MonkeyPatch) -> None:
    from authfi import claude_agent

    path = r"C:\Program Files\Python\python.exe"
    monkeypatch.setattr("os.name", "nt")
    assert claude_agent._shell_word(path) == f'"{path}"'
    assert claude_agent._shell_word(r"C:\Python\python.exe") == r"C:\Python\python.exe"
    monkeypatch.setattr("os.name", "posix")
    assert claude_agent._shell_word(path) == f"'{path}'"


# --- the agent behind each exported span ------------------------------------------------------------------


def _export(*spans: dict[str, str]) -> bytes:
    """An OTLP trace export of spans with these string attributes, as Claude Code sends it."""
    pytest.importorskip("opentelemetry.proto")
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
    from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue

    request = ExportTraceServiceRequest()
    scope = request.resource_spans.add().scope_spans.add()
    for number, attributes in enumerate(spans, start=1):
        span = scope.spans.add(name="claude_code.llm_request", span_id=number.to_bytes(8, "big"))
        span.trace_id = b"\x01" * 16
        for key, value in attributes.items():
            span.attributes.append(KeyValue(key=key, value=AnyValue(string_value=value)))
    return bytes(request.SerializeToString())


MAIN = {"session.id": "s1", "gen_ai.conversation.id": "s1"}
WIKI = {"session.id": "s1", "agent_id": "a1", "gen_ai.conversation.id": "a1"}
WIKI_BY_CONVERSATION = {"session.id": "s1", "gen_ai.conversation.id": "a1"}  # a span that does not say agent_id
STRANGER = {"session.id": "s1", "agent_id": "a9", "gen_ai.conversation.id": "a9"}
TRACES = "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"


#: How long a test waits for the proxy to answer an export: httpx's default of 5 s is shorter than a loaded runner
#: needs to walk a 3 MB body, and a refusal that arrives late is still the refusal under test.
_EXPORT_TIMEOUT = 60.0


async def _send_export(url: str, body: bytes, **headers: str) -> Any:
    import httpx

    async with httpx.AsyncClient(timeout=_EXPORT_TIMEOUT) as http:
        return await http.post(
            url,
            content=body,
            headers={"Content-Type": "application/x-protobuf", "Authorization": "Bearer tok-claude-code", **headers},
        )


def _agent_names(fake: FakeGateway) -> list[str | None]:
    """``gen_ai.agent.name`` of each span AuthFI received, ``None`` where a span has none."""
    return [s["attributes"].get("gen_ai.agent.name") or None for s in fake.exported_spans()]


def _received(fake: FakeGateway) -> list[dict[str, Any]]:
    return [r for r in fake.requests if r["path"] == "/gateway/otlp/v1/traces"]


async def test_each_exported_span_names_its_agent_a_sub_agent_by_its_type_and_the_main_loop_by_its_name(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    options = await claude.options(model="claude-haiku-5-5", export_steps=True, agent_name="support")
    started: Any = options.hooks["SubagentStart"][0].hooks[0]  # type: ignore[index]
    await started({"hook_event_name": "SubagentStart", "agent_id": "a1", "agent_type": "wiki_researcher"}, None, {})

    answer = await _send_export(
        dict(options.env)[TRACES],
        _export(MAIN, WIKI, WIKI_BY_CONVERSATION),
        **{"X-Request-Id": "run-1", "Cookie": "a=b", "X-Anything": "x", "User-Agent": "claude-cli/2"},
    )

    assert answer.status_code == 200
    assert _agent_names(fake) == ["support", "wiki_researcher", "wiki_researcher"]
    (sent,) = _received(fake)
    assert sent["headers"]["authorization"] == "Bearer tok-claude-code"  # Claude Code's own token, to AuthFI only
    assert sent["headers"]["user-agent"] == "claude-cli/2" and sent["headers"]["content-type"].endswith("protobuf")
    # an allowlist: the request id is not sent (the model route does not either), nor a cookie nor anything else
    assert not {"x-request-id", "cookie", "x-anything"} & set(sent["headers"])


async def test_the_main_loop_is_named_claude_code_unless_the_application_names_it(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    options = await claude.options(model="claude-haiku-5-5", export_steps=True)

    await _send_export(dict(options.env)[TRACES], _export(MAIN))

    assert _agent_names(fake) == ["claude_code"]
    with pytest.raises(ConfigurationError, match="agent_name"):
        await claude.options(model="claude-haiku-5-5", export_steps=True, agent_name=" ")


async def test_a_sub_agent_whose_start_was_never_seen_is_not_named_for_its_parent(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    options = await claude.options(model="claude-haiku-5-5", export_steps=True, agent_name="support")

    await _send_export(dict(options.env)[TRACES], _export(MAIN, STRANGER))

    assert _agent_names(fake) == [
        "support",
        "a9",
    ]  # its id, which is true; "support" would read its calls as the parent's


async def test_a_tool_hook_inside_a_sub_agent_teaches_its_type_when_its_start_was_missed(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    options = await claude.options(model="claude-haiku-5-5", export_steps=True)
    ask: Any = options.hooks["PreToolUse"][-1].hooks[0]  # type: ignore[index]

    await ask({"tool_name": "Read", "agent_id": "a1", "agent_type": "wiki_researcher"}, None, {})
    await _send_export(dict(options.env)[TRACES], _export(WIKI))

    assert _agent_names(fake) == ["wiki_researcher"]


async def test_a_span_that_already_names_its_agent_keeps_it(fake: FakeGateway, claude: ClaudeAgentIntegration) -> None:
    options = await claude.options(model="claude-haiku-5-5", export_steps=True)

    await _send_export(dict(options.env)[TRACES], _export({**MAIN, "gen_ai.agent.name": "theirs"}))

    assert _agent_names(fake) == ["theirs"]


async def test_a_compressed_export_is_read_and_sent_on_uncompressed(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    import gzip

    options = await claude.options(model="claude-haiku-5-5", export_steps=True, agent_name="support")

    await _send_export(dict(options.env)[TRACES], gzip.compress(_export(MAIN)), **{"Content-Encoding": "gzip"})

    assert _agent_names(fake) == ["support"]
    assert "content-encoding" not in _received(fake)[0]["headers"]


@pytest.mark.parametrize(
    ("encoding", "body", "status"),
    [
        ("", b"\xff\xfe not an export", 400),
        ("gzip", b"\xff\xfe not gzip", 400),
        ("br", b"anything", 415),
    ],
)
async def test_an_export_that_cannot_be_read_is_refused_and_not_sent_on_unnamed(
    fake: FakeGateway, claude: ClaudeAgentIntegration, encoding: str, body: bytes, status: int
) -> None:
    options = await claude.options(model="claude-haiku-5-5", export_steps=True)
    extra = {"Content-Encoding": encoding} if encoding else {}

    answer = await _send_export(dict(options.env)[TRACES], body, **extra)

    assert answer.status_code == status
    assert not _received(fake)  # unnamed, a sub-agent's spans would read as the main loop's


async def test_a_truncated_compressed_export_is_malformed(fake: FakeGateway, claude: ClaudeAgentIntegration) -> None:
    import gzip

    options = await claude.options(model="claude-haiku-5-5", export_steps=True)

    answer = await _send_export(
        dict(options.env)[TRACES], gzip.compress(_export(MAIN))[:-6], **{"Content-Encoding": "gzip"}
    )

    assert answer.status_code == 400
    assert not _received(fake)


def _length(size: int) -> bytes:
    out = bytearray()
    while size > 0x7F:
        out.append(size & 0x7F | 0x80)
        size >>= 7
    out.append(size)
    return bytes(out)


def _many_spans(count: int, *, field: bytes = b"") -> bytes:
    """An export of ``count`` empty spans (two bytes each on the wire)."""
    spans = (b"\x12" + _length(len(field)) + field) * count  # ScopeSpans.spans
    scope_spans = b"\x12" + _length(len(spans)) + spans  # ResourceSpans.scope_spans
    return b"\x0a" + _length(len(scope_spans)) + scope_spans  # ExportTraceServiceRequest.resource_spans


class _Refusal:
    """What an export's refusal did: the messages made of it, and the fields its wire walk read."""

    def __init__(self) -> None:
        self.made = 0
        self.walked: list[int] = []
        self.decoded: list[int] = []


def _watch_refusals(monkeypatch: pytest.MonkeyPatch) -> _Refusal:
    """Count what the rewrite does with an export, so a refusal is proved by what it did and not by how long it took.

    A request message is made only after the shape check, and the wire walk reads at most its field budget (one over
    it, the field that refuses). Decompression is asked for at most one byte over the decoded cap.
    """
    import zlib
    from types import SimpleNamespace

    from opentelemetry.proto.collector.trace.v1 import trace_service_pb2

    from authfi import _claude_steps

    seen = _Refusal()
    real = trace_service_pb2.ExportTraceServiceRequest
    walk = _claude_steps._fields  # pyright: ignore[reportPrivateUsage]

    class Counting:
        """The request type, counting every message made of it; the walk only needs its schema."""

        DESCRIPTOR = real.DESCRIPTOR

        def __new__(cls) -> Any:
            seen.made += 1
            return real()

    def counting_walk(buf: bytes, start: int, end: int, budget: list[int]) -> list[tuple[int, int, int]]:
        try:
            return walk(buf, start, end, budget)
        finally:
            seen.walked.append(_claude_steps.MAX_FIELDS - budget[0])  # fields read so far, over the whole walk

    class Reader:
        """A decompressor that records how much each call made."""

        def __init__(self, wbits: int) -> None:
            self._inner = zlib.decompressobj(wbits)

        @property
        def eof(self) -> bool:
            return self._inner.eof

        def decompress(self, data: bytes, max_length: int = 0) -> bytes:
            out = self._inner.decompress(data, max_length)
            seen.decoded.append(len(out))
            return out

    def decompressobj(wbits: int = zlib.MAX_WBITS) -> Reader:
        return Reader(wbits)

    monkeypatch.setattr(trace_service_pb2, "ExportTraceServiceRequest", Counting)
    monkeypatch.setattr(_claude_steps, "_fields", counting_walk)
    monkeypatch.setattr(
        _claude_steps, "zlib", SimpleNamespace(decompressobj=decompressobj, error=zlib.error, MAX_WBITS=zlib.MAX_WBITS)
    )
    return seen


async def _responsive_while(work: Any) -> float:
    """The longest the event loop went without running while ``work`` was awaited."""
    import asyncio
    import time

    longest = 0.0
    running = True

    async def tick() -> None:
        nonlocal longest
        last = time.monotonic()
        while running:
            await asyncio.sleep(0.01)
            now = time.monotonic()
            longest = max(longest, now - last)
            last = now

    ticker = asyncio.create_task(tick())
    try:
        await work
    finally:
        running = False
        await ticker
    return longest


async def test_a_compression_bomb_is_refused_413_and_the_loop_stays_responsive(
    fake: FakeGateway, claude: ClaudeAgentIntegration, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gzip

    # about 100 MB of empty spans, a few hundred kilobytes compressed: far past the decoded cap, under the body cap
    bomb = gzip.compress(b"\x12\x00" * 50_000_000, compresslevel=9)
    assert len(bomb) < 1024 * 1024
    from authfi import _claude_steps

    options = await claude.options(model="claude-haiku-5-5", export_steps=True)
    answers: list[Any] = []
    seen = _watch_refusals(monkeypatch)

    async def send() -> None:
        answers.append(await _send_export(dict(options.env)[TRACES], bomb, **{"Content-Encoding": "gzip"}))

    longest = await _responsive_while(send())

    assert answers[0].status_code == 413
    assert not _received(fake)
    assert seen.made == 0 and not seen.walked  # refused while decoding, before the export was read at all
    # Decompression was never asked for more than the cap and one byte, so the 100 MB it holds was never made.
    assert seen.decoded and max(seen.decoded) == _claude_steps.MAX_DECODED + 1
    assert longest < 5.0  # the work stays off the event loop; ten times what an idle runner needs


async def test_an_export_with_millions_of_spans_is_refused_before_a_message_is_made(
    fake: FakeGateway, claude: ClaudeAgentIntegration, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gzip

    from authfi import _claude_steps

    options = await claude.options(model="claude-haiku-5-5", export_steps=True)
    packed = _many_spans(1_500_000)  # 3 MB: under every size cap, over the span cap
    answers: list[Any] = []
    seen = _watch_refusals(monkeypatch)

    async def send() -> None:
        answers.append(await _send_export(dict(options.env)[TRACES], packed))
        answers.append(
            await _send_export(dict(options.env)[TRACES], gzip.compress(packed), **{"Content-Encoding": "gzip"})
        )

    longest = await _responsive_while(send())

    assert [a.status_code for a in answers] == [413, 413]
    assert not _received(fake)
    assert seen.made == 0  # refused before any message was made of it
    # The walk stopped at its field budget, one field over it: it did not read the million and a half spans sent.
    assert max(seen.walked) == _claude_steps.MAX_FIELDS + 1
    # The loop is not blocked by the work. This is a guard against the work moving onto the loop, not a speed bound:
    # the structural checks above prove the refusal, so the bound is ten times what an idle runner needs.
    assert longest < 5.0


async def test_an_export_with_millions_of_fields_in_a_span_is_refused(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    options = await claude.options(model="claude-haiku-5-5", export_steps=True)
    one_span_many_fields = _many_spans(1, field=b"\x4a\x00" * 1_500_000)  # Span.attributes, 3 MB

    answer = await _send_export(dict(options.env)[TRACES], one_span_many_fields)

    assert answer.status_code == 413
    assert not _received(fake)


async def test_exports_are_rewritten_one_at_a_time_off_the_event_loop(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    import asyncio
    import threading
    import time
    from dataclasses import replace

    options = await claude.options(model="claude-haiku-5-5", export_steps=True)
    proxy = claude._proxy  # pyright: ignore[reportPrivateUsage]
    relay = proxy._traces  # pyright: ignore[reportPrivateUsage]
    assert relay is not None
    inside = peak = 0
    threads: set[int] = set()
    lock = threading.Lock()

    def slow(body: bytes, encoding: str) -> bytes:
        nonlocal inside, peak
        with lock:
            inside += 1
            peak = max(peak, inside)
            threads.add(threading.get_ident())
        time.sleep(0.15)
        with lock:
            inside -= 1
        return relay.rewrite(body, encoding)

    proxy._traces = replace(relay, rewrite=slow)  # pyright: ignore[reportPrivateUsage]
    url = dict(options.env)[TRACES]

    answers = await asyncio.gather(*[_send_export(url, _export(MAIN)) for _ in range(4)])

    assert [a.status_code for a in answers] == [200] * 4
    assert peak == 1
    assert threading.get_ident() not in threads


async def test_a_failure_of_the_rewrite_is_a_5xx_and_nothing_is_sent(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    from dataclasses import replace

    options = await claude.options(model="claude-haiku-5-5", export_steps=True)
    proxy = claude._proxy  # pyright: ignore[reportPrivateUsage]
    relay = proxy._traces  # pyright: ignore[reportPrivateUsage]
    assert relay is not None

    def broken(body: bytes, encoding: str) -> bytes:
        raise RuntimeError("a bug")

    proxy._traces = replace(relay, rewrite=broken)  # pyright: ignore[reportPrivateUsage]

    answer = await _send_export(dict(options.env)[TRACES], _export(MAIN))

    assert answer.status_code == 500
    assert not _received(fake)


async def test_a_refusal_is_logged_once_a_minute_for_its_kind_and_without_a_traceback(
    claude: ClaudeAgentIntegration, caplog: pytest.LogCaptureFixture
) -> None:
    options = await claude.options(model="claude-haiku-5-5", export_steps=True)

    with caplog.at_level("DEBUG", logger="authfi"):
        for _ in range(5):
            await _send_export(dict(options.env)[TRACES], b"\xff not an export")
        await _send_export(dict(options.env)[TRACES], b"x", **{"Content-Encoding": "br"})

    refusals = [r for r in caplog.records if "trace export was refused" in r.getMessage()]
    assert [r.levelname for r in refusals].count("WARNING") == 2  # one for each kind, not one for each export
    assert not [r for r in refusals if r.exc_info]


async def test_the_trace_client_keeps_to_a_small_number_of_connections(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    options = await claude.options(model="claude-haiku-5-5", export_steps=True)

    await _send_export(dict(options.env)[TRACES], _export(MAIN))

    client = claude._proxy._trace_client  # pyright: ignore[reportPrivateUsage]
    assert client is not None
    assert client._transport._pool._max_connections == 8  # type: ignore[attr-defined]  # pyright: ignore


async def test_an_agent_name_of_another_type_is_kept_and_not_given_a_second(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
    from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue

    options = await claude.options(model="claude-haiku-5-5", export_steps=True)
    request = ExportTraceServiceRequest()
    span = request.resource_spans.add().scope_spans.add().spans.add(name="s", span_id=b"\x00" * 7 + b"\x01")
    span.attributes.append(KeyValue(key="gen_ai.agent.name", value=AnyValue(int_value=7)))
    span.attributes.append(KeyValue(key="agent_id", value=AnyValue(string_value="a1")))
    span.attributes.append(KeyValue(key="gen_ai.agent.id", value=AnyValue(bool_value=True)))

    answer = await _send_export(dict(options.env)[TRACES], request.SerializeToString())

    assert answer.status_code == 200
    sent = ExportTraceServiceRequest()
    sent.ParseFromString(_received(fake)[0]["body"])
    keys = [kv.key for kv in sent.resource_spans[0].scope_spans[0].spans[0].attributes]
    assert keys.count("gen_ai.agent.name") == 1 and keys.count("gen_ai.agent.id") == 1


async def test_asking_for_no_steps_after_asking_for_them_stops_serving_the_trace_route(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    first = await claude.options(model="claude-haiku-5-5", export_steps=True)
    url = dict(first.env)[TRACES]
    assert (await _send_export(url, _export(MAIN))).status_code == 200

    await claude.options(model="claude-haiku-5-5")

    assert (await _send_export(url, _export(MAIN))).status_code == 404
    assert len(_received(fake)) == 1


async def test_without_export_steps_the_proxy_does_not_serve_the_trace_route(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    options = await claude.options(model="claude-haiku-5-5")
    base = dict(options.env)["ANTHROPIC_BASE_URL"]

    answer = await _send_export(base + "/gateway/otlp/v1/traces", _export(MAIN))

    assert answer.status_code == 404
    assert not _received(fake)


async def test_only_the_trace_export_is_served_beside_the_model_call(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    options = await claude.options(model="claude-haiku-5-5", export_steps=True)
    base = dict(options.env)["ANTHROPIC_BASE_URL"]

    refused = [
        await _send_export(base + "/gateway/otlp/v1/metrics", _export(MAIN)),
        await _send_export(base + "/gateway/otlp/v1/traces?x=1", _export(MAIN)),
        await _send_export(base + "/gateway/otlp/v1/traces/", _export(MAIN)),
        await _send_export(base.rsplit("/", 1)[0] + "/wrong/otlp/v1/traces", _export(MAIN)),
    ]

    assert [r.status_code for r in refused] == [404] * 4
    assert not [r for r in fake.requests if r["path"].startswith("/gateway/otlp")]


async def test_a_hook_input_that_is_not_an_agent_and_its_type_teaches_nothing(claude: ClaudeAgentIntegration) -> None:
    options = await claude.options(model="claude-haiku-5-5", export_steps=True)
    started: Any = options.hooks["SubagentStart"][0].hooks[0]  # type: ignore[index]

    for given in (
        {},
        {"agent_id": "a1"},
        {"agent_type": "x"},
        {"agent_id": 1, "agent_type": "x"},
        {"agent_id": "", "agent_type": "x"},
    ):
        await started(given, None, {})

    assert claude._names.name_of("a1") == "a1"  # pyright: ignore[reportPrivateUsage]


async def test_without_the_protocol_types_the_trace_goes_to_authfi_unchanged_and_the_log_says_so(
    fake: FakeGateway, claude: ClaudeAgentIntegration, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("authfi.claude_agent.agent_names_available", lambda: False)

    with caplog.at_level("WARNING", logger="authfi"):
        options = await claude.options(model="claude-haiku-5-5", export_steps=True)

    assert dict(options.env)[TRACES] == fake.issuer + "/gateway/otlp/v1/traces"
    assert "authfi[otel] @ git+https://github.com/" in caplog.text


def test_an_export_is_read_whatever_encoding_the_exporter_chose() -> None:
    import gzip
    import zlib

    from authfi._claude_steps import AgentNames
    from authfi._model_proxy import TraceRefused

    names = AgentNames("support")
    body = _export(MAIN)

    for encoded, encoding in (
        (body, ""),
        (body, "identity"),
        (gzip.compress(body), "GZIP"),
        (zlib.compress(body), "deflate"),
    ):
        assert b"support" in names.rewrite(encoded, encoding)
    for given, encoding, status in (
        (gzip.compress(body), "br", 415),  # an encoding it does not read
        (b"not gzip", "gzip", 400),
        (gzip.compress(body)[:-3], "gzip", 400),  # cut short
        (b"\xff\xfe", "", 400),
    ):
        with pytest.raises(TraceRefused) as refused:
            names.rewrite(given, encoding)
        assert refused.value.status == status


def test_it_remembers_a_bounded_number_of_sub_agents(monkeypatch: pytest.MonkeyPatch) -> None:
    from authfi import _claude_steps
    from authfi._claude_steps import AgentNames

    monkeypatch.setattr(_claude_steps, "_MAX_AGENTS", 2)
    names = AgentNames()
    for number in range(3):
        names.learn(f"a{number}", f"type{number}")

    assert [names.name_of(f"a{number}") for number in range(3)] == ["a0", "type1", "type2"]  # the oldest is forgotten


def test_each_cap_refuses_on_its_own_before_anything_is_built() -> None:
    import gzip

    from authfi import _claude_steps
    from authfi._model_proxy import TraceRefused

    names = _claude_steps.AgentNames()
    cases = {
        "decoded-too-large": (gzip.compress(b"\x00" * (_claude_steps.MAX_DECODED + 1)), "gzip"),
        "body-too-large": (b"\x00" * (_claude_steps.MAX_BODY + 1), ""),
        "too-many-spans": (_many_spans(_claude_steps.MAX_SPANS + 1), ""),
        "too-many-fields": (_many_spans(1, field=b"\x4a\x00" * (_claude_steps.MAX_FIELDS + 1)), ""),
    }
    for kind, (given, encoding) in cases.items():
        with pytest.raises(TraceRefused) as refused:
            names.rewrite(given, encoding)
        assert (refused.value.kind, refused.value.status) == (kind, 413)


async def test_a_declared_length_over_the_trace_cap_is_refused_before_the_body_is_read(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    import asyncio

    from authfi._claude_steps import MAX_BODY

    options = await claude.options(model="claude-haiku-5-5", export_steps=True)
    origin, _, path = dict(options.env)[TRACES].removeprefix("http://").partition("/")
    host, _, port = origin.partition(":")
    reader, writer = await asyncio.open_connection(host, int(port))
    try:
        writer.write(
            f"POST /{path} HTTP/1.1\r\nHost: x\r\nContent-Length: {MAX_BODY + 1}\r\n\r\n".encode()  # and no body
        )
        await writer.drain()
        answer = await asyncio.wait_for(reader.read(200), 5)
    finally:
        writer.close()

    assert answer.startswith(b"HTTP/1.1 413")
    assert not _received(fake)


def _wrap(tag: int, payload: bytes) -> bytes:
    return bytes([tag]) + _length(len(payload)) + payload


def _nested_values(count: int) -> bytes:
    """An export of one span with one attribute whose value is an array of ``count`` empty values (two bytes each)."""
    key_value = _wrap(0x12, _wrap(0x2A, b"\x0a\x00" * count))  # KeyValue.value = AnyValue.array_value of empty values
    return _many_spans(1, field=_wrap(0x4A, key_value))  # Span.attributes


def _nested_depth(levels: int) -> bytes:
    """An export of one span with an attribute nested ``levels`` arrays deep."""
    value = b""
    for _ in range(levels):
        value = _wrap(0x2A, _wrap(0x0A, value))  # AnyValue.array_value holding ArrayValue.values
    return _many_spans(1, field=_wrap(0x4A, _wrap(0x12, value)))


async def test_millions_of_empty_values_inside_one_attribute_are_refused_and_nothing_is_sent(
    fake: FakeGateway, claude: ClaudeAgentIntegration, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gzip

    from authfi._claude_steps import MAX_FIELDS

    options = await claude.options(model="claude-haiku-5-5", export_steps=True)
    plain = _nested_values(1_500_000)  # 3 MB: under the body cap, and one attribute in one span
    packed = gzip.compress(_nested_values(7_000_000), compresslevel=9)  # 14 MB decoded: under the decoded cap too
    answers: list[Any] = []
    seen = _watch_refusals(monkeypatch)

    async def send() -> None:
        answers.append(await _send_export(dict(options.env)[TRACES], plain))
        answers.append(await _send_export(dict(options.env)[TRACES], packed, **{"Content-Encoding": "gzip"}))

    longest = await _responsive_while(send())

    assert [a.status_code for a in answers] == [413, 413]
    assert not _received(fake)
    assert seen.made == 0  # refused before any message was made of either export
    assert max(seen.walked) == MAX_FIELDS + 1  # each walk stopped at its budget, not at the millions of values
    assert longest < 5.0  # the work stays off the event loop; ten times what an idle runner needs


def test_what_is_nested_in_a_resource_a_scope_an_event_or_a_link_is_walked_too() -> None:
    from authfi import _claude_steps
    from authfi._model_proxy import TraceRefused

    key_value = _wrap(0x12, _wrap(0x2A, b"\x0a\x00" * 1_500_000))  # KeyValue.value = array of empty values
    holders = {
        # Resource.attributes in ResourceSpans.resource
        "resource": _wrap(0x0A, _wrap(0x0A, _wrap(0x0A, key_value))),
        # InstrumentationScope.attributes in ScopeSpans.scope
        "scope": _wrap(0x0A, _wrap(0x12, _wrap(0x0A, _wrap(0x1A, key_value)))),
        # Event.attributes in Span.events, Link.attributes in Span.links
        "event": _many_spans(1, field=_wrap(0x5A, _wrap(0x1A, key_value))),
        "link": _many_spans(1, field=_wrap(0x6A, _wrap(0x22, key_value))),
    }
    for name, body in holders.items():
        with pytest.raises(TraceRefused) as refused:
            _claude_steps.AgentNames().rewrite(body, "")
        assert refused.value.status == 413, name


def test_a_value_nested_too_deep_is_refused_and_a_real_nesting_is_not() -> None:
    from authfi._claude_steps import MAX_DEPTH, AgentNames
    from authfi._model_proxy import TraceRefused

    with pytest.raises(TraceRefused) as refused:
        AgentNames().rewrite(_nested_depth(MAX_DEPTH + 10), "")
    assert (refused.value.status, refused.value.kind) == (413, "too-deep")
    assert b"claude_code" in AgentNames().rewrite(_nested_depth(3), "")


# --- a wait that does not end, and one that fails ---------------------------------------------------


async def test_a_wait_that_never_ends_is_refused_and_the_approval_stays_open(
    fake: FakeGateway, af: AsyncAuthFI, key_file: Path
) -> None:
    async def never(pending: PendingApproval) -> None:
        await asyncio.Event().wait()

    claude = ClaudeAgentIntegration(
        af.agent(AGENT, AgentKey.from_file(key_file, kid="k1")), wait_for_decision=never, approval_timeout=0.05
    )
    decision = await claude.can_use_tool(_name(STEP_UP), ARGS, CONTEXT)

    assert isinstance(decision, PermissionResultDeny)
    assert decision.interrupt is False
    assert "did not come in time" in decision.message
    (approval_id,) = fake.pending()
    assert approval_id not in decision.message
    fake.decide(approval_id, "approved")
    assert isinstance(await claude.can_use_tool(_name(STEP_UP), ARGS, CONTEXT), PermissionResultAllow)


async def test_a_wait_that_fails_is_refused_to_the_model_without_its_error(
    fake: FakeGateway, af: AsyncAuthFI, key_file: Path
) -> None:
    def broken(pending: PendingApproval) -> None:
        raise RuntimeError("poll failed for " + pending.approval_id)

    claude = ClaudeAgentIntegration(af.agent(AGENT, AgentKey.from_file(key_file, kid="k1")), wait_for_decision=broken)
    decision = await claude.can_use_tool(_name(STEP_UP), ARGS, CONTEXT)

    assert isinstance(decision, PermissionResultDeny)
    assert "could not be checked" in decision.message
    (approval_id,) = fake.pending()
    assert approval_id not in decision.message
    assert fake.tool_calls == []


async def test_a_wait_that_finds_the_agent_revoked_stops_the_run(
    fake: FakeGateway, af: AsyncAuthFI, key_file: Path
) -> None:
    def revoked(pending: PendingApproval) -> None:
        fake.revoked = True

    claude = ClaudeAgentIntegration(af.agent(AGENT, AgentKey.from_file(key_file, kid="k1")), wait_for_decision=revoked)
    decision = await claude.can_use_tool(_name(STEP_UP), ARGS, CONTEXT)

    assert isinstance(decision, PermissionResultDeny)
    assert decision.interrupt is True
    assert isinstance(claude.token_refused, GatewayTokenRefused)


# --- approval_poll ----------------------------------------------------------------------------------


@pytest.fixture
def readable() -> Iterator[FakeGateway]:
    with FakeGateway(approvals_readable=True) as gateway:
        yield gateway


async def _polling(readable: FakeGateway, key_file: Path, **options: Any) -> tuple[ClaudeAgentIntegration, AsyncAuthFI]:
    project = AsyncAuthFI(readable.issuer)
    claude = ClaudeAgentIntegration(
        project.agent(AGENT, AgentKey.from_file(key_file, kid="k1")),
        approval_poll=True,
        poll_interval=0.01,
        **options,
    )
    return claude, project


async def _held(readable: FakeGateway) -> str:
    """The approval the held call has opened, waited for: the call reaches the gateway on its own schedule."""
    for _ in range(500):
        pending = readable.pending()
        if pending:
            (approval_id,) = pending
            return approval_id
        await asyncio.sleep(0.01)
    raise AssertionError("the held call opened no approval")


async def test_a_held_call_continues_by_itself_once_the_person_decides(readable: FakeGateway, key_file: Path) -> None:
    claude, project = await _polling(readable, key_file)
    async with project:
        deciding = asyncio.ensure_future(claude.can_use_tool(_name(STEP_UP), ARGS, CONTEXT))
        approval_id = await _held(readable)
        assert not deciding.done()
        readable.decide(approval_id, "approved")
        decision = await asyncio.wait_for(deciding, 5)

        assert isinstance(decision, PermissionResultAllow)
        answer = await _handler(claude, STEP_UP)(ARGS)
        assert "answered for pallets/flask" in answer["content"][0]["text"]
        assert approval_id not in json.dumps(answer)


async def test_a_denied_approval_reaches_the_model_as_refused(readable: FakeGateway, key_file: Path) -> None:
    claude, project = await _polling(readable, key_file)
    async with project:
        deciding = asyncio.ensure_future(claude.can_use_tool(_name(STEP_UP), ARGS, CONTEXT))
        approval_id = await _held(readable)
        readable.decide(approval_id, "denied")
        assert isinstance(await asyncio.wait_for(deciding, 5), PermissionResultAllow)
        answer = await _handler(claude, STEP_UP)(ARGS)
        assert "approval_denied" in answer["content"][0]["text"]
        assert readable.tool_calls == []


async def test_an_undecided_approval_is_refused_for_now_when_the_poll_times_out(
    readable: FakeGateway, key_file: Path
) -> None:
    claude, project = await _polling(readable, key_file, approval_timeout=0.1)
    async with project:
        decision = await claude.can_use_tool(_name(STEP_UP), ARGS, CONTEXT)
        assert isinstance(decision, PermissionResultDeny)
        assert "did not come in time" in decision.message
        assert len(readable.pending()) == 1


async def test_a_poll_that_ends_pending_is_refused_for_now_even_with_time_left(
    readable: FakeGateway, key_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude, project = await _polling(readable, key_file, approval_timeout=30)

    async def undecided(*_: Any, **__: Any) -> str:
        return "pending"

    async with project:
        monkeypatch.setattr(claude.gateway, "await_approval", undecided)
        decision = await asyncio.wait_for(claude.can_use_tool(_name(STEP_UP), ARGS, CONTEXT), 5)
        assert isinstance(decision, PermissionResultDeny)
        assert "did not come in time" in decision.message


async def test_an_agent_revoked_while_waiting_ends_the_run(readable: FakeGateway, key_file: Path) -> None:
    claude, project = await _polling(readable, key_file)
    async with project:
        deciding = asyncio.ensure_future(claude.can_use_tool(_name(STEP_UP), ARGS, CONTEXT))
        await _held(readable)
        readable.revoked = True
        decision = await asyncio.wait_for(deciding, 5)
        assert isinstance(decision, PermissionResultDeny)
        assert decision.interrupt is True


# --- where the content of a model request came from (AuthFI-Input-Source) --------------------------------------------


async def _through_the_proxy(claude: ClaudeAgentIntegration, bodies: list[str]) -> None:
    import httpx

    options = await claude.options(model="claude-haiku-5-5")
    base = dict(options.env)["ANTHROPIC_BASE_URL"]
    async with httpx.AsyncClient(timeout=_EXPORT_TIMEOUT) as http:
        for body in bodies:
            await http.post(base + "/v1/messages", content=body, headers={"content-type": "application/json"})


PERSON_ONLY = '{"max_tokens": 1, "messages": [{"role": "user", "content": "Summarise the wiki"}]}'
AFTER_A_TOOL = (
    '{"max_tokens": 1, "messages": [{"role": "user", "content": "Summarise the wiki"}, '
    '{"role": "assistant", "content": '
    '[{"type": "tool_use", "id": "t1", "name": "read", "input": {}}]}, {"role": "user", "content": '
    '[{"type": "tool_result", "tool_use_id": "t1", "content": "page text"}]}]}'
)
ODD_SHAPE = '{"max_tokens": 1, "messages": [{"role": "user", "content": [{"type": "video"}]}]}'


async def test_the_model_proxy_marks_the_request_after_a_tool_result_and_not_the_persons_own_first_turn(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    await _through_the_proxy(claude, [PERSON_ONLY, AFTER_A_TOOL])

    assert fake.input_sources() == [None, "untrusted"]


async def test_the_model_proxy_marks_a_request_whose_shape_it_cannot_read(
    fake: FakeGateway, claude: ClaudeAgentIntegration
) -> None:
    await _through_the_proxy(claude, [ODD_SHAPE, "not json"])

    assert fake.input_sources() == ["untrusted", "untrusted"]
