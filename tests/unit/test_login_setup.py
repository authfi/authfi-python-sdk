"""``authfi login`` sets the coding tools up and ``authfi logout`` puts them back, end to end against the fake server.

The sign-in is the one of ``test_login``; what is new is the tools' settings (in a temporary home), the programs that
are run for them (fakes), and what the person is told about model access.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

from authfi import _login, cli
from authfi._login import LoginError, Runtime
from tests.support import Platform, json_response
from tests.unit.test_login import ISSUER, FakeAS, MemoryVault, browser

MODELS = "/gateway/llm/v1/models"


class Output:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.calls: list[list[str]] = []

    installed: frozenset[str] = frozenset({"claude", "codex"})

    def which(self, name: str) -> str | None:
        return f"/usr/bin/{name}" if name in self.installed else None

    def run(self, argv: Sequence[str]) -> tuple[int, str]:
        self.calls.append(list(argv))
        return 0, ""

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@pytest.fixture
def platform() -> Platform:
    return Platform(issuer=ISSUER)


@pytest.fixture
def server(platform: Platform) -> FakeAS:
    return FakeAS(platform)


@pytest.fixture
def vault() -> MemoryVault:
    return MemoryVault()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return tmp_path / "person"


@pytest.fixture
def out() -> Output:
    return Output()


def runtime(platform: Platform, server: FakeAS, vault: MemoryVault, home: Path, out: Output, tmp_path: Path) -> Runtime:
    return Runtime(
        env={"AUTHFI_CONFIG_DIR": str(tmp_path / "config")},
        vault=vault,
        http_client=platform.client(),
        open_browser=browser(server),
        out=out.lines.append,
        err=lambda text: None,
        home=home,
        which=out.which,
        run=out.run,
    )


def serve_models(platform: Platform, ids: list[str]) -> None:
    platform.route("GET", MODELS, lambda _r: json_response({"object": "list", "data": [{"id": i} for i in ids]}))


def test_login_signs_in_and_sets_up_each_installed_tool(
    platform: Platform, server: FakeAS, vault: MemoryVault, home: Path, out: Output, tmp_path: Path
) -> None:
    serve_models(platform, ["claude-sonnet-5-5", "gpt-5"])
    rt = runtime(platform, server, vault, home, out, tmp_path)
    assert _login.login(rt, ISSUER, timeout=10) == 0

    claude = json.loads((home / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert claude["env"]["ANTHROPIC_BASE_URL"] == ISSUER + "/gateway/llm"
    assert claude["apiKeyHelper"].endswith(" -I -m authfi token --resource llm")
    assert (home / ".codex" / "config.toml").exists()
    assert not (home / ".config" / "opencode").exists()  # not installed, so not written
    assert out.calls and out.calls[0][1:4] == ["mcp", "add", "--transport"]
    assert "models you may use: claude-sonnet-5-5, gpt-5" in out.text


def test_no_token_reaches_any_file_the_login_wrote(
    platform: Platform, server: FakeAS, vault: MemoryVault, home: Path, out: Output, tmp_path: Path
) -> None:
    serve_models(platform, ["m"])
    assert _login.login(runtime(platform, server, vault, home, out, tmp_path), ISSUER, timeout=10) == 0
    secrets = [*server.live, *(v for (_, name), v in vault.values.items() if name in {"access", "refresh"})]
    assert secrets
    for path in tmp_path.rglob("*"):
        if path.is_file():
            body = path.read_text(encoding="utf-8", errors="replace")
            assert not any(secret in body for secret in secrets), path
    assert not any(secret in out.text for secret in secrets)


def test_the_model_check_sends_the_person_token_to_the_llm_door_only(
    platform: Platform, server: FakeAS, vault: MemoryVault, home: Path, out: Output, tmp_path: Path
) -> None:
    serve_models(platform, ["m"])
    assert _login.login(runtime(platform, server, vault, home, out, tmp_path), ISSUER, timeout=10) == 0
    (request,) = platform.calls("GET", MODELS)
    assert request.headers["Authorization"].startswith("Bearer ")
    assert str(request.url) == ISSUER + MODELS


def test_a_person_with_no_model_is_told_to_ask_and_nothing_is_granted(
    platform: Platform, server: FakeAS, vault: MemoryVault, home: Path, out: Output, tmp_path: Path
) -> None:
    serve_models(platform, [])
    assert _login.login(runtime(platform, server, vault, home, out, tmp_path), ISSUER, timeout=10) == 0
    assert "ask your administrator for model access" in out.text
    assert platform.calls("POST", "/apis/regional/v1/grants") == []
    assert all(r.method in {"GET", "POST"} for r in platform.requests)
    assert not [r for r in platform.requests if r.method in {"PUT", "PATCH", "DELETE"}]


def test_a_project_that_keeps_its_peoples_own_tools_off_says_who_can_turn_them_on(
    platform: Platform, server: FakeAS, vault: MemoryVault, home: Path, out: Output, tmp_path: Path
) -> None:
    platform.route("GET", MODELS, httpx.Response(403, json={"error": "external_clients_off", "code": "EEXT004"}))
    assert _login.login(runtime(platform, server, vault, home, out, tmp_path), ISSUER, timeout=10) == 0
    assert "ask your administrator to turn on People's own tools" in out.text


def test_a_door_that_does_not_list_models_is_not_an_error(
    platform: Platform, server: FakeAS, vault: MemoryVault, home: Path, out: Output, tmp_path: Path
) -> None:
    assert _login.login(runtime(platform, server, vault, home, out, tmp_path), ISSUER, timeout=10) == 0
    assert "model access" not in out.text


def test_no_setup_signs_in_and_touches_no_tool(
    platform: Platform, server: FakeAS, vault: MemoryVault, home: Path, out: Output, tmp_path: Path
) -> None:
    assert _login.login(runtime(platform, server, vault, home, out, tmp_path), ISSUER, timeout=10, setup=False) == 0
    assert not home.exists()
    assert out.calls == []
    assert "apiKeyHelper" in out.text


def test_tool_names_only_that_tool(
    platform: Platform, server: FakeAS, vault: MemoryVault, home: Path, out: Output, tmp_path: Path
) -> None:
    rt = runtime(platform, server, vault, home, out, tmp_path)
    assert _login.login(rt, ISSUER, timeout=10, tools=["codex"]) == 0
    assert (home / ".codex" / "config.toml").exists()
    assert not (home / ".claude").exists()


def test_no_tool_installed_says_so_and_still_signs_in(
    platform: Platform, server: FakeAS, vault: MemoryVault, home: Path, out: Output, tmp_path: Path
) -> None:
    out.installed = frozenset()
    rt = runtime(platform, server, vault, home, out, tmp_path)
    assert _login.login(rt, ISSUER, timeout=10) == 0
    assert "no coding tool was found" in out.text
    assert vault.values


def test_logout_puts_the_settings_back_and_revokes_the_token(
    platform: Platform, server: FakeAS, vault: MemoryVault, home: Path, out: Output, tmp_path: Path
) -> None:
    settings = home / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True)
    original = b'{\n  "model": "opus"\n}\n'
    settings.write_bytes(original)
    rt = runtime(platform, server, vault, home, out, tmp_path)
    assert _login.login(rt, ISSUER, timeout=10) == 0
    assert settings.read_bytes() != original

    assert _login.logout(rt, None) == 0
    assert settings.read_bytes() == original
    assert not (home / ".codex" / "config.toml").read_text(encoding="utf-8").count("authfi")
    assert vault.values == {}
    assert server.revoked
    assert out.calls[-1][1:] == ["mcp", "remove", "authfi", "--scope", "user"]


def test_logout_restores_the_settings_even_when_the_server_does_not_confirm(
    platform: Platform, server: FakeAS, vault: MemoryVault, home: Path, out: Output, tmp_path: Path
) -> None:
    rt = runtime(platform, server, vault, home, out, tmp_path)
    assert _login.login(rt, ISSUER, timeout=10) == 0
    server.revoke_status = 503
    with pytest.raises(LoginError):
        _login.logout(rt, None)
    assert "authfi" not in (home / ".codex" / "config.toml").read_text(encoding="utf-8")
    assert "apiKeyHelper" not in (home / ".claude" / "settings.json").read_text(encoding="utf-8")
    assert vault.values == {}


def test_the_command_line_has_the_setup_flags() -> None:
    args = cli._parser().parse_args(
        ["login", "--issuer", ISSUER, "--tool", "codex", "--tool", "claude-code", "--no-setup"]
    )  # pyright: ignore[reportPrivateUsage]
    assert args.tool == ["codex", "claude-code"] and args.no_setup is True
    with pytest.raises(SystemExit):
        cli._parser().parse_args(["login", "--tool", "emacs"])  # pyright: ignore[reportPrivateUsage]
