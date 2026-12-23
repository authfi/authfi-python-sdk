"""What ``authfi login`` writes into Claude Code, Codex and OpenCode, and what ``authfi logout`` gives back.

Every test runs against a temporary home directory and fake programs: nothing here finds, runs or edits a tool
installed on the machine that runs the tests (``conftest._no_real_tools`` also makes that true of every other test).
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from authfi import _setup
from authfi._setup import CLAUDE_CODE, CODEX, OPENCODE, Context

ISSUER = "https://acme.authfi.io"
CRLF = bytes([13, 10])
LF = bytes([10])
HELPER = '"/opt/py/python" -I -m authfi token --resource llm'
ARGS = ["-I", "-m", "authfi", "token", "--resource", "llm"]


class Programs:
    """Which programs are installed and what running one does; every call is recorded."""

    def __init__(self, *installed: str, mcp_exit: int = 0) -> None:
        self.installed = set(installed)
        self.calls: list[list[str]] = []
        self.mcp_exit = mcp_exit

    def which(self, name: str) -> str | None:
        return f"/usr/bin/{name}" if name in self.installed else None

    def run(self, argv: Sequence[str]) -> tuple[int, str]:
        self.calls.append(list(argv))
        return self.mcp_exit, "" if self.mcp_exit == 0 else "an MCP server named authfi already exists"


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "person"
    path.mkdir()
    return path


@pytest.fixture
def config(tmp_path: Path) -> Path:
    return tmp_path / "authfi-config"


def context(home: Path, programs: Programs, env: dict[str, str] | None = None) -> Context:
    return Context(home=home, env=env or {}, which=programs.which, run=programs.run)


def apply(ctx: Context, config: Path, *, issuer: str = ISSUER, only: Sequence[str] = ()) -> dict[str, Any]:
    results = _setup.apply(ctx, config, issuer, helper=HELPER, helper_args=ARGS, only=only)
    return {r.tool: r for r in results}


def write_json(path: Path, value: object) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return path.read_bytes()


# --- detection ----------------------------------------------------------------------------------------------


def test_a_tool_is_found_by_its_program_or_by_its_settings_folder(home: Path) -> None:
    (home / ".codex").mkdir()
    ctx = context(home, Programs("claude"))
    assert _setup.detect(ctx) == [CLAUDE_CODE, CODEX]
    assert _setup.detect(context(home, Programs())) == [CODEX]


def test_no_tool_installed_writes_nothing(home: Path, config: Path) -> None:
    assert _setup.apply(context(home, Programs()), config, ISSUER, helper=HELPER, helper_args=ARGS) == []
    assert not config.exists()
    assert list(home.iterdir()) == []


def test_a_named_tool_that_is_not_installed_says_so(home: Path, config: Path) -> None:
    results = apply(context(home, Programs()), config, only=[CODEX])
    assert results[CODEX].status == "not_found"


# --- Claude Code --------------------------------------------------------------------------------------------


def test_claude_code_gets_the_base_url_the_helper_and_the_tool_door(home: Path, config: Path) -> None:
    programs = Programs("claude")
    results = apply(context(home, programs), config)

    settings = json.loads((home / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert settings == {"env": {"ANTHROPIC_BASE_URL": ISSUER + "/gateway/llm"}, "apiKeyHelper": HELPER}
    assert programs.calls == [
        ["/usr/bin/claude", "mcp", "add", "--transport", "http", "--scope", "user", "authfi", ISSUER + "/gateway/mcp"]
    ]
    assert results[CLAUDE_CODE].status == "configured"
    assert "key" not in json.dumps(settings).lower().replace("apikeyhelper", "")


def test_claude_code_logout_restores_the_persons_own_settings_exactly(home: Path, config: Path) -> None:
    path = home / ".claude" / "settings.json"
    original = write_json(
        path,
        {
            "model": "opus",
            "permissions": {"allow": ["Bash(ls)"]},
            "env": {"FOO": "1", "ANTHROPIC_BASE_URL": "https://old.example/anthropic"},
            "apiKeyHelper": "/usr/local/bin/their-helper",
        },
    )
    programs = Programs("claude")
    ctx = context(home, programs)
    apply(ctx, config)
    changed = json.loads(path.read_text(encoding="utf-8"))
    assert changed["model"] == "opus" and changed["env"]["FOO"] == "1"
    assert changed["apiKeyHelper"] == HELPER

    undone = _setup.undo(ctx, config, ISSUER)
    assert path.read_bytes() == original
    assert undone[0].status == "configured"
    assert programs.calls[-1] == ["/usr/bin/claude", "mcp", "remove", "authfi", "--scope", "user"]
    assert not (config / "setup.json").exists()


def test_json_settings_keep_their_line_endings_and_indent(home: Path, config: Path) -> None:
    path = home / ".claude" / "settings.json"
    path.parent.mkdir()
    original = b"{" + CRLF + b'	"model": "opus"' + CRLF + b"}" + CRLF
    path.write_bytes(original)
    ctx = context(home, Programs("claude"))
    apply(ctx, config)
    written = path.read_bytes()
    assert CRLF + b"	" in written and LF not in written.replace(CRLF, b"")
    _setup.undo(ctx, config, ISSUER)
    assert path.read_bytes() == original


def test_claude_code_logout_removes_what_it_added_and_the_env_it_made(home: Path, config: Path) -> None:
    path = home / ".claude" / "settings.json"
    write_json(path, {"model": "opus"})
    ctx = context(home, Programs("claude"))
    apply(ctx, config)
    _setup.undo(ctx, config, ISSUER)
    assert json.loads(path.read_text(encoding="utf-8")) == {"model": "opus"}


def test_signing_in_again_does_not_record_authfi_s_value_as_the_persons_own(home: Path, config: Path) -> None:
    path = home / ".claude" / "settings.json"
    original = write_json(path, {"apiKeyHelper": "/their/helper"})
    ctx = context(home, Programs("claude", mcp_exit=0))
    apply(ctx, config)
    apply(ctx, config)
    apply(ctx, config, issuer="https://other.authfi.io")
    _setup.undo(ctx, config, "https://other.authfi.io")
    assert path.read_bytes() == original


def test_a_value_the_person_changed_after_login_is_left_and_named(home: Path, config: Path) -> None:
    path = home / ".claude" / "settings.json"
    ctx = context(home, Programs("claude"))
    apply(ctx, config)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["apiKeyHelper"] = "/mine/now"
    write_json(path, data)

    (result,) = _setup.undo(ctx, config, ISSUER)
    assert json.loads(path.read_text(encoding="utf-8"))["apiKeyHelper"] == "/mine/now"
    assert "env" not in json.loads(path.read_text(encoding="utf-8"))
    assert any("apiKeyHelper" in line and "left as it is" in line for line in result.lines)


def test_settings_that_are_not_valid_json_are_never_overwritten(home: Path, config: Path) -> None:
    path = home / ".claude" / "settings.json"
    path.parent.mkdir()
    path.write_text('{"model": "opus", // a comment\n}', encoding="utf-8")
    before = path.read_bytes()
    programs = Programs("claude")
    results = apply(context(home, programs), config)
    assert results[CLAUDE_CODE].status == "skipped"
    assert path.read_bytes() == before
    assert programs.calls == []
    assert not (config / "setup.json").exists()


def test_a_stored_key_in_the_settings_is_named_and_never_printed(home: Path, config: Path) -> None:
    secret = "sk-ant-api03-DO-NOT-PRINT"
    path = home / ".claude" / "settings.json"
    write_json(path, {"env": {"ANTHROPIC_API_KEY": secret}, "forceLoginMethod": "console"})
    results = apply(context(home, Programs("claude")), config)
    text = "\n".join(results[CLAUDE_CODE].lines)
    assert "ANTHROPIC_API_KEY" in text and "forceLoginMethod" in text
    assert secret not in text
    assert secret not in (config / "setup.json").read_text(encoding="utf-8")


def test_a_failed_tool_door_does_not_undo_the_model_door_and_says_why(home: Path, config: Path) -> None:
    results = apply(context(home, Programs("claude", mcp_exit=1)), config)
    lines = "\n".join(results[CLAUDE_CODE].lines)
    assert results[CLAUDE_CODE].status == "configured"
    assert "tool door was not added" in lines
    ctx = context(home, Programs("claude", mcp_exit=1))
    programs = Programs("claude")
    _setup.undo(context(home, programs), config, ISSUER)
    assert programs.calls == []  # nothing was added, so nothing is removed
    del ctx


def test_logout_of_another_project_leaves_the_settings_alone(home: Path, config: Path) -> None:
    path = home / ".claude" / "settings.json"
    ctx = context(home, Programs("claude"))
    apply(ctx, config)
    before = path.read_bytes()
    assert _setup.undo(ctx, config, "https://other.authfi.io") == []
    assert path.read_bytes() == before


def test_claude_config_dir_moves_the_settings(home: Path, config: Path, tmp_path: Path) -> None:
    moved = tmp_path / "elsewhere"
    apply(context(home, Programs("claude"), {"CLAUDE_CONFIG_DIR": str(moved)}), config)
    assert (moved / "settings.json").exists()
    assert not (home / ".claude").exists()


# --- Codex --------------------------------------------------------------------------------------------------

CODEX_ORIGINAL = (
    '# my codex\nmodel = "gpt-5"\nmodel_provider = "openai"\n\n[model_providers.mine]\nname = "Mine"\n'
    'base_url = "https://mine.example/v1"\n\n[mcp_servers.docs]\nurl = "https://docs.example/mcp"\n'
)


def codex_file(home: Path) -> Path:
    return home / ".codex" / "config.toml"


def test_codex_gets_a_provider_with_a_credential_command_and_the_tool_door(home: Path, config: Path) -> None:
    results = apply(context(home, Programs("codex")), config)
    parsed = tomllib.loads(codex_file(home).read_text(encoding="utf-8"))
    assert parsed["model_provider"] == "authfi"
    provider = parsed["model_providers"]["authfi"]
    assert provider["base_url"] == ISSUER + "/gateway/llm/v1"
    assert provider["wire_api"] == "responses"
    assert provider["auth"]["args"] == ARGS
    assert provider["auth"]["command"]
    assert "env_key" not in provider and "experimental_bearer_token" not in provider
    assert parsed["mcp_servers"]["authfi"] == {"url": ISSUER + "/gateway/mcp"}
    assert results[CODEX].status == "configured"


def test_codex_keeps_the_persons_providers_and_servers_and_logout_restores_the_file_exactly(
    home: Path, config: Path
) -> None:
    path = codex_file(home)
    path.parent.mkdir()
    path.write_text(CODEX_ORIGINAL, encoding="utf-8")
    ctx = context(home, Programs("codex"))
    apply(ctx, config)
    parsed = tomllib.loads(path.read_text(encoding="utf-8"))
    assert parsed["model_provider"] == "authfi" and parsed["model"] == "gpt-5"
    assert parsed["model_providers"]["mine"]["base_url"] == "https://mine.example/v1"
    assert parsed["mcp_servers"]["docs"]["url"] == "https://docs.example/mcp"

    _setup.undo(ctx, config, ISSUER)
    assert path.read_text(encoding="utf-8") == CODEX_ORIGINAL


def test_codex_with_no_provider_of_its_own_is_restored_without_one(home: Path, config: Path) -> None:
    path = codex_file(home)
    path.parent.mkdir()
    original = 'model = "gpt-5"\n\n[mcp_servers.docs]\nurl = "https://docs.example/mcp"\n'
    path.write_text(original, encoding="utf-8")
    ctx = context(home, Programs("codex"))
    apply(ctx, config)
    _setup.undo(ctx, config, ISSUER)
    assert path.read_text(encoding="utf-8") == original


def test_codex_login_twice_does_not_lose_the_persons_provider(home: Path, config: Path) -> None:
    path = codex_file(home)
    path.parent.mkdir()
    path.write_text(CODEX_ORIGINAL, encoding="utf-8")
    ctx = context(home, Programs("codex"))
    apply(ctx, config)
    apply(ctx, config)
    assert path.read_text(encoding="utf-8").count("[model_providers.authfi]") == 1
    _setup.undo(ctx, config, ISSUER)
    assert path.read_text(encoding="utf-8") == CODEX_ORIGINAL


def test_codex_crlf_files_stay_crlf(home: Path, config: Path) -> None:
    path = codex_file(home)
    path.parent.mkdir()
    original = CODEX_ORIGINAL.replace("\n", "\r\n").encode()
    path.write_bytes(original)
    ctx = context(home, Programs("codex"))
    apply(ctx, config)
    assert b"\r\n" in path.read_bytes() and b"\n" not in path.read_bytes().replace(b"\r\n", b"")
    _setup.undo(ctx, config, ISSUER)
    assert path.read_bytes() == original


def test_codex_with_an_authfi_entry_of_its_own_is_never_touched(home: Path, config: Path) -> None:
    path = codex_file(home)
    path.parent.mkdir()
    original = '[model_providers.authfi]\nname = "mine"\nbase_url = "https://x.example/v1"\n'
    path.write_text(original, encoding="utf-8")
    results = apply(context(home, Programs("codex")), config)
    assert results[CODEX].status == "skipped"
    assert path.read_text(encoding="utf-8") == original


def test_codex_config_that_is_not_valid_toml_is_never_touched(home: Path, config: Path) -> None:
    path = codex_file(home)
    path.parent.mkdir()
    path.write_text("model = = broken\n", encoding="utf-8")
    results = apply(context(home, Programs("codex")), config)
    assert results[CODEX].status == "skipped"
    assert path.read_text(encoding="utf-8") == "model = = broken\n"


def test_codex_home_moves_the_file(home: Path, config: Path, tmp_path: Path) -> None:
    moved = tmp_path / "codex-home"
    apply(context(home, Programs("codex"), {"CODEX_HOME": str(moved)}), config)
    assert (moved / "config.toml").exists()


def test_codex_logout_leaves_a_block_the_person_deleted_and_says_so(home: Path, config: Path) -> None:
    path = codex_file(home)
    ctx = context(home, Programs("codex"))
    apply(ctx, config)
    path.write_text('model = "mine"\n', encoding="utf-8")
    (result,) = _setup.undo(ctx, config, ISSUER)
    assert path.read_text(encoding="utf-8") == 'model = "mine"\n'
    assert any("changed or removed" in line for line in result.lines)


# --- OpenCode -----------------------------------------------------------------------------------------------


def opencode_file(home: Path) -> Path:
    return home / ".config" / "opencode" / "opencode.json"


def test_opencode_gets_a_provider_and_a_remote_server_and_no_key(home: Path, config: Path) -> None:
    results = apply(context(home, Programs("opencode")), config)
    data = json.loads(opencode_file(home).read_text(encoding="utf-8"))
    provider = data["providers"]["authfi"]
    assert provider["package"] == _setup.OPENCODE_PACKAGE
    assert provider["settings"]["baseURL"] == "{env:AUTHFI_LLM_BASE_URL}"
    assert provider["settings"]["apiKey"] == "{env:AUTHFI_LLM_KEY}"
    assert data["mcp"]["servers"]["authfi"] == {"type": "remote", "url": ISSUER + "/gateway/mcp"}
    assert results[OPENCODE].status == "configured"


def test_opencode_lists_the_models_the_person_may_use(home: Path, config: Path) -> None:
    results = _setup.apply(
        context(home, Programs("opencode")),
        config,
        ISSUER,
        helper=HELPER,
        helper_args=ARGS,
        models=["claude-sonnet-5-5", "gpt-5"],
    )
    assert results[0].status == "configured"
    provider = json.loads(opencode_file(home).read_text(encoding="utf-8"))["providers"]["authfi"]
    assert provider["models"] == {"claude-sonnet-5-5": {"name": "claude-sonnet-5-5"}, "gpt-5": {"name": "gpt-5"}}


def test_opencode_logout_restores_the_file_and_keeps_the_persons_servers(home: Path, config: Path) -> None:
    path = opencode_file(home)
    original = write_json(
        path, {"model": "x/y", "mcp": {"servers": {"mine": {"type": "remote", "url": "https://m/mcp"}}}}
    )
    ctx = context(home, Programs("opencode"))
    apply(ctx, config)
    assert "mine" in json.loads(path.read_text(encoding="utf-8"))["mcp"]["servers"]
    _setup.undo(ctx, config, ISSUER)
    assert path.read_bytes() == original


def test_opencode_with_an_authfi_entry_of_its_own_is_never_touched(home: Path, config: Path) -> None:
    path = opencode_file(home)
    original = write_json(path, {"providers": {"authfi": {"name": "mine"}}})
    results = apply(context(home, Programs("opencode")), config)
    assert results[OPENCODE].status == "skipped"
    assert path.read_bytes() == original


def test_opencode_jsonc_is_skipped_because_comments_cannot_be_edited_safely(home: Path, config: Path) -> None:
    path = opencode_file(home).with_suffix(".jsonc")
    path.parent.mkdir(parents=True)
    path.write_text('{ // mine\n "model": "x/y" }', encoding="utf-8")
    before = path.read_bytes()
    results = apply(context(home, Programs("opencode")), config)
    assert results[OPENCODE].status == "skipped"
    assert path.read_bytes() == before
    assert not opencode_file(home).exists()


# --- all three ----------------------------------------------------------------------------------------------


def test_every_installed_tool_is_set_up_in_one_pass_and_the_journal_holds_no_secret(home: Path, config: Path) -> None:
    results = apply(context(home, Programs("claude", "codex", "opencode")), config)
    assert {r.status for r in results.values()} == {"configured"}
    journal = (config / "setup.json").read_text(encoding="utf-8")
    assert set(json.loads(journal)) == {CLAUDE_CODE, CODEX, OPENCODE}
    for word in ("Bearer", "access_token", "refresh"):
        assert word not in journal


def test_only_names_the_tools_to_set_up(home: Path, config: Path) -> None:
    results = apply(context(home, Programs("claude", "codex", "opencode")), config, only=[CODEX])
    assert list(results) == [CODEX]
    assert not (home / ".claude").exists()


# --- review fixes ------------------------------------------------------------------------------------------


def test_a_settings_file_that_is_a_link_stays_a_link_and_its_target_is_what_changes(home: Path, config: Path) -> None:
    target = home / "dotfiles" / "claude-settings.json"
    original = write_json(target, {"model": "opus"})
    link = home / ".claude" / "settings.json"
    link.parent.mkdir()
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("this machine cannot make symbolic links")
    ctx = context(home, Programs("claude"))
    apply(ctx, config)
    assert link.is_symlink() and json.loads(target.read_text(encoding="utf-8"))["apiKeyHelper"] == HELPER
    _setup.undo(ctx, config, ISSUER)
    assert link.is_symlink() and target.read_bytes() == original


@pytest.mark.parametrize(
    "previous",
    [
        "echo sk-ant-api03-DO-NOT-COPY",
        "curl -H 'Authorization: Bearer abcdef0123456789' https://x.example/token",
        "TOKEN=abcdef0123456789 /usr/bin/helper",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0",
    ],
)
def test_a_previous_value_that_holds_a_credential_is_never_copied_so_the_tool_is_skipped(
    home: Path, config: Path, previous: str
) -> None:
    path = home / ".claude" / "settings.json"
    original = write_json(path, {"apiKeyHelper": previous})
    results = apply(context(home, Programs("claude")), config)
    assert results[CLAUDE_CODE].status == "skipped"
    assert "apiKeyHelper" in results[CLAUDE_CODE].lines[0] and previous not in results[CLAUDE_CODE].lines[0]
    assert path.read_bytes() == original
    assert not (config / "setup.json").exists()


def test_a_previous_url_with_a_password_is_never_copied(home: Path, config: Path) -> None:
    path = home / ".claude" / "settings.json"
    original = write_json(path, {"env": {"ANTHROPIC_BASE_URL": "https://user:hunter2hunter2@proxy.example/v1"}})
    results = apply(context(home, Programs("claude")), config)
    assert results[CLAUDE_CODE].status == "skipped" and path.read_bytes() == original


def test_the_journal_holds_only_plain_previous_values(home: Path, config: Path) -> None:
    write_json(home / ".claude" / "settings.json", {"apiKeyHelper": "/their/helper"})
    apply(context(home, Programs("claude")), config)
    assert "/their/helper" in (config / "setup.json").read_text(encoding="utf-8")


def test_a_repeated_key_in_a_settings_file_is_refused_because_a_rewrite_would_drop_one(
    home: Path, config: Path
) -> None:
    path = home / ".claude" / "settings.json"
    path.parent.mkdir()
    path.write_text('{"model": "opus", "model": "sonnet"}', encoding="utf-8")
    before = path.read_bytes()
    results = apply(context(home, Programs("claude")), config)
    assert results[CLAUDE_CODE].status == "skipped"
    assert path.read_bytes() == before


def test_codex_web_search_is_off_and_logout_gives_back_the_persons_setting(home: Path, config: Path) -> None:
    path = codex_file(home)
    path.parent.mkdir()
    original = 'web_search = "live"\nmodel = "gpt-5"\n\n[tools]\nview_image = true\n'
    path.write_text(original, encoding="utf-8")
    ctx = context(home, Programs("codex"))
    apply(ctx, config)
    apply(ctx, config)
    parsed = tomllib.loads(path.read_text(encoding="utf-8"))
    assert parsed["web_search"] == "disabled"
    assert parsed["model_provider"] == "authfi"
    assert parsed["model_providers"]["authfi"]["auth"]["timeout_ms"] == 30_000
    _setup.undo(ctx, config, ISSUER)
    assert path.read_text(encoding="utf-8") == original
