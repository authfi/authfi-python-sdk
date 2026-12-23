"""What ``authfi login`` writes into the coding tools' own settings, and what ``authfi logout`` takes back out.

A person signs in once and each tool installed on the machine is pointed at the project's two doors: the model door
(``<issuer>/gateway/llm``) with ``authfi token`` as its credential command, and the tool
door (``<issuer>/gateway/mcp``). Nothing here
stores or prints a credential: a tool is given a command to run, never a key.

====================  ==============================================  ======================================
tool                  model door                                      tool door
====================  ==============================================  ======================================
Claude Code           ``~/.claude/settings.json``: ``env`` carries    ``claude mcp add --transport http``
                      ``ANTHROPIC_BASE_URL``, ``apiKeyHelper`` runs
                      ``authfi token``
Codex                 ``~/.codex/config.toml``: a ``model_provider``  an ``mcp_servers`` entry
                      whose ``auth.command`` runs ``authfi token``,
                      and ``web_search = "disabled"``
OpenCode              ``opencode.json``: a provider whose base URL    a remote entry in ``mcp``
                      and key come from the variables ``authfi
                      opencode`` sets for it
====================  ==============================================  ======================================

Each change is recorded in ``setup.json`` (the previous value of every key it replaced, the lines it added), so
``authfi logout`` puts the person's own settings back. What the person changed after login is left alone and named.
A file that cannot be read safely (not valid JSON or TOML, or an entry of the same name that is the person's own) is
never written: that tool is skipped with the reason.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

__all__ = [
    "CLAUDE_CODE",
    "CODEX",
    "OPENCODE",
    "TOOLS",
    "Context",
    "Journal",
    "ToolResult",
    "apply",
    "detect",
    "find",
    "home_of",
    "run_process",
    "undo",
]

CLAUDE_CODE = "claude-code"
CODEX = "codex"
OPENCODE = "opencode"
TOOLS = (CLAUDE_CODE, CODEX, OPENCODE)

#: The name every AuthFI entry carries in a tool's settings: the provider, and the tool server.
ENTRY = "authfi"
JOURNAL_NAME = "setup.json"
#: The variables a tool that has no credential command is started with (see :mod:`authfi.opencode`).
OPENCODE_BASE_URL_VARIABLE = "AUTHFI_LLM_BASE_URL"
OPENCODE_KEY_VARIABLE = "AUTHFI_LLM_KEY"
OPENCODE_PACKAGE = "@opencode/ai/providers/openai-compatible"

_BEGIN = "# >>> authfi login: managed block, removed by authfi logout"
_END = "# <<< authfi login"
_ROOT_MARK = "# authfi:managed"

Status = Literal["configured", "unchanged", "not_found", "skipped", "failed"]
Outcome = tuple[int, str]


@dataclass(frozen=True, slots=True)
class ToolResult:
    """What happened to one tool: its status and the lines to show the person."""

    tool: str
    status: Status
    lines: tuple[str, ...] = ()


def find(name: str) -> str | None:
    """The program ``name`` on the path, or ``None``."""
    return shutil.which(name)


def run_process(argv: Sequence[str]) -> Outcome:
    """Run ``argv`` without a shell and return its exit code and its error text."""
    try:
        done = subprocess.run(  # noqa: S603 - argv is built here, never from the person's input
            list(argv), capture_output=True, text=True, timeout=60, check=False, stdin=subprocess.DEVNULL
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, f"{type(exc).__name__}"
    return done.returncode, (done.stderr or done.stdout or "").strip()[:300]


@dataclass(frozen=True, slots=True)
class Context:
    """Where the tools keep their settings and how to find and run them; tests replace the pieces."""

    home: Path
    env: Mapping[str, str]
    which: Callable[[str], str | None]
    run: Callable[[Sequence[str]], Outcome]

    def path_of(self, variable: str, default: Path) -> Path:
        value = self.env.get(variable)
        return Path(value) if value else default


def home_of(env: Mapping[str, str]) -> Path:
    """The person's home directory: ``USERPROFILE`` on Windows, ``HOME`` elsewhere."""
    name = "USERPROFILE" if sys.platform == "win32" else "HOME"
    return Path(env.get(name) or Path.home())


# --- the record of what was written -------------------------------------------------------------------------


class Journal:
    """``setup.json``: per tool, the issuer set up and the exact changes, so they can be taken back. No secrets."""

    def __init__(self, directory: Path) -> None:
        self.path = directory / JOURNAL_NAME

    def read(self) -> dict[str, dict[str, Any]]:
        try:
            data: Any = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return cast("dict[str, dict[str, Any]]", data) if isinstance(data, dict) else {}

    def entry(self, tool: str) -> dict[str, Any]:
        value = self.read().get(tool)
        return value if isinstance(value, dict) else {}

    def put(self, tool: str, entry: dict[str, Any]) -> None:
        data = self.read()
        data[tool] = entry
        self._write(data)

    def drop(self, tool: str) -> None:
        data = self.read()
        if data.pop(tool, None) is not None:
            if data:
                self._write(data)
            else:
                with contextlib.suppress(OSError):
                    self.path.unlink()

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(self.path, json.dumps(data, indent=2, sort_keys=True) + "\n", mode=0o600)


def _write_atomic(path: Path, text: str, *, mode: int | None = None) -> None:
    """Write ``text`` beside ``path`` and move it over; the file keeps its permissions unless ``mode`` is given."""
    path = path.resolve()  # a settings file that is a link to a dotfiles repository stays a link
    existing = None
    with contextlib.suppress(OSError):
        existing = path.stat().st_mode & 0o777
    temporary = path.with_name(path.name + f".{os.getpid()}.authfi-tmp")
    try:
        with open(temporary, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        with contextlib.suppress(OSError):
            temporary.chmod(mode if mode is not None else (existing if existing is not None else 0o600))
        os.replace(temporary, path)
    except OSError:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise


def _read_raw(path: Path) -> str:
    """The text of ``path`` with its line endings as they are on disk."""
    return path.read_bytes().decode("utf-8")


class _Refused(Exception):
    """A tool's settings cannot be changed safely; the message says what to do."""


# --- detection ----------------------------------------------------------------------------------------------


def _claude_dir(ctx: Context) -> Path:
    return ctx.path_of("CLAUDE_CONFIG_DIR", ctx.home / ".claude")


def _codex_dir(ctx: Context) -> Path:
    return ctx.path_of("CODEX_HOME", ctx.home / ".codex")


def _opencode_dir(ctx: Context) -> Path:
    base = ctx.env.get("XDG_CONFIG_HOME")
    return (Path(base) if base else ctx.home / ".config") / "opencode"


_BINARY = {CLAUDE_CODE: "claude", CODEX: "codex", OPENCODE: "opencode"}
_FOLDER = {CLAUDE_CODE: _claude_dir, CODEX: _codex_dir, OPENCODE: _opencode_dir}
_LABEL = {CLAUDE_CODE: "Claude Code", CODEX: "Codex", OPENCODE: "OpenCode"}


def detect(ctx: Context) -> list[str]:
    """The tools installed here: the program is on the path, or its settings folder exists (an IDE extension)."""
    return [t for t in TOOLS if ctx.which(_BINARY[t]) or _FOLDER[t](ctx).is_dir()]


# --- JSON settings ------------------------------------------------------------------------------------------


def _no_duplicate_members(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """An object whose member names are all different; a repeated name would be silently dropped on rewrite."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate member {key!r}")
        out[key] = value
    return out


def _read_json_object(path: Path) -> dict[str, Any]:
    """The JSON object in ``path``; empty when the file does not exist; :class:`_Refused` when it cannot be trusted."""
    try:
        raw = _read_raw(path)
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError) as exc:
        raise _Refused(f"cannot read {path}: {getattr(exc, 'strerror', None) or exc}") from exc
    if not raw.strip():
        return {}
    try:
        data: Any = json.loads(raw, object_pairs_hook=_no_duplicate_members)
    except ValueError as exc:
        raise _Refused(
            f"{path} is not valid JSON (a comment, a trailing comma or a repeated key?), so it was left alone; fix "
            "it and run authfi login again"
        ) from exc
    if not isinstance(data, dict):
        raise _Refused(f"{path} is not a JSON object, so it was left alone")
    return cast("dict[str, Any]", data)


def _indent_of(path: Path) -> int | str:
    try:
        for line in _read_raw(path).splitlines():
            if line.startswith("\t"):
                return "\t"
            stripped = line.lstrip(" ")
            if stripped and stripped != line:
                return len(line) - len(stripped)
    except OSError:
        pass
    return 2


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    newline = "\n"
    with contextlib.suppress(OSError, UnicodeDecodeError):
        newline = _split_lines(_read_raw(path))[1]
    text = json.dumps(data, indent=_indent_of(path), ensure_ascii=False) + "\n"
    _write_atomic(path, text.replace("\n", newline))


def _get(data: dict[str, Any], dotted: str) -> tuple[bool, Any]:
    node: Any = data
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = cast("dict[str, Any]", node)[part]
    return True, node


def _set(data: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = data
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = cast("dict[str, Any]", child)
    node[parts[-1]] = value


def _delete(data: dict[str, Any], dotted: str) -> None:
    """Remove ``dotted`` and any object it leaves empty."""
    parts = dotted.split(".")
    chain: list[dict[str, Any]] = [data]
    for part in parts[:-1]:
        child = chain[-1].get(part)
        if not isinstance(child, dict):
            return
        chain.append(cast("dict[str, Any]", child))
    chain[-1].pop(parts[-1], None)
    for depth in range(len(parts) - 1, 0, -1):
        if chain[depth]:
            break
        chain[depth - 1].pop(parts[depth - 1], None)


_SECRET_SHAPES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),  # provider API keys
    re.compile(r"\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),  # a JWT
    re.compile(r"\b(?:ghp|gho|ghu|ghs|github_pat|xox[abp]|AKIA)[A-Za-z0-9_-]{8,}"),
    re.compile(r"://[^/\s:@]+:[^/\s@]+@"),  # a password in a URL
    re.compile(r"(?i)(?:api[_-]?key|token|secret|password)\s*[=:]\s*\S{8,}"),
)


def _looks_secret(value: object) -> bool:
    """Whether ``value`` seems to carry a credential, so it is never copied into the journal."""
    return isinstance(value, str) and any(shape.search(value) for shape in _SECRET_SHAPES)


def _set_keys(
    path: Path, wanted: Mapping[str, Any], earlier: Mapping[str, Any], *, replace: bool = True
) -> dict[str, Any]:
    """Set each dotted key in the JSON file ``path`` and return the record that undoes it.

    A key this login already wrote and the person has not changed keeps the value it first replaced, so signing in
    again never records the AuthFI value as the person's own. With ``replace`` false a key the person already has is
    never overwritten: :class:`_Refused`, before anything is written.
    """
    data = _read_json_object(path)
    record: dict[str, Any] = {}
    for key, value in wanted.items():
        had, current = _get(data, key)
        before = cast("dict[str, Any]", earlier.get(key)) if isinstance(earlier.get(key), dict) else None
        if before is not None and had and current == before.get("wrote"):
            record[key] = {"had": before.get("had"), "previous": before.get("previous"), "wrote": value}
        else:
            if had and not replace:
                raise _Refused(f"{path} already has {key} of its own, so it was left alone")
            if had and _looks_secret(current):
                raise _Refused(
                    f"{key} in {path} seems to hold a credential, which would have to be copied to be restored; "
                    "move it out of the settings, then run authfi login again"
                )
            record[key] = {"had": had, "previous": current if had else None, "wrote": value}
        _set(data, key, value)
    _write_json(path, data)
    return record


def _restore_keys(path: Path, record: Mapping[str, Any]) -> list[str]:
    """Undo :func:`_set_keys`; the keys the person changed since are left and returned."""
    kept: list[str] = []
    try:
        data = _read_json_object(path)
    except _Refused:
        return list(record)
    for key, item in record.items():
        had, current = _get(data, key)
        if not had or current != item.get("wrote"):
            if had:
                kept.append(key)
            continue
        if item.get("had"):
            _set(data, key, item.get("previous"))
        else:
            _delete(data, key)
    _write_json(path, data)
    return kept


# --- Claude Code --------------------------------------------------------------------------------------------


def _apply_claude(ctx: Context, issuer: str, helper: str, earlier: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    path = _claude_dir(ctx) / "settings.json"
    existing = _read_json_object(path)
    notes: list[str] = []
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        if _get(existing, f"env.{name}")[0]:
            notes.append(
                f"{path} sets {name}: it was left in place, and it can take the place of the sign-in; remove it"
            )
    if "forceLoginMethod" in existing:
        notes.append(f"{path} sets forceLoginMethod, which stops Claude Code using apiKeyHelper; remove it")
    record = _set_keys(
        path,
        {"env.ANTHROPIC_BASE_URL": issuer + "/gateway/llm", "apiKeyHelper": helper},
        cast("dict[str, Any]", earlier.get("keys") or {}),
    )
    entry: dict[str, Any] = {"issuer": issuer, "file": str(path), "keys": record, "mcp": earlier.get("mcp", False)}
    notes.insert(0, f"model door: {issuer}/gateway/llm through apiKeyHelper (authfi token), in {path}")
    binary = ctx.which("claude")
    if binary is None:
        notes.append("the claude program is not on the path, so the tool door was not added; run authfi login again")
        return entry, notes
    code, message = ctx.run(
        [binary, "mcp", "add", "--transport", "http", "--scope", "user", ENTRY, issuer + "/gateway/mcp"]
    )
    if code == 0:
        entry["mcp"] = True
        notes.append(
            f"tool door: {issuer}/gateway/mcp added with claude mcp add; sign in to it from /mcp inside Claude Code"
        )
    elif entry["mcp"]:
        notes.append(f"tool door: {issuer}/gateway/mcp is already added")
    else:
        notes.append(f"tool door was not added: {message or 'claude mcp add failed'} (an entry named authfi exists?)")
    return entry, notes


def _undo_claude(ctx: Context, entry: Mapping[str, Any]) -> list[str]:
    notes: list[str] = []
    path = Path(str(entry.get("file", "")))
    kept = _restore_keys(path, cast("dict[str, Any]", entry.get("keys") or {}))
    notes.extend(f"{key} in {path} was changed after login, so it was left as it is" for key in kept)
    if entry.get("mcp"):
        binary = ctx.which("claude")
        code, message = (
            ctx.run([binary, "mcp", "remove", ENTRY, "--scope", "user"])
            if binary
            else (127, "claude is not on the path")
        )
        if code != 0:
            notes.append(f"the authfi tool server could not be removed ({message}); run: claude mcp remove authfi")
    return notes


# --- Codex --------------------------------------------------------------------------------------------------


def _toml_string(value: str) -> str:
    return json.dumps(value)


#: The top-level Codex keys ``authfi login`` sets: the entry each replaced line is kept under in ``setup.json``, and
#: the value written. Web search is a tool the model provider runs itself, so it is off through the gateway.
_CODEX_ROOT = (
    ("model_provider", "previous_root_line", ENTRY, re.compile(r"^\s*model_provider\s*=")),
    ("web_search", "previous_web_search_line", "disabled", re.compile(r"^\s*web_search\s*=")),
)
#: How long Codex waits for ``authfi token``; its own default of 5 s is shorter than a cold start with a refresh.
_CODEX_TOKEN_TIMEOUT_MS = 30_000
_HEADER = re.compile(r"^\s*\[")


def _split_lines(text: str) -> tuple[list[str], str]:
    newline = "\r\n" if "\r\n" in text else "\n"
    return text.replace("\r\n", "\n").split("\n"), newline


def _strip_block(lines: list[str]) -> tuple[list[str], bool]:
    """``lines`` without the managed block; whether there was one."""
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == _BEGIN)
        end = next(i for i in range(start, len(lines)) if lines[i].strip() == _END)
    except StopIteration:
        return lines, False
    return lines[:start] + lines[end + 1 :], True


def _restore_root_lines(lines: list[str], previous: Mapping[str, Any]) -> None:
    """Put back, in place, every top-level line an earlier login replaced, and drop the ones it added."""
    for _, record, _, pattern in _CODEX_ROOT:
        for i, line in enumerate(lines):
            if line.rstrip().endswith(_ROOT_MARK) and pattern.match(line):
                if previous.get(record) is None:
                    del lines[i]
                else:
                    lines[i] = previous[record]
                break


def _codex_block(issuer: str, command: str, args: Sequence[str]) -> list[str]:
    return [
        _BEGIN,
        f"[model_providers.{ENTRY}]",
        'name = "AuthFI"',
        f"base_url = {_toml_string(issuer + '/gateway/llm/v1')}",
        'wire_api = "responses"',
        "",
        f"[model_providers.{ENTRY}.auth]",
        f"command = {_toml_string(command)}",
        "args = [" + ", ".join(_toml_string(a) for a in args) + "]",
        f"timeout_ms = {_CODEX_TOKEN_TIMEOUT_MS}",
        "",
        f"[mcp_servers.{ENTRY}]",
        f"url = {_toml_string(issuer + '/gateway/mcp')}",
        _END,
    ]


def _parse_toml(text: str, path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise _Refused(f"{path} is not valid TOML ({exc}), so it was left alone") from exc


def _apply_codex(
    ctx: Context, issuer: str, helper_args: Sequence[str], earlier: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    path = _codex_dir(ctx) / "config.toml"
    try:
        text = _read_raw(path)
    except FileNotFoundError:
        text = ""
    except (OSError, UnicodeDecodeError) as exc:
        raise _Refused(f"cannot read {path}: {getattr(exc, 'strerror', None) or exc}") from exc
    lines, newline = _split_lines(text)
    lines, _ = _strip_block(lines)
    # the managed root lines from an earlier login are put back to what they replaced before these are made
    _restore_root_lines(lines, earlier)
    clean = newline.join(lines)
    data = _parse_toml(clean, path)
    if ENTRY in cast("dict[str, Any]", data.get("model_providers") or {}) or ENTRY in cast(
        "dict[str, Any]", data.get("mcp_servers") or {}
    ):
        raise _Refused(f"{path} already has an entry named {ENTRY} of its own, so it was left alone")
    replaced: dict[str, str | None] = {}
    for key, record, value, pattern in _CODEX_ROOT:
        root_at = next((i for i, line in enumerate(lines) if _HEADER.match(line)), len(lines))
        existing = next((i for i in range(root_at) if pattern.match(lines[i])), None)
        managed = f"{key} = {_toml_string(value)} {_ROOT_MARK}"
        replaced[record] = lines[existing] if existing is not None else None
        if existing is not None:
            lines[existing] = managed
        else:
            lines.insert(0, managed)
    while lines and lines[-1] == "":
        lines.pop()
    command = sys.executable
    block = _codex_block(issuer, command, helper_args)
    out = newline.join([*lines, "", *block, ""])
    check = _parse_toml(out, path)
    provider = cast("dict[str, Any]", cast("dict[str, Any]", check.get("model_providers", {})).get(ENTRY, {}))
    root_set = all(check.get(key) == value for key, _, value, _ in _CODEX_ROOT)
    if not root_set or provider.get("base_url") != issuer + "/gateway/llm/v1":
        raise _Refused(f"{path} could not be changed safely, so it was left alone")
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(path, out)
    entry = {"issuer": issuer, "file": str(path), **replaced}
    return entry, [
        f"model door: {issuer}/gateway/llm/v1 as model provider {ENTRY} (authfi token), in {path}",
        "web search: off, because the model provider runs it itself and the gateway does not forward such tools",
        f"tool door: {issuer}/gateway/mcp as mcp server {ENTRY}; sign in to it from Codex's MCP settings first",
    ]


def _undo_codex(entry: Mapping[str, Any]) -> list[str]:
    path = Path(str(entry.get("file", "")))
    try:
        text = _read_raw(path)
    except (OSError, UnicodeDecodeError):
        return [f"{path} cannot be read, so the authfi entries in it were not removed"]
    lines, newline = _split_lines(text)
    lines, found = _strip_block(lines)
    notes: list[str] = []
    if not found:
        notes.append(f"the authfi block in {path} was changed or removed after login, so it was left as it is")
    _restore_root_lines(lines, entry)
    while lines and lines[-1] == "":
        lines.pop()
    out = newline.join([*lines, ""]) if lines else ""
    try:
        _parse_toml(out, path)
    except _Refused:
        return [f"removing the authfi entries would leave {path} invalid, so it was left as it is"]
    _write_atomic(path, out)
    return notes


# --- OpenCode -----------------------------------------------------------------------------------------------


def _opencode_file(ctx: Context) -> Path:
    folder = _opencode_dir(ctx)
    if not (folder / "opencode.json").exists() and (folder / "opencode.jsonc").exists():
        raise _Refused(
            f"{folder / 'opencode.jsonc'} can hold comments, which cannot be edited safely, so it was left alone; "
            "add the provider and mcp entry from the AuthFI guide by hand"
        )
    return folder / "opencode.json"


def _apply_opencode(
    ctx: Context, issuer: str, earlier: dict[str, Any], models: Sequence[str]
) -> tuple[dict[str, Any], list[str]]:
    path = _opencode_file(ctx)
    provider: dict[str, Any] = {
        "name": "AuthFI",
        "package": OPENCODE_PACKAGE,
        "env": [OPENCODE_KEY_VARIABLE],
        "settings": {
            "baseURL": "{env:" + OPENCODE_BASE_URL_VARIABLE + "}",
            "apiKey": "{env:" + OPENCODE_KEY_VARIABLE + "}",
        },
    }
    if models:
        provider["models"] = {model: {"name": model} for model in models}
    server = {"type": "remote", "url": issuer + "/gateway/mcp"}
    record = _set_keys(
        path,
        {f"providers.{ENTRY}": provider, f"mcp.servers.{ENTRY}": server},
        cast("dict[str, Any]", earlier.get("keys") or {}),
        replace=False,
    )
    entry = {"issuer": issuer, "file": str(path), "keys": record}
    return entry, [
        f"model door: {issuer}/gateway/llm/v1 as provider {ENTRY}, in {path}; start OpenCode with: authfi opencode",
        f"tool door: {issuer}/gateway/mcp as a remote server; OpenCode signs in to it when it first needs it",
    ]


def _undo_opencode(entry: Mapping[str, Any]) -> list[str]:
    path = Path(str(entry.get("file", "")))
    kept = _restore_keys(path, cast("dict[str, Any]", entry.get("keys") or {}))
    return [f"{key} in {path} was changed after login, so it was left as it is" for key in kept]


# --- the two entry points -----------------------------------------------------------------------------------


def apply(
    ctx: Context,
    directory: Path,
    issuer: str,
    *,
    helper: str,
    helper_args: Sequence[str],
    only: Sequence[str] = (),
    models: Sequence[str] = (),
) -> list[ToolResult]:
    """Point each installed tool (or each of ``only``) at ``issuer``; one that cannot be set up is reported."""
    journal = Journal(directory)
    present = detect(ctx)
    results: list[ToolResult] = []
    for tool in TOOLS:
        if only and tool not in only:
            continue
        if tool not in present:
            if only:
                results.append(ToolResult(tool, "not_found", (f"{_LABEL[tool]} is not installed here",)))
            continue
        earlier = journal.entry(tool)
        try:
            if tool == CLAUDE_CODE:
                entry, notes = _apply_claude(ctx, issuer, helper, earlier)
            elif tool == CODEX:
                entry, notes = _apply_codex(ctx, issuer, helper_args, earlier)
            else:
                entry, notes = _apply_opencode(ctx, issuer, earlier, models)
        except _Refused as refusal:
            results.append(ToolResult(tool, "skipped", (str(refusal),)))
            continue
        except OSError as exc:
            results.append(
                ToolResult(tool, "failed", (f"{_LABEL[tool]} settings could not be written: {exc.strerror or exc}",))
            )
            continue
        journal.put(tool, entry)
        results.append(ToolResult(tool, "configured", tuple(notes)))
    return results


def undo(ctx: Context, directory: Path, issuer: str) -> list[ToolResult]:
    """Take back what login wrote for ``issuer``; settings that point at another project are not touched."""
    journal = Journal(directory)
    results: list[ToolResult] = []
    for tool in TOOLS:
        entry = journal.entry(tool)
        if not entry or entry.get("issuer") != issuer:
            continue
        try:
            if tool == CLAUDE_CODE:
                notes = _undo_claude(ctx, entry)
            elif tool == CODEX:
                notes = _undo_codex(entry)
            else:
                notes = _undo_opencode(entry)
        except OSError as exc:
            results.append(
                ToolResult(tool, "failed", (f"{_LABEL[tool]} settings could not be restored: {exc.strerror or exc}",))
            )
            continue
        journal.drop(tool)
        results.append(ToolResult(tool, "configured", tuple([f"{_LABEL[tool]} settings restored", *notes])))
    return results
