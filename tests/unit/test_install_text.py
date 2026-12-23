"""Install from GitHub until the registry release: no text installs ``authfi`` by its name alone."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from authfi import _install

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_install_text.py"
GIT = "@ git+https://github.com/authfi/authfi-python-sdk"


def check(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False)  # noqa: S603


def test_this_repository_installs_the_sdk_from_github() -> None:
    result = check()
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("README.md", "pip install authfi"),
        ("docs/x.md", 'pip install "authfi[langgraph]"'),
        ("examples/a/README.md", "uv add authfi"),
        ("src/authfi/x.py", "raise ImportError(\"pip install 'authfi[adk]'\")"),
        ("README.md", "pip install -U authfi anthropic"),
    ],
)
def test_an_install_by_name_is_refused(tmp_path: Path, name: str, text: str) -> None:
    (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / name).write_text(text + "\n", encoding="utf-8")
    result = check(str(tmp_path))
    assert result.returncode == 1
    assert f"{name}:1:" in result.stderr


@pytest.mark.parametrize(
    "text",
    [f'pip install "authfi {GIT}"', f'pip install "authfi[adk] {GIT}@v1.2.3" uvicorn', "pip install authlib"],
)
def test_the_github_form_is_accepted(tmp_path: Path, text: str) -> None:
    (tmp_path / "README.md").write_text(text + "\n", encoding="utf-8")
    assert check(str(tmp_path)).returncode == 0


@pytest.mark.parametrize(("ref", "suffix"), [("", ""), ("v1.2.3", "@v1.2.3")])
def test_the_hint_pins_the_release_tag_when_one_is_set(monkeypatch: pytest.MonkeyPatch, ref: str, suffix: str) -> None:
    monkeypatch.setattr(_install, "SOURCE_REF", ref)
    assert _install.install_hint("adk") == f"pip install 'authfi[adk] {GIT}{suffix}'"
