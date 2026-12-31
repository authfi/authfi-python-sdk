"""No example or guide signs an agent in with a key file: a running agent proves where it runs."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
#: The calls and variables of a sign-in with an agent's own key.
KEY_SIGN_IN = re.compile(r"agent_from_env|AUTHFI_AGENT_KEY_FILE|AUTHFI_AGENT_PRIVATE_KEY|AUTHFI_AGENT_KID")


def _shipped() -> list[Path]:
    found = [ROOT / "README.md", *(ROOT / "docs").rglob("*.md")]
    found += [p for p in (ROOT / "examples").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    return found


def test_no_example_or_guide_signs_in_with_a_key_file() -> None:
    wrong = [
        f"{path.relative_to(ROOT).as_posix()}:{number}"
        for path in _shipped()
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1)
        if KEY_SIGN_IN.search(line)
    ]
    assert not wrong, "sign in with InstanceAuth.from_environment or authfi.connect() instead: " + ", ".join(wrong)
