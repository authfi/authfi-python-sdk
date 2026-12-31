"""No retired URL spelling in what ships: the source, the documents, the examples and the tests."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RETIRED = re.compile(
    r"(?<![\w-])api\.authfi\.io|scim\.authfi\.io|dev\.authfi\.|authfi\.app\b"
    r"|authfi\.(io|example)/(mcp|llm|a2a|otlp|v1|authorize|token|userinfo|login)\b"
    r"|(issuer|ISSUER)[>})]+/(mcp|llm|a2a|otlp|v1)\b"
    r"|/apis/regional/v1/agents/"
)
# Files that name a retired spelling on purpose: each one asserts that it is refused or still understood.
ON_PURPOSE = {
    "docs/migration-0.2.md",
    "tests/unit/test_url_spellings.py",
    "tests/unit/test_login.py",
    "tests/unit/test_verify.py",
    "tests/compat/test_main_user_half.py",
    "tests/fixtures/platform-beta/agent-configuration.json",
    "tests/fixtures/platform-beta/oauth-protected-resource.json",
}


def test_no_retired_url_spelling() -> None:
    files = [ROOT / "README.md"]
    for top in ("src", "docs", "examples", "tests"):
        files += [p for p in (ROOT / top).rglob("*") if p.suffix in {".py", ".md", ".json", ".example"}]
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{number}: {line.strip()}"
        for path in files
        if path.relative_to(ROOT).as_posix() not in ON_PURPOSE
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if RETIRED.search(line)
    ]
    assert found == []
