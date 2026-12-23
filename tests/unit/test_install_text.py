"""Install from GitHub until the registry release: no text tells anyone to install `authfi` by its name alone."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# `authfi` as the name pip resolves (not part of a path or URL), with no GitHub reference after it.
BY_NAME = re.compile(
    r"""pip3? install [^\n`]*?(?<![\w./@-])authfi(?![\w./-])(?!(\[[a-z{}-]+\])? @ git\+https://github\.com/)"""
)


def test_no_text_installs_authfi_by_name_alone() -> None:
    paths = [*ROOT.glob("*.md"), *(p for d in ("src", "docs", "examples") for p in (ROOT / d).rglob("*"))]
    found = [
        f"{path.relative_to(ROOT)}:{number}: {line.strip()}"
        for path in sorted(paths)
        if path.suffix in {".py", ".md"}
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if BY_NAME.search(line)
    ]
    assert not found, found
