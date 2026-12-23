"""Fails when a README, doc, example or source message installs ``authfi`` by name from the registry.

Until the registry release the one install is ``authfi @ git+https://github.com/authfi/authfi-python-sdk``::

    python scripts/check_install_text.py [root]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

#: An install verb, then ``authfi`` as the name the installer resolves, with no GitHub reference after it.
BY_NAME = re.compile(
    r"\b(?:pip3?\s+install|pipx\s+install|uv\s+add|poetry\s+add)\b[^\n`]*?"
    r"(?<![\w./@-])authfi(?![\w./-])(?!(\[[a-z{}-]+\])?\s@\sgit\+https://github\.com/authfi/)"
)
TEXT = {".py", ".md", ".toml", ".txt", ".yml", ".yaml"}


def problems(root: Path) -> list[str]:
    """Each offending line under ``root`` as ``path:line: text``."""
    paths = [*root.glob("*.md"), *(p for d in ("src", "docs", "examples", "runner") for p in (root / d).rglob("*"))]
    return [
        f"{path.relative_to(root).as_posix()}:{number}: {line.strip()}"
        for path in sorted(paths)
        if path.suffix in TEXT and path.is_file()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if BY_NAME.search(line)
    ]


if __name__ == "__main__":
    found = problems(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
    if found:
        sys.exit("check-install-text: FAILED\n" + "\n".join(found))
    print("check-install-text: ok")
