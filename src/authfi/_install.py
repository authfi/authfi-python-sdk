"""The install command the SDK's messages print: from GitHub until the registry release."""

from __future__ import annotations

#: The tag an install command pins. The release workflow sets it; empty installs the default branch.
SOURCE_REF = ""


def install_hint(extra: str) -> str:
    """The command that installs this SDK with ``extra``, as a user can paste it."""
    ref = f"@{SOURCE_REF}" if SOURCE_REF else ""
    return f"pip install 'authfi[{extra}] @ git+https://github.com/authfi/authfi-python-sdk{ref}'"
