"""What an error answer said, safe to put in an error."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from typing import Any, cast
from urllib.parse import parse_qsl, quote, quote_plus

from authfi._log import redact

#: The shortest sent value that is taken out of an answer: shorter ones are words, not credentials.
_MIN_SECRET = 6
_SECRET_HEADERS = ("authorization", "dpop", "oauth-client-attestation", "oauth-client-attestation-pop", "cookie")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]+")


def _is_json(text: str) -> bool:
    if text.lstrip().startswith(("{", "[")):
        return True
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def _strings(value: Any, depth: int = 0) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif depth < 4 and isinstance(value, dict):
        for item in cast(dict[str, Any], value).values():
            yield from _strings(item, depth + 1)
    elif depth < 4 and isinstance(value, list):
        entries: list[Any] = value  # pyright: ignore[reportUnknownVariableType]
        for item in entries:
            yield from _strings(item, depth + 1)


def _sent_values(headers: Mapping[str, str], body: bytes) -> list[str]:
    """Every value this request sent that an answer could repeat, as sent and percent-encoded, longest first."""
    values: list[str] = []
    for name, value in headers.items():
        if name.lower() in _SECRET_HEADERS:
            values += [value, value.split(" ", 1)[-1]]
    sent = body.decode("utf-8", "replace")
    try:
        values += list(_strings(json.loads(sent)))
    except ValueError:
        values += [value for _, value in parse_qsl(sent)]
    forms = {f for v in values if len(v) >= _MIN_SECRET for f in (v, quote(v, safe=""), quote_plus(v))}
    return sorted(forms, key=len, reverse=True)


def answer_line(status: int, answer: bytes, sent_headers: Mapping[str, str], sent_body: bytes) -> str:
    """The first line of an answer with status 400 or more, safe to print.

    Everything this request sent and every token is taken out, and a JSON answer is only named. Empty otherwise.
    """
    if status < 400 or not answer:
        return ""
    text = answer.decode("utf-8", "replace")
    if _is_json(text):
        return "a JSON answer"
    for value in _sent_values(sent_headers, sent_body):
        text = text.replace(value, "[redacted]")
    lines = redact(text).strip().splitlines()
    return _CONTROL.sub(" ", lines[0]).strip()[:200] if lines else ""


#: A reference comes from a header and goes into logs: it is quoted only when it looks like one.
_RAY = re.compile(r"[A-Za-z0-9-]{1,64}")


def stopped_in_front(status: int, content_type: str | None, ray: str | None, request_id: str | None) -> str:
    """What to say of a 403 that is a web page from the network in front of AuthFi; empty for any other answer.

    AuthFi puts ``X-Request-Id`` on its own answers, including a model provider's page it passes on.
    """
    media = (content_type or "").split(";", 1)[0].strip().lower()
    if status != 403 or not ray or request_id or media != "text/html":
        return ""
    words = "the request was stopped in front of AuthFi, before it reached the service"
    return f"{words}; reference {ray}" if _RAY.fullmatch(ray) else words
