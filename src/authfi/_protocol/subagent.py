"""Sub-agents: the requests that make one and the answers that describe it.

A sub-agent is an agent of its own that a running agent makes by presenting its own access token. It holds no key, so
only the agent that made it can get a token for it, and it holds only what that agent holds: a request for more is
refused whole (``ESUBAGENT002``). The answer names where it sits in its tree.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from authfi._protocol.errors import api_error
from authfi._protocol.http import HttpRequest, HttpResponse, Retry
from authfi.errors import APIError, ConfigurationError
from authfi.secret import Secret

__all__ = [
    "MAX_SUB_AGENT_PERMISSIONS",
    "SUB_AGENT_PATH",
    "SubAgentGrant",
    "SubAgentRenewal",
    "parse_sub_agent",
    "parse_sub_agent_renewal",
    "sub_agent_request",
    "sub_agent_token_request",
]

#: Below the plane and version prefix, next to the transaction-token route.
SUB_AGENT_PATH = "/apis/regional/v1/ai/agents/subagents"
#: The most permissions one sub-agent holds (the platform refuses more).
MAX_SUB_AGENT_PERMISSIONS = 64


@dataclass(frozen=True, slots=True)
class SubAgentGrant:
    """A sub-agent as the platform recorded it, and its first token."""

    agent_id: str
    wimse_id: str
    name: str
    parent_agent_id: str
    root_agent_id: str
    depth: int
    #: The agents above it, its parent first and the registered root last.
    chain: tuple[str, ...]
    capabilities: tuple[str, ...]
    #: The profile it runs, and what the platform's check of it came to: ``approved``, ``observed`` (the root's
    #: version does not list it; admitted while an observation window is open) or ``skipped_no_approved_version``.
    profile: str
    profile_check: str
    #: The root's approved configuration version the token names, a number on the wire; 0 when there is none.
    cfg_ver: int
    scope: str
    access_token: Secret
    token_type: str
    expires_in: int


@dataclass(frozen=True, slots=True)
class SubAgentRenewal:
    """A sub-agent's next token. The platform answers no lineage on a renewal: it does not change after the spawn."""

    agent_id: str
    capabilities: tuple[str, ...]
    #: The configuration version the token names; 0 when the answer carries none (the spawn's still stands).
    cfg_ver: int
    scope: str
    access_token: Secret
    token_type: str
    expires_in: int


def _permissions(values: Sequence[str]) -> list[str]:
    if isinstance(values, str):
        raise ConfigurationError("permissions is a list of the permissions the sub-agent needs, not a string")
    out: list[str] = []
    for value in values:
        if not isinstance(value, str) or not value.strip() or any(c.isspace() for c in value.strip()):  # type: ignore[redundant-expr]  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ConfigurationError(
                "a permission is a name with no spaces, such as mcp:crm.read", code="sub_agent_request_invalid"
            )
        if value.strip() not in out:
            out.append(value.strip())
    if not out:
        raise ConfigurationError(
            "a sub-agent needs at least one permission, and only ones its parent holds",
            code="sub_agent_request_invalid",
        )
    if len(out) > MAX_SUB_AGENT_PERMISSIONS:
        raise ConfigurationError(f"a sub-agent holds at most {MAX_SUB_AGENT_PERMISSIONS} permissions")
    return out


def sub_agent_request(
    url: str,
    credential: Mapping[str, str],
    *,
    name: str,
    profile: str,
    permissions: Sequence[str],
    audience: str | None,
    framework: str | None,
) -> HttpRequest:
    """Make a sub-agent with the parent's own access token and its DPoP proof. Never retried after send."""
    if not name or not name.strip():
        raise ConfigurationError("name is required: it is what people read for this sub-agent")
    if not isinstance(profile, str) or not profile.strip():  # type: ignore[redundant-expr]  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ConfigurationError(
            "profile is required: the name of a profile in the registered agent's approved configuration",
            code="sub_agent_request_invalid",
        )
    body: dict[str, Any] = {"name": name.strip(), "profile": profile.strip(), "permissions": _permissions(permissions)}
    if audience:
        body["audience"] = audience
    if framework:
        body["framework"] = framework
    return _json("POST", url, "the sub-agent endpoint", credential, body)


def sub_agent_token_request(url: str, credential: Mapping[str, str], *, audience: str | None) -> HttpRequest:
    """A fresh token for a sub-agent the caller made."""
    return _json("POST", url, "the sub-agent token endpoint", credential, {"audience": audience} if audience else {})


def _json(method: str, url: str, what: str, headers: Mapping[str, str], body: Mapping[str, Any]) -> HttpRequest:
    return HttpRequest(
        "POST",
        url,
        what=what,
        headers={"Accept": "application/json", **headers},
        json_body=dict(body),
        retry=Retry.NEVER_AFTER_SEND,
    )


def _text(data: Mapping[str, Any], key: str, what: str, status: int) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise APIError("invalid_response", f"{what} answered no {key}", status)
    return value


def _strings(data: Mapping[str, Any], key: str, what: str, status: int) -> tuple[str, ...]:
    value = data.get(key)
    if not isinstance(value, list) or not all(isinstance(v, str) for v in cast(list[object], value)):
        raise APIError("invalid_response", f"{what} answered no {key}", status)
    return tuple(cast(list[str], value))


def _cfg_ver(data: Mapping[str, Any], what: str, status: int) -> int:
    value = data.get("cfg_ver")
    if value is None:
        return 0
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise APIError("invalid_response", f"{what} answered a cfg_ver that is not a number", status)
    return value


def _expires_in(data: Mapping[str, Any], what: str, status: int) -> int:
    value = data.get("expires_in")
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise APIError("invalid_response", f"{what} answered no positive expires_in", status)
    return value


def _data(response: HttpResponse, what: str) -> dict[str, Any]:
    if response.status not in (200, 201):
        raise api_error(response, what)
    data = (response.json_object() or {}).get("data")
    if not isinstance(data, dict):
        raise APIError("invalid_response", f"{what} answered no data", response.status)
    return cast(dict[str, Any], data)


def parse_sub_agent_renewal(
    response: HttpResponse, agent_id: str, what: str = "the sub-agent token endpoint"
) -> SubAgentRenewal:
    """A renewal: the same agent, what it holds now and a token. Any lineage in the answer is ignored."""
    found = _data(response, what)
    if _text(found, "agent_id", what, response.status) != agent_id:
        raise APIError("invalid_response", "a renewal answered for another agent", response.status)
    return SubAgentRenewal(
        agent_id=agent_id,
        capabilities=_strings(found, "capabilities", what, response.status),
        cfg_ver=_cfg_ver(found, what, response.status),
        scope=str(found.get("scope") or ""),
        access_token=Secret(_text(found, "access_token", what, response.status)),
        token_type=str(found.get("token_type") or "Bearer"),
        expires_in=_expires_in(found, what, response.status),
    )


def parse_sub_agent(response: HttpResponse, what: str = "the sub-agent endpoint") -> SubAgentGrant:
    """The sub-agent and its token, or the platform's refusal (``ESUBAGENT002``: more than its parent holds)."""
    found = _data(response, what)
    agent_id = _text(found, "agent_id", what, response.status)
    parent_id = _text(found, "parent_agent_id", what, response.status)
    root_id = _text(found, "root_agent_id", what, response.status)
    if agent_id == parent_id or agent_id == root_id:
        raise APIError("invalid_response", f"{what} answered an identity that is its parent's", response.status)
    depth = found.get("depth")
    if not isinstance(depth, int) or isinstance(depth, bool) or depth < 1:
        raise APIError("invalid_response", f"{what} answered no depth", response.status)
    chain = _strings(found, "chain", what, response.status)
    if not chain or chain[0] != parent_id or chain[-1] != root_id:
        raise APIError(
            "invalid_response",
            f"{what} answered a chain that does not run from its parent to its root",
            response.status,
        )
    caps = _strings(found, "capabilities", what, response.status)
    expires = _expires_in(found, what, response.status)
    return SubAgentGrant(
        agent_id=agent_id,
        wimse_id=str(found.get("wimse_id") or ""),
        name=str(found.get("name") or ""),
        parent_agent_id=parent_id,
        root_agent_id=root_id,
        depth=depth,
        chain=chain,
        capabilities=caps,
        profile=str(found.get("profile") or ""),
        profile_check=str(found.get("profile_check") or ""),
        cfg_ver=_cfg_ver(found, what, response.status),
        scope=str(found.get("scope") or ""),
        access_token=Secret(_text(found, "access_token", what, response.status)),
        token_type=str(found.get("token_type") or "Bearer"),
        expires_in=expires,
    )
