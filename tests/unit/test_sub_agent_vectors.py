"""The sub-agent conformance vectors (``conformance/subagents.json``), identical in every SDK.

They are the platform's own wire shapes (agent-identity ``subagent.go``): the request body, the answer to a spawn
and the answer to a renewal, which names no lineage. A hand-written fake in one SDK cannot be wrong the same way here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from authfi import APIError, ConfigurationError
from authfi._protocol.http import HttpResponse
from authfi._protocol.subagent import parse_sub_agent, parse_sub_agent_renewal, sub_agent_request

DIRECTORY = Path(__file__).resolve().parents[2] / "conformance"
DOCUMENT: dict[str, Any] = json.loads((DIRECTORY / "subagents.json").read_text(encoding="utf-8"))
URL = "https://x.example" + DOCUMENT["path"]


def _response(case: dict[str, Any]) -> HttpResponse:
    return HttpResponse(
        status=case["status"], headers=(), body=json.dumps(case["body"]).encode(), url=URL, request_id="r"
    )


def test_the_vectors_are_the_file_that_was_published() -> None:
    text = (DIRECTORY / "subagents.json").read_bytes()
    recorded = (DIRECTORY / "subagents.json.sha256").read_text(encoding="utf-8").split()[0]
    assert hashlib.sha256(text).hexdigest() == recorded


@pytest.mark.parametrize("case", DOCUMENT["requests"], ids=[c["name"] for c in DOCUMENT["requests"]])
def test_request(case: dict[str, Any]) -> None:
    call = case["call"]

    def build() -> Any:
        return sub_agent_request(
            URL,
            {},
            name=call["name"],
            profile=call["profile"],
            permissions=call["permissions"],
            audience=call.get("audience"),
            framework=call.get("framework"),
        )

    if case.get("refused"):
        with pytest.raises(ConfigurationError):
            build()
        return
    assert build().json_body == case["body"]


@pytest.mark.parametrize("case", DOCUMENT["spawn_answers"], ids=[c["name"] for c in DOCUMENT["spawn_answers"]])
def test_spawn_answer(case: dict[str, Any]) -> None:
    expect = case["expect"]
    if not expect["valid"]:
        with pytest.raises(APIError) as caught:
            parse_sub_agent(_response(case))
        if "code" in expect:
            assert caught.value.code == expect["code"]
        return
    grant = parse_sub_agent(_response(case))
    got = {
        "agent_id": grant.agent_id,
        "parent_agent_id": grant.parent_agent_id,
        "root_agent_id": grant.root_agent_id,
        "depth": grant.depth,
        "chain": list(grant.chain),
        "capabilities": list(grant.capabilities),
        "profile": grant.profile,
        "profile_check": grant.profile_check,
        "cfg_ver": grant.cfg_ver,
        "scope": grant.scope,
        "expires_in": grant.expires_in,
    }
    assert got == {k: v for k, v in expect.items() if k != "valid"}
    assert isinstance(grant.cfg_ver, int)


@pytest.mark.parametrize("case", DOCUMENT["renewal_answers"], ids=[c["name"] for c in DOCUMENT["renewal_answers"]])
def test_renewal_answer(case: dict[str, Any]) -> None:
    expect = case["expect"]
    if not expect["valid"]:
        with pytest.raises(APIError) as caught:
            parse_sub_agent_renewal(_response(case), case["agent_id"])
        if "code" in expect:
            assert caught.value.code == expect["code"]
        return
    renewal = parse_sub_agent_renewal(_response(case), case["agent_id"])
    got = {
        "capabilities": list(renewal.capabilities),
        "cfg_ver": renewal.cfg_ver,
        "scope": renewal.scope,
        "token_type": renewal.token_type,
        "expires_in": renewal.expires_in,
    }
    assert got == {k: v for k, v in expect.items() if k != "valid"}
    assert renewal.access_token.reveal()
