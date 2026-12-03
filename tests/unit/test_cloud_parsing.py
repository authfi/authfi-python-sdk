"""The cloud credential door's answers, read directly: the shapes a gateway could send that the fake never does."""

from __future__ import annotations

import json
from typing import Any

import pytest

from authfi import APIError
from authfi._protocol.gateway import CloudHandle, parse_cloud_handle, parse_cloud_secret
from authfi._protocol.http import HttpResponse

URL = "https://project.example/mcp"


def _answer(body: Any, status: int = 200) -> HttpResponse:
    return HttpResponse(status, (), json.dumps(body).encode(), URL, "afr-1")


def _issued(**handle: Any) -> HttpResponse:
    return _answer({"result": {"content": [], "structuredContent": {"credential_id": "cred-1", **handle}}})


def test_a_tool_answer_with_no_result_object_is_an_invalid_response() -> None:
    with pytest.raises(APIError) as caught:
        parse_cloud_handle(_answer({"result": "nothing"}))
    assert caught.value.code == "invalid_response"


def test_a_handle_with_an_unreadable_expiry_has_none() -> None:
    handle, approval = parse_cloud_handle(_issued(expires_at="tomorrow-ish"))
    assert approval is None
    assert handle is not None and handle.credential_id == "cred-1" and handle.expires_at is None


def test_a_secret_answer_with_no_data_object_is_an_invalid_response() -> None:
    handle = CloudHandle(credential_id="cred-1", account="a", role="r", expires_at=None, scope="")
    with pytest.raises(APIError) as caught:
        parse_cloud_secret(_answer({"data": ["not", "an", "object"]}), handle, 0.0)
    assert caught.value.code == "invalid_response"


def test_a_secret_with_an_unreadable_expiry_falls_back_to_the_handles() -> None:
    handle, _ = parse_cloud_handle(_issued(expires_at="2030-01-01T00:00:00Z"))
    assert handle is not None
    credential = parse_cloud_secret(_answer({"data": {"provider": "aws", "expiration": "soon"}}), handle, 0.0)
    assert credential.expires_at == handle.expires_at


def test_an_error_result_that_carries_a_handle_is_not_an_issued_credential() -> None:
    body = {"result": {"isError": True, "content": [], "structuredContent": {"credential_id": "cred-1"}}}
    with pytest.raises(APIError) as caught:
        parse_cloud_handle(_answer(body))
    assert caught.value.code == "invalid_response"
