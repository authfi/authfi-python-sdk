"""Signing in from a cloud runtime: what is found, what is signed, and what never appears in a log or an error."""

from __future__ import annotations

import base64
import json
import logging
import time
from collections.abc import Iterator, Mapping
from typing import Any

import httpx
import jwt
import pytest
from botocore.auth import SigV4Auth  # type: ignore[import-untyped]
from botocore.awsrequest import AWSRequest  # type: ignore[import-untyped]
from botocore.credentials import Credentials  # type: ignore[import-untyped]

import authfi
from authfi import _cloud
from authfi._cloud import aws_present, google_present, signed_sts_request
from authfi.errors import APIError, ConfigurationError
from authfi.instance import AsyncInstanceAuth, Evidence, InstanceAuth, find_evidence
from tests.instance_platform import CONFIG, InstancePlatform

AGENT = "agt_test1"
ACCESS, SECRET, SESSION = "ASIAEXAMPLEEXAMPLE12", "secret-key-canary", "session-token-canary"
REAL_METADATA = "authfi._cloud._metadata"
_METHOD_CACHE = _cloud._workload_method  # pyright: ignore[reportPrivateUsage]


@pytest.fixture
def platform() -> InstancePlatform:
    return InstancePlatform()


@pytest.fixture(autouse=True)
def _fresh_probes() -> Iterator[None]:
    google_present.cache_clear()
    _METHOD_CACHE.cache_clear()
    yield
    google_present.cache_clear()
    _METHOD_CACHE.cache_clear()


@pytest.fixture
def aws_role(monkeypatch: pytest.MonkeyPatch) -> None:
    """Role credentials from the environment, the chain's first stop, and a region."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", ACCESS)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    monkeypatch.setenv("AWS_SESSION_TOKEN", SESSION)
    monkeypatch.setenv("AWS_REGION", "ap-south-1")
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")


def _env(platform: InstancePlatform, **extra: str) -> dict[str, str]:
    return {
        "AUTHFI_ISSUER": platform.issuer,
        "AUTHFI_AGENT_ID": AGENT,
        "AUTHFI_CONFIG_VERSION": str(CONFIG["version"]),
        "AUTHFI_CONFIG_DIGEST": str(CONFIG["digest"]),
        **extra,
    }


def _found(monkeypatch: pytest.MonkeyPatch, *, aws: bool = False, google: bool = False) -> None:

    def role(env: Mapping[str, str]) -> bool:
        return aws

    monkeypatch.setattr("authfi._cloud.aws_present", role)
    monkeypatch.setattr("authfi._cloud.google_present", lambda: google)


def _evidence(platform: InstancePlatform) -> dict[str, Any]:
    token = platform.attests[-1]["evidence"]["token"]
    sent: dict[str, Any] = json.loads(base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)))
    return sent


# --- which evidence --------------------------------------------------------------------------------


def test_one_cloud_identity_is_found_and_two_are_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    assert find_evidence({}) is None
    _found(monkeypatch, aws=True)
    assert find_evidence({}) == Evidence("aws")
    _found(monkeypatch, google=True)
    assert find_evidence({}) == Evidence("gcp")
    _found(monkeypatch, aws=True, google=True)
    with pytest.raises(ConfigurationError, match="AUTHFI_EVIDENCE"):
        find_evidence({})


def test_the_choice_wins_over_what_is_there(monkeypatch: pytest.MonkeyPatch) -> None:
    _found(monkeypatch, aws=True, google=True)
    both = {"AUTHFI_DEVICE_KEY_FILE": "/d", "AUTHFI_SERVICE_ACCOUNT_TOKEN_FILE": "/t"}
    assert find_evidence({"AUTHFI_EVIDENCE": "AWS", **both}) == Evidence("aws")
    assert find_evidence({"AUTHFI_EVIDENCE": "gcp", **both}) == Evidence("gcp")
    assert find_evidence({"AUTHFI_EVIDENCE": "k8s", **both}) == Evidence("k8s", "/t")
    assert find_evidence({"AUTHFI_EVIDENCE": "device", **both}) == Evidence("device", "/d")
    with pytest.raises(ConfigurationError, match="AUTHFI_DEVICE_KEY_FILE"):
        find_evidence({"AUTHFI_EVIDENCE": "device"})
    with pytest.raises(ConfigurationError, match="aws, gcp, k8s or device"):
        find_evidence({"AUTHFI_EVIDENCE": "azure"})


def test_a_pod_token_or_a_device_key_is_still_taken_first(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*_: object) -> bool:
        raise AssertionError("no cloud is asked")

    monkeypatch.setattr("authfi._cloud.aws_present", never)
    monkeypatch.setattr("authfi._cloud.google_present", never)
    assert find_evidence({"AUTHFI_SERVICE_ACCOUNT_TOKEN_FILE": "/t"}) == Evidence("k8s", "/t")
    assert find_evidence({"AUTHFI_DEVICE_KEY_FILE": "/d"}) == Evidence("device", "/d")
    # a named agent key is what this process was given: no cloud is looked for
    assert find_evidence({"AUTHFI_AGENT_KEY_FILE": "/k"}) is None
    assert find_evidence({"AUTHFI_AGENT_PRIVATE_KEY": "pem"}) is None


@pytest.mark.parametrize(
    ("method", "env", "found"),
    [
        ("iam-role", {}, True),
        ("container-role", {}, True),
        ("assume-role-with-web-identity", {}, True),
        # AgentCore Runtime, as seen there: botocore's own provider name and these variables, no keys among them.
        (
            "agentcore-workload-identity",
            {
                "AGENTCORE_RUNTIME_URL": "https://example.invalid",
                "AGENT_OBSERVABILITY_ENABLED": "true",
                "AWS_DEFAULT_REGION": "ap-south-1",
                "AWS_DNS_SUFFIX": "amazonaws.com",
                "AWS_EXECUTION_ENV": "AWS_Lambda_python3.13",
                "AWS_REGION": "ap-south-1",
            },
            True,
        ),
        ("env", {"AWS_LAMBDA_FUNCTION_NAME": "f"}, True),
        ("env", {}, False),
        ("shared-credentials-file", {}, False),
        ("sso", {}, False),
        (None, {}, False),
    ],
)
def test_only_a_workloads_own_role_is_detected(
    monkeypatch: pytest.MonkeyPatch, method: str | None, env: dict[str, str], found: bool
) -> None:
    monkeypatch.setattr("authfi._cloud._workload_method", lambda: method)
    assert aws_present(env) is found


@pytest.mark.parametrize(
    ("answer", "found"),
    [
        (httpx.Response(200, headers={"Metadata-Flavor": "Google"}), True),
        (httpx.Response(404), False),
        (None, False),
    ],
)
def test_google_is_found_only_by_its_own_header(
    monkeypatch: pytest.MonkeyPatch, answer: httpx.Response | None, found: bool
) -> None:
    def metadata(*_: object) -> httpx.Response:
        if answer is None:
            raise httpx.ConnectError("no such host")
        return answer

    monkeypatch.setattr(REAL_METADATA, metadata)
    assert google_present() is found


# --- AWS -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("region", ["ap-south-1", "", "cn-north-1", "us-gov-west-1"])
def test_the_signature_is_the_one_botocore_makes(region: str) -> None:
    ours = signed_sts_request(ACCESS, SECRET, SESSION, region=region, binding="b|c", now=1_790_000_000)
    headers = dict(ours["headers"])
    authorization = headers.pop("authorization")
    # botocore ships no types: its signer is driven as Any
    request: Any = AWSRequest(method="POST", url=ours["url"], data=ours["body"], headers=headers)
    request.context["timestamp"] = headers["x-amz-date"]
    signer: Any = SigV4Auth(Credentials(ACCESS, SECRET, SESSION), "sts", region or "us-east-1")
    canonical = signer.canonical_request(request)
    theirs = str(signer.signature(signer.string_to_sign(request, canonical), request))
    assert authorization.endswith("Signature=" + theirs)


def test_an_aws_role_signs_in_with_only_the_issuer_and_the_agent_id(
    platform: InstancePlatform, aws_role: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    platform.binding_kind = "aws"
    _found(monkeypatch, aws=True)
    with caplog.at_level(logging.DEBUG):
        agent = authfi.connect(_env(platform), http_client=platform.client())
        assert isinstance(agent, InstanceAuth)
        assert agent.token()
        agent._core.attestation = None  # pyright: ignore[reportPrivateUsage]
        assert agent.token(force=True)
    assert len(platform.attests) == 2 and not platform.refused
    sent = _evidence(platform)
    assert sent["url"] == "https://sts.ap-south-1.amazonaws.com/"
    assert sent["headers"]["x-amz-security-token"] == SESSION
    assert SECRET not in json.dumps(sent)
    for secret in (SECRET, SESSION, platform.attests[-1]["evidence"]["token"], sent["headers"]["authorization"]):
        assert secret not in caplog.text
    agent.project.close()


async def test_the_asyncio_credential_signs_in_from_an_aws_role(platform: InstancePlatform, aws_role: None) -> None:
    platform.binding_kind = "aws"
    agent = authfi.connect_async(_env(platform, AUTHFI_EVIDENCE="aws"), http_client=platform.async_client())
    assert isinstance(agent, AsyncInstanceAuth)
    assert (await agent.headers("GET", platform.issuer + "/instance/echo"))["Authorization"].startswith("DPoP ")
    await agent.project.aclose()


def test_no_aws_credentials_says_what_to_give_the_runtime(
    platform: InstancePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    agent = authfi.connect(_env(platform, AUTHFI_EVIDENCE="aws"), http_client=platform.client())
    with pytest.raises(ConfigurationError, match="IAM role"):
        agent.token()
    assert not platform.attests
    agent.project.close()


def test_without_botocore_the_error_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    def gone(name: str) -> object:
        raise ImportError(name)

    monkeypatch.setattr("authfi._cloud.importlib.import_module", gone)
    with pytest.raises(ConfigurationError, match="aws extra"):
        _cloud.AwsRole({}).prepare()
    assert aws_present({}) is False


def test_a_region_that_is_none_of_stss_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="AWS_REGION"):
        signed_sts_request(ACCESS, SECRET, None, region="evil.example.com/", binding="b", now=0)


# --- Google ----------------------------------------------------------------------------------------


def _google(platform: InstancePlatform, monkeypatch: pytest.MonkeyPatch, **claims: Any) -> list[tuple[str, Any]]:
    """A metadata server that signs a new token per call; returns what it was asked."""
    asked: list[tuple[str, Any]] = []

    def metadata(url: str, params: Any, _timeout: float) -> httpx.Response:
        asked.append((url, params))
        now = int(time.time())
        body = {"aud": params["audience"], "iat": now, "exp": now + 3600, "n": len(asked)}
        body |= {"email": platform.service_account, "email_verified": True} | claims
        token = jwt.encode(body, platform.cluster_key, algorithm="EdDSA")
        return httpx.Response(200, text=token, headers={"Metadata-Flavor": "Google"})

    monkeypatch.setattr(REAL_METADATA, metadata)
    return asked


def test_a_google_service_account_signs_in_with_only_the_issuer_and_the_agent_id(
    platform: InstancePlatform, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    platform.binding_kind = "gcp"
    _found(monkeypatch, google=True)
    asked = _google(platform, monkeypatch)
    with caplog.at_level(logging.DEBUG):
        agent = authfi.connect(_env(platform), http_client=platform.client())
        assert agent.token()
    assert asked[0][0].endswith("/instance/service-accounts/default/identity")
    assert asked[0][1] == {"audience": platform.issuer, "format": "full"}
    assert platform.attests[0]["evidence"]["token"] not in caplog.text
    agent.project.close()


async def test_the_asyncio_credential_asks_google_once_per_sign_in(
    platform: InstancePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    platform.binding_kind = "gcp"
    asked = _google(platform, monkeypatch)
    agent = authfi.connect_async(_env(platform, AUTHFI_EVIDENCE="gcp"), http_client=platform.async_client())
    await agent.headers("GET", platform.issuer + "/instance/echo")
    assert len(asked) == 1 and len(platform.attests) == 1
    await agent.project.aclose()


def test_the_same_google_token_is_never_sent_twice(platform: InstancePlatform, monkeypatch: pytest.MonkeyPatch) -> None:
    platform.binding_kind = "gcp"
    token = jwt.encode(
        {"aud": platform.issuer, "iat": int(time.time()), "exp": int(time.time()) + 3600}
        | {"email": platform.service_account, "email_verified": True},
        platform.cluster_key,
        algorithm="EdDSA",
    )
    answer = httpx.Response(200, text=token, headers={"Metadata-Flavor": "Google"})

    def same(*_: object) -> httpx.Response:
        return answer

    monkeypatch.setattr(REAL_METADATA, same)
    agent = authfi.connect(_env(platform, AUTHFI_EVIDENCE="gcp"), http_client=platform.client())
    assert isinstance(agent, InstanceAuth)
    agent.token()
    agent._core.attestation = None  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ConfigurationError, match="works once") as caught:
        agent.token(force=True)
    assert token not in str(caught.value) and len(platform.attests) == 1
    agent.project.close()


@pytest.mark.parametrize("answer", [httpx.Response(404, text="not found"), httpx.Response(200, text="a.b.c"), None])
def test_a_metadata_server_that_gives_no_token_is_a_clear_error(
    platform: InstancePlatform, monkeypatch: pytest.MonkeyPatch, answer: httpx.Response | None
) -> None:
    def metadata(*_: object) -> httpx.Response:
        if answer is None:
            raise httpx.ConnectError("down")
        return answer

    monkeypatch.setattr(REAL_METADATA, metadata)
    agent = authfi.connect(_env(platform, AUTHFI_EVIDENCE="gcp"), http_client=platform.client())
    with pytest.raises(ConfigurationError, match="metadata server"):
        agent.token()
    assert not platform.attests
    agent.project.close()


def test_another_service_accounts_token_is_refused_by_the_platform(
    platform: InstancePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    platform.binding_kind = "gcp"
    _google(platform, monkeypatch, email="other@p.iam.gserviceaccount.com")
    agent = authfi.connect(_env(platform, AUTHFI_EVIDENCE="gcp"), http_client=platform.client())
    with pytest.raises(APIError):
        agent.token()
    assert platform.refused == ["claim_mismatch"]
    agent.project.close()
