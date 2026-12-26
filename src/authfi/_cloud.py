"""Evidence from a cloud runtime: a signed AWS STS request, or a Google ID token.

Nothing here logs or puts in an error a credential, a signature or a token. The AWS request is signed here,
not by botocore, because botocore's signer logs the signed headers, session token among them, at DEBUG.
botocore only finds the credentials, by the standard AWS chain (the ``aws`` extra).
"""

from __future__ import annotations

import base64
import functools
import hashlib
import hmac
import importlib
import json
import os
import re
import time
from collections.abc import Mapping
from typing import Any

import httpx

from authfi.errors import ConfigurationError

STS_BODY = "Action=GetCallerIdentity&Version=2011-06-15"
STS_CONTENT_TYPE = "application/x-www-form-urlencoded; charset=utf-8"
BINDING_HEADER = "x-authfi-binding"
_BINDING_PREFIX = "authfi-agent-attest/1"
_REGION = re.compile(r"[a-z]{2}(-gov)?-[a-z]+-[0-9]+")
#: Where botocore finds a workload's own role: the instance or microVM metadata, a container, a web identity,
#: or the provider Amazon Bedrock AgentCore Runtime puts in the chain.
_WORKLOAD_METHODS = frozenset(
    {"iam-role", "container-role", "assume-role-with-web-identity", "agentcore-workload-identity"}
)

_GOOGLE_ROOT = "http://metadata.google.internal/computeMetadata/v1/"
_GOOGLE_IDENTITY = _GOOGLE_ROOT + "instance/service-accounts/default/identity"
_GOOGLE_HEADERS = {"Metadata-Flavor": "Google"}


def _session() -> Any:
    try:
        botocore: Any = importlib.import_module("botocore.session")
    except ImportError:
        raise ConfigurationError(
            "signing in from an AWS role needs botocore to find the role's keys: install authfi with its aws extra"
        ) from None
    return botocore.get_session()


@functools.cache
def _workload_method() -> str | None:
    """How botocore found credentials on this machine, or ``None``. Asked once a process."""
    try:
        credentials = _session().get_credentials()
    except Exception:  # no botocore, or a chain that cannot be read: nothing was detected
        return None
    return None if credentials is None else str(credentials.method)


def aws_present(env: Mapping[str, str]) -> bool:
    """Whether this is an AWS workload with a role of its own. A person's keys and profiles are not one."""
    method = _workload_method()
    if method is None:
        return False
    # Lambda hands the function's role over in the environment variables.
    return method in _WORKLOAD_METHODS or (method == "env" and "AWS_LAMBDA_FUNCTION_NAME" in env)


class AwsRole:
    """The workload's IAM role, by the standard AWS credential chain."""

    def __init__(self, env: Mapping[str, str] | None = None) -> None:
        self._env = os.environ if env is None else env
        self._held: Any = None

    def _frozen(self) -> tuple[Any, str]:
        """The current keys and the region to sign for. botocore renews the keys when they are old."""
        session: Any = None
        if self._held is None:
            session = _session()
        try:
            if self._held is None:
                self._held = (session.get_credentials(), session.get_config_variable("region"))
            credentials, configured = self._held
            keys = None if credentials is None else credentials.get_frozen_credentials()
        except Exception as error:
            self._held = None
            raise ConfigurationError(f"the AWS credential chain failed ({type(error).__name__})") from None
        if keys is None:
            self._held = None
            raise ConfigurationError(
                "no AWS credentials: run this with an IAM role (the runtime's execution role, a task or instance role)"
            )
        region = self._env.get("AWS_REGION") or self._env.get("AWS_DEFAULT_REGION") or configured or ""
        return keys, str(region)

    def prepare(self) -> None:
        """Fetch the credentials now, so that signing does no network call."""
        self._frozen()

    def evidence(self, audience: str, nonce: str, agent_id: str) -> str:
        """An ``sts:GetCallerIdentity`` request signed for this project, nonce and agent, not sent: base64url JSON."""
        keys, region = self._frozen()
        request = signed_sts_request(
            str(keys.access_key),
            str(keys.secret_key),
            str(keys.token) if keys.token else None,
            region=region,
            binding=f"{_BINDING_PREFIX}|{audience}|{nonce}|{agent_id}",
            now=time.time(),
        )
        return base64.urlsafe_b64encode(json.dumps(request).encode()).rstrip(b"=").decode()


def signed_sts_request(
    access_key: str, secret_key: str, token: str | None, *, region: str, binding: str, now: float
) -> dict[str, Any]:
    """The request the platform replays to STS, signed with SigV4. With no region it is the global endpoint."""
    if region and not _REGION.fullmatch(region):
        raise ConfigurationError(f"AWS_REGION {region!r} is not a region STS can be signed for")
    suffix = ".amazonaws.com.cn" if region.startswith("cn-") else ".amazonaws.com"
    host = f"sts.{region}{suffix}" if region else "sts.amazonaws.com"
    region = region or "us-east-1"
    date = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now))
    headers = {"content-type": STS_CONTENT_TYPE, "host": host, "x-amz-date": date, BINDING_HEADER: binding}
    if token:
        headers["x-amz-security-token"] = token
    signed = ";".join(sorted(headers))
    canonical = "\n".join(
        (
            "POST",
            "/",
            "",
            "".join(f"{name}:{headers[name]}\n" for name in sorted(headers)),
            signed,
            hashlib.sha256(STS_BODY.encode()).hexdigest(),
        )
    )
    scope = f"{date[:8]}/{region}/sts/aws4_request"
    to_sign = "\n".join(("AWS4-HMAC-SHA256", date, scope, hashlib.sha256(canonical.encode()).hexdigest()))
    key = f"AWS4{secret_key}".encode()
    for part in scope.split("/"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    headers["authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed}, Signature={signature}"
    )
    return {"method": "POST", "url": f"https://{host}/", "body": STS_BODY, "headers": headers}


def _metadata(url: str, params: Mapping[str, str] | None, timeout: float) -> httpx.Response:
    # trust_env=False: a proxy from the environment never sees a metadata call.
    with httpx.Client(trust_env=False, timeout=timeout, follow_redirects=False) as client:
        return client.get(url, params=dict(params or {}), headers=_GOOGLE_HEADERS)


@functools.cache
def google_present() -> bool:
    """Whether Google's metadata server answers. Asked once a process."""
    try:
        response = _metadata(_GOOGLE_ROOT, None, 1.0)
    except httpx.HTTPError:
        return False
    return bool(response.headers.get("Metadata-Flavor") == "Google")


def google_id_token(audience: str) -> str:
    """The attached service account's ID token for ``audience``, with its e-mail (``format=full``)."""
    try:
        response = _metadata(_GOOGLE_IDENTITY, {"audience": audience, "format": "full"}, 5.0)
    except httpx.HTTPError as error:
        raise ConfigurationError(f"Google's metadata server did not answer ({type(error).__name__})") from None
    token = response.text.strip()
    if response.status_code != 200 or response.headers.get("Metadata-Flavor") != "Google" or token.count(".") != 2:
        raise ConfigurationError(
            f"Google's metadata server gave no ID token (status {response.status_code}): run this with a service "
            "account attached"
        )
    return token
