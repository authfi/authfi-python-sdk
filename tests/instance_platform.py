"""A faithful fake of contract C3: instance sign-in on the agent surface (agent-identity #159).

The attest route reads its body strictly (a field it does not know is a 400), answers a refusal of any kind
with the same 401 (the reason is kept in ``refused`` for the test, never sent), and replies without a ``data``
wrapper. It checks what the platform checks: a challenge that works once, evidence the binding row allows (a
service-account token for the project's origin, ten minutes at most, single use by ``jti``, carrying the
``kubernetes.io`` pod claims, from a pod that is live; the bound device key; a signed ``sts:GetCallerIdentity``
request, as agent-identity's ``attest/aws.go`` checks it; or a Google ID token, as its ``gcpRule`` does), the
approved configuration, a
proof signed by the instance key, and then at the token endpoint the attestation chain's signature, the proof of
possession, and a DPoP proof by the key the attestation names. It refuses a bound token presented as Bearer.

On the routes an agent dials itself (the CIBA start, the approval request and its status read) it takes the
instance's access token as the credential, with no assertion, as agent-identity's ``instcred`` package does: the
token must be an active agent token of the tenant, sent with the DPoP scheme, and the DPoP proof must be made by the
key the token is bound to for this method and URL, with ``ath`` of the token. A refusal there is a 401 with the
DPoP challenge and no body. At the token endpoint the CIBA grant is authenticated like the mint: attestation,
proof of possession and a DPoP proof. While ``observe_window`` is open an attestation naming no version
(version 0, empty digest) is admitted, to be observed; such an instance asks no person (403).
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import jwt
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, utils

from authfi.instance import Configuration
from tests.agent_platform import CIBA, AgentPlatform
from tests.support import TENANT, form_of, json_response

ATTEST = "/apis/regional/v1/ai/agents/attest"
CHALLENGE = ATTEST + "/challenge"
CONFIG: dict[str, Any] = {"version": 7, "digest": "sha256:" + "ab" * 32}
#: The same, as the SDK takes it.
CONFIG_REF = Configuration(7, "sha256:" + "ab" * 32)
#: The members the attest route reads; any other is a 400.
ATTEST_FIELDS = {"agent_id", "evidence", "instance_key", "config", "image_digest", "proof"}
IMAGE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
#: What agent-identity says to an instance admitted only to be observed.
OBSERVE_ONLY_WORDS = (
    "this instance was admitted to be observed, with no approved version: it cannot ask a person until a version "
    "is approved"
)


def thumbprint(jwk: dict[str, Any]) -> str:
    members = ("crv", "kty", "x", "y") if jwk["kty"] == "EC" else ("crv", "kty", "x")
    canonical = json.dumps({m: jwk[m] for m in members}, sort_keys=True, separators=(",", ":"))
    return base64.urlsafe_b64encode(hashlib.sha256(canonical.encode()).digest()).rstrip(b"=").decode()


@dataclass
class InstancePlatform(AgentPlatform):
    """A project whose agent is bound to a workload."""

    binding_kind: str = "k8s"
    approved_config: dict[str, Any] = field(default_factory=lambda: dict(CONFIG))
    pod_live: bool = True
    device_jwk: dict[str, Any] | None = None
    #: The e-mail a gcp binding names.
    service_account: str = "bot@p.iam.gserviceaccount.com"
    spent_evidence: set[str] = field(default_factory=set[str])
    cluster_key: ed25519.Ed25519PrivateKey = field(default_factory=ed25519.Ed25519PrivateKey.generate)
    nonces: dict[str, float] = field(default_factory=dict[str, float])
    evidence_jtis: set[str] = field(default_factory=set[str])
    pop_jtis: set[str] = field(default_factory=set[str])
    dpop_jtis: set[str] = field(default_factory=set[str])
    attests: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    token_requests: list[httpx.Request] = field(default_factory=list[httpx.Request])
    attestation_lifetime: int = 900
    require_dpop_nonce: str | None = None
    token_lifetime: int = 900
    refused: list[str] = field(default_factory=list[str])  # the reasons, as the platform's tape would hold them
    unavailable: bool = False  # answer 503 temporarily_unavailable
    #: A person has an observation window open for the agent: an attestation naming no version is admitted.
    observe_window: bool = False
    ciba_starts: list[dict[str, str]] = field(default_factory=list[dict[str, str]])
    ciba_redeems: list[httpx.Request] = field(default_factory=list[httpx.Request])
    #: Each request an instance route accepted: it passed the token and holder check.
    instance_calls: list[httpx.Request] = field(default_factory=list[httpx.Request])
    holder_refusals: list[str] = field(default_factory=list[str])
    #: When set, the attest route answers this after recording the body, whatever the evidence says.
    attest_answer: Callable[[], httpx.Response] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.route("POST", CHALLENGE, self._challenge)
        self.route("POST", ATTEST, self._attest)
        self.route("GET", "/instance/echo", self._echo)
        self.route("POST", "/apis/regional/v1/ai/auth/backchannel-authorize", self._instance_ciba_start)
        self.route("POST", "/apis/regional/v1/ai/auth/request-approval", self._instance_request_approval)

    # --- helpers ---------------------------------------------------------------------------------

    def _ok(self, body: dict[str, Any]) -> httpx.Response:
        return json_response(body)

    def k8s_token(self, *, aud: str | None = None, ttl: int = 600, jti: str | None = None, pod: bool = True) -> str:
        now = int(time.time())
        claims: dict[str, Any] = {
            "iss": "https://oidc.eks.ap-south-1.amazonaws.com/id/ABC",
            "sub": "system:serviceaccount:agents:researcher",
            "aud": [aud or self.issuer],
            "iat": now,
            "exp": now + ttl,
            "jti": jti or str(uuid.uuid4()),
        }
        if pod:
            claims["kubernetes.io"] = {
                "namespace": "agents",
                "serviceaccount": {"name": "researcher", "uid": "sa-uid"},
                "pod": {"name": "researcher-0", "uid": "pod-uid"},
                "node": {"name": "node-1"},
            }
        return jwt.encode(claims, self.cluster_key, algorithm="EdDSA", headers={"kid": "cluster-1"})

    def refuse_with(self, reason: str, status: int = 401) -> httpx.Response:
        """Every refusal is the same answer: the route is no oracle. The reason goes on the tape."""
        self.refused.append(reason)
        if status == 400:
            return json_response({"error": "invalid_request", "error_description": "malformed JSON body"}, status=400)
        return json_response({"error": "unauthorized", "error_description": "unauthorized"}, status=401)

    # --- challenge and attest ---------------------------------------------------------------------

    def _challenge(self, _request: httpx.Request) -> httpx.Response:
        nonce = uuid.uuid4().hex
        self.nonces[nonce] = time.time()
        return self._ok({"nonce": nonce})

    def _take_nonce(self, nonce: object) -> bool:
        issued = self.nonces.pop(str(nonce), None)
        return issued is not None and time.time() - issued <= 60

    def _attest(self, request: httpx.Request) -> httpx.Response:
        try:
            body: dict[str, Any] = json.loads(request.content)
        except ValueError:
            return self.refuse_with("request_invalid", 400)
        self.attests.append(body)
        if self.attest_answer is not None:
            return self.attest_answer()
        if set(body) - ATTEST_FIELDS:
            return self.refuse_with("request_invalid", 400)
        if body.get("agent_id") != self.agent_id:
            return self.refuse_with("agent_unknown")
        key_jwk: dict[str, Any] = body.get("instance_key") or {}
        if "d" in key_jwk:
            return self.refuse_with("instance_key_invalid")
        try:
            proof = jwt.decode(
                body["proof"],
                jwt.PyJWK(key_jwk).key,
                algorithms=["EdDSA", "ES256"],
                audience=self.issuer,
                options={"verify_exp": False, "verify_iat": False},
            )
        except (jwt.PyJWTError, KeyError, ValueError):
            return self.refuse_with("proof_invalid")
        if proof.get("agent_id") != self.agent_id or not proof.get("nonce"):
            return self.refuse_with("proof_invalid")
        if not self._take_nonce(proof.get("nonce")):
            return self.refuse_with("nonce_invalid")
        evidence: dict[str, Any] = body.get("evidence") or {}
        kind: str | None = evidence.get("kind")
        if kind != self.binding_kind:
            return self.refuse_with("evidence_kind_mismatch")
        if kind == "k8s":
            problem = self._k8s(evidence)
        elif kind == "aws":
            problem = self._aws(evidence, proof["nonce"])
        elif kind == "gcp":
            problem = self._gcp(evidence)
        else:
            problem = self._device(evidence, proof["nonce"], thumbprint(key_jwk))
        if problem is not None:
            return problem
        want: dict[str, Any] = body.get("config") or {}
        approved = self.approved_config
        observing = want.get("version") == 0 and want.get("digest") == ""
        if observing:
            if not self.observe_window:
                return self.refuse_with("config_not_approved")
        elif want.get("version") != approved["version"] or str(want.get("digest", "")).removeprefix("sha256:") != str(
            approved["digest"]
        ).removeprefix("sha256:"):
            return self.refuse_with("config_not_approved")
        image = body.get("image_digest")
        if image and not IMAGE_DIGEST.fullmatch(image):
            return self.refuse_with("request_invalid", 400)
        if self.unavailable:
            self.refused.append("identity_key_unavailable")
            return json_response({"error": "temporarily_unavailable"}, status=503)
        public = {m: key_jwk[m] for m in ("kty", "crv", "x", "y", "n", "e") if m in key_jwk}
        return self._ok({"attestation": self._attestation(body, public), "expires_in": self.attestation_lifetime})

    def _k8s(self, evidence: dict[str, Any]) -> httpx.Response | None:
        try:
            claims = jwt.decode(
                evidence["token"],
                self.cluster_key.public_key(),
                algorithms=["EdDSA"],
                audience=self.issuer,
                options={"verify_iat": False},
            )
        except (jwt.PyJWTError, KeyError):
            return self.refuse_with("token_invalid")
        if claims["exp"] - claims["iat"] > 600:
            return self.refuse_with("token_lifetime_too_long")
        pod = claims.get("kubernetes.io", {})
        if not (pod.get("pod", {}).get("name") and pod.get("pod", {}).get("uid") and pod.get("node")):
            return self.refuse_with("token_not_pod_bound")
        if claims["jti"] in self.evidence_jtis:
            return self.refuse_with("token_reused")
        self.evidence_jtis.add(claims["jti"])
        if not self.pod_live:
            return self.refuse_with("pod_not_live")
        return None

    def _aws(self, evidence: dict[str, Any], nonce: str) -> httpx.Response | None:
        """The checks of agent-identity's ``checkSTSRequest`` and ``checkAWSHeaders``; STS's own answer is taken."""
        try:
            request = json.loads(base64url_decode(evidence["token"]))
            assert set(request) == {"method", "url", "body", "headers"}
            assert request["method"] == "POST" and request["body"] == "Action=GetCallerIdentity&Version=2011-06-15"
            host = re.fullmatch(
                r"https://(sts(?:\.([a-z]{2}(?:-gov)?-[a-z]+-[0-9]+))?\.amazonaws\.com(?:\.cn)?)/", request["url"]
            )
            assert host is not None
            headers: dict[str, str] = request["headers"]
            assert set(headers) <= {
                "host", "content-type", "content-length", "x-amz-date", "x-amz-security-token", "authorization",
                "x-authfi-binding",
            }  # fmt: skip
            assert headers["host"] == host[1]
            assert headers["content-type"] == "application/x-www-form-urlencoded; charset=utf-8"
            assert headers["x-authfi-binding"] == f"authfi-agent-attest/1|{self.issuer}|{nonce}|{self.agent_id}"
            found = re.fullmatch(
                r"AWS4-HMAC-SHA256 Credential=([A-Za-z0-9]{16,128})/([0-9]{8})/([a-z0-9-]+)/sts/aws4_request, "
                r"SignedHeaders=([a-z0-9;-]+), Signature=([0-9a-f]{64})",
                headers["authorization"],
            )
            assert found is not None
            assert found[2] == headers["x-amz-date"][:8] and found[3] == (host[2] or "us-east-1")
            signed = set(found[4].split(";"))
            assert {"host", "x-amz-date", "x-authfi-binding"} <= signed
            assert "x-amz-security-token" not in headers or "x-amz-security-token" in signed
        except (AssertionError, KeyError, ValueError, TypeError):
            return self.refuse_with("aws_evidence_invalid")
        if headers["authorization"] in self.spent_evidence:
            return self.refuse_with("aws_signature_reused")
        self.spent_evidence.add(headers["authorization"])
        return None

    def _gcp(self, evidence: dict[str, Any]) -> httpx.Response | None:
        token = str(evidence.get("token"))
        try:
            claims = jwt.decode(token, self.cluster_key.public_key(), algorithms=["EdDSA"], audience=self.issuer)
        except jwt.PyJWTError:
            return self.refuse_with("token_invalid")
        if claims.get("email") != self.service_account or claims.get("email_verified") is not True:
            return self.refuse_with("claim_mismatch")
        if claims["exp"] - claims["iat"] > 3600:
            return self.refuse_with("token_lifetime_too_long")
        if token in self.spent_evidence:
            return self.refuse_with("token_reused")
        self.spent_evidence.add(token)
        return None

    def _device(self, evidence: dict[str, Any], nonce: str, instance_jkt: str) -> httpx.Response | None:
        """The token is the bound device key's raw signature over the platform's message, base64url."""
        if self.device_jwk is None:
            return self.refuse_with("agent_not_bound")
        try:
            token = evidence["token"]
            signature = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))
        except (KeyError, ValueError, TypeError):
            return self.refuse_with("device_signature_invalid")
        message = f"authfi-agent-attest\n{nonce}\n{self.agent_id}\n{instance_jkt}".encode()
        public = jwt.PyJWK(self.device_jwk).key
        try:
            if isinstance(public, ed25519.Ed25519PublicKey):
                public.verify(signature, message)
            else:  # ES256 signs r and s as two 32-byte integers
                r_int, s_int = int.from_bytes(signature[:32], "big"), int.from_bytes(signature[32:], "big")
                public.verify(utils.encode_dss_signature(r_int, s_int), message, ec.ECDSA(hashes.SHA256()))
        except (InvalidSignature, ValueError, TypeError):
            return self.refuse_with("device_signature_invalid")
        return None

    def _attestation(self, body: dict[str, Any], run_jwk: dict[str, Any]) -> str:
        now = int(time.time())
        claims: dict[str, Any] = {
            "iss": f"spiffe://acme.authfi.io/ai/agent/{self.agent_id}",
            "sub": self.agent_id,
            "iat": now,
            "exp": now + self.attestation_lifetime,
            "jti": str(uuid.uuid4()),
            "cnf": {"jwk": run_jwk},
            "authfi_instance": {
                "instance_id": "inst_" + uuid.uuid4().hex,
                "workload": {"kind": body["evidence"]["kind"], "namespace": "agents", "service_account": "researcher"},
                "config": body.get("config"),
                "custody": "software",
                "environment": "np",
            },
        }
        if body.get("image_digest"):
            claims["authfi_instance"]["image_digest"] = body["image_digest"]
        if body.get("config") == {"version": 0, "digest": ""}:
            claims["authfi_instance"]["observe"] = True
        headers = {
            "typ": "oauth-client-attestation+jwt",
            "kid": self.keys.ed_kid,
            "x5c": ["agent-cert", "project-ca", "intermediate"],
        }
        return jwt.encode(claims, self.keys.ed_key, algorithm="EdDSA", headers=headers)

    # --- the token endpoint -------------------------------------------------------------------------

    def _token(self, request: httpx.Request) -> httpx.Response:
        if "oauth-client-attestation" not in request.headers:
            return super()._token(request)
        self.token_requests.append(request)
        return self._attested_token(request)

    def _attested_token(self, request: httpx.Request) -> httpx.Response:
        form = form_of(request)
        if form.get("grant_type") not in ("client_credentials", CIBA) or form.get("client_id") != self.agent_id:
            return self.refuse("invalid_client", 401)
        try:
            attestation = request.headers["oauth-client-attestation"]
            header = jwt.get_unverified_header(attestation)
            claims = jwt.decode(
                attestation, self.keys.ed_key.public_key(), algorithms=["EdDSA"], options={"verify_aud": False}
            )
        except jwt.PyJWTError:
            return self.refuse("invalid_client", 401)
        if header.get("typ") != "oauth-client-attestation+jwt" or claims["sub"] != self.agent_id:
            return self.refuse("invalid_client", 401)
        cnf_jwk = claims["cnf"]["jwk"]
        try:
            pop = jwt.decode(
                request.headers["oauth-client-attestation-pop"],
                jwt.PyJWK(cnf_jwk).key,
                algorithms=["EdDSA", "ES256"],
                audience=self.issuer,
                options={"verify_exp": False, "verify_iat": False},
            )
            pop_header = jwt.get_unverified_header(request.headers["oauth-client-attestation-pop"])
        except (jwt.PyJWTError, KeyError):
            return self.refuse("invalid_client", 401)
        if pop_header.get("typ") != "oauth-client-attestation-pop+jwt" or pop["iss"] != self.agent_id:
            return self.refuse("invalid_client", 401)
        if pop["jti"] in self.pop_jtis:
            return self.refuse("invalid_client", 401)
        self.pop_jtis.add(pop["jti"])
        refusal = self.check_dpop(request, thumbprint(cnf_jwk), access_token=None)
        if refusal is not None:
            return refusal
        instance = claims["authfi_instance"]
        observing = bool(instance.get("observe"))
        if form["grant_type"] == CIBA:
            self.ciba_redeems.append(request)
            if observing:
                return json_response(
                    {"error": "observe_only_instance", "error_description": OBSERVE_ONLY_WORDS}, status=403
                )
            return self._ciba_redeem(form, thumbprint(cnf_jwk))
        self.minted += 1
        version: dict[str, Any] = {"cfg_obs": True} if observing else {"cfg_ver": instance["config"]["version"]}
        token = self.agent_token(
            form.get("resource"),
            cnf={"jkt": thumbprint(cnf_jwk)},
            run_id=instance["instance_id"],
            authfi_config=instance.get("config"),
            exp=int(time.time()) + self.token_lifetime,
            **version,
        )
        return json_response(
            {
                "access_token": token,
                "token_type": "DPoP",
                "expires_in": self.token_lifetime,
                "scope": " ".join(self.capabilities),
            }
        )

    def check_dpop(self, request: httpx.Request, jkt: str, *, access_token: str | None) -> httpx.Response | None:
        raw = request.headers.get("dpop")
        if not raw:
            return self.refuse("invalid_dpop_proof", 400)
        try:
            header = jwt.get_unverified_header(raw)
            proof = jwt.decode(
                raw,
                jwt.PyJWK(header["jwk"]).key,
                algorithms=["EdDSA", "ES256"],
                options={"verify_exp": False, "verify_iat": False, "verify_aud": False},
            )
        except (jwt.PyJWTError, KeyError):
            return self.refuse("invalid_dpop_proof", 400)
        url = str(request.url).split("?", 1)[0]
        ok = (
            header.get("typ") == "dpop+jwt"
            and thumbprint(header["jwk"]) == jkt
            and proof.get("htm") == request.method
            and proof.get("htu") == url
            and proof["jti"] not in self.dpop_jtis
        )
        if ok and access_token is not None:
            digest = hashlib.sha256(access_token.encode()).digest()
            ok = proof.get("ath") == base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
        if not ok:
            return self.refuse("invalid_dpop_proof", 400)
        if self.require_dpop_nonce and proof.get("nonce") != self.require_dpop_nonce:
            return json_response(
                {"error": "use_dpop_nonce"}, status=400, headers={"DPoP-Nonce": self.require_dpop_nonce}
            )
        self.dpop_jtis.add(proof["jti"])
        return None

    # --- the routes an agent dials itself: the instance token is the credential --------------------------

    def _holder_refusal(self, reason: str, nonce: str | None = None) -> httpx.Response:
        """The 401 the holder check writes: the DPoP challenge, a nonce when that is the remedy, and no body."""
        self.holder_refusals.append(reason)
        headers = {"WWW-Authenticate": f'DPoP error="{reason}"'}
        if nonce:
            headers["DPoP-Nonce"] = nonce
        return httpx.Response(401, headers=headers)

    def _instance_agent(self, request: httpx.Request) -> tuple[dict[str, Any] | None, httpx.Response | None]:
        """The claims of the instance token the request carries, or the refusal; ``(None, None)`` when it has none."""
        scheme, _, raw = request.headers.get("authorization", "").partition(" ")
        if not raw:
            return None, None
        try:
            claims: dict[str, Any] = jwt.decode(
                raw, self.keys.ed_key.public_key(), algorithms=["EdDSA"], options={"verify_aud": False}
            )
        except jwt.PyJWTError:
            return None, self._holder_refusal("agent_token_invalid")
        if not str(claims.get("sub", "")).startswith("agt_") or claims.get("tenant_id") != TENANT:
            return None, self._holder_refusal("agent_token_invalid")
        jkt = str(claims.get("cnf", {}).get("jkt", ""))
        if jkt and scheme.lower() != "dpop":
            return None, self._holder_refusal("token_dpop_proof_required")
        refusal = self.check_dpop(request, jkt, access_token=raw)
        if refusal is not None:
            body: dict[str, Any] = json.loads(refusal.content)
            return None, self._holder_refusal(str(body.get("error")), refusal.headers.get("DPoP-Nonce"))
        self.instance_calls.append(request)
        return claims, None

    def _instance_ciba_start(self, request: httpx.Request) -> httpx.Response:
        claims, refusal = self._instance_agent(request)
        if refusal is not None:
            return refusal
        if claims is None:
            return self._ciba_start(request)
        form = form_of(request)
        if form.get("client_id", claims["sub"]) != claims["sub"] or "client_assertion" in form:
            return self.refuse("invalid_client", 401)
        if claims.get("cfg_obs"):
            return json_response({"error": "unauthorized_client", "error_description": OBSERVE_ONLY_WORDS}, status=403)
        self.ciba_starts.append(form)
        return json_response({"auth_req_id": "req-123", "expires_in": 300, "interval": 5})

    def _instance_request_approval(self, request: httpx.Request) -> httpx.Response:
        claims, refusal = self._instance_agent(request)
        if refusal is not None:
            return refusal
        if claims is None:
            return self._request_approval(request)
        body: dict[str, Any] = json.loads(request.content)
        if body.get("agent_id") != claims["sub"] or "client_assertion" in body:
            return self.refuse("unauthorized", 401)
        return self._approval_accepted(body)

    def _read_approval(self, request: httpx.Request) -> httpx.Response:
        claims, refusal = self._instance_agent(request)
        if refusal is not None:
            return refusal
        if claims is None:
            return super()._read_approval(request)
        self.approval_reads += 1
        if isinstance(self.approval_status, int):
            return self.refuse("forbidden", self.approval_status)
        return self._approval_answer(request)

    def _echo(self, request: httpx.Request) -> httpx.Response:
        """A resource that takes a DPoP-bound token only (C4)."""
        scheme, _, raw = request.headers.get("authorization", "").partition(" ")
        if not raw:
            return self.refuse("unauthorized", 401)
        claims = jwt.decode(raw, options={"verify_signature": False})
        if "cnf" in claims and scheme.lower() != "dpop":
            return self.refuse("token_dpop_proof_required", 401)
        refusal = self.check_dpop(request, claims.get("cnf", {}).get("jkt", ""), access_token=raw)
        return refusal or json_response({"ok": True, "sub": claims["sub"]})


def base64url_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
