"""ML-DSA-44 and composite ML-DSA-44-Ed25519 verification, against the shared vectors."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric import ed25519, mldsa

from authfi import AsyncAuthFI, AuthFI, ConfigurationError, InvalidToken
from authfi._protocol import pq
from authfi._protocol.jwks import parse_jwks, parse_pq_jwks
from tests.support import FakeClock, Platform, json_response

VECTORS = Path(__file__).resolve().parents[1] / "fixtures" / "pq"
ISSUER = "https://vectors.authfi.test"
AUDIENCE = ["vectors-api"]
PIN = ["ES256", "ML-DSA-44", "ML-DSA-44-Ed25519"]


def load(name: str) -> Any:
    return json.loads((VECTORS / name).read_text(encoding="utf-8"))


def serve(*, classical: Any = None, pq_set: Any = None, pq_status: int = 200, extra: Any = None) -> Platform:
    """A project at the vector issuer serving the vector key sets; ``pq_set=False`` answers the PQ path with 500."""
    platform = Platform(issuer=ISSUER)
    doc = classical if classical is not None else load("jwks-classical.json")
    if extra:
        doc = {"keys": [*doc["keys"], *extra]}
    platform.route("GET", "/.well-known/jwks.json", lambda _r: json_response(doc))
    if pq_set is not False:
        pq_doc = pq_set if pq_set is not None else load("jwks-pq.json")
        platform.route("GET", "/.well-known/jwks-pq.json", lambda _r: json_response(pq_doc, status=pq_status))
    return platform


def verifier(platform: Platform, algorithms: list[str] | None = PIN, clock: FakeClock | None = None) -> Any:
    af = AuthFI(ISSUER, http_client=platform.client(), clock=clock or FakeClock())
    return af.verifier(audience=AUDIENCE, algorithms=algorithms)


def code_of(fn: Any, *args: Any) -> str:
    with pytest.raises(InvalidToken) as caught:
        fn(*args)
    code: str = caught.value.code
    return code


TOKENS = load("tokens.json")["tokens"]
EXPECTED_CODES = {
    "mldsa44_tampered_payload": "token_signature_invalid",
    "mldsa44_tampered_signature": "token_signature_invalid",
    "mldsa44_truncated_signature": "token_signature_invalid",
    "mldsa44_expired": "token_expired",
    "mldsa44_wrong_key": "token_signature_invalid",
    "mldsa44_kid_not_in_pq_jwks": "token_key_unknown",
    "mldsa44_alg_names_composite_key": "token_key_unknown",
    "mldsa44_only_in_classical_jwks": "token_keyset_unavailable",
    "composite_tampered_payload": "token_signature_invalid",
    "composite_bad_mldsa_half": "token_signature_invalid",
    "composite_bad_ed25519_half": "token_signature_invalid",
    "composite_mldsa_half_only": "token_signature_invalid",
    "composite_ed25519_half_only": "token_signature_invalid",
    "composite_halves_swapped": "token_signature_invalid",
    "composite_expired": "token_expired",
    "composite_unknown_kid": "token_key_unknown",
    "composite_against_classical_only_key": "token_key_unknown",
    "composite_pq_jwks_unavailable": "token_keyset_unavailable",
    "composite_alg_names_mldsa_key": "token_key_unknown",
    "composite_header_with_pure_signature": "token_signature_invalid",
    "mldsa44_header_with_composite_signature": "token_signature_invalid",
    "alg_none": "token_signature_invalid",
    "alg_mldsa65_not_allowed": "token_signature_invalid",
    "alg_hs256": "token_signature_invalid",
    "alg_lowercase": "token_signature_invalid",
    "alg_composite_es256_not_allowed": "token_signature_invalid",
    "composite_unknown_crit": "token_claims_invalid",
}


def platform_for(vector: dict[str, Any]) -> Platform:
    return serve(pq_set=False) if vector["jwks"] == "classical" else serve()


def test_the_vector_set_is_whole() -> None:
    assert len(TOKENS) == 30
    assert load("tokens.json")["allowed_algs"] == PIN


@pytest.mark.parametrize("vector", TOKENS, ids=[t["name"] for t in TOKENS])
def test_shared_token_vectors(vector: dict[str, Any]) -> None:
    v = verifier(platform_for(vector))
    if vector["valid"]:
        assert v.verify(vector["token"]).principal.id == "user-1"
        return
    code = code_of(v.verify, vector["token"])
    assert code == EXPECTED_CODES.get(vector["name"], code), vector["name"]
    assert vector["name"] in EXPECTED_CODES or code.startswith("token_")


@pytest.mark.parametrize("vector", TOKENS, ids=[t["name"] for t in TOKENS])
async def test_shared_token_vectors_async(vector: dict[str, Any]) -> None:
    platform = platform_for(vector)
    async with AsyncAuthFI(ISSUER, http_client=platform.async_client(), clock=FakeClock()) as af:
        v = af.verifier(audience=AUDIENCE, algorithms=PIN)
        if vector["valid"]:
            assert (await v.verify(vector["token"])).principal.id == "user-1"
            return
        with pytest.raises(InvalidToken) as caught:
            await v.verify(vector["token"])
        assert caught.value.code == EXPECTED_CODES.get(vector["name"], caught.value.code)


PINNING = load("pinning.json")


@pytest.mark.parametrize("case", PINNING["cases"], ids=[c["name"] for c in PINNING["cases"]])
def test_per_app_pinning_and_downgrade(case: dict[str, Any]) -> None:
    v = verifier(serve(extra=PINNING["extra_classical_keys"]), case["pin"])
    if case["valid"]:
        assert v.verify(case["token"]).principal.id == "user-1"
    else:
        assert code_of(v.verify, case["token"]) == "token_alg_not_allowed"


@pytest.mark.parametrize("case", PINNING["invalid_pins"], ids=[c["name"] for c in PINNING["invalid_pins"]])
def test_an_invalid_pin_is_a_configuration_error(case: dict[str, Any]) -> None:
    af = AuthFI(ISSUER, http_client=serve().client(), clock=FakeClock())
    with pytest.raises(ConfigurationError):
        af.verifier(audience=AUDIENCE, algorithms=case["pin"])


def test_a_bare_string_is_not_a_pin() -> None:
    af = AuthFI(ISSUER, http_client=serve().client(), clock=FakeClock())
    with pytest.raises(ConfigurationError):
        af.verifier(audience=AUDIENCE, algorithms="ML-DSA-44")


def token_named(name: str) -> str:
    token: str = next(t["token"] for t in TOKENS if t["name"] == name)
    return token


def test_the_default_pin_refuses_a_post_quantum_token_before_any_key_fetch() -> None:
    platform = serve()
    v = verifier(platform, None)
    assert code_of(v.verify, token_named("composite_valid")) == "token_alg_not_allowed"
    assert code_of(v.verify, token_named("mldsa44_valid")) == "token_alg_not_allowed"
    assert not platform.calls("GET", "/.well-known/jwks-pq.json")
    assert not platform.calls("GET", "/.well-known/jwks.json")


def test_a_classical_token_never_fetches_the_post_quantum_set() -> None:
    platform = serve()
    assert verifier(platform).verify(token_named("es256_valid")).principal.id == "user-1"
    assert not platform.calls("GET", "/.well-known/jwks-pq.json")


def test_a_post_quantum_token_fetches_only_the_post_quantum_set() -> None:
    platform = serve()
    verifier(platform).verify(token_named("composite_valid"))
    assert len(platform.calls("GET", "/.well-known/jwks-pq.json")) == 1
    assert not platform.calls("GET", "/.well-known/jwks.json")


def test_a_failed_post_quantum_fetch_refuses_and_is_not_cached() -> None:
    platform = serve(pq_status=500)
    v = verifier(platform)
    assert code_of(v.verify, token_named("composite_valid")) == "token_keyset_unavailable"
    assert code_of(v.verify, token_named("composite_valid")) == "token_keyset_unavailable"
    assert len(platform.calls("GET", "/.well-known/jwks-pq.json")) >= 2


def test_a_classical_token_still_verifies_while_the_post_quantum_set_is_down() -> None:
    assert verifier(serve(pq_set=False)).verify(token_named("es256_valid")).principal.id == "user-1"


def test_discovery_names_the_post_quantum_key_set() -> None:
    platform = serve(pq_set=False)
    platform.discovery["authfi_pq_jwks_uri"] = f"{ISSUER}/keys/pq.json"
    platform.route("GET", "/keys/pq.json", lambda _r: json_response(load("jwks-pq.json")))
    assert verifier(platform).verify(token_named("composite_valid")).principal.id == "user-1"
    assert platform.calls("GET", "/keys/pq.json")


def test_an_unusable_post_quantum_uri_in_discovery_refuses() -> None:
    platform = serve()
    platform.discovery["authfi_pq_jwks_uri"] = "not a url"
    assert code_of(verifier(platform).verify, token_named("composite_valid")) == "token_keyset_unavailable"


def test_an_unknown_kid_refetches_the_post_quantum_set_once_per_interval() -> None:
    clock = FakeClock()
    platform = serve()
    v = verifier(platform, clock=clock)
    v.verify(token_named("composite_valid"))
    assert code_of(v.verify, token_named("composite_unknown_kid")) == "token_key_unknown"
    after_first = len(platform.calls("GET", "/.well-known/jwks-pq.json"))
    for _ in range(5):
        code_of(v.verify, token_named("composite_unknown_kid"))
    assert len(platform.calls("GET", "/.well-known/jwks-pq.json")) == after_first
    clock.advance(31)
    code_of(v.verify, token_named("composite_unknown_kid"))
    assert len(platform.calls("GET", "/.well-known/jwks-pq.json")) == after_first + 1


def test_a_post_quantum_key_in_the_classical_set_is_ignored() -> None:
    mixed = {"keys": [*load("jwks-classical.json")["keys"], *load("jwks-pq.json")["keys"]]}
    assert len(parse_jwks(mixed, "x")) == 2
    only_pq = {"keys": [*load("jwks-pq.json")["keys"], *load("jwks-classical.json")["keys"]]}
    assert len(parse_pq_jwks(only_pq, "x")) == 2


def test_a_post_quantum_key_that_carries_priv_is_refused() -> None:
    keys = load("jwks-pq.json")["keys"]
    leaky = [{**k, "priv": "AAAA"} for k in keys]
    assert len(parse_pq_jwks({"keys": leaky}, "x")) == 0


@pytest.mark.parametrize(
    "mutate",
    [
        {"pub": "AAAA"},
        {"pub": 5},
        {"pub": "!!!"},
        {"alg": "ML-DSA-65"},
        {"kty": "OKP"},
        {"use": "enc"},
        {"kid": ""},
    ],
)
def test_a_malformed_post_quantum_key_is_left_out(mutate: dict[str, Any]) -> None:
    keys = [{**k, **mutate} for k in load("jwks-pq.json")["keys"]]
    assert len(parse_pq_jwks({"keys": keys}, "x")) == 0


def test_a_pq_key_set_that_is_not_a_jwks_document_is_refused() -> None:
    from authfi.errors import DiscoveryError

    with pytest.raises(DiscoveryError):
        parse_pq_jwks({"nope": 1}, "x")


def test_a_pq_pin_is_a_configuration_error_when_the_backend_cannot_verify(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pq, "supported", lambda: False)
    af = AuthFI(ISSUER, http_client=serve().client(), clock=FakeClock())
    with pytest.raises(ConfigurationError, match=r"OpenSSL 3\.5"):
        af.verifier(audience=AUDIENCE, algorithms=["ML-DSA-44-Ed25519"])
    assert af.verifier(audience=AUDIENCE, algorithms=["RS256"]).issuer == ISSUER


def test_a_backend_that_stops_verifying_refuses_instead_of_skipping(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_a: Any, **_k: Any) -> bool:
        raise UnsupportedAlgorithm("no ML-DSA")

    monkeypatch.setattr(pq, "verify_composite", broken)
    assert code_of(verifier(serve()).verify, token_named("composite_valid")) == "token_signature_invalid"


def test_supported_is_true_here() -> None:
    assert pq.supported()


# --- known answers -------------------------------------------------------------------------------


def b64(value: str) -> bytes:
    return base64.b64decode(value)


def test_rfc_10073_known_answer() -> None:
    kat = load("kat-rfc10073-mldsa44-ed25519.json")
    key = pq.load_composite(b64(kat["pk"]))
    m, ctx = b64(kat["m"]), b64(kat["ctx"])
    assert pq.verify_composite(key, b64(kat["s"]), m)
    assert pq.verify_composite(key, b64(kat["sWithContext"]), m, ctx)
    assert not pq.verify_composite(key, b64(kat["s"]), m, ctx)
    assert not pq.verify_composite(key, b64(kat["sWithContext"]), m)
    assert not pq.verify_composite(key, b64(kat["s"]), b"x" + m)


def test_rfc_10073_each_half_alone_is_refused() -> None:
    kat = load("kat-rfc10073-mldsa44-ed25519.json")
    key = pq.load_composite(b64(kat["pk"]))
    m, s = b64(kat["m"]), bytearray(b64(kat["s"]))
    assert pq.verify_composite(key, bytes(s), m)
    for index in (0, pq.MLDSA44_SIGNATURE_BYTES - 1, pq.MLDSA44_SIGNATURE_BYTES, len(s) - 1):
        bad = bytearray(s)
        bad[index] ^= 1
        assert not pq.verify_composite(key, bytes(bad), m)
    assert not pq.verify_composite(key, bytes(s[: pq.MLDSA44_SIGNATURE_BYTES]), m)
    assert not pq.verify_composite(key, bytes(s[pq.MLDSA44_SIGNATURE_BYTES :]), m)


def test_wycheproof_ml_dsa_44_verify() -> None:
    doc = load("kat-wycheproof-mldsa44-verify.json")
    seen = 0
    for group in doc["groups"]:
        try:
            key = pq.load_mldsa44(bytes.fromhex(group["publicKey"]))
        except ValueError:
            assert all(case["result"] == "invalid" for case in group["tests"])
            seen += len(group["tests"])
            continue
        for case in group["tests"]:
            ok = pq.verify_mldsa44(
                key, bytes.fromhex(case["sig"]), bytes.fromhex(case["msg"]), bytes.fromhex(case["ctx"])
            )
            assert ok == (case["result"] == "valid"), f"tcId {case['tcId']}: {case['comment']}"
            seen += 1
    assert seen >= 20


def test_acvp_key_generation() -> None:
    doc = load("kat-acvp-mldsa-keygen.json")
    entries = [v for v in doc["vectors"] if v["alg"] == "ML-DSA-44"]
    assert entries
    for entry in entries:
        key = mldsa.MLDSA44PrivateKey.from_seed_bytes(bytes.fromhex(entry["seed"]))
        assert key.public_key().public_bytes_raw() == bytes.fromhex(entry["pk"]), entry["tcId"]


def test_kernel_generated_vectors() -> None:
    doc = load("kat-kernel-generated.json")
    plain, comp = doc["mldsa44"], doc["composite"]
    key = mldsa.MLDSA44PrivateKey.from_seed_bytes(bytes.fromhex(plain["seed"]))
    public = bytes.fromhex(plain["public_key"])
    assert key.public_key().public_bytes_raw() == public
    loaded = pq.load_mldsa44(public)
    message = bytes.fromhex(plain["message"])
    assert pq.verify_mldsa44(loaded, bytes.fromhex(plain["signature"]), message)
    assert pq.verify_mldsa44(loaded, bytes.fromhex(plain["ctx_signature"]), message, bytes.fromhex(plain["ctx"]))
    assert not pq.verify_mldsa44(loaded, bytes.fromhex(plain["ctx_signature"]), message)
    seed = bytes.fromhex(comp["seed"])
    derived = (
        mldsa.MLDSA44PrivateKey.from_seed_bytes(seed[:32]).public_key().public_bytes_raw()
        + ed25519.Ed25519PrivateKey.from_private_bytes(seed[32:]).public_key().public_bytes_raw()
    )
    assert derived == bytes.fromhex(comp["public_key"])
    assert pq.verify_composite(
        pq.load_composite(derived), bytes.fromhex(comp["signature"]), bytes.fromhex(comp["message"])
    )


def test_key_loaders_refuse_the_wrong_length() -> None:
    with pytest.raises(ValueError, match="1312"):
        pq.load_mldsa44(b"x" * 5)
    with pytest.raises(ValueError, match="1344"):
        pq.load_composite(b"x" * 1312)
    key = pq.load_mldsa44(b64(load("kat-rfc10073-mldsa44-ed25519.json")["pk"])[:1312])
    assert not pq.verify_mldsa44(key, b"short", b"m")
    assert not pq.verify_composite(
        pq.load_composite(b64(load("kat-rfc10073-mldsa44-ed25519.json")["pk"])), b"short", b"m"
    )


def test_supported_is_false_when_the_backend_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse() -> Any:
        raise UnsupportedAlgorithm("no")

    monkeypatch.setattr(mldsa.MLDSA44PrivateKey, "generate", staticmethod(refuse))
    assert not pq.supported()


def test_the_error_log_names_no_signature_bytes(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    code_of(verifier(serve()).verify, token_named("composite_bad_ed25519_half"))
    token = token_named("composite_bad_ed25519_half")
    assert token.split(".")[2] not in caplog.text


def test_an_http_failure_type_is_an_authfi_error() -> None:
    platform = serve()
    platform.route("GET", "/.well-known/jwks-pq.json", httpx.Response(200, content=b"not json"))
    assert code_of(verifier(platform).verify, token_named("composite_valid")) == "token_keyset_unavailable"
