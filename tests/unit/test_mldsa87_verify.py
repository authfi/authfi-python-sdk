"""ML-DSA-87 agent-token verification: opt-in, key-driven, pure signature with the empty context."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric import mldsa

from authfi import AsyncAuthFI, AuthFI, ConfigurationError, InvalidToken
from authfi._protocol import pq
from authfi._protocol.jwks import parse_pq_jwks
from tests.support import FakeClock, Platform, json_response

PQ = Path(__file__).resolve().parents[1] / "fixtures" / "pq"
ISSUER = "https://vectors.authfi.test"
AUDIENCE = ["vectors-api"]
FIX = json.loads((PQ / "mldsa87.json").read_text(encoding="utf-8"))
TOKENS: list[dict[str, Any]] = FIX["tokens"]
SHARED = json.loads((PQ / "tokens.json").read_text(encoding="utf-8"))["tokens"]
PQ_44_KEYS = json.loads((PQ / "jwks-pq.json").read_text(encoding="utf-8"))["keys"]
CLASSICAL = json.loads((PQ / "jwks-classical.json").read_text(encoding="utf-8"))

EXPECTED = {
    "mldsa87_tampered_payload": "token_signature_invalid",
    "mldsa87_tampered_signature": "token_signature_invalid",
    "mldsa87_truncated_signature": "token_signature_invalid",
    "mldsa87_extended_signature": "token_signature_invalid",
    "mldsa87_wrong_key": "token_signature_invalid",
    "mldsa87_non_empty_context": "token_signature_invalid",
    "mldsa87_prehashed": "token_signature_invalid",
    "mldsa87_unknown_kid": "token_key_unknown",
    "mldsa87_missing_kid": "token_key_unknown",
    "mldsa87_header_names_mldsa44": "token_key_unknown",
    "mldsa87_header_names_composite": "token_key_unknown",
    "mldsa87_alg_at_mldsa44_kid": "token_key_unknown",
    "mldsa87_alg_at_composite_kid": "token_key_unknown",
    "mldsa87_expired": "token_expired",
}


def b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def serve(keys: list[dict[str, Any]] | None = None, classical: Any = None) -> Platform:
    platform = Platform(issuer=ISSUER)
    platform.route("GET", "/.well-known/jwks.json", lambda _r: json_response(classical or CLASSICAL))
    doc = {"keys": [*PQ_44_KEYS, FIX["key"]] if keys is None else keys}
    platform.route("GET", "/.well-known/jwks-pq.json", lambda _r: json_response(doc))
    return platform


def verifier(platform: Platform, *, on: bool = True, algorithms: list[str] | None = None, clock: Any = None) -> Any:
    af = AuthFI(ISSUER, http_client=platform.client(), clock=clock or FakeClock())
    return af.verifier(audience=AUDIENCE, algorithms=algorithms, accept_ml_dsa_87_agent_tokens=on)


def code_of(fn: Any, *args: Any) -> str:
    with pytest.raises(InvalidToken) as caught:
        fn(*args)
    code: str = caught.value.code
    return code


def token_of(name: str) -> str:
    token: str = next(t["token"] for t in TOKENS if t["name"] == name)
    return token


def shared(name: str) -> str:
    token: str = next(t["token"] for t in SHARED if t["name"] == name)
    return token


def rewrite_header(token: str, **changes: Any) -> str:
    head, body, sig = token.split(".")
    header = json.loads(base64.urlsafe_b64decode(head + "=" * (-len(head) % 4)))
    header.update(changes)
    return ".".join([b64(json.dumps(header, separators=(",", ":")).encode()), body, sig])


def test_the_fixture_is_whole() -> None:
    assert len(TOKENS) == 15
    assert len(base64.urlsafe_b64decode(FIX["key"]["pub"] + "==")) == 2592
    assert len(token_of("mldsa87_valid").split(".")[2]) == 6170


def test_a_valid_token_verifies_when_opted_in() -> None:
    assert verifier(serve()).verify(token_of("mldsa87_valid")).principal.id == "user-1"


async def test_a_valid_token_verifies_when_opted_in_async() -> None:
    platform = serve()
    async with AsyncAuthFI(ISSUER, http_client=platform.async_client(), clock=FakeClock()) as af:
        v = af.verifier(audience=AUDIENCE, accept_ml_dsa_87_agent_tokens=True)
        assert (await v.verify(token_of("mldsa87_valid"))).principal.id == "user-1"
        with pytest.raises(InvalidToken) as caught:
            await v.verify(token_of("mldsa87_tampered_signature"))
        assert caught.value.code == "token_signature_invalid"


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_every_bad_token_is_refused_with_its_code(name: str) -> None:
    v = verifier(serve(), algorithms=["ML-DSA-44", "ML-DSA-44-Ed25519"])
    assert code_of(v.verify, token_of(name)) == EXPECTED[name]


def test_the_default_refuses_an_ml_dsa_87_token_and_never_reads_its_key() -> None:
    platform = serve()
    v = verifier(platform, on=False)
    assert code_of(v.verify, token_of("mldsa87_valid")) == "token_signature_invalid"
    assert not platform.calls("GET", "/.well-known/jwks-pq.json")
    assert not platform.calls("GET", "/.well-known/jwks.json")


def test_the_default_refuses_it_even_when_the_pin_names_every_other_post_quantum_alg() -> None:
    v = verifier(serve(), on=False, algorithms=["ML-DSA-44", "ML-DSA-44-Ed25519", "ES256"])
    assert code_of(v.verify, token_of("mldsa87_valid")) == "token_signature_invalid"


def test_an_ml_dsa_87_name_in_the_pin_is_not_a_way_to_opt_in() -> None:
    af = AuthFI(ISSUER, http_client=serve().client(), clock=FakeClock())
    with pytest.raises(ConfigurationError):
        af.verifier(audience=AUDIENCE, algorithms=["ML-DSA-87"])


def test_the_default_key_parse_drops_ml_dsa_87_keys() -> None:
    doc = {"keys": [*PQ_44_KEYS, FIX["key"]]}
    default = parse_pq_jwks(doc, "x")
    assert len(default) == 2 and default.get("pq-87") is None
    assert parse_pq_jwks(doc, "x", ml_dsa_87=True).get("pq-87") is not None


def test_opting_in_does_not_loosen_the_classical_default_or_a_44_token() -> None:
    v = verifier(serve())
    assert code_of(v.verify, shared("mldsa44_valid")) == "token_alg_not_allowed"
    assert v.verify(shared("es256_valid")).principal.id == "user-1"


def test_opting_in_keeps_the_pinned_algorithms_working() -> None:
    v = verifier(serve(), algorithms=["ML-DSA-44"])
    assert v.verify(shared("mldsa44_valid")).principal.id == "user-1"
    assert v.verify(token_of("mldsa87_valid")).principal.id == "user-1"
    assert code_of(v.verify, shared("es256_valid")) == "token_alg_not_allowed"


def test_a_44_and_a_composite_token_still_name_their_own_key() -> None:
    v = verifier(serve(), algorithms=["ML-DSA-44", "ML-DSA-44-Ed25519"])
    assert v.verify(shared("composite_valid")).principal.id == "user-1"
    assert code_of(v.verify, rewrite_header(shared("mldsa44_valid"), kid="pq-87")) == "token_key_unknown"
    assert code_of(v.verify, rewrite_header(shared("composite_valid"), kid="pq-87")) == "token_key_unknown"


def test_the_algorithm_comes_from_the_key_not_the_header() -> None:
    for alg in ("ML-DSA-44", "ML-DSA-44-Ed25519", "ES256", "RS256"):
        v = verifier(serve(), algorithms=["ML-DSA-44", "ML-DSA-44-Ed25519", "ES256", "RS256"])
        assert code_of(v.verify, rewrite_header(token_of("mldsa87_valid"), alg=alg)) in {
            "token_key_unknown",
            "token_signature_invalid",
        }


def test_a_key_that_is_not_in_the_pq_set_is_refused_and_a_classical_key_under_its_kid_is_no_fallback() -> None:
    classical_key = {**CLASSICAL["keys"][0], "kid": "pq-87"}
    platform = serve(keys=list(PQ_44_KEYS), classical={"keys": [classical_key, *CLASSICAL["keys"][1:]]})
    assert code_of(verifier(platform).verify, token_of("mldsa87_valid")) == "token_key_unknown"
    assert not platform.calls("GET", "/.well-known/jwks.json")


def test_a_wrong_length_key_is_left_out() -> None:
    short = {**FIX["key"], "pub": b64(base64.urlsafe_b64decode(FIX["key"]["pub"] + "==")[:-1])}
    from_44 = {**FIX["key"], "pub": PQ_44_KEYS[0]["pub"]}
    for bad in (short, from_44):
        assert len(parse_pq_jwks({"keys": [bad]}, "x", ml_dsa_87=True)) == 0
        assert code_of(verifier(serve(keys=[bad])).verify, token_of("mldsa87_valid")) == "token_key_unknown"


def test_an_ml_dsa_87_key_carrying_priv_or_no_kid_or_wrong_use_is_refused() -> None:
    for bad in ({**FIX["key"], "priv": "AAAA"}, {**FIX["key"], "kid": ""}, {**FIX["key"], "use": "enc"}):
        assert len(parse_pq_jwks({"keys": [bad]}, "x", ml_dsa_87=True)) == 0


def test_a_key_labelled_with_another_alg_is_not_read_as_87() -> None:
    relabelled = {**FIX["key"], "alg": "ML-DSA-44"}
    assert len(parse_pq_jwks({"keys": [relabelled]}, "x", ml_dsa_87=True)) == 0


def test_the_signature_is_pure_over_the_signing_input() -> None:
    key = mldsa.MLDSA87PrivateKey.generate()
    pub = pq.load_mldsa87(key.public_key().public_bytes_raw())
    sig = key.sign(b"m", b"")
    assert pq.verify_mldsa87(pub, sig, b"m")
    assert not pq.verify_mldsa87(pub, key.sign(b"m", b"c"), b"m")
    assert not pq.verify_mldsa87(pub, sig[:-1], b"m")
    assert not pq.verify_mldsa87(pub, sig, b"n")
    with pytest.raises(ValueError):
        pq.load_mldsa87(b"\x00" * 2591)


def test_an_unknown_kid_refetches_the_set_once_per_interval() -> None:
    clock = FakeClock()
    platform = serve()
    v = verifier(platform, clock=clock)
    v.verify(token_of("mldsa87_valid"))
    assert code_of(v.verify, token_of("mldsa87_unknown_kid")) == "token_key_unknown"
    first = len(platform.calls("GET", "/.well-known/jwks-pq.json"))
    for _ in range(4):
        code_of(v.verify, token_of("mldsa87_unknown_kid"))
    assert len(platform.calls("GET", "/.well-known/jwks-pq.json")) == first
    clock.advance(31)
    code_of(v.verify, token_of("mldsa87_unknown_kid"))
    assert len(platform.calls("GET", "/.well-known/jwks-pq.json")) == first + 1


def test_an_opted_in_and_a_default_verifier_of_one_project_do_not_share_parsed_keys() -> None:
    platform = serve()
    af = AuthFI(ISSUER, http_client=platform.client(), clock=FakeClock())
    default = af.verifier(audience=AUDIENCE, algorithms=["ML-DSA-44"])
    opted = af.verifier(audience=AUDIENCE, accept_ml_dsa_87_agent_tokens=True)
    assert opted.verify(token_of("mldsa87_valid")).principal.id == "user-1"
    assert default.verify(shared("mldsa44_valid")).principal.id == "user-1"
    assert code_of(default.verify, token_of("mldsa87_valid")) == "token_signature_invalid"
    assert opted.verify(token_of("mldsa87_valid")).principal.id == "user-1"


def test_a_failed_key_set_fetch_refuses_instead_of_skipping() -> None:
    platform = Platform(issuer=ISSUER)
    platform.route("GET", "/.well-known/jwks-pq.json", lambda _r: json_response({}, status=500))
    assert code_of(verifier(platform).verify, token_of("mldsa87_valid")) == "token_keyset_unavailable"


def test_a_runtime_without_ml_dsa_87_refuses_the_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pq, "supported_mldsa87", lambda: False)
    af = AuthFI(ISSUER, http_client=serve().client(), clock=FakeClock())
    with pytest.raises(ConfigurationError, match=r"OpenSSL 3\.5"):
        af.verifier(audience=AUDIENCE, accept_ml_dsa_87_agent_tokens=True)
    assert af.verifier(audience=AUDIENCE).issuer == ISSUER


def test_the_token_cap_still_holds() -> None:
    padded = rewrite_header(token_of("mldsa87_valid"), pad="x" * 17000)
    assert code_of(verifier(serve()).verify, padded) == "token_malformed"


def test_a_default_verifier_used_first_does_not_hide_the_87_key_from_an_opted_in_one() -> None:
    af = AuthFI(ISSUER, http_client=serve().client(), clock=FakeClock())
    default = af.verifier(audience=AUDIENCE, algorithms=["ML-DSA-44"])
    opted = af.verifier(audience=AUDIENCE, accept_ml_dsa_87_agent_tokens=True)
    assert default.verify(shared("mldsa44_valid")).principal.id == "user-1"
    assert opted.verify(token_of("mldsa87_valid")).principal.id == "user-1"


def test_a_default_verifier_never_parses_the_87_keys() -> None:
    af = AuthFI(ISSUER, http_client=serve().client(), clock=FakeClock())
    default = af.verifier(audience=AUDIENCE, algorithms=["ML-DSA-44"])
    assert default.verify(shared("mldsa44_valid")).principal.id == "user-1"
    assert af._pq_jwks.fetched_at("jwks") is not None  # pyright: ignore[reportPrivateUsage]
    assert af._pq_jwks.fetched_at("jwks-87") is None  # pyright: ignore[reportPrivateUsage]
    assert af._pq_key("pq-87") is None  # pyright: ignore[reportPrivateUsage]
