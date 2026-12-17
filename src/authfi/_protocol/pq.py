"""ML-DSA-44, ML-DSA-87 and composite ML-DSA-44+Ed25519 signature checks. No I/O.

The composite is RFC 10073 section 4 with the empty application context: the ML-DSA half signs
``M' = Prefix || Label || 0x00 || SHA-512(M)`` under the label as its FIPS 204 context, the
Ed25519 half signs the same ``M'``, and the signature is the two concatenated (2420 + 64 bytes).
Both halves must verify; there is no function here that checks one half.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric import ed25519, mldsa

__all__ = [
    "COMPOSITE",
    "MLDSA44",
    "MLDSA87",
    "PQ_ALGS",
    "CompositePublicKey",
    "load_composite",
    "load_mldsa44",
    "load_mldsa87",
    "supported",
    "supported_mldsa87",
    "uses_pq_key_set",
    "verify_composite",
    "verify_mldsa44",
    "verify_mldsa87",
]

MLDSA44 = "ML-DSA-44"
COMPOSITE = "ML-DSA-44-Ed25519"
PQ_ALGS = frozenset({MLDSA44, COMPOSITE})
#: ML-DSA-87 is not in ``PQ_ALGS`` on purpose: a verifier accepts it only when its caller opted in.
MLDSA87 = "ML-DSA-87"

MLDSA44_PUBLIC_BYTES = 1312
MLDSA44_SIGNATURE_BYTES = 2420
MLDSA87_PUBLIC_BYTES = 2592
MLDSA87_SIGNATURE_BYTES = 4627
ED25519_PUBLIC_BYTES = 32
ED25519_SIGNATURE_BYTES = 64
MAX_CONTEXT_BYTES = 255

_PREFIX = b"CompositeAlgorithmSignatures2025"
_LABEL = b"COMPSIG-MLDSA44-Ed25519-SHA512"


@dataclass(frozen=True, slots=True)
class CompositePublicKey:
    """The two public keys of one composite key."""

    mldsa: mldsa.MLDSA44PublicKey = field(repr=False)
    ed25519: ed25519.Ed25519PublicKey = field(repr=False)


def supported() -> bool:
    """``True`` when this process's cryptography backend can verify ML-DSA-44 (OpenSSL 3.5 or later)."""
    try:
        mldsa.MLDSA44PrivateKey.generate()
    except UnsupportedAlgorithm:
        return False
    return True


def uses_pq_key_set(alg: str) -> bool:
    """``True`` when a token of ``alg`` is verified against the post-quantum key set."""
    return alg in PQ_ALGS or alg == MLDSA87


def supported_mldsa87() -> bool:
    """``True`` when this process's cryptography backend can verify ML-DSA-87 (OpenSSL 3.5 or later)."""
    try:
        mldsa.MLDSA87PrivateKey.generate()
    except UnsupportedAlgorithm:
        return False
    return True


def load_mldsa87(raw: bytes) -> mldsa.MLDSA87PublicKey:
    """The ML-DSA-87 public key in ``raw`` (2592 bytes), or ``ValueError``."""
    if len(raw) != MLDSA87_PUBLIC_BYTES:
        raise ValueError(f"an ML-DSA-87 public key is {MLDSA87_PUBLIC_BYTES} bytes, not {len(raw)}")
    return mldsa.MLDSA87PublicKey.from_public_bytes(raw)


def verify_mldsa87(key: mldsa.MLDSA87PublicKey, signature: bytes, message: bytes) -> bool:
    """``True`` when ``signature`` is a pure ML-DSA-87 signature over ``message`` (empty context, no pre-hash)."""
    if len(signature) != MLDSA87_SIGNATURE_BYTES:
        return False
    try:
        key.verify(signature, message, b"")
    except InvalidSignature:
        return False
    return True


def load_mldsa44(raw: bytes) -> mldsa.MLDSA44PublicKey:
    """The ML-DSA-44 public key in ``raw`` (1312 bytes), or ``ValueError``."""
    if len(raw) != MLDSA44_PUBLIC_BYTES:
        raise ValueError(f"an ML-DSA-44 public key is {MLDSA44_PUBLIC_BYTES} bytes, not {len(raw)}")
    return mldsa.MLDSA44PublicKey.from_public_bytes(raw)


def load_composite(raw: bytes) -> CompositePublicKey:
    """The composite public key in ``raw`` (ML-DSA-44 key then Ed25519 key, 1344 bytes), or ``ValueError``."""
    if len(raw) != MLDSA44_PUBLIC_BYTES + ED25519_PUBLIC_BYTES:
        raise ValueError(
            f"a composite public key is {MLDSA44_PUBLIC_BYTES + ED25519_PUBLIC_BYTES} bytes, not {len(raw)}"
        )
    return CompositePublicKey(
        mldsa=load_mldsa44(raw[:MLDSA44_PUBLIC_BYTES]),
        ed25519=ed25519.Ed25519PublicKey.from_public_bytes(raw[MLDSA44_PUBLIC_BYTES:]),
    )


def verify_mldsa44(key: mldsa.MLDSA44PublicKey, signature: bytes, message: bytes, context: bytes = b"") -> bool:
    """``True`` when ``signature`` is a valid ML-DSA-44 signature over ``message`` under ``context``."""
    if len(signature) != MLDSA44_SIGNATURE_BYTES or len(context) > MAX_CONTEXT_BYTES:
        return False
    try:
        key.verify(signature, message, context)
    except InvalidSignature:
        return False
    return True


def composite_message(message: bytes, context: bytes = b"") -> bytes:
    """``M'`` of RFC 10073 section 4 for the ML-DSA-44+Ed25519 pair."""
    return b"".join([_PREFIX, _LABEL, bytes([len(context)]), context, hashlib.sha512(message).digest()])


def verify_composite(key: CompositePublicKey, signature: bytes, message: bytes, context: bytes = b"") -> bool:
    """``True`` only when both halves of ``signature`` verify over ``message``."""
    if len(signature) != MLDSA44_SIGNATURE_BYTES + ED25519_SIGNATURE_BYTES:
        return False
    mp = composite_message(message, context)
    first = verify_mldsa44(key.mldsa, signature[:MLDSA44_SIGNATURE_BYTES], mp, _LABEL)
    try:
        key.ed25519.verify(signature[MLDSA44_SIGNATURE_BYTES:], mp)
    except InvalidSignature:
        return False
    return first
