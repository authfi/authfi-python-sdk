"""How long an instance waits before it asks to be attested again after a refusal. No I/O.

A refused sign-in is held and raised again without sending a request. One that needs a person (the agent is
stopped, its configuration is not approved, the instance is observe-only) is asked again only slowly, a rate limit
waits its ``Retry-After``, and a platform that cannot answer is held for a shorter time. Attestation and every
token request of a credential follow this.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum

from authfi._protocol.http import HttpResponse
from authfi._protocol.instance import OBSERVE_ONLY_CODES
from authfi._protocol.oauth import TokenResponse, parse_token_response
from authfi._protocol.retry import parse_retry_after
from authfi.errors import AuthFIError, ConfigurationError, TransportError

__all__ = ["AttestBackoff", "AttestHold", "Kind", "SignInGate", "classify", "note_retry_after"]

#: The refusal codes that stay until a person acts. Any 401 or 403 does too.
TERMINAL_CODES = frozenset(
    {"config_not_approved", "invalid_client", "unauthorized_client", "access_denied", *OBSERVE_ONLY_CODES}
)
_NEEDS_A_PERSON = "a person has to act: the agent may be stopped, or its configuration not approved"
_RETRY_AFTER_KEY = "_retry_after"
_MAX_DOUBLINGS = 30


class Kind(Enum):
    """What a failed attestation needs before it can succeed."""

    TERMINAL = "terminal"
    RATE_LIMITED = "rate_limited"
    TRANSIENT = "transient"


@dataclass(frozen=True, slots=True)
class AttestBackoff:
    """The wait between attestation attempts after a failure: exponential, jittered, capped.

    Attributes:
        base: seconds before the second attempt; each further failure doubles it.
        max: the cap, in seconds, after a refusal that needs a person, and on a ``Retry-After``.
        unavailable_max: the cap, in seconds, after a 5xx, a network failure or another refusal.
        rng: ``(low, high)`` to a random float; the wait is its ceiling times ``rng(0.5, 1.0)``.
    """

    base: float = 5.0
    max: float = 300.0
    unavailable_max: float = 30.0
    rng: Callable[[float, float], float] = random.uniform

    def __post_init__(self) -> None:
        if self.base <= 0 or self.max < self.base or self.unavailable_max < self.base:
            raise ConfigurationError(
                "attest backoff: base is above 0, and max and unavailable_max are at least base; "
                f"got base={self.base}, max={self.max}, unavailable_max={self.unavailable_max}"
            )

    def delay(self, failures: int, cap: float) -> float:
        """The wait after ``failures`` consecutive failures, never above ``cap``."""
        ceiling = min(cap, self.base * float(2 ** min(max(failures - 1, 0), _MAX_DOUBLINGS)))
        return ceiling * self.rng(0.5, 1.0)


def classify(error: AuthFIError) -> Kind | None:
    """What kind of failure ``error`` is, or ``None`` when no request was answered to hold (a local error)."""
    status = error.status
    if status == 429:
        return Kind.RATE_LIMITED
    if status in (401, 403) or (error.code in TERMINAL_CODES and status is not None and 400 <= status < 500):
        return Kind.TERMINAL
    if status is not None and (status >= 500 or 400 <= status < 500):
        return Kind.TRANSIENT
    if status is None and isinstance(error, TransportError):
        return Kind.TRANSIENT
    return None


def note_retry_after(error: AuthFIError, seconds: float | None) -> None:
    """Remember on ``error`` the ``Retry-After`` the platform answered with."""
    if seconds is not None:
        error.__dict__[_RETRY_AFTER_KEY] = seconds


class AttestHold:
    """The refusal an instance holds, and until when. Callers serialise access; the clock is theirs."""

    def __init__(self, policy: AttestBackoff) -> None:
        self.policy = policy
        self._failures = 0
        self._until = 0.0
        self._error: AuthFIError | None = None

    def check(self, mono: float, wall: float) -> None:
        """Raise the held refusal while the wait lasts; return when an attempt is allowed."""
        error = self._error
        if error is None or mono >= self._until:
            return
        remaining = self._until - mono
        raise held_copy(error, remaining, wall + remaining)

    def failed(self, error: AuthFIError, mono: float) -> None:
        """Start or extend the wait after ``error``; an error nothing answered, or one already held, changes nothing."""
        kind = classify(error)
        if kind is None or error.__dict__.get("held"):
            return
        self._failures += 1
        cap = self.policy.max if kind is Kind.TERMINAL else self.policy.unavailable_max
        wait = self.policy.delay(self._failures, cap)
        advised = error.__dict__.get(_RETRY_AFTER_KEY)
        if isinstance(advised, int | float):
            told = min(float(advised), self.policy.max)
            wait = max(1.0, told) if kind is Kind.RATE_LIMITED else max(wait, told)
        self._until = mono + wait
        self._error = error

    def succeeded(self) -> None:
        """Forget every failure."""
        self._failures = 0
        self._until = 0.0
        self._error = None


def held_copy(error: AuthFIError, remaining: float, next_at: float) -> AuthFIError:
    """``error`` again, as the same type, saying it is the held refusal and when the next attempt is allowed."""
    again = type(error).__new__(type(error))
    again.__dict__.update(error.__dict__)
    when = datetime.fromtimestamp(next_at, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    person = f"; {_NEEDS_A_PERSON}" if classify(error) is Kind.TERMINAL else ""
    again.args = (
        f"{error.message} [held refusal: no request was sent; the next attempt is allowed in "
        f"{remaining:.0f}s, at {when}{person}]",
    )
    again.__dict__["held"] = True
    again.__dict__["retry_in"] = remaining
    return again


class SignInGate:
    """The sign-ins of one credential: a hold for each resource it asks tokens for, and whether one needs a person."""

    def __init__(self, policy: AttestBackoff) -> None:
        self.policy = policy
        self._holds: dict[str, AttestHold] = {}
        self._needs_a_person: AuthFIError | None = None

    def hold(self, resource: str | None, mono: float, wall: float) -> AttestHold:
        """The hold of ``resource``; raises its refusal while the wait lasts."""
        hold = self._holds.setdefault(resource or "", AttestHold(self.policy))
        hold.check(mono, wall)
        return hold

    def read(self, hold: AttestHold, response: HttpResponse, mono: float, wall: float) -> TokenResponse:
        """The token endpoint's answer. A refusal is held, and raised."""
        try:
            answer = parse_token_response(response, "the token endpoint")
        except AuthFIError as error:
            note_retry_after(error, parse_retry_after(response.header("Retry-After"), wall))
            hold.failed(error, mono)
            self.refused(error)
            raise
        hold.succeeded()
        self._needs_a_person = None
        return answer

    def refused(self, error: AuthFIError) -> None:
        """Note a refused sign-in, so that nothing that runs by itself signs in again before the program does."""
        if classify(error) is Kind.TERMINAL:
            self._needs_a_person = error

    def check_export(self) -> None:
        """Raise when the last sign-in was refused until a person acts: trace export never signs in again by itself."""
        error = self._needs_a_person
        if error is None:
            return
        again = type(error).__new__(type(error))
        again.__dict__.update(error.__dict__)
        again.args = (f"{error.message} [{_NEEDS_A_PERSON}; trace export does not sign in again by itself]",)
        raise again
