"""How long an instance waits before it asks to be attested again after a refusal. No I/O.

A refusal that needs a person (the agent is not active, the configuration is not approved, the instance is
observe-only) is held and raised again without sending a request, for a wait that grows up to ``max``. A platform
that cannot answer is held for a shorter time.

The wait belongs to the agent, not to one credential object: every credential of this process that signs in as the
same agent, with the same evidence and configuration, shares it. So a program that drops a refused credential and
connects again still waits, and when the wait ends one credential asks for all of them.
"""

from __future__ import annotations

import random
import threading
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum

from authfi._protocol.instance import OBSERVE_ONLY_CODES
from authfi.errors import AuthFIError, ConfigurationError, TransportError

__all__ = [
    "AttestBackoff",
    "AttestHold",
    "Kind",
    "classify",
    "evidence_used",
    "forget_holds",
    "note_retry_after",
    "shared_hold",
    "token_still_serves",
]

#: The refusal codes that stay until a person approves a configuration.
TERMINAL_CODES = frozenset({"config_not_approved", *OBSERVE_ONLY_CODES})
_RETRY_AFTER_KEY = "_retry_after"
_EVIDENCE_USED_KEY = "_evidence_used"
_MAX_DOUBLINGS = 30
#: How many agents' waits a process keeps; the oldest goes first.
_MAX_HOLDS = 1024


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
        max: the cap, in seconds, after a 401, a 429 or a refusal that needs a person, and on a ``Retry-After``.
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
    if error.code in TERMINAL_CODES and status is not None and 400 <= status < 500:
        return Kind.TERMINAL
    if status == 401:  # one answer for every refused sign-in, an agent that is not active included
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


def evidence_used(message: str) -> ConfigurationError:
    """The error for evidence that works once, was used, and has not been replaced yet."""
    error = ConfigurationError(message)
    error.__dict__[_EVIDENCE_USED_KEY] = True
    return error


def token_still_serves(error: AuthFIError) -> bool:
    """Whether a token not yet expired serves after ``error``: the platform could not answer, which refuses nobody."""
    if error.__dict__.get(_EVIDENCE_USED_KEY):
        return True
    return isinstance(error, TransportError) if error.status is None else error.status >= 500


class AttestHold:
    """The refusal an agent's credentials hold, and until when. Safe to share between threads; the clock is theirs."""

    def __init__(self, policy: AttestBackoff) -> None:
        self.policy = policy
        self._failures = 0
        self._until = 0.0
        self._error: AuthFIError | None = None
        self._round = 0  # moves with every wait given and every attempt let through after a refusal
        self._lock = threading.Lock()

    def check(self, mono: float, wall: float) -> int:
        """Raise the held refusal while the wait lasts; return the attempt's ticket when one is allowed.

        After a refusal one caller is let through, and the others hold until its answer, ``unavailable_max`` at most.
        The caller gives the ticket back to :meth:`failed`, and to :meth:`release` when the attempt is over.
        """
        with self._lock:
            error = self._error
            if error is None:
                return 0
            if mono >= self._until:
                self._until = mono + self.policy.unavailable_max
                self._round += 1
                return self._round
            remaining = self._until - mono
        raise held_copy(error, remaining, wall + remaining)

    def failed(self, error: AuthFIError, mono: float, ticket: int = 0, *, sent: bool = False) -> None:
        """Start or extend the wait after ``error``. An error already held changes nothing.

        A local error starts no wait. When it ends the one attempt let through after a refusal, and that attempt had
        ``sent`` a request, the next one waits ``base``.
        """
        if error.__dict__.get("held"):
            return
        kind = classify(error)
        with self._lock:
            if self._error is not None and not token_still_serves(self._error):
                error.__dict__.pop(_EVIDENCE_USED_KEY, None)  # the last answer was a refusal, and it stands
            asked = ticket != 0 and ticket == self._round
            if kind is None:
                if asked and sent:
                    self._until = mono + self.policy.delay(1, self.policy.base)
                    self._round += 1
                return
            if self._error is not None and not asked and mono < self._until:
                return  # sent before another caller's refusal, which already started the wait
            self._failures += 1
            cap = self.policy.unavailable_max if kind is Kind.TRANSIENT else self.policy.max
            wait = self.policy.delay(self._failures, cap)
            advised = error.__dict__.get(_RETRY_AFTER_KEY)
            if isinstance(advised, int | float):
                wait = max(wait, min(float(advised), self.policy.max))
            self._until = mono + wait
            self._round += 1
            self._error = _copy(error)  # not the error itself: its traceback keeps the credential and the request

    def release(self, ticket: int, mono: float) -> None:
        """Let another caller ask at once when the attempt of ``ticket`` ended with no answer to record."""
        with self._lock:
            if ticket != 0 and ticket == self._round:
                self._until = mono

    def succeeded(self) -> None:
        """Forget every failure."""
        with self._lock:
            self._failures = 0
            self._until = 0.0
            self._error = None


_holds: dict[Hashable, AttestHold] = {}
_holds_lock = threading.Lock()


def shared_hold(who: Hashable, policy: AttestBackoff) -> AttestHold:
    """This process's hold for ``who`` (the agent, its evidence and its configuration) under ``policy``."""
    key = (who, policy)
    with _holds_lock:
        hold = _holds.get(key)
        if hold is None:
            while len(_holds) >= _MAX_HOLDS:
                del _holds[next(iter(_holds))]
            hold = _holds[key] = AttestHold(policy)
        return hold


def forget_holds() -> None:
    """Forget every wait of this process, for tests."""
    with _holds_lock:
        _holds.clear()


def _copy(error: AuthFIError) -> AuthFIError:
    """``error`` as the same type, without its traceback, cause and context."""
    again = type(error).__new__(type(error))
    again.args = error.args
    again.__dict__.update(error.__dict__)
    return again


def held_copy(error: AuthFIError, remaining: float, next_at: float) -> AuthFIError:
    """``error`` again, as the same type, saying it is the held refusal and when the next attempt is allowed."""
    again = _copy(error)
    when = datetime.fromtimestamp(next_at, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    again.args = (
        f"{error.message} [held refusal: no request was sent; the next attempt is allowed in {remaining:.0f}s, "
        f"at {when}]",
    )
    again.__dict__["held"] = True
    again.__dict__["retry_in"] = remaining
    return again
