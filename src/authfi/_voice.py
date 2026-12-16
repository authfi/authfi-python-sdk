"""A voice session's own token: one fresh, short-lived, sender-constrained token per Realtime session.

The Realtime door ends a session when the token it was opened with expires, and a long call that shared the agent's
cached token would be cut when another caller's session aged it. A voice session therefore mints its own token for the
LLM door, holds it nowhere else, signs the upgrade with it once, and drops it when the session closes. Design:
``plans/ai-gateway/v7-sdk-voice-token.md`` in the planning repo.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast
from urllib.parse import quote

from authfi import _dpop
from authfi.errors import ConfigurationError, VoiceSessionError

if TYPE_CHECKING:
    from authfi.agents.agent import _Minted  # pyright: ignore[reportPrivateUsage]

#: The longest model name the Realtime door reads, in bytes (``maxModelParam`` in authfi-regional-mcp).
MAX_MODEL_LENGTH = 200
#: A token with less than this many seconds left is not used to open a session: the door ends it at expiry.
MIN_REMAINING = 30.0


def model_query(model: str) -> str:
    """The ``?model=`` query of the Realtime door, refusing a name the door would refuse."""
    name = model.strip()
    if len(name.encode("utf-8")) > MAX_MODEL_LENGTH:
        raise ConfigurationError(f"a voice session needs a model name of at most {MAX_MODEL_LENGTH} bytes")
    if not name or len(name) > MAX_MODEL_LENGTH or any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise ConfigurationError(f"a voice session needs a model name of 1 to {MAX_MODEL_LENGTH} printable characters")
    return "?model=" + quote(name, safe="/:")


class _SessionBase:
    """The state both flavours share: one token, one upgrade, one close."""

    def __init__(self, gateway: Any, source: Any, model: str, minted: _Minted) -> None:
        self._gateway = gateway
        self._source = source
        self._minted: _Minted | None = minted
        self._query = model_query(model)
        self._model = model.strip()
        self._clock = gateway.project.clock
        self._proofs = 0
        self._retried = False
        self._log = gateway.project.logger
        self._log.info(
            "voice session opened for model %s, token good for %ds",
            self._model,
            int(self.expires_at - self._clock.time()),
        )

    @property
    def url(self) -> str:
        """The Realtime door's WebSocket URL for this session's model."""
        return str(self._gateway.realtime_url) + self._query

    @property
    def model(self) -> str:
        """The model this session asked for."""
        return self._model

    @property
    def expires_at(self) -> float:
        """When this session's token expires (epoch seconds); the door ends the session then. ``0`` once closed."""
        return self._minted.expires_at if self._minted is not None else 0.0

    @property
    def closed(self) -> bool:
        """``True`` once :meth:`close` ran: the token is dropped and nothing can be signed with it."""
        return self._minted is None

    @property
    def bound(self) -> bool:
        """``True`` when the token is sender-constrained (DPoP); ``False`` for a Bearer token."""
        return self._minted is not None and self._minted.key is not None

    def close(self) -> None:
        """End the session on the client side: drop the token. Safe to call again."""
        if self._minted is not None:
            self._minted = None
            self._log.info("voice session for model %s closed", self._model)

    def _live(self) -> _Minted:
        minted = self._minted
        if minted is None:
            raise VoiceSessionError("voice_session_closed", "this voice session is closed; open a new one")
        if minted.expires_at - self._clock.time() < MIN_REMAINING:
            raise VoiceSessionError(
                "voice_session_expired", "this voice session's token is about to expire; call renew() for a new session"
            )
        return minted

    def _upgrade(self) -> _Minted:
        """The token for the one upgrade this session makes."""
        minted = self._live()
        if self._proofs:
            raise VoiceSessionError(
                "voice_session_spent", "this voice session already opened its socket; a reconnect is a new session"
            )
        self._proofs = 1
        return minted

    def _again(self, url: str, status: int, www_authenticate: str | None, nonce: str | None) -> _Minted | None:
        """The token for the one retry a server nonce asks for, or ``None`` when none is asked."""
        minted = self._live()
        if not self._proofs or self._retried or minted.key is None:
            return None
        if not _dpop.learn_nonce(url, status, www_authenticate, nonce):
            return None
        self._retried = True
        return minted

    def _door(self) -> str:
        return str(self._gateway.realtime_door)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self._model!r}, closed={self.closed})"


class VoiceSession(_SessionBase):
    """One Realtime session's token. Made by :meth:`authfi.Gateway.voice_session`.

    Use it as a context manager around the socket::

        with gateway.voice_session(model="openai/gpt-realtime-2.1") as session:
            ws = connect(session.url, headers=session.headers())

    The token is minted when the session is made, bound to the agent's key, never read from the cache and never
    given to another session. :meth:`headers` signs the one upgrade; a second call raises ``voice_session_spent``.
    When the door closes the socket with ``EREALTIME010`` (the token ran out), or the socket drops, call
    :meth:`renew` for a new session.
    """

    def __enter__(self) -> VoiceSession:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def headers(self) -> dict[str, str]:
        """The headers for this session's one WebSocket upgrade: ``Authorization`` and, when bound, a ``DPoP`` proof."""
        minted = self._upgrade()
        return cast("dict[str, str]", self._source.headers_with(minted, "GET", self._door()))

    def retry_headers(
        self, status: int, www_authenticate: str | None = None, nonce: str | None = None
    ) -> dict[str, str] | None:
        """The one retry a ``use_dpop_nonce`` refusal of the upgrade asks for, or ``None`` when it asks for none."""
        minted = self._again(self._door(), status, www_authenticate, nonce)
        if minted is None:
            return None
        return cast("dict[str, str]", self._source.headers_with(minted, "GET", self._door()))

    def renew(self) -> VoiceSession:
        """Close this session and open a new one for the same model, with a token of its own."""
        self.close()
        return cast("VoiceSession", self._gateway.voice_session(model=self._model))


class AsyncVoiceSession(_SessionBase):
    """:class:`VoiceSession` for asyncio code."""

    async def __aenter__(self) -> AsyncVoiceSession:
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.close()

    def headers(self) -> dict[str, str]:
        """See :meth:`VoiceSession.headers` (not awaited: the token was minted when the session was made)."""
        minted = self._upgrade()
        return cast("dict[str, str]", self._source.headers_with(minted, "GET", self._door()))

    def retry_headers(
        self, status: int, www_authenticate: str | None = None, nonce: str | None = None
    ) -> dict[str, str] | None:
        """See :meth:`VoiceSession.retry_headers`."""
        minted = self._again(self._door(), status, www_authenticate, nonce)
        if minted is None:
            return None
        return cast("dict[str, str]", self._source.headers_with(minted, "GET", self._door()))

    async def renew(self) -> AsyncVoiceSession:
        """See :meth:`VoiceSession.renew`."""
        self.close()
        return cast("AsyncVoiceSession", await self._gateway.voice_session(model=self._model))
