"""OpenCode, through the project's ``/gateway/llm`` door, as the person who ran ``authfi login``.

::

    authfi opencode [-- ARGS]

OpenCode has no command that prints a credential, so it cannot be given ``authfi token`` the way Claude Code and
Codex are. This starts it behind the loopback model proxy instead: OpenCode is given the proxy's address and a
random key made for this run (the two variables ``authfi login`` wrote into its provider), and every model call leaves
this process with the person's own access token, renewed as it nears expiry. The proxy listens on 127.0.0.1 on a random
port, answers only a request that presents the run's key (compared in constant time), and closes when OpenCode exits, so
another program on the computer cannot borrow the person's access. The token itself never enters OpenCode's
environment or files; the key does, so a program OpenCode starts can use the access for that run.

The proxy is the one :mod:`authfi.launcher` uses: it forwards ``POST /v1/chat/completions`` and
``POST /v1/responses`` and nothing else, under a secret this process made for the run, and drops the key and any other
credential the caller sends.
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
import sys
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any, cast
from urllib.parse import urlsplit

import httpx

from authfi import _launch, _login, _setup
from authfi._model_proxy import ModelProxy
from authfi.errors import AuthFIError, ConfigurationError, GatewayTokenRefused

__all__ = ["PersonGateway", "child_environment", "command", "run"]

#: A token with less than this many seconds left is renewed before a call is sent.
MIN_VALIDITY = 30.0


class _Bearer(httpx.Auth):
    """Sends the person's current access token, to the project's origin only."""

    def __init__(self, origin: str, token: Callable[[], str]) -> None:
        self._origin = origin
        self._token = token

    async def async_auth_flow(self, request: httpx.Request) -> AsyncGenerator[httpx.Request, httpx.Response]:
        if f"{request.url.scheme}://{request.url.netloc.decode()}" != self._origin:
            raise httpx.UnsupportedProtocol("the person's token is sent to the project's own origin only")
        request.headers["Authorization"] = "Bearer " + await asyncio.to_thread(self._token)
        yield request


class PersonGateway:
    """What :class:`~authfi._model_proxy.ModelProxy` needs of a gateway, for a person's own access token.

    ``token`` returns a current access token (it may block: it is run on a worker thread).
    """

    def __init__(
        self,
        issuer: str,
        token: Callable[[], str],
        *,
        logger: logging.Logger | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        parts = urlsplit(issuer)
        self._origin = f"{parts.scheme}://{parts.netloc}"
        self.llm_url = _login.resource_for(issuer)
        self.project = SimpleNamespace(logger=logger or logging.getLogger("authfi.opencode"))
        self._client = httpx.AsyncClient(
            auth=_Bearer(self._origin, token),
            follow_redirects=False,
            timeout=httpx.Timeout(600.0, connect=15.0),
            transport=transport,
        )

    def http_client(self, module: object | None = None) -> httpx.AsyncClient:
        """The client that signs each model call with the person's token."""
        return self._client

    async def aclose(self) -> None:
        """Close the HTTP client."""
        await self._client.aclose()


def child_environment(base: Mapping[str, str], proxy_url: str, key: str) -> tuple[dict[str, str], list[str]]:
    """OpenCode's environment, and the names of the person's own variables that this one replaces."""
    given = {_setup.OPENCODE_BASE_URL_VARIABLE: proxy_url + "/v1", _setup.OPENCODE_KEY_VARIABLE: key}
    ours = {name.upper() for name in given}
    overridden = sorted(name for name in base if name.upper() in ours and base[name])
    env = {n: v for n, v in base.items() if n.upper() not in ours and not n.upper().startswith("AUTHFI_")}
    env.update(given)
    return env, overridden


async def run(
    args: Sequence[str] = (),
    *,
    runtime: _login.Runtime | None = None,
    issuer: str | None = None,
    opencode: str | None = None,
    spawn: _launch.Spawn | None = None,
    warn: Callable[[str], None] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """Run OpenCode with ``args`` through the project's ``/gateway/llm`` door; returns its exit code."""
    rt = runtime or _login.Runtime(env=os.environ, vault=_login.open_vault())
    say: Callable[[str], None] = warn or _launch.to_stderr
    binary = opencode or rt.tools().which("opencode")
    if not binary:
        raise ConfigurationError("OpenCode (`opencode`) is not on PATH: install it, then run this again")
    config = rt.config()
    project = config.canonical(_login.resolve_issuer(issuer, rt.env, config))
    _login.check_environment(rt.env, project, config)

    def token() -> str:
        return _login.access_token(rt, project, min_validity=MIN_VALIDITY)

    token()  # not signed in, or a refusal, is said before anything starts
    gateway = PersonGateway(project, token, transport=transport)
    refused: list[GatewayTokenRefused] = []
    key = secrets.token_urlsafe(32)  # the run's own API key: only a caller that holds it is served
    proxy = ModelProxy(
        cast("Any", gateway), on_refused=refused.append, on_run=lambda _run: None, api="openai", api_key=key
    )
    try:
        proxy_url = await proxy.start()
        child, overridden = child_environment(dict(rt.env), proxy_url, key)
        if overridden:
            say(f"authfi: {', '.join(overridden)} is set; OpenCode is given the AuthFI gateway's value instead")
        code = await (spawn or _launch.spawn)([binary, *args], child)
    finally:
        await proxy.aclose()
        await gateway.aclose()
    if refused:
        say(f"authfi: the gateway refused your token: {refused[0].message}; run authfi login again")
    return code


def command(args: Sequence[str]) -> int:
    """``authfi opencode``: :func:`run`, with a failure printed on stderr and exit code 1."""
    try:
        return asyncio.run(run(args))
    except AuthFIError as error:
        print(f"authfi: {error.message}", file=sys.stderr)
        return 1
