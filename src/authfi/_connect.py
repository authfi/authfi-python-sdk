"""``authfi.connect()``: the credential the environment names, ready to build framework integrations on."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Unpack

import httpx

from authfi.agents.agent import AgentAuth, AsyncAgentAuth
from authfi.client import AsyncAuthFI, AuthFI, AuthFIOptions
from authfi.errors import ConfigurationError
from authfi.instance import AsyncInstanceAuth, AttestBackoff, InstanceAuth, find_evidence, observe_asked
from authfi.machine import AsyncClientCredentials, ClientCredentials

if TYPE_CHECKING:
    from authfi._frameworks import FrameworkCredential

__all__ = ["connect", "connect_async"]


def _names_agent(env: Mapping[str, str]) -> bool:
    return bool(env.get("AUTHFI_AGENT_ID", "").strip())


def _names_key(env: Mapping[str, str]) -> bool:
    return bool(env.get("AUTHFI_AGENT_KEY_FILE", "").strip() or env.get("AUTHFI_AGENT_PRIVATE_KEY", "").strip())


def _no_way_in() -> ConfigurationError:
    return ConfigurationError(
        "AUTHFI_AGENT_ID is set but the agent has no way to sign in: bind its workload and run it there "
        "(a projected service-account token, a cloud role, AUTHFI_EVIDENCE, or AUTHFI_DEVICE_KEY_FILE), or, legacy, "
        "set AUTHFI_AGENT_KEY_FILE"
    )


def _legacy_key_note(project: AuthFI | AsyncAuthFI) -> None:
    project.logger.info(
        "signing in with a long-lived agent key (legacy): bind the agent's workload to sign in by instance "
        "attestation, with no key to keep"
    )


def _signs_in_as_instance(env: Mapping[str, str], observe: bool = False) -> bool:
    """Whether the environment shows an instance: evidence of where it runs, and the configuration it runs.

    Every pod has a service-account token, so evidence alone does not say the agent was set up to sign in by
    attestation: a key file named with no configuration is the legacy key, as it always was.
    """
    if find_evidence(env) is None:
        return False
    named_config = bool(env.get("AUTHFI_CONFIG_VERSION", "").strip() or env.get("AUTHFI_CONFIG_DIGEST", "").strip())
    return named_config or observe_asked(env, observe) or not _names_key(env)


def _observe_needs_an_instance() -> ConfigurationError:
    return ConfigurationError(
        "observe is for an agent that signs in as an instance (a projected service-account token, a "
        "cloud role, or AUTHFI_DEVICE_KEY_FILE); this environment does not show one"
    )


def _names_client(env: Mapping[str, str]) -> bool:
    return bool(env.get("AUTHFI_CLIENT_ID", "").strip())


def _nothing_named() -> ConfigurationError:
    return ConfigurationError(
        "no credential in the environment: set AUTHFI_AGENT_ID with AUTHFI_AGENT_KEY_FILE (an agent), or "
        "AUTHFI_CLIENT_ID with AUTHFI_CLIENT_SECRET (a machine client)"
    )


def _started(credential: FrameworkCredential, run_id: str | None) -> None:
    if run_id is not None:
        credential.start_run(run_id)


def connect(
    env: Mapping[str, str] | None = None,
    *,
    resource: str | None = None,
    run_id: str | None = None,
    observe: bool = False,
    attest_backoff: AttestBackoff | None = None,
    http_client: httpx.Client | None = None,
    **options: Unpack[AuthFIOptions],
) -> AgentAuth | ClientCredentials:
    """The credential the environment names, for blocking code.

    ``AUTHFI_ISSUER`` names the project. Then ``AUTHFI_AGENT_ID`` is an agent, which wins when both are set. It
    signs in as an instance when it shows evidence of where it runs (a projected service-account token,
    ``AUTHFI_DEVICE_KEY_FILE``, an AWS role or a Google service account; see :mod:`authfi.instance`) and the
    configuration it runs, else with
    ``AUTHFI_AGENT_KEY_FILE`` (or ``AUTHFI_AGENT_PRIVATE_KEY``), the legacy long-lived key; otherwise
    ``AUTHFI_CLIENT_ID`` with ``AUTHFI_CLIENT_SECRET`` is a machine client. A missing variable is a
    :class:`~authfi.ConfigurationError` that names it. ``run_id`` starts the run under that id.

    ``observe=True`` (or ``AUTHFI_CONFIG_OBSERVE=1``) signs an instance in naming no approved version, for a new
    agent while a person has an observation window open for it; it is never the default, and an instance that
    names no version and does not ask for this is refused.

    ``attest_backoff`` sets the wait between attestation attempts after a failure (see
    :class:`~authfi.instance.AttestBackoff`); the defaults hold a refusal for 5 s, doubling to 300 s.
    Every credential this process makes for the same agent shares the wait, so connecting again does not shorten it.

    The result carries ``langchain()``, ``langgraph()``, ``openai_agents()``, ``claude_agent()`` and
    ``adk()``, and ``.project`` to close when you are done. The frameworks that run on asyncio need
    :func:`connect_async`.
    """
    source = os.environ if env is None else env
    project = AuthFI.from_env(source, http_client=http_client, **options)
    try:
        credential: AgentAuth | ClientCredentials
        if _names_agent(source):
            if _signs_in_as_instance(source, observe):
                credential = InstanceAuth.from_environment(
                    project, source, resource=resource, observe=observe, attest_backoff=attest_backoff
                )
            elif observe_asked(source, observe):
                raise _observe_needs_an_instance()
            elif _names_key(source):
                _legacy_key_note(project)
                credential = project.agent_from_env(source, resource=resource)
            else:
                raise _no_way_in()
        elif _names_client(source):
            credential = project.client_credentials_from_env(source, resource=resource)
        else:
            raise _nothing_named()
        _started(credential, run_id)
    except BaseException:
        project.close()
        raise
    return credential


def connect_async(
    env: Mapping[str, str] | None = None,
    *,
    resource: str | None = None,
    run_id: str | None = None,
    observe: bool = False,
    attest_backoff: AttestBackoff | None = None,
    http_client: httpx.AsyncClient | None = None,
    **options: Unpack[AuthFIOptions],
) -> AsyncAgentAuth | AsyncClientCredentials:
    """:func:`connect` for asyncio code: the same environment, the asyncio credential.

    It returns at once (nothing is awaited until the credential is used), so a plain ``def`` can call it;
    close the project with ``await credential.project.aclose()``.
    """
    source = os.environ if env is None else env
    project = AsyncAuthFI.from_env(source, http_client=http_client, **options)
    credential: AsyncAgentAuth | AsyncClientCredentials
    if _names_agent(source):
        if _signs_in_as_instance(source, observe):
            credential = AsyncInstanceAuth.from_environment(
                project, source, resource=resource, observe=observe, attest_backoff=attest_backoff
            )
        elif observe_asked(source, observe):
            raise _observe_needs_an_instance()
        elif _names_key(source):
            _legacy_key_note(project)
            credential = project.agent_from_env(source, resource=resource)
        else:
            raise _no_way_in()
    elif _names_client(source):
        credential = project.client_credentials_from_env(source, resource=resource)
    else:
        raise _nothing_named()
    _started(credential, run_id)
    return credential
