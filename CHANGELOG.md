# Changelog

All notable changes to this package. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).
Before 1.0 a minor version may break, with an entry here.

## [0.3.0] - RELEASE-DATE

### Fixed

- A LangChain prompt template is exported as framework plumbing, not as a model call.
- `authorize_action` proves the key the frozen action is bound to, so an agent with a key-bound token gets its decision.
- `ClaudeAgentIntegration` takes an agent that signs in from where it runs, as the other integrations do.
- The examples and guides sign an agent in from where it runs, with `authfi.connect()` or `InstanceAuth`.
- `agent.exchange(...)` renews the agent's own token and asks once more when it is refused with `invalid_grant`,
  so an agent released after a Stop gets a new token on its next exchange.
- An instance refused at sign-in waits longer each time, up to 5 minutes, also after a 401 and a 429. A longer
  `Retry-After` is followed, up to the same limit. The wait is shared by every credential the process makes for the same
  agent, so connecting again keeps it, and any new attestation clears it.
- While AuthFI cannot be reached, or answers that it cannot decide, or the agent's service-account token has not rotated
  yet, an agent uses the token it holds until it expires.
- `authfi.otel.register(...)` keeps one exporter for an agent that connects again: the newer credential takes the
  older one's place.

### Added

- `AUTHFI_TASK=<template>` makes an autonomous agent's run through a framework helper work under a
  task of that template: the first call asks the template's approval group and waits, and every model and tool call
  is then held to the task. One task per run, and one group member's yes for each running copy.
- The `langgraph` extra installs `langchain-anthropic`, which `LangGraphIntegration.chat_model` needs.
- An agent on a cloud runtime signs in with its cloud identity: an AWS IAM role (the `aws` extra)
  or a Google service account's ID token, found by `authfi.connect()` when there is no device key and no
  service-account token. `AUTHFI_EVIDENCE` chooses one.
- `agent.exchange(..., bind=True)` binds a token for your own API behind an AuthFI API gateway to the process's key:
  each call then carries its own DPoP proof. The token goes only to the origins named in `send_to`.


### Coding tools

- `authfi login` sets Codex up with `web_search = "disabled"` (web search runs at the model provider, outside the
  gateway) and waits up to 30 s for `authfi token`. `authfi logout` gives both settings back.

### Gateway addresses

- A request stopped by the network in front of AuthFi says so, with the reference to quote.
- A delegated token from token exchange is used until it expires: when an exchange within `refresh_skew` of its expiry
  fails, or answers a token that ends as soon, the held token serves and no second exchange is made for it.
- When AuthFI says the person's sign-in has ended, `exchange()` and the delegated token raise `ConsentExpired` and
  the token is not sent again. Any other refused exchange is tried again after 30 s.
- A token answered with `expires_in` 0 is expired. One answered with no `expires_in` lasts to its `exp`, else 60 s.
- A gateway sends each token to its own door only (`/gateway/mcp` and the trace door for the tools token,
  `/gateway/llm` for the model token), and refuses any other URL on AuthFI's origins before anything is sent.
- An answer with no error code is reported with its status, request id, `CF-Ray` and, for an error page, its first
  line with everything the request sent taken out.

### Added

- An instance holds a refused attestation instead of asking again on every call. After `config_not_approved` (or an
  observe-only refusal) the same error is raised at once, with no request, until a wait ends: 5 s, doubling with
  jitter, to 300 s. A 5xx, a network failure or another refusal waits up to 30 s; a 429 waits its `Retry-After`
  (at most 300 s). A success clears the wait, and callers that arrive together share one attempt. The held error is
  the same type and code as the original and says when the next attempt is allowed. `AttestBackoff(base, max,
  unavailable_max)` sets the waits, passed as `attest_backoff=` to `connect()`, `connect_async()` or the instance.
- `gateway.voice_session(model=...)`: one fresh, DPoP-bound token per Realtime voice session. It is minted for the LLM door when
  the session is made, never taken from or put in the token cache, signs the one upgrade, and is dropped at close;
  `renew()` opens a new session after the door ends one at the token's expiry. `VoiceSessionError` carries
  `voice_session_closed`, `voice_session_spent` and `voice_session_expired`.
- `af.verifier(..., accept_ml_dsa_87_agent_tokens=True)` also accepts agent tokens signed with the project's ML-DSA-87
  key (opt-in, off by default; the key is read by `kid` from the post-quantum key set, the signature is pure ML-DSA-87
  with the empty context). Off, behaviour is unchanged.
- Verify ML-DSA-44 and composite ML-DSA-44-Ed25519 access tokens. `af.verifier(audience, algorithms=[...])` names the
  algorithms of your API (the classical three by default); the token never chooses. Post-quantum keys are read by
  `kid` from the post-quantum key set only, a composite passes only when both halves verify, and an unreadable key set
  refuses the token (`token_keyset_unavailable`). RS256, ES256 and EdDSA verify exactly as before. Requires
  `cryptography` 48.0.1 or later (OpenSSL 3.5), now the minimum.
- Steps say what they are. Every framework's `export_steps()` now marks each span with `authfi.step.kind`
  (`agent`, `llm`, `tool`, `retriever`, `handoff`, `guardrail`, `parallel`, `sequential`, `loop`, `callback`, `state`),
  `authfi.step.name`, `authfi.step.group`, `authfi.step.summary` (built from names only), and where they apply
  `authfi.step.outcome`, `authfi.step.keys`, `authfi.loop.round`, `authfi.loop.max` and `authfi.retry.attempt`. The
  exporter holds every span to this allow-list. See [docs/frameworks/steps.md](docs/frameworks/steps.md).
- Google ADK: `adk.mark_steps(root)` (sequential, parallel and loop agents, with groups, rounds and `max_iterations`;
  callbacks and guardrails as steps with their outcome) and `adk.steps_plugin()` (state changes as steps naming the keys,
  never the values).
- LangGraph: `langgraph.mark_steps(graph)` marks fan-out groups and loops from the compiled graph.
- CrewAI, OpenAI Agents and the Claude Agent SDK: step kinds, crew process, handoffs, guardrail outcomes, hooks and
  a model request's retry attempts.
- Reasoning text stays off. With `capture_content=True` a reasoning summary leaves as the content attribute
  `gen_ai.reasoning.summary` (ADK thought parts, OpenAI Agents reasoning summaries) and AuthFI seals it.

### Changed

- **Breaking: the gateway's doors are under `/gateway`.** Tools are `<issuer>/gateway/mcp` and models
  `<issuer>/gateway/llm`. An address written by hand must follow.
- A gateway sends each token to its own door only (`/gateway/mcp` and the trace door for the tools token,
  `/gateway/llm` for the model token), and refuses any other URL on AuthFI's origins before anything is sent.
- The OpenAI Agents guardrail span no longer carries `authfi.guardrail.triggered`; its outcome is `authfi.step.outcome`.

## [0.2.0]

The first public release. Install it from GitHub as the [README](README.md#install) shows.

The SDK is rebuilt on one core that every area shares: people signing in, APIs verifying tokens,
machine clients and AI agents. See [docs/migration-0.2.md](docs/migration-0.2.md).

### Added

- `authfi login` sets up every coding tool installed on the machine in one step: Claude Code (`apiKeyHelper`, `ANTHROPIC_BASE_URL`,
  `claude mcp add`), Codex (`model_provider` with `auth.command`, `mcp_servers`) and OpenCode (provider and remote MCP
  server), each pointed at the project's `/llm` and `/mcp` with `authfi token` as its credential command and no stored
  key. `authfi logout` takes it back and restores the person's previous settings. `--tool` and `--no-setup` choose what is
  set up; `authfi opencode` starts OpenCode behind a loopback proxy that adds the signed-in person's token. It tells the
  person when no model is granted to them. See [docs/coding-tools.md](docs/coding-tools.md).
- `Gateway.realtime_url` and `Gateway.realtime_headers()` (and the async gateway's): the headers for the Realtime
  door's WebSocket upgrade, a DPoP proof for the `GET` when the token is bound to the process's key, Bearer when it is not.
- `Task.hand_over(to=<thumbprint>)` and `AgentAuth.take_over(...)` (and `AsyncAgentAuth.take_over`) give a whole task to
  another process with no key travelling: the receiver reports `run_key_thumbprint()`, the sender signs a 30-second,
  single-use key move with its run key and hands over the root and the move (`Handover`, `to_wire()` / `from_wire()`),
  and the platform renews the root for the receiver's key and stops the sender's. Each refusal is a typed
  `TakeOverRefused`: `KeyMoveRefused`, `KeyMoveSpent`, `TaskMoved`, `TaskEnded`, `TaskNotYours`, `TakeOverSlowDown`.
- Every tool call through the gateway client carries one `Idempotency-Key`: fresh for each logical call, the same on
  every attempt of it (a nonce challenge, a refused token, a server error). A test runs a whole task, a handover and a
  takeover and finds no run key in the environment, any file, any log, an error report or any byte the gateway received.
- `approval_poll` on the Claude Agent SDK, LangGraph, OpenAI Agents and Pydantic AI integrations, `ADKIntegration.await_decision`
  and `AsyncGateway.await_approval`: a held call waits for the person's decision in AuthFI, polled with the agent's
  own token, then continues. `held()`/`adopt()` resume a saved run after a restart. `authfi.langchain_hitl`
  (extra `langchain-hitl`) is LangChain's `create_agent` pause decided by AuthFI. `ApprovalUnavailable` says why an
  approval cannot be read (a revoked or suspended agent no longer reads as a project without approval status).
  `ToolRefused.why` is `approval_other_run` when a project binds approvals to the run.
- `ClaudeAgentIntegration(approval_timeout=...)`: `wait_for_decision` now has a time limit (900 seconds), and a wait that
  raises no longer escapes `can_use_tool`. Either way the call is refused for now, never run, and the approval stays
  open; a refused token still ends the run.
- A model request says where its content came from. Every model request through the gateway's HTTP clients (every adapter,
  and Claude Code's model proxy) carries `AuthFI-Input-Source: untrusted` when it holds a tool's output (a `tool_result`
  block, a `tool` or `function` message, a `function_call_output` item), text a framework labelled as an observation, or a
  block or shape the SDK does not know; ADK and the OpenAI Agents adapter, which make their own model calls, decide from
  the content they hold. A request of only what the person typed sends nothing, because the gateway reads one
  request-level header and lets code add taint, never remove it. `with authfi.untrusted_input():` marks every model
  request made inside it, for an app that fetches text into a user turn.
- A workload-bound instance can ask for a task: `request_task` and `await_task` on `InstanceAuth` and `AsyncInstanceAuth` send the
  instance's own access token as the actor (`actor_token_type` the access-token type) in place of a client assertion, which an
  instance holds no key to sign, and the task is held by the instance's own key, the one that signs the request's proof.
  Before this a bound agent, the only kind that can be registered, raised `instance_assertion` when it asked for a task.
- `authfi login`, `authfi token --resource llm` and `authfi logout` give a person Claude Code's credential for the
  project's `/llm` door (the `login` extra). The login registers a public client once per machine (RFC 7591),
  signs in with the code flow, PKCE S256 and a one-shot loopback listener (RFC 8252), and asks for `resource=<issuer>/llm`
  with `openid llm:invoke offline_access`. The refresh token lives in the operating system's credential store and
  nowhere else: with no usable store the login refuses before it contacts the project. `token --resource llm` renews under a
  cross-process lock (the refresh token rotates and its reuse ends the sign-in), keeps the access token only in the
  credential store until shortly before it expires, and on failure prints the reason on stderr and nothing on stdout.
  `logout` revokes at the revocation endpoint and deletes what is stored. Bare `authfi token` is unchanged. See
  [docs/claude-code.md](docs/claude-code.md). `ServerMetadata.registration_endpoint`, `WebApp.start_sign_in(resource=...)`
  and `WebApp.revoke()` (and their async twins) are the pieces it is built from. Only the operating system's stores
  are accepted (Keychain, Credential Locker, Secret Service, KWallet; a file backend is refused), a long refresh token
  is kept in pieces, `login` and `logout` share the renewal's lock, a renewal of unknown outcome is never repeated with
  the spent token, `token --resource llm` prints nothing when its environment would steer the token elsewhere or expose it (another base URL or provider, an unallowed proxy, a CA or TLS variable), and the
  issuer comes from the discovery document.
- `authfi claude` runs the interactive Claude Code through the AuthFI AI gateway as the agent the environment names (a person's own agent), so a team works in Claude Code with no Anthropic sign-in, subscription or key. It reuses the loopback model proxy of `authfi.claude_agent`; the environment both give Claude Code is now built in one place. Claude Code's `count_tokens`, `models` and `api/hello` calls, which the gateway's model door does not serve, are answered `404` by the proxy and sent nowhere.
- `authfi run [--format openai|anthropic] -- TOOL [ARGS]` runs any coding tool (Codex CLI, OpenCode) through the same loopback proxy: it sets `OPENAI_BASE_URL`, `OPENAI_API_BASE` and `OPENAI_API_KEY` (or the `ANTHROPIC_*` three) to the proxy and a placeholder key, overrides and names the person's own values, keeps `AUTHFI_*` away from the tool, and replaces `{base_url}` in the tool's arguments. `ModelProxy` takes `api="openai"` to forward `POST /v1/chat/completions` and `POST /v1/responses`, and answers its refusals in that API's error shape. See [docs/agents.md](docs/agents.md).
- `scripts/b3_np_check.py` runs the platform's DPoP refusals (Bearer, no proof, a replayed proof, a proof for another URL,
  method or token) against a probe project on np, each beside its admitted control. `tests/unit/test_b3_dpop_window.py`
  holds the SDK to the same rules offline: a renewal after the nonce rotated, no downgrade to Bearer after a refusal.
- A task, a person-acting token and a token for one resource name the step their agent's framework is executing.
  The framework exports its steps for the agent's credential, but a call made under the agent's task is signed with the
  task's own, so its `traceparent` was fresh and unsampled and joined no stored step. The credential made from another now
  asks through it (`link_step_owner`), after any source of its own. The registry's lock is re-entrant: a credential
  collected while it was held, in the same thread, used to wait on itself.
- A bound agent (`connect()` returning an `InstanceAuth` or `AsyncInstanceAuth`) asks a person and opens approvals with
  its own credentials and no agent key: `request_user_token` and `request_approval` present its access token with
  a DPoP proof of the instance key (method, URL and `ath`), `await_user_token` presents its attestation as the token
  request does and returns a token bound to the instance key, and the approval read works as before. An agent with a
  key signs in as it did. An instance admitted only to be observed is refused by the platform (403
  `unauthorized_client` or `observe_only_instance`); the error now says to approve a configuration version and run
  with `AUTHFI_CONFIG_VERSION` and `AUTHFI_CONFIG_DIGEST`. A wait that outlives the attestation renews it before the
  next poll.
- Observe mode: `AUTHFI_CONFIG_OBSERVE=1`, `connect(observe=True)` or `Configuration.observe()` signs an instance in
  naming no version (`version` 0, empty `digest`), for a new agent while a person has an observation window open
  for it. It is never the default: an instance that names no version and does not ask for this is still refused
  before anything is sent, and naming a version with it is a `ConfigurationError`. When the platform refuses it, the
  error says to ask a person to open an observation window for the agent in the console, or to set the version and
  digest.
- Claude Agent SDK: `options()` sets `CLAUDE_CODE_ATTRIBUTION_HEADER=0`, so Claude Code sends no `x-anthropic-billing-header` system part (its suffix changes with the first user message), and `tools=["Agent"]`, so the model is offered the agent's AuthFI tools and the sub-agent tool and none of Claude Code's other built-ins. The owner's `env` and `tools` win; see docs/frameworks.md.
- The steps name their agents in the OpenTelemetry GenAI standard: the agent behind a step or a gateway call is the
  nearest `gen_ai.agent.name` above it. LangGraph: the run of each compiled graph is an `invoke_agent` step named for
  the graph (`agent_graph(..., name=...)`; `LangGraph` when LangGraph gave it none), so a sub-agent's graph run names
  the sub-agent. Claude Agent SDK: with `export_steps`, Claude Code's trace goes through the loopback proxy, which
  says `gen_ai.agent.name` on each span: a sub-agent's type (from the `SubagentStart` hook) and the main loop's name
  (`options(agent_name=...)`, else `claude_code`).
- A gateway call names the step that made it. With `export_steps()`, every tool call, model call and cloud
  credential request carries the `traceparent` (trace id and span id) of the OpenAI Agents, LangChain, LangGraph,
  ADK or Claude Agent SDK step executing when it is made, as that step is exported to `/otlp/v1/traces`; model
  calls LiteLLM makes with its own HTTP client carry it too, and an MCP call is sent with the step in its
  `_meta.traceparent`. With no step executing and no active OpenTelemetry span, no `traceparent` is sent (it used to be a fresh
  value with the sampled flag off).
  LangSmith's OpenTelemetry bridge now makes a run's span from the run's UUID, so the id is known when the run
  starts.
- A model call that goes to the AI gateway with no DPoP proof is said once in the log: the gateway refuses such a
  call once it enforces proofs on model calls, unless the workload is caged.
  `authfi.gateway.learn_nonce_from` keeps the nonce a gateway asked for in an answer the caller cannot resend.
- CrewAI's model calls answer the gateway's DPoP nonce: the nonce is kept and the provider SDK is told to try
  again, where a nonce challenge was reported as a refused token and never learned.
- An agent's token is bound to a key it holds (DPoP, RFC 9449), and every gateway call proves it: the
  MCP tools, the models, `/otlp/v1/traces` and the cloud credential door. The server's nonce is
  answered once. `af.agent(..., dpop=False)` keeps a Bearer token for a process that cannot hold the key
  (`authfi token` does). Tokens that a person's approval or an exchange yields are bound the same way.
- `agent.task(...)`, `request_task` and `await_task`: authority for one piece of work (a mandate), asked for
  with a token exchange and `authorization_details`. The task is a credential: an adapter takes it in the
  agent's place (`LangGraphIntegration(task)`), and the gateway holds each call to it. A call the task refuses
  reaches the model with what it can still do (`ToolRefused.why`, `next_step`, `as_dict()`). A task is one
  level deep.
- `agent.cloud.credentials(account, role, duration)` for short-lived cloud credentials.

- Extras cover each framework's major version (`google-adk` 2.x, `mcp` 2.x where the framework allows it,
  `litellm` 1.x). `authfi[langchain]` installs only `langchain-core`; the Claude model is
  `authfi[langchain-anthropic]`. LangSmith is never required, and `configure_tracing()` does nothing without it.
- Instance sign-in: on a bound workload `connect()` returns an `InstanceAuth` that signs in by attestation with no key
  to keep (a projected service-account token or a device key, then challenge, attest and a DPoP-bound token with
  the `OAuth-Client-Attestation` headers), renews the attestation before it expires, and sends `Authorization: DPoP`
  with a fresh proof on every call. The agent key file stays as the labelled legacy fallback. See `authfi.instance`.
- LangSmith tracing: `authfi.otel.register()` also sets `langsmith.span.kind` and `langsmith.trace.name`, every gateway
  decision is a `tool` child span (`authfi.decision.*`, `authfi.mandate.id`), and a secret-shaped value or a
  credential-named attribute is replaced before any export, with content capture on or off (`authfi.tracing`).
- `authfi.langgraph_auth`: an `Auth()` for `langgraph.json` that verifies AuthFI tokens (JWKS, DPoP proof, delegation
  chain) and asks the project's policy engine about every thread, assistant, run, cron and store call (extra
  `langgraph-auth`).
- `authfi.a2a`: fetch and verify an A2A 1.0 agent card (JWS over RFC 8785, certificate chain to a root you trust),
  call the remote agent with this agent's DPoP-bound token, and map AuthFI decisions to task states.
- `authfi.connect()` and `connect_async()`: the credential the environment names (`AUTHFI_AGENT_ID` with a
  key, or `AUTHFI_CLIENT_ID` with `AUTHFI_CLIENT_SECRET`), with `langchain()`, `langgraph()`,
  `openai_agents()`, `claude_agent()` and `adk()` building the integrations. `client_credentials_from_env()`
  on both project clients. A machine client has a gateway of its own (`m2m.gateway()`) that every
  integration built on it shares.
- A run id on every credential (`run_id`, `start_run()`): `X-Request-Id: <run id>.<n>` on every gateway call,
  `authfi_run_id` in the metadata of LangChain and OpenAI Agents runs, `authfi.run_id` in the trace resource
  attributes of ADK and Claude Code. The `User-Agent` of a machine client's gateway calls says
  `authfi-credential/client-credentials`.
- `authfi.otel` (extra `otel`): an OTLP/HTTP exporter to `<issuer origin>/otlp/v1/traces` that authenticates
  with the credential's current token on every export, removes GenAI content unless allowed, and tags spans
  with `authfi.agent_id` and `authfi.run_id`; `export_steps()` on the LangChain, LangGraph, OpenAI Agents and
  ADK integrations, and `export_steps=True` on the Claude Agent SDK's options, wire it into each framework's
  own tracing.
- `AuthFI` and `AsyncAuthFI`: the project client, configured by its issuer alone, with discovery
  (RFC 8414 / OpenID), the key set, and one HTTP transport shared by every area.
- Timeouts on every request (connect, read, and a deadline per call), and retries only where
  repeating a request is safe; a refusal is never retried.
- `X-Request-Id`, `traceparent` and a named `User-Agent` on every request; the platform's
  request id on every error.
- `resolve_api_origin()` on both clients, for building a machine-API URL on a project with a custom domain.
- Typed errors with stable codes (`AuthFIError.code`), including the platform's token refusal
  codes.
- `Secret`, which does not print, pickle or serialise a credential.
- `TokenSource` and `AsyncTokenSource`: one interface for every credential, each refusing to be
  sent to an origin it was not made for.
- `TokenSet`, `TokenStore` and `InMemoryTokenStore` for a person's tokens, with refreshes made
  once per refresh token across threads and tasks.
- Type information (`py.typed`); the package passes `mypy --strict` and pyright in strict mode.
- `af.verifier(audience=[...])`: a strict access-token verifier for APIs. It requires `typ`
  `at+jwt`, the issuer, an audience (never AuthFI's own), `exp`, `sub` and `tenant_id`; verifies
  RS256, ES256 and EdDSA by the issuer's key; pins the tenant; and refuses a sender-constrained
  token presented as Bearer. `AccessToken` gives every token the same shape, with `Principal`.
- `MultiIssuerVerifier`, pinning each accepted issuer to its tenant.
- `af.check(...)`: a live authorization decision from the project's policy.
- `af.client_credentials(...)`: a machine client's token for one API, cached and renewed, and
  sent only to that API's origins.
- `authfi.fastapi.AuthFIBearer` and `authfi.flask.AuthFIFlask`, answering refusals as RFC 6750
  and RFC 9470 say, with the precise reason in the log only.
- `af.agent(agent_id, key)` and `af.agent_from_env()`: an AI agent on the shared core. Its own
  token (client credentials with `private_key_jwt`, at the project's token endpoint), CIBA with a
  required `binding_message`, token exchange, the action gate (`transaction_token`,
  `authorize_action`) and approvals. `AsyncAgentAuth` is its asyncio twin, on
  `httpx.AsyncClient`, never threads.
- `DelegatedToken`: a token an agent holds for a person, as a `TokenSource`. A CIBA token is
  never renewed; an exchanged one is exchanged again while the person's token lives.
- `AgentKey` for Ed25519, P-256 and RSA, signing through PyJWT; `write()` creates an owner-only
  file (POSIX mode or Windows DACL), and `from_file()` refuses one others can read.
- The `authfi` command: `keygen`, `token` and `headers`.
- `agent.gateway()`: the AuthFI gateways for any credential. `http_client()` (the token per
  request, origin-pinned, no redirects, `X-Request-Id` and `traceparent`), `read_result()` into a
  `ToolOutcome` (a union of `ToolAllowed`, `ToolRefused` and `ToolApprovalRequired`, which a `match` narrows), model base URLs, the grant a tool
  needs, and `cloud_credentials()`. A held call's text never reaches a model; a model-written
  approval id is removed.
- `authfi.langchain.LangChainIntegration` (extra `langchain`): a `ChatAnthropic` on the AI gateway
  whose token is attached per request, never a model setting LangSmith records; tracing without
  content by default; `GatewayTokenRefused` when the gateway refuses the token.
- `authfi.langgraph.LangGraphIntegration` (extra `langgraph`): the gateway's MCP tools under the
  gateway's names, through one MCP client; a refusal as the tool's error so the run carries on; a
  held call recorded in graph state and resumed through an approval node that calls `interrupt()`
  first; `agent_graph()` for a ready agent. The approval id never passes through the model.
- `Gateway.governance_of(tool)`: the agent's advisory outlook for a tool from `tools/list`.
- `authfi.openai_agents.OpenAIAgentsIntegration` (extra `openai-agents`): `configure_tracing()`
  removes the SDK's default exporter and keeps content out of spans; `model()` reaches Claude
  through the AI gateway with the agent's token and no OpenAI key; `mcp_server()` gives the
  gateway's tools, refusals the model reads, and approvals through the SDK's own approval items,
  approved only once the gateway has decided (`resolve()`).
- `AsyncGateway.mcp_client_factory()`: HTTP clients for MCP libraries, which get a refused token
  as a JSON-RPC error at once instead of waiting out their session timeout.
- `authfi.claude_agent.ClaudeAgentIntegration` (extra `claude-agent`): `options()` gives Claude Code
  model calls through a loopback proxy in your process that sends them with the agent's credential (never in
  Claude Code's environment), the gateway's tools through an MCP server in your process, approvals through
  `can_use_tool` with a permission mode that makes Claude Code ask it, and OpenTelemetry content off.
- `authfi.adk.ADKIntegration` (extra `adk`): a LiteLLM model that puts the agent's token on each
  call outside ADK's traces; ADK's `McpToolset` on the gateway with the token on every request and
  Google's mTLS client kept off it (checked against the tested ADK, loudly); refusals the model
  reads; held calls as ADK's tool confirmation; ADK span content off by default.
- `AsyncGateway.token_refused`: the gateway's refusal of the token as an MCP client last saw it.
- `af.web_app(...)`: people signing in to a server-rendered app. The code flow with PKCE S256,
  `state` and `nonce`; the callback's `iss` required (RFC 9207); the pending sign-in encrypted
  (AES-256-GCM under `state_key`, bound to the client and redirect URI, ten minutes); the ID token
  verified (discovery's algorithm, `typ`, audience and `azp`, `nonce`, `at_hash`, `max_age`, `acr`);
  `StepUpRequired` for a weaker sign-in than asked; single-flight `refresh` (callers that overlap share one request; a later caller holding the spent refresh token is refused by the server, never answered from memory); `userinfo` checked
  against the person who signed in; `sign_out` revoking the refresh token before ending the
  session; `session()`, the person's token as a `TokenSource` shared through a `TokenStore`.
  `AsyncWebApp` is its asyncio twin.

### Fixed

- `approval()`, `wait_for_approval()` and `transaction_token()` prove the token when it is bound to a key. They sent it as
  Bearer, which AuthFI refuses, so an agent could not learn that a person had decided.
- Claude Code's model calls and its tools are one run of the agent's key. The model calls went with a Bearer
  token from a helper process, so the gateway counted them on the agent's one coarse run while the tools
  (which prove the key) were on another, and the steps Claude Code exported (also sent with that Bearer token) were
  on the coarse run too. The options now point Claude Code at a loopback proxy that sends its model calls with the
  process's credential and name the gateway's run in the exported trace.
- `ClaudeAgentIntegration.options(export_steps=True)` could export nothing. Claude Code runs `otelHeadersHelper`
  at its first export, which for a short run is while it shuts down, when it gives its exporter under two
  seconds; the helper takes about a second, and a slower start (a busy machine) ran out of time with no request
  sent. Claude Code now exports every second and keeps the helper's headers for four minutes.

### Changed

- **Model calls go to the LLM door, `<issuer>/llm`.** The platform moved the AI gateway off `/mcp/v1/*`: Anthropic
  Messages, OpenAI Chat Completions and Responses are now `/llm/v1/messages`, `/llm/v1/chat/completions` and
  `/llm/v1/responses`. `gateway.model_base_url("anthropic")` is `<issuer>/llm` and `model_base_url("openai")` is
  `<issuer>/llm/v1`, so the adapters follow. A base URL you wrote by hand as `<issuer>/mcp` or `<issuer>/mcp/v1` must
  change: `<issuer>/mcp` is the tool gateway only. New: `gateway.llm_url`. The model proxy of `authfi claude` forwards
  to `/llm/v1/messages`.
- **A token is for one door.** `/mcp` refuses a token minted for `<issuer>/llm`, `/llm` refuses one minted for
  `<issuer>/mcp`. An agent, a machine client and a task hold a token for each door, cached apart (the agent's two are
  bound to the same key), and a request carries only the token of the door it goes to. A token held for a person has
  one token: a model call through it is refused before it is sent until it is given one for the door,
  `gateway.with_llm_source(token)`. A task is accepted at both doors.
- **Cloud credentials are issued by the `cloud.credentials` tool.** The HTTP door `POST /mcp/v1/cloud/credentials` is
  removed from the platform. `gateway.cloud_credentials()` sends a JSON-RPC `tools/call` of `cloud.credentials` to
  `<issuer>/mcp` (a person's approval id goes as the `_authfi_approval_id` argument), reads the handle or the hold from
  the tool result, is sent once and never retried, then redeems the secret once at
  `POST <issuer>/mcp/cloud/credentials/{credential_id}/secret`. The result is still `CloudCredentialOutcome`, and a
  refusal is still an `APIError` with its `ECLOUDCRED` code.
- Python 3.11 or later is required (was 3.8).
- The package is configured by issuer. `tenant`, `api_key`, `api_url` and `base_domain` are no
  longer how a project is named.
- HTTP goes through httpx (was `urllib`, with no timeout).

### Deprecated

- 0.1's `AuthFI(tenant, api_key, ...)`, `verify_token`, `require`, `require_role`,
  `current_user`, the 0.1 attributes, and `AgentAuthError`; 0.1's `AgentAuth(agent_id, key,
  platform_url=...)`, `AgentAuth.from_env()`, `token(audience)`, `auth_header`, `can`,
  `discovery`, `request_user_approval`, and `AgentKey`'s `key_id` and `private_pem`: each still
  works and warns
  `AuthFIDeprecationWarning`; removed at 1.0. See [docs/migration-0.2.md](docs/migration-0.2.md).

### Removed

- `register_permission`, `sync` and `auto_sync`, and `cloud_credentials` / `cloud_token` on the
  project: they called routes that do not exist. They raise `NotSupportedError` naming what
  replaces them.
- Verifying a token without an audience, or without a `kid`, and accepting a JWT that is not an
  access token. These are intended breaks; see the migration guide.
- `AgentAuth` no longer has a default project: an agent's project must be named.
- CIBA and token exchange return a `DelegatedToken`, not the token response `dict`, which put a
  person's token in a printable value.
- The single-module `authfi.py` layout. The names it exported are kept at the top level.
- A wait that runs out its own `timeout` no longer raises `OAuthError` `authorization_pending`, the
  server's word for "not decided yet": it raises `WaitTimeout` (`code == "wait_timeout"`), and a
  CIBA request that really expired raises `ConsentExpired`. An intended break.
- `send_to` on `af.agent()`, and a customer API's `resource` there: the agent sends its own token to
  AuthFI's endpoints, so it holds only a token for AuthFI. Use `agent.for_resource(resource,
  send_to=[...])` for a customer API.
