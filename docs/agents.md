# AI agents

An AuthFI agent is an OAuth client that holds its own private key. It authenticates by signing a
short assertion; the key never leaves the process, and there is no secret to leak. Its token
comes from the same token endpoint as everyone else's, and an API verifies it with the same
verifier.

## The key

```bash
authfi keygen --out /run/secrets/agent.key        # EdDSA; or --alg ES256 / PS256
```

This writes the private key to a new file that only its owner can read, and prints the public
JWK and its thumbprint. Register the public JWK on the agent in the AuthFI console; its `kid` is
the key id the agent signs with.

In code:

```python
from authfi import AgentKey

key = AgentKey.generate()                 # Ed25519; kid = its RFC 7638 thumbprint
key.write("/run/secrets/agent.key")       # exclusive create, owner-only
print(key.public_jwk())                   # what you register

key = AgentKey.from_file("/run/secrets/agent.key", kid="...")
```

| Key | Algorithm |
|---|---|
| Ed25519 | EdDSA (the default) |
| P-256 | ES256 |
| RSA 2048 to 4096 bits | PS256 (3072 bits when generated) |

`from_file` refuses a key file that others can read: a POSIX mode wider than `0600`, or on
Windows a permission that lets Everyone, Users or Authenticated Users read it. No method returns
the private key as a value; `write(path)` is the one way out.

## The agent

```python
from authfi import AuthFI

af = AuthFI.from_env()                    # AUTHFI_ISSUER
agent = af.agent("agt_...", key)          # or af.agent_from_env()

agent.token()                             # its own token, for the AuthFI gateway (<issuer>/gateway/mcp)
agent.capabilities()                      # the capability names it was granted
httpx.Client(auth=agent.httpx_auth())     # the current token on every request to AuthFI
```

The token is cached and renewed `refresh_skew` (60 s) before it expires; concurrent callers share
one request. The agent's own token is for AuthFI: `af.agent(..., resource=)` takes only AuthFI's own
resources, because the agent sends this token to AuthFI's endpoints (the action gate, approvals,
token exchange) and must never hold a token minted for another API by default. For a customer's API,
make a token source for it, naming the origins it may go to:

```python
orders = agent.for_resource("api_orders", send_to=["https://api.example.com"])
```

### The token is bound to a key (DPoP)

Nothing to write. The first time the agent asks for its token, it proves it holds a key that lives
only in this process (Ed25519, or P-256 where the runtime or the project has no Ed25519), and the
platform binds the token to that key (`cnf.jkt`, `token_type` `DPoP`). From then on every call the
agent makes to the gateway, `/gateway/mcp`, `/gateway/llm`, `/gateway/otlp/v1/traces` and the cloud credential redeem route, is
`Authorization: DPoP <token>` with a new proof for that request. A stolen token is of no use without
the key, and a replayed proof is refused.

- A project may answer with a nonce (`use_dpop_nonce`). The SDK learns it, sends the request again
  once, and keeps the nonce for the next. A server that keeps asking is not asked a third time.
- A token the platform leaves unbound (a project without DPoP) is sent as Bearer, as before.
- Only a token for AuthFI itself is bound. `agent.for_resource(...)`, the token for a customer's API, is Bearer: that
  API verifies it, and a verifier built on this SDK takes no proof.
- A machine client's token (`af.client_credentials(...)`) is **not** bound: the platform cannot bind a
  `client_credentials` token for an app, so it stays Bearer.
- `af.agent(..., dpop=False)` asks for a Bearer token. It is for a credential you hand to a process
  that cannot hold the key; `authfi token` and `authfi headers` do it for a tool's
  `apiKeyHelper` or `otelHeadersHelper`. `agent.headers(method, url)` carries a proof good for one request, so make one per request.
- The approval status read and the action gate take the agent's token as Bearer, as those routes do.

### The Realtime door

The Realtime door is a WebSocket, opened with one `GET`. Your WebSocket client opens it; the gateway client gives
it the headers for that upgrade:

```python
gateway = agent.gateway()
async with websockets.connect(gateway.realtime_url, additional_headers=gateway.realtime_headers()) as ws:
    ...
```

A token bound to the process's key goes as `Authorization: DPoP <token>` with a new `DPoP` proof for that `GET`
(the async gateway's `realtime_headers()` is awaited). A token the platform left unbound goes as Bearer, with no
proof. A proof is good once, so ask for the headers on every connect.

### A voice session's own token

A voice product opens one Realtime session per call. Ask for a session, not for headers: each session mints its own
token for the LLM door, bound to the agent's key, never shared with another call and never read from the cache.

```python
with gateway.voice_session(model="openai/gpt-realtime-2.1") as session:
    async with websockets.connect(session.url, additional_headers=session.headers()) as ws:
        ...
```

`session.headers()` signs the one upgrade; asking again raises `voice_session_spent` (`session.retry_headers(status,
www_authenticate, nonce)` gives the single retry a server nonce asks for). Leaving the `with` drops the token. The door ends
a session when its token expires (close code 1008, `EREALTIME010`); call `session.renew()` for a new session with a new
token. With the asyncio gateway, `await gateway.voice_session(...)` and `async with`.

### From the environment

| Variable | What it is |
|---|---|
| `AUTHFI_ISSUER` | Your project's address (read by `AuthFI.from_env`) |
| `AUTHFI_AGENT_ID` | The agent's id, `agt_...` |
| `AUTHFI_AGENT_KEY_FILE` | The path of its private key file. The default and the documented way. |
| `AUTHFI_AGENT_KID` | The key id, when the file is PEM |
| `AUTHFI_AGENT_PRIVATE_KEY` | The PEM itself, for a runtime with no filesystem only. Every child process inherits an environment variable, so this warns. |
| `AUTHFI_AGENT_RESOURCE` | What its own token is for, when not the AuthFI gateway |

## Acting for a person with no browser (CIBA)

A voice or chat agent asks the person on their own device, and receives a token that acts for
them:

```python
request = agent.request_user_token("priya@acme.com", binding_message="Refund order 4411")
as_priya = agent.await_user_token(request)          # waits for their decision
httpx.Client(auth=as_priya.httpx_auth())
```

- `binding_message` is required: it is what the person reads before they approve.
- The agent never sees or relays a code.
- The wait polls at the interval the project asks for. `poll_interval=` may ask for a longer wait; a
  smaller value is raised to the project's interval, and it must be finite and above zero
  (`ConfigurationError`). It raises `ConsentDenied` if they say no and
  `ConsentExpired` if the request runs out. At your own `timeout` it raises `WaitTimeout`
  (`code == "wait_timeout"`); the request stays open, and waiting on it again continues it.
- `agent.token_as_user(...)` does both steps.
- An agent bound to a workload (`authfi.connect()` on its pod or device) does this with no key: it asks with its own
  access token and a proof of its instance key, and the token you get is bound to that key. If the platform
  admitted the instance only to be observed (it names no approved version), asking is refused and the error says
  to approve a version and run with `AUTHFI_CONFIG_VERSION` and `AUTHFI_CONFIG_DIGEST`.

The token is bound to the same key as the agent's own, and `as_priya.headers(method, url)` carries
its proof. Approving an action (below) and lending an identity (this) are different things: the
person's yes to acting for them says nothing about any one action, and `scope=["mcp:cloud.credentials"]`
on the request is what lets the agent ask for cloud credentials as them.

The token's `sub` is the person and `act.sub` the agent. It is never renewed: the person's
approval was for this token. Shortly before it expires, `token()` raises `ConsentExpired`, so no
call is made with a token about to die.

## Acting for a person signed in to your app (token exchange)

```python
as_her = agent.exchange(Secret(persons_access_token))     # or her session, a TokenSource
```

The project's policy decides whether this agent may act for this person; a refusal is
`OAuthError` `access_denied`. The token is exchanged again near its expiry, while the person's own
token lives.

For an API behind an AuthFI API gateway, bind the token to the process's key, so that each call carries its own
DPoP proof:

```python
orders = agent.exchange(
    Secret(persons_access_token), resource=GATEWAY_CLIENT_ID, send_to=["https://api.example.com"], bind=True
)
url = "https://api.example.com/orders/7"
httpx.get(url, headers=orders.headers("GET", url))
```

A `DelegatedToken` is a `TokenSource`: it goes wherever the agent's own token goes. It does not
print its token and does not pickle: a checkpoint stores the person's id, never their token.

## Tasks: authority for one piece of work

A task is what a person gives an agent for one job: the tools it may use, a budget, a deadline. The
project defines the templates (`support.refund`); the agent asks for one with the person's token from an
app linked to it.

```python
with agent.task("support.refund", subject_token=persons_token, params={"order": "4411"}) as task:
    langgraph = LangGraphIntegration(task)      # the task is the credential; so is `task.gateway()`
    run_the_agent(langgraph)
```

That is the whole change to your agent: the task is a credential, like the agent's own token, and an adapter
takes it in the agent's place. The gateway holds each tool call, model call and cloud request to the task:

- a tool the task does not allow is refused `EMDT005`, a call over the budget `EMDT006`, an ended or
  expired task `EMDT004` / `EMDT003`;
- the refusal reaches the model as a tool result that says what it can still do ("Use a tool the task
  allows, or stop and tell the person what you could not do."), and `ToolRefused.why`,
  `ToolRefused.next_step` and `ToolRefused.as_dict()` give code the same answer to plan around;
- an ended task makes the gateway refuse the credential itself (HTTP 401, `GatewayTokenRefused`).

If the template needs the person's approval, `agent.task` waits for it. To show them the link yourself
and not block:

```python
started = agent.request_task("support.refund", subject_token=persons_token, params={"order": "4411"})
if isinstance(started, TaskPending):
    notify(started.approval_url)                    # the person approves on their own device
    task = agent.await_task(started, timeout=600)   # ConsentDenied, ConsentExpired or WaitTimeout
else:
    task = started
```

Nothing swaps the agent's own token for the task's behind your back, because a framework may keep a session
open from before the task (ADK and the OpenAI Agents SDK do), and a call through it would go with the agent's
wider token. So the task is passed in, and the adapter's sessions are made with it. Leaving the `with` forgets
the credential.

A task is one level deep, and nothing raises it. Inside a task `agent.task(...)` is refused
(`ConfigurationError`, `code == "task_nested"`), and no refusal offers a way to ask for more: only a
person gives a task. Its credential goes only to AuthFI's origins, does not print and does not
pickle. `ClaudeAgentIntegration` does not take a task: Claude Code's own model calls go through a proxy that sends
the agent's credential, not the task's.

### Handing a task to another process

One process holds a task at a time, under its run key. The run key is made once in the process, kept in memory,
and never written to a file, logged, put in an environment variable or sent: only its public thumbprint and the
proofs it signs leave. A forked child makes its own.

To give the whole task to another process, the receiver says which key it holds, the sender signs a move to that
key, and the platform renews the task's root for the receiver's key. No private key travels.

```python
# Receiving process
to = agent.run_key_thumbprint()          # a string; send it to the process that holds the task

# Sending process
handover = task.hand_over(to=to)         # a Handover: the root and a key move signed by this process's run key
channel.send(handover.to_wire())         # JSON text; it is a credential, so send it privately and do not log it

# Receiving process, within 30 seconds of the hand over
task = agent.take_over(channel.receive())      # a Handover, or its to_wire() text
```

- `hand_over` closes the task in the sender. From then on the sender's own calls raise `ConfigurationError`
  (`code == "task_closed"`), and once the receiver has taken the task the platform refuses the sender's root
  although it has life left. A move is good once and for 30 seconds: a second hand over needs a task the sender
  still holds.
- The `Handover` holds a root that is bound to the sender's key and a move that names the receiver's key. Neither
  is a private key, and neither is any use to a process whose run key is not the one named. `repr()` and pickling
  do not show or take them.
- `take_over` is refused before it is sent when the handover was made for another key (`ConfigurationError`,
  `code == "handover_for_another_key"`) or its move has run out. A task is one level deep: `take_over` inside a
  task is refused as `agent.task` is.
- The same methods exist on `AsyncAgentAuth` (`await agent.run_key_thumbprint()`, `await agent.take_over(...)`);
  `hand_over` does no I/O and is a plain call on `AsyncTask` too.

The platform's refusals are typed. Each is a `TakeOverRefused` (an `OAuthError`, `code == "invalid_grant"` unless
noted) with the platform's reason in `description`:

| Error | The platform said |
|---|---|
| `KeyMoveRefused` | the move is not signed by the key that holds the task, is for another task or another key, has expired or lives longer than a minute, or is unreadable |
| `KeyMoveSpent` | the move has already been used |
| `TaskMoved` | the root belongs to a key that no longer holds the task, another key took it first, or this key already holds it |
| `TaskEnded` | the task is not active, or cannot be taken over now |
| `TaskNotYours` | there is no such task for this agent, or the root is not one this agent may renew |
| `TakeOverSlowDown` (`code == "slow_down"`) | a move of this task is already asked for, or too many were asked this hour |
| `TemporarilyUnavailable` | the platform could not check the root or move the task now; ask again |
| `TakeOverRefused` | any other refusal of a takeover, such as an approval used twice |

### One idempotency key per tool call

Every `tools/call` the gateway client sends carries an `Idempotency-Key` (a UUIDv7): a fresh one for each logical
call, and the same one on every attempt of it, whether the attempt is sent again after a DPoP nonce challenge, a
refused token or a server error. A call is named by its MCP session, its JSON-RPC id, its tool and its arguments;
once the platform has answered it, a later call that looks the same is a new call with a new key. A key you set on
the request yourself is kept. The gateway uses the key to run a spending call once.

## Cloud credentials, just in time

```python
outcome = agent.cloud.credentials("prod", "deployer", 300)     # account, role, seconds (1 to 900)
if outcome.kind == "approval_required":
    ...                                                        # once a person has decided:
    outcome = agent.cloud.credentials("prod", "deployer", 300, approval_id=outcome.approval_id)
credential = outcome.credential        # access_key_id, secret_access_key (a Secret), expires_at
```

The credentials are short-lived. The SDK issues the handle with a `tools/call` of `cloud.credentials` on
`<issuer>/gateway/mcp` (sent once, never retried) and redeems its secret once at
`POST <issuer>/gateway/mcp/cloud/credentials/{credential_id}/secret`. `task.cloud.credentials(...)` holds the request to a task. A role the agent is not granted raises `APIError` (`ECLOUDCRED003`). An agent that speaks MCP also
sees this as the gateway's `cloud__credentials` tool, and a held request surfaces as any held tool call
does. A tool result goes to the model: when it should not read the secret, take it from `agent.cloud` in
your own code.

## The action gate

For a high-risk action, freeze it, then ask the gate:

```python
txn = agent.transaction_token("refund", resource="order:4411", context={"amount": 120})
decision = agent.authorize_action(txn)     # allow, deny or approval_required
```

The transaction token lives 60 seconds, and the gate refuses it for any other action, resource or
context. Constraints are checked before it is made, so an action over a limit never gets one.

## Approvals

A person approves one action; no token results:

```python
approval = agent.request_approval("refund order 4411", context={"amount": 120})
approval = agent.wait_for_approval(approval.approval_id)
if approval.status == "approved": ...
```

A bound agent opens and reads approvals with its own access token and a proof of its instance key, as above.

`wait_for_approval(approval_id, timeout=300, poll_interval=3)` returns the approval whatever the
person decided (`approved`, `denied` or `expired`). At your `timeout` it raises `WaitTimeout`, whose
`pending_id` is the approval's id; the approval stays open, and waiting on it again continues.

## In asyncio code

`AsyncAuthFI(...).agent(...)` gives an `AsyncAgentAuth` with the same methods as coroutines; its
delegated tokens are `AsyncDelegatedToken`. Cancel the task to stop a wait.

## The command line

| Command | What it prints |
|---|---|
| `authfi keygen --out PATH [--alg ...] [--kid ...]` | the public JWK and its thumbprint |
| `authfi token` | the agent's current token |
| `authfi headers` | `{"Authorization": "Bearer ..."}` as JSON, with `X-Request-Id` from `AUTHFI_RUN_ID` |
| `authfi claude [--model M] [--small-model M] [-- ARGS]` | runs Claude Code, its model calls through the AI gateway as this agent |
| `authfi run [--format openai\|anthropic] -- TOOL [ARGS]` | runs any coding tool (Codex CLI, OpenCode, ...) the same way |

`token` and `headers` read the environment above. A failure prints nothing on standard output and
exits 1, so a tool that runs them never mistakes an error for a credential.

`authfi claude` runs the interactive Claude Code as the agent the environment names: typically a person's own
personal-assistant agent bound to their device. Claude Code's model calls go to a loopback proxy in this process, which
sends them to the project's AI gateway with the agent's credential, so no Anthropic sign-in, subscription or API key is
used. A person's own `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` or `ANTHROPIC_BASE_URL` is overridden and named; the
`AUTHFI_*` variables are not given to Claude Code; its non-essential traffic is off. `--model` is the session's first
model (`/model` switches among what the gateway serves), `--small-model` the one Claude Code uses for its own
background work; both default to `claude-haiku-5-5`.

Claude Code also asks for `POST /v1/messages/count_tokens`, `GET /v1/models` (when its gateway model discovery is on)
and `HEAD /api/hello`. The proxy answers each `404` itself and sends nothing on; Claude Code then estimates token
counts and keeps its own model list. Claude Code runs the key helper `echo authfi-loopback` from `--settings`; it sends
that value in `Authorization` and `x-api-key`, and the proxy drops both.

### Other coding tools: `authfi run`

`authfi run [--format openai|anthropic] -- TOOL [ARGS]` starts the same loopback proxy and runs `TOOL` with the
variables its model SDK reads, set to the proxy and a placeholder key. Every call leaves with the agent's credential
for the AI gateway. `--format` is the API the tool speaks: `openai` (the default) forwards `POST /v1/chat/completions`
and `POST /v1/responses`; `anthropic` forwards `POST /v1/messages`. Anything else the tool asks for is answered `404` in
that API's error shape and sent nowhere.

| format | variables set for the tool |
|---|---|
| `openai` | `OPENAI_BASE_URL` and `OPENAI_API_BASE` (`http://127.0.0.1:PORT/SECRET/v1`), `OPENAI_API_KEY` (a placeholder) |
| `anthropic` | `ANTHROPIC_BASE_URL` (`http://127.0.0.1:PORT/SECRET`), `ANTHROPIC_API_KEY` (a placeholder), `ANTHROPIC_AUTH_TOKEN` (empty) |

A person's own value of any of these is overridden and named on stderr, and `AUTHFI_*` is not passed to the tool. A tool
that takes its base URL from a configuration file rather than the environment can be given it on the command line:
`{base_url}` in an argument is replaced by the value `OPENAI_BASE_URL` (or `ANTHROPIC_BASE_URL`) has. The port and
secret are new for every launch, so each launch is also its own run key, and its own run at the gateway.

**Codex CLI** reads the base URL of its built-in OpenAI provider from the `openai_base_url` key of `config.toml`, which
the command line can set with `-c`, and the key from the variable a provider's `env_key` names:

```
authfi run -- codex -c 'openai_base_url="{base_url}"'
```

**OpenCode** takes a provider's base URL and key variable from the provider block of its configuration, as its
provider documentation describes for an OpenAI-compatible endpoint, and replaces `{env:NAME}` in that file by the
environment's value. Set the block's base URL to `{env:OPENAI_BASE_URL}` and its key variable to `OPENAI_API_KEY`, then
run `authfi run -- opencode`. The block is written once and serves every launch. The model names are the ones
`GET <issuer>/gateway/llm/v1/models` lists, in the form `<provider>/<model>`.
