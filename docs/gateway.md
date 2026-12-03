# The AuthFI gateways

`<issuer>/mcp` is the MCP gateway, which governs an agent's tool calls, and `<issuer>/llm` is the AI gateway,
which governs its model calls. A `Gateway` connects any credential (an agent's own token, or a token it
holds for a person) to them.

Each door takes only a token requested for it: a token for `<issuer>/mcp` is refused at `/llm`, and the reverse.
So an agent that calls models holds two tokens, the second requested with `resource=<issuer>/llm`, both signed
with the same key (one run). `Gateway` asks for the second by itself and caches it apart from the first; it puts the
model token on `/llm` requests and the tool token on every other gateway request, and never the other way round.
`gateway.llm_url` is the model door and `gateway.llm_source` its credential. A credential that cannot make a model
token (a token the agent holds for a person) is refused when it is used at `/llm`, instead of being sent there.

```python
gateway = agent.gateway()                   # or Gateway(af, delegated_token)
```

## An HTTP client for the gateways

```python
client = gateway.http_client()
```

The client puts the current token on every request, sends it to AuthFI's origin only, follows no
redirect, and sends an `X-Request-Id` and a `traceparent`, so a trace joins the gateway's record of
the call. The `traceparent` is the framework step executing when the request is made, when the adapter exports
its steps (`export_steps()`, see [frameworks](frameworks.md)); otherwise the active OpenTelemetry span, else a
fresh value with the sampled flag off. A header you set is kept. An MCP call that names its step in
`params._meta.traceparent`, the MCP convention for trace context, is sent with that step: an MCP client sends a
request from a task that began with its session, which is not necessarily the call's step. It is made once and closed with the project; do not close it yourself.
`gateway.new_http_client()` makes one you own and close, as an MCP client factory does.

Give it to an MCP client or a provider SDK. The newer `anthropic` and `openai` packages are built
on `httpx2`; ask for a client of that package:

```python
import httpx2

anthropic.Anthropic(base_url=gateway.model_base_url("anthropic"), api_key="unused",
                    http_client=gateway.http_client(httpx2))
openai.OpenAI(base_url=gateway.model_base_url("openai"), api_key="unused",
              http_client=gateway.http_client(httpx2))
```

`gateway.model_base_url("anthropic")` is `<issuer>/llm` and `("openai")` is `<issuer>/llm/v1`, so the SDKs call
`/llm/v1/messages` and `/llm/v1/chat/completions`.

The token is never the SDK's `api_key` or a default header, which tracers record.

## Where a model request's content came from

A framework often puts a tool's output or fetched text into a user turn, which the gateway cannot tell from the person's own
words. The SDK says so with `AuthFI-Input-Source: untrusted` on any model request that holds a tool's output, a text the
framework labelled `Observation:` or `Tool result:`, or a block or shape it does not know (when in doubt, it marks). A request
of only what the person typed sends no header: the gateway lets code add taint and never remove it. For text your app fetches
into a user turn itself:

```python
with authfi.untrusted_input():
    answer = run_the_agent(fetched_text)
```

## The agent's token is bound to its key

An agent's token is bound to a key this process holds (DPoP). `http_client()`, `new_http_client()`, the
MCP client factory and `cloud_credentials` send `Authorization: DPoP <token>` and a new proof for every
request, and answer the server's nonce once (`use_dpop_nonce`). You do nothing. For a request of your own,
use `agent.headers(method, url)`: a proof is good for one request. A machine client's token is not bound
(the platform cannot bind a `client_credentials` token), so it stays Bearer, and so does an agent's token for a
customer's API. `task.gateway()` is this gateway with a task's credential.

## What the gateway answered

```python
outcome = gateway.read_result(call_tool_result)
match outcome:
    case ToolAllowed(result=result):                   use(result)
    case ToolRefused():                                tell_the_model(outcome.model_text)   # code, reason, required_scope, result
    case ToolApprovalRequired(approval_id=approval):   pause_until_a_person_decides(approval)
```

A call a task refused (`EMDT003` to `EMDT014`) says why in one word (`outcome.why`: `outside_task`,
`over_budget`, `task_ended`, ...) and what the agent can still do (`outcome.next_step`; `outcome.as_dict()`
for code). `model_text` carries it, and it never offers to start a new task.

`ToolOutcome` is the union of those three frozen dataclasses (from `authfi` or `authfi.gateway`), so a
type checker narrows each arm: `approval_id` is a `str` where a call is held, and exists nowhere
else. A refusal keeps the gateway's own answer in `result`.

A refused or held call is a tool result, not an exception, so a run carries on and the model reads
why. Only the token itself being refused (HTTP 401) ends a run: no call can succeed with that token.
The framework adapters raise `GatewayTokenRefused` for it; with your own client,
`authfi.gateway.token_refusal(error)` finds it in whatever the client raised.

**A held call's approval never goes through the model.** Give the model `outcome.model_text` (for
a hold, "This action is waiting for a person's approval in AuthFI."), keep `approval_id` yourself, and send
the call again with `gateway.with_approval(arguments, approval_id)` once the person has decided.
Remove any approval id a model wrote with `gateway.strip_approval_argument(arguments)`.

`gateway.scope_of(tool)` reads the grant a tool from `tools/list` needs, and
`gateway.governance_of(tool)` the agent's outlook for it (`no_policy_restriction`,
`may_require_approval` or `never_allowed`; advisory, as the gateway decides each call). Tool names are
`<server>__<tool>`, as the gateway lists them.

## Cloud credentials

```python
outcome = gateway.cloud_credentials("prod", "deployer", expires_in=900)
if outcome.kind == "approval_required":
    ...   # once a person has decided:
    outcome = gateway.cloud_credentials("prod", "deployer", approval_id=outcome.approval_id)
credential = outcome.credential       # access_key_id, secret_access_key (a Secret), expires_at
```

The call is the `cloud.credentials` tool, a `tools/call` on `<issuer>/mcp`, which answers a handle
(`credential_id`, `account`, `role`, `expires_at`, `scope`) and never the secret. The SDK then redeems the secret
once, with `POST <issuer>/mcp/cloud/credentials/{credential_id}/secret`, with the same token and proof, so the
secret reaches your process and no tool result a model reads. The issue call is never sent again after it went:
it may have opened an approval.

A refusal raises `APIError` with the gateway's code. `expires_in` is 1 to 900 seconds, the most the platform issues.
`agent.cloud.credentials(account, role, duration)` is the same call.

## In asyncio code

`AsyncAgentAuth.gateway()` gives an `AsyncGateway`, whose `http_client()` is an
`httpx.AsyncClient` and whose `cloud_credentials` is a coroutine.
