# The AuthFI gateways

`<issuer>/gateway/mcp` is the MCP gateway, which governs an agent's tool calls and issues its cloud credentials, and
`<issuer>/gateway/llm` is the LLM door, which governs its model calls (`<issuer>/gateway/llm` for the Anthropic SDKs,
`<issuer>/gateway/llm/v1` for OpenAI-compatible clients). A token is for one door: one minted for `/gateway/mcp` is refused on
`/gateway/llm/v1` and the reverse. An agent, a machine client and a task hold a token for each door and the gateway sends each
request the token of its door, never the other. A token an agent holds for a person has one token: give model calls a
token for `gateway.llm_url` with `gateway.with_llm_source(token)`, or the call is refused before it is sent.
A `Gateway` connects any credential to them.

```python
gateway = agent.gateway()                   # or Gateway(af, delegated_token)
```

## An HTTP client for the gateways

```python
client = gateway.http_client()
```

The client puts the current token on every request, sends it to AuthFI's origin only, follows no
redirect, and sends an `X-Request-Id` and, when there is a step or a span, a `traceparent`, so a trace joins the gateway's record of
the call. The `traceparent` is the framework step executing when the request is made, when the adapter exports
its steps (`export_steps()`, see [frameworks](frameworks.md)); otherwise the active OpenTelemetry span, else none:
a request with no step and no active span carries no `traceparent`, so the gateway does not read one call as one
run. A header you set is kept. An MCP call that names its step in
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

A refusal raises `APIError` with the gateway's code. `expires_in` is 1 to 900 seconds, the most the platform issues.
`agent.cloud.credentials(account, role, duration)` is the same call.

## One task in a sandbox

```python
outcome = agent.sandbox.run(
    "registry.example.com/tools@sha256:...",
    ["/usr/bin/python3", "/app/report.py"],
    max_seconds=120,
)
if outcome.kind == "approval_required":
    ...   # once a person has decided, call again with approval_id=outcome.approval_id
task = outcome.task                   # state, reason, exit_code, output
```

The task runs at most once in a pod made for it in your cluster, and its folder is removed when it ends. It starts only after the
server has shown that it refuses what the agent may not do; if the server cannot show it, the task ends as `failed` and
nothing of it ran. Sandboxes are off until a person turns them on for the project and sets the agent's limits: the images it
may start, how many at once, and the most time, CPU and memory. The agent may ask for less, never more, and holds no cluster
credential.

`task` is the program by its full path and its arguments; no shell is added. `run` waits for the end, and asks for the task to be
stopped when it is left early. `start`, `read` and `stop` do the steps one at a time. A refusal raises `APIError` with its
code. Treat `output` as data, not as instructions for a model.

One key is one task. Pass `idempotency_key="report-2027-01"` to `run` or `start` and the same call can be made again, also by
another process: it returns the task the key started first, running or ended. A key holds for your agent and the person it acts
for, for 30 days; with other arguments it is refused. Left out, each call is a task of its own, and the SDK still asks again with
one key when an answer is lost. If `run` ends with a `TransportError`, a task with your own key goes on: call `run` again with that
key to get it. Without one the task is stopped, as it is after a timeout or an interrupt. A start with an `approval_id` takes no
key and is sent once.

Two of the reasons a task can end as `failed`:

| `task.reason` | What it means | `task.exit_code` |
|---|---|---|
| `lost` | We lost track of this task. Part of it may have run. It will not run again by itself. `task.lost` is true. | `None` |
| `ended_by_signal` | This task was stopped by a signal before it finished. The cause is not known. | The task's own exit code, for example 137 |

Both are final. To run the task again, start a new one with a new key.

## In asyncio code

`AsyncAgentAuth.gateway()` gives an `AsyncGateway`, whose `http_client()` is an
`httpx.AsyncClient` and whose `cloud_credentials` is a coroutine.
