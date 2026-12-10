# Steps: what a run did, in one vocabulary

`export_steps()` sends each framework's steps to AuthFI as OpenTelemetry spans. Every step also says what it is, so the console
shows a run's shape (what ran together, what repeated, what was retried) without guessing from timings. Every attribute
below is a name or a count. A prompt, an answer, a tool argument or a state value is never one of them.

| Attribute | Meaning | Limit |
|---|---|---|
| `authfi.step.kind` | `agent` `llm` `tool` `retriever` `handoff` `guardrail` `parallel` `sequential` `loop` `callback` `state` | one of these |
| `authfi.step.name` | the agent, tool, callback or guardrail | 80 characters |
| `authfi.step.group` | the id of the parallel, sequential or loop container the step belongs to | 64 characters |
| `authfi.step.summary` | a plain-words label built from names, such as `Called orders.read` | 160 characters |
| `authfi.step.outcome` | what a callback, guardrail or state change did: `passed`, `blocked`, `changed` | one of these |
| `authfi.step.keys` | the names of the state keys a `state` step changed, comma separated | 16 names, 512 characters |
| `authfi.loop.round` | the round of its loop a step ran in, from 1 | 1 to 1000 |
| `authfi.loop.max` | the most rounds the loop may run, when it has a limit | 1 to 1000 |
| `authfi.retry.attempt` | 2 on the first retry of a failed call, 3 on the next; absent on a first try | 2 to 100 |

A label is cut to its limit and to letters, digits and `_ . , : / @ + ( ) -`; anything else becomes `_`. Names are the
names you gave your agents, tools and callbacks: do not put text from a prompt or a user in one. AuthFI's intake keeps only
these attributes in this vocabulary and drops the rest.

## By framework

| Framework | What is marked | How |
|---|---|---|
| Google ADK | `SequentialAgent`, `ParallelAgent` and `LoopAgent` as `sequential`, `parallel`, `loop`, with the group, each sub-agent's group, the loop's round and `max_iterations`; callbacks and guardrails as steps with their outcome; state changes as `state` steps with key names | `adk.mark_steps(root_agent)` once, and `plugins=[adk.steps_plugin()]` on the runner |
| LangGraph | nodes a node fans out to by plain edges (`parallel:<node>`); nodes in a cycle (`loop:<nodes>`, with the round, and the limit if you pass `max_rounds`); agent, model and tool kinds | `langgraph.mark_steps(graph)` once |
| CrewAI | a sequential crew as `sequential`; a hierarchical crew as an `agent` step "under a manager agent"; an agent working an asynchronous task in `parallel:<crew>`; model and tool kinds | automatic with `export_steps()` |
| OpenAI Agents | agent, model and tool kinds; handoffs as `handoff` naming both agents; guardrails with `passed` or `blocked` | automatic with `export_steps()` |
| Claude Agent SDK | Claude Code's interaction, model request, tool, permission wait and hook as `agent`, `llm`, `tool`, `guardrail`, `callback`; a model request's second attempt | automatic with `export_steps()` |

A retry is any call whose span has the same name under the same parent as a call that failed just before it.

## ADK callbacks, guardrails and state

```python
agent = adk.agent(name="support", instruction="...", model="claude-haiku-5-5",
                  before_model_callback=screen_input)       # a guardrail step: passed or blocked
workflow = adk.mark_steps(SequentialAgent(name="flow", sub_agents=[agent, ...]))
runner = InMemoryRunner(agent=workflow, app_name="support", plugins=[adk.steps_plugin()])
```

`before_model` and `before_tool` callbacks are `guardrail` steps; every other callback is a `callback` step. Returning a value from a
`before_` callback is `blocked`; from an `after_` callback it is `changed`; returning nothing is `passed`. The step records
the callback's name and that outcome, never its arguments or what it returned.

## Reasoning text

Reasoning is content, so it is **off by default** and never an attribute from the table. It leaves the process only when
you turn content capture on for the exporter:

```python
adk.export_steps(capture_content=True)      # the same switch on every framework's export_steps()
```

and AuthFI keeps it only if the project's capture policy seals it. It travels as `gen_ai.reasoning.summary`, a content
attribute (at most 2000 characters): AuthFI's intake must route it to the sealed capture and never store it as a span
attribute. With `capture_content=False` (the default) the exporter removes it before sending, and no step is made for it.
Today ADK (thought parts) and the OpenAI Agents SDK (reasoning summaries in a response) supply reasoning. The ADK plugin
takes its own `capture_content` (`adk.steps_plugin(capture_content=True)`): with the exporter's switch off the step it makes
is sent without the text.

A workflow agent nested inside a `LoopAgent` carries no round of its own; the agents under it do.
