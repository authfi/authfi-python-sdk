# LangGraph

```bash
pip install "authfi[langgraph] @ git+https://github.com/authfi/authfi-python-sdk@006786dfc626e6c5d796c66d58fd87dedaa905ce"
```

```python
import authfi
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from authfi.langgraph import ask

af = authfi.connect_async()
lg = af.langgraph()
graph = lg.agent_graph(lg.chat_model("claude-haiku-5-5"), await lg.tools(), checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "run-1"}}
state = await graph.ainvoke(ask("Refund order 4411"), config)
while "__interrupt__" in state:                       # a call a person must approve
    print(state["__interrupt__"][0].value["authfi_approvals"])
    state = await graph.ainvoke(Command(resume=True), config)   # once they decided in AuthFI
```

- **Model** through `<issuer>/gateway/llm`; **tools** from `<issuer>/gateway/mcp`, under the gateway's names. A refused call goes back
  to the model as the tool's error.
- **Approval** is LangGraph's own `interrupt()`. The model never reads the approval id.
- **Steps:** `lg.export_steps()`. Name each graph (`agent_graph(..., name="support")`) so a sub-agent's calls read
  as its own.

More: [docs/frameworks.md](../frameworks.md#langgraph).

## Run under a task

An autonomous agent that runs with no person asks its approval group before it acts. Make a task template in
AuthFI whose approver is a group and whose agents include yours, then name it where the program runs:

```bash
export AUTHFI_TASK=support.answer
```

The code above does not change. Know these two things before you turn it on:

- **One task per run.** The first model or tool call asks for the task. Every later call of that run is held to it.
- **One group member's yes for each running copy.** Each copy asks for its own task and waits until a member of the
  group approves. A restart asks again.
- **At most 3 requests wait at once** for one agent, and 10 in an hour. So with more than 3 copies they start one
  after another: a copy over the limit waits and tries again by itself.
- **A refusal is final for that run.** If a member says no, the request runs out, or the answer to the request is
  lost, the program gets the error and does not ask again until it is restarted.
- **Only the framework helpers work under the task.** `AUTHFI_TASK` needs the asyncio credential from
  `authfi.connect_async()`; an agent with a key, or the blocking credential, is refused. A call you make yourself
  with `agent.gateway()` is not held to the task.

