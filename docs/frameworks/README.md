# Frameworks

One credential, one line, and each framework's own tool, model, approval and tracing seams go through AuthFI:

```python
import authfi

af = authfi.connect_async()      # authfi.connect() for blocking code (LangChain)
```

| Framework | Install | Page |
|---|---|---|
| LangChain | `pip install "authfi[langchain-anthropic] @ git+https://github.com/authfi/authfi-python-sdk@006786dfc626e6c5d796c66d58fd87dedaa905ce"` | [langchain](langchain.md) |
| LangGraph | `pip install "authfi[langgraph] @ git+https://github.com/authfi/authfi-python-sdk@006786dfc626e6c5d796c66d58fd87dedaa905ce"` | [langgraph](langgraph.md) |
| OpenAI Agents SDK | `pip install "authfi[openai-agents] @ git+https://github.com/authfi/authfi-python-sdk@006786dfc626e6c5d796c66d58fd87dedaa905ce"` | [openai-agents](openai-agents.md) |
| Claude Agent SDK | `pip install "authfi[claude-agent] @ git+https://github.com/authfi/authfi-python-sdk@006786dfc626e6c5d796c66d58fd87dedaa905ce"` | [claude-agent](claude-agent.md) |
| Google ADK | `pip install "authfi[adk] @ git+https://github.com/authfi/authfi-python-sdk@006786dfc626e6c5d796c66d58fd87dedaa905ce"` | [adk](adk.md) |
| Pydantic AI | `pip install "authfi[pydantic-ai] @ git+https://github.com/authfi/authfi-python-sdk@006786dfc626e6c5d796c66d58fd87dedaa905ce"` | [pydantic-ai](pydantic-ai.md) |
| CrewAI | `pip install "authfi[crewai] @ git+https://github.com/authfi/authfi-python-sdk@006786dfc626e6c5d796c66d58fd87dedaa905ce"` (in its own environment) | [crewai](crewai.md) |
| LlamaIndex | `pip install "authfi[llama-index] @ git+https://github.com/authfi/authfi-python-sdk@006786dfc626e6c5d796c66d58fd87dedaa905ce"` | [llama-index](llama-index.md) |

Start with the [quickstart](../quickstart.md). Every page has the same four parts: models go through
`<issuer>/gateway/llm`, tools through `<issuer>/gateway/mcp`, a call a person must approve pauses and resumes on the person's
decision, and `export_steps()` (extra `otel`) sends the framework's steps to AuthFI. The token is attached to each
request by the integration and never appears in a framework setting or a trace.

What each step says about itself (its kind, group, loop round, retry) is the same everywhere: see [steps](steps.md).
