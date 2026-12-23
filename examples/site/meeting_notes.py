import asyncio

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langsmith.run_trees import get_cached_client

import authfi
from authfi.langchain_hitl import AuthFIApprovalMiddleware


async def main() -> None:
    af = authfi.connect_async()  # AUTHFI_* variables
    # site:begin
    lc = af.langchain()
    steps = lc.export_steps()
    server = af.langgraph().connection()  # MCP gateway
    mcp = MultiServerMCPClient({"authfi": server})
    hitl = AuthFIApprovalMiddleware(lc, approval_poll=True)
    agent = create_agent(
        lc.chat_model("claude-haiku-5-5"),
        await mcp.get_tools(),
        middleware=[hitl],
        checkpointer=InMemorySaver(),
        name="meeting-notes",
    )
    # site:end
    state = await agent.ainvoke(
        {
            "messages": [
                {"role": "user", "content": "Write up today"},
            ]
        },
        {"configurable": {"thread_id": "notes-1"}},
    )
    print(state["messages"][-1].content)
    await asyncio.to_thread(get_cached_client().flush)
    await asyncio.to_thread(steps.force_flush)


asyncio.run(main())
