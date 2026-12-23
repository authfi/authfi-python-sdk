import asyncio

from langgraph.checkpoint.memory import InMemorySaver
from langsmith.run_trees import get_cached_client

import authfi
from authfi.langgraph import ask


async def main() -> None:
    # site:begin
    af = authfi.connect_async()  # AUTHFI_* variables
    lg = af.langgraph(approval_poll=True)  # a person approves
    steps = lg.export_steps()
    graph = lg.agent_graph(
        lg.chat_model("claude-haiku-5-5"),
        await lg.tools(),
        checkpointer=InMemorySaver(),
        name="claims-intake",
    )
    # site:end
    state = await graph.ainvoke(
        ask("File the new claim"),
        {"configurable": {"thread_id": "claim-1"}},
    )
    print(state["messages"][-1].content)
    await asyncio.to_thread(get_cached_client().flush)
    await asyncio.to_thread(steps.force_flush)


asyncio.run(main())
