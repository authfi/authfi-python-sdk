import asyncio

from pydantic_ai import Agent
from pydantic_ai import DeferredToolRequests as Held
from pydantic_ai import DeferredToolResults as Decisions

import authfi


async def main() -> None:
    # site:begin
    af = authfi.connect_async()  # AUTHFI_* variables
    pai = af.pydantic_ai()
    steps = pai.export_steps()
    async with pai.toolset(approval_poll=True) as tools:
        agent = Agent(
            pai.model("claude-haiku-5-5"),
            name="invoice-reader",
            toolsets=[tools],
            output_type=[str, Held],
        )
    # site:end
        result = await agent.run("Read invoice 4411")
        while isinstance(result.output, Held):
            decisions = Decisions()
            asked = result.output
            waiting = await tools.resolve(asked, decisions)
            if not waiting:
                result = await agent.run(
                    message_history=result.all_messages(),
                    deferred_tool_results=decisions,
                )
    print(result.output)
    await asyncio.to_thread(steps.force_flush)


asyncio.run(main())
