import asyncio

from agents import Agent, Runner

import authfi


async def main() -> None:
    # site:begin
    af = authfi.connect_async()  # AUTHFI_* variables
    oa = af.openai_agents()
    oa.configure_tracing()
    steps = oa.export_steps()
    async with oa.mcp_server(approval_poll=True) as tools:
        agent = Agent(
            name="ticket-router",
            model=oa.model("claude-haiku-5-5"),
            mcp_servers=[tools],
        )
    # site:end
        config = oa.run_config()
        result = await Runner.run(
            agent, "Route ticket 4411", run_config=config
        )
        while result.interruptions:  # a call needs a person
            state = result.to_state()
            calls = result.interruptions
            waiting = await tools.resolve(state, calls)
            if not waiting:
                result = await Runner.run(
                    agent, state, run_config=config
                )
    print(result.final_output)
    await asyncio.to_thread(steps.force_flush)


asyncio.run(main())
