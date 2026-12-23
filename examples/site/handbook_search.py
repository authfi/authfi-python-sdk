import asyncio

from llama_index.core.agent.workflow import FunctionAgent

import authfi


async def main() -> None:
    # site:begin
    af = authfi.connect_async()  # AUTHFI_* variables
    llama = af.llama_index()
    steps = llama.export_steps()
    agent = FunctionAgent(
        name="handbook-search",
        description="Answers from the staff handbook",
        tools=list(await llama.tools()),
        llm=llama.llm("claude-haiku-5-5"),
    )
    # site:end
    async with llama.guard():
        answer = await agent.run(user_msg="How much leave?")
    print(answer)
    await asyncio.to_thread(steps.force_flush)


asyncio.run(main())
