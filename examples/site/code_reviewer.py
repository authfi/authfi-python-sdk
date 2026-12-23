import asyncio

from claude_agent_sdk import ClaudeSDKClient

import authfi


async def main() -> None:
    # site:begin
    af = authfi.connect_async()  # AUTHFI_* variables
    claude = af.claude_agent(approval_poll=True)
    options = await claude.options(
        model="claude-haiku-5-5",
        export_steps=True,
        agent_name="code-reviewer",
    )
    # site:end
    async with ClaudeSDKClient(options) as client:
        await client.query("Review the open change")
        async for message in client.receive_response():
            print(message)


asyncio.run(main())
