import asyncio

from crewai import Agent, Crew, Task

import authfi


async def main() -> None:
    # site:begin
    af = authfi.connect_async()  # AUTHFI_* variables
    crewai = af.crewai()
    steps = crewai.export_steps()
    analyst = Agent(
        role="market-brief",
        goal="Write a short market brief",
        backstory="You read sources and report plainly.",
        llm=crewai.llm("claude-haiku-5-5"),
        tools=await crewai.tools(),
    )
    # site:end
    task = Task(
        description="Brief me on today's market",
        expected_output="Five bullet points",
        agent=analyst,
    )
    async with crewai.guard():
        crew = Crew(agents=[analyst], tasks=[task])
        print(await crew.akickoff())
    await asyncio.to_thread(steps.force_flush)


asyncio.run(main())
