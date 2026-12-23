import asyncio

from google.adk.runners import InMemoryRunner
from google.genai import types

import authfi


async def main() -> None:
    # site:begin
    af = authfi.connect_async()  # AUTHFI_* variables
    adk = af.adk()
    steps = adk.export_steps()  # before the runner is built
    agent = adk.agent(
        name="trip_planner",
        instruction="Plan short trips.",
        model="claude-haiku-5-5",
    )
    # site:end
    runner = InMemoryRunner(agent=agent, app_name="trips")
    session = await runner.session_service.create_session(
        app_name="trips", user_id="u1"
    )
    message: types.Content | None
    message = types.UserContent("Plan a weekend")
    while message is not None:
        events = [
            event
            async for event in runner.run_async(
                user_id="u1",
                session_id=session.id,
                new_message=message,
            )
        ]
        print(events[-1].content)
        message = None
        for held in adk.held_approvals(events):
            # waits for a person to decide in AuthFI
            message = await adk.await_decision(held)
    await asyncio.to_thread(steps.force_flush)


asyncio.run(main())
