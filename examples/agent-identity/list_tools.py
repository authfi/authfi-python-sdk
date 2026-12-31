"""An agent with its own identity lists the tools the AuthFI gateway lets it call.

Run it::

    see README.md in this folder for the install command
    authfi keygen --out agent.key            # register the printed public JWK as the agent's device key
    cp .env.example .env                     # then fill it in
    python list_tools.py
"""

from __future__ import annotations

import httpx

from authfi import AuthFI
from authfi.instance import InstanceAuth


def main() -> None:
    """Print the tools this agent may call."""
    with AuthFI.from_env() as af:  # AUTHFI_ISSUER
        agent = InstanceAuth.from_environment(af)  # AUTHFI_AGENT_ID and where it runs
        print("capabilities:", sorted(agent.capabilities()))
        # The token is attached to each request, and only to AuthFI's own origin.
        with httpx.Client(auth=agent.httpx_auth(), timeout=30) as client:
            answer = client.post(
                af.issuer + "/gateway/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                headers={"Accept": "application/json, text/event-stream"},
            )
            answer.raise_for_status()
            for tool in answer.json()["result"]["tools"]:
                print(tool["name"])


if __name__ == "__main__":
    main()
