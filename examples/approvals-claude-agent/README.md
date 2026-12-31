# Approvals in a Claude Agent SDK agent

Claude Code, driven by the Claude Agent SDK, runs as an AuthFI agent: its model calls and its tool
calls go through the AuthFI gateways, and a call that needs a person's approval waits in
`can_use_tool` until they decide.

## What it shows

- **No token in Claude Code's environment.** Claude Code's model calls go to a proxy in this process,
  which signs them with the agent's own credential.
- **Governed tools.** The gateway's tools reach Claude Code through an MCP server in this process,
  with the current token on every call.
- **Approval through Claude Code's own permission callback.** The held call waits in `can_use_tool`;
  once the person has decided, the gateway decides the call.

## Run it

```bash
pip install "authfi[claude-agent] @ git+https://github.com/authfi/authfi-python-sdk@v0.3.0"
cp .env.example .env    # fill it in
set -a; . ./.env; set +a
python support_agent.py "Read the wiki contents of pallets/flask"
```
