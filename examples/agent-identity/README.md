# Agent identity

An AI agent with its own identity, its own token, and the AuthFI gateway.

## What it shows

- **No secret.** The agent proves where it runs: here with a device key that `authfi keygen` writes, readable only by you.
  You register its public half; the private half never leaves the machine.
- **No token handling.** The agent gets a short-lived token bound to a key it holds in memory, reuses it, and
  renews it before it expires. `agent.httpx_auth()` puts the current token on every request.
- **The token goes only to AuthFI.** A request to any other origin is refused before the token
  leaves the process.

## Run it

```bash
pip install "authfi @ git+https://github.com/authfi/authfi-python-sdk@v0.3.0"
authfi keygen --out agent.key
```

In the AuthFI console, register an agent with the printed public JWK as its device key, and grant it a tool. For the
first run set `AUTHFI_CONFIG_OBSERVE=1` while a person has an observation window open; once the person approves, set the
version and digest the console shows. Then:

```bash
cp .env.example .env    # fill it in
set -a; . ./.env; set +a
python list_tools.py
```
