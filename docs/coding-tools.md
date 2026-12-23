# Claude Code, Codex and OpenCode through your project

`authfi login` signs you in through your project's own sign-in (single sign-on included) and sets up every coding tool
installed on the machine in one step. Each tool is pointed at the project's two doors, `<project origin>/gateway/llm` for
models and `<project origin>/gateway/mcp` for tools, and is given a command that fetches your token when it needs one. No API
key is written anywhere.

```bash
pip install "authfi[login] @ git+https://github.com/authfi/authfi-python-sdk@006786dfc626e6c5d796c66d58fd87dedaa905ce"
authfi login --issuer https://acme.authfi.io
```

```text
signed in to https://acme.authfi.io as usr_ada
claude-code: configured
  model door: https://acme.authfi.io/gateway/llm through apiKeyHelper (authfi token), in ~/.claude/settings.json
  tool door: https://acme.authfi.io/gateway/mcp added with claude mcp add; sign in to it from /mcp inside Claude Code
codex: configured
  ...
models you may use: claude-sonnet-5-5, gpt-5
```

## What is written for each tool

| tool | model door | tool door |
|---|---|---|
| Claude Code | `~/.claude/settings.json` (`CLAUDE_CONFIG_DIR` moves it): `env.ANTHROPIC_BASE_URL` is `<origin>/gateway/llm` and `apiKeyHelper` runs `authfi token --resource llm` | `claude mcp add --transport http --scope user authfi <origin>/gateway/mcp` |
| Codex | `~/.codex/config.toml` (`CODEX_HOME` moves it): `model_provider = "authfi"`, a `[model_providers.authfi]` table with `base_url` `<origin>/gateway/llm/v1` and `auth.command` running `authfi token --resource llm` (with `timeout_ms = 30000`), and `web_search = "disabled"` because web search runs at the model provider | `[mcp_servers.authfi]` with `url` `<origin>/gateway/mcp` |
| OpenCode | `~/.config/opencode/opencode.json`: a provider `authfi` whose base URL and key come from the variables `authfi opencode` sets | `mcp.servers.authfi`, a remote server at `<origin>/gateway/mcp` |

OpenCode has no command that prints a credential, so start it with `authfi opencode`: it runs OpenCode behind a
loopback proxy that adds your token to each model call. The token never enters OpenCode's environment.

The proxy listens on `127.0.0.1` on a random port and answers only a request that carries a key made for that run, so no
other program on the computer can use your access. The key is OpenCode's API key for the run, and the access it gives lasts
for that OpenCode run: the proxy closes when OpenCode exits.

`--tool claude-code|codex|opencode` (repeatable) sets up only the tools you name. `--no-setup` signs in and leaves every
tool as it is.

## What it never does

- It stores no API key. Tools run `authfi token` for a short-lived token, and the refresh token stays in your operating
  system's credential store.
- It grants nothing to itself. What you may call is the project's policy for you: the models and the budget your
  administrator has granted. If you have none, `authfi login` says so: ask your administrator for model access. If the
  project has not turned on people's own tools, it says that too.
- It does not overwrite a file it cannot read safely (JSON with comments, TOML that does not parse, or an `authfi`
  entry you wrote yourself). That tool is skipped and the reason is printed.

## Signing out

```bash
authfi logout
```

revokes your refresh token, deletes what is stored, and puts each tool's settings back: a value your login replaced
returns to what you had, and what it added is removed. A setting you changed after signing in is left as it is, and
named. The record of what was written is `setup.json` in the `authfi` config directory; it holds no secret.
