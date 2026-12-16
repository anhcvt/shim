# claude-shim

An OpenAI-compatible Chat Completions server backed by `claude -p`, the headless mode of the
[Claude Code](https://claude.com/claude-code) CLI. It lets an agent harness, an eval judge or any
OpenAI-style client talk to Claude through the Claude Code login on your machine.

It is one Python file (`claude_shim.py`, needs `aiohttp`) and is meant for local development.

## How it works

Each request runs one `claude -p` call with every built-in tool, MCP server, plugin, skill and
settings file turned off, from an empty working folder, so Claude acts as a plain LLM:

- **System prompt.** The client's system message replaces Claude Code's own system prompt.
- **Tool calls.** The client's `tools` are listed in the system prompt as actions. Claude answers
  with one JSON object (`{"content": ..., "tool_calls": [...]}`), which the shim returns as OpenAI
  `tool_calls`. If the reply does not parse, the shim asks again and then falls back to
  `--json-schema` structured output.
  A text reply can run into a loop that repeats one call hundreds of times, so the shim drops a call
  identical to the one before it, a third copy of the same call in a turn and calls that lack a
  required argument, and returns at most
  `CLAUDE_SHIM_MAX_TOOL_CALLS` calls. The usage log counts them as `dropped_calls`.
- **Prompt cache.** After a tool-using reply the shim remembers which Claude session holds the
  conversation. When the next request extends the same conversation, it resumes a fork of that
  session and sends only the new messages, so the earlier turns are read from the prompt cache.
  A first turn, a compacted history or an edited history starts a fresh session with the full
  transcript.
- **Images.** Images given as base64 data URLs in user or tool messages are passed to Claude.
  Images given as http(s) links are not fetched.

## Requirements

- The Claude Code CLI (`claude`) on `PATH`, logged in. Tested with version 2.1.347.
- [uv](https://docs.astral.sh/uv/) for `start.sh`, or Python 3.10+ with `aiohttp` installed.

## Quick start

```bash
git clone https://github.com/anhcvt/shim.git && cd shim
echo "CLAUDE_SHIM_KEY=$(openssl rand -hex 24)" > .env    # the key clients must send
./start.sh                                               # listens on port 4100
```

```bash
source .env
curl -s localhost:4100/v1/chat/completions \
  -H "Authorization: Bearer $CLAUDE_SHIM_KEY" -H 'Content-Type: application/json' \
  -d '{"model": "sonnet", "messages": [{"role": "user", "content": "Say hello."}]}'
```

With the OpenAI Python client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:4100/v1", api_key="<CLAUDE_SHIM_KEY>")
reply = client.chat.completions.create(
    model="claude-opus", reasoning_effort="high",
    messages=[{"role": "user", "content": "Say hello."}])
print(reply.choices[0].message.content)
```

Without uv: `pip install aiohttp`, then `CLAUDE_SHIM_KEY=... python claude_shim.py`.

## API

| Route | Notes |
| --- | --- |
| `POST /v1/chat/completions` (also `/chat/completions`) | `messages`, `tools`, `tool_choice: "none"`, `reasoning_effort`, `response_format` of type `json_schema`, `stream` |
| `GET /v1/models` | a fixed list of names |
| `GET /health` | `{"ok": true}` |

- **Model.** A model name containing `opus`, `sonnet` or `haiku` selects that Claude model. Any
  other name uses `CLAUDE_SHIM_MODEL`.
- **Effort.** `reasoning_effort` accepts `minimal` (treated as `low`), `low`, `medium`, `high`,
  `xhigh` and `max`. Without it the shim uses `CLAUDE_SHIM_EFFORT`.
- **Streaming.** `stream: true` is accepted, but the whole reply arrives in one chunk when the
  call finishes.
- **Usage.** `usage` reports prompt tokens (cached ones included, and also given under
  `prompt_tokens_details.cached_tokens`) and completion tokens.
- **Errors.** A rate limit from Claude comes back as 429, a timeout as 504, any other failure
  as 502.
- **Ignored.** Sampling parameters such as `temperature`, `max_tokens` and `n` have no effect.
  Thinking is not returned unless `CLAUDE_SHIM_THINKING=1`.

## Settings

Set these in the environment or in `.env` (or the file named by `CLAUDE_SHIM_ENV`).

| Variable | Default | Meaning |
| --- | --- | --- |
| `CLAUDE_SHIM_KEY` | required | bearer key clients must send |
| `CLAUDE_SHIM_PORT` | `4100` | port |
| `CLAUDE_SHIM_HOST` | `0.0.0.0` | bind address; see the note below |
| `CLAUDE_SHIM_MODEL` | `sonnet` | model for names the shim does not map |
| `CLAUDE_SHIM_EFFORT` | `medium` | effort when the request sets none |
| `CLAUDE_SHIM_CONCURRENCY` | `2` | parallel `claude` calls; further requests wait |
| `CLAUDE_SHIM_TIMEOUT` | `1200` | seconds per call |
| `CLAUDE_SHIM_CHAIN` | `1` | `0` sends the full transcript on every call |
| `CLAUDE_SHIM_TEXT_JSON` | `1` | `0` always uses `--json-schema` for tool calls (more turns and tokens) |
| `CLAUDE_SHIM_MAX_TOOL_CALLS` | `64` | most tool calls returned for one turn; `0` means no limit |
| `CLAUDE_SHIM_THINKING` | `0` | `1` returns Claude's thinking summary as `reasoning_content` on the assistant message (a summary, not the raw reasoning; a few extra tokens per call) |
| `CLAUDE_SHIM_LOG` | `./shim_calls.jsonl` | usage log, one line per call, no prompt content |
| `CLAUDE_SHIM_MISS_LOG` | `./shim_misses.jsonl` | conversations that could not be chained, no prompt content |
| `CLAUDE_SHIM_TRANSCRIPTS` | `1` | `0` turns full transcripts off |
| `CLAUDE_SHIM_TRANSCRIPT_DIR` | `./transcripts` | where transcripts go, one JSONL file per day |

## Logs and transcripts

- `shim_calls.jsonl` holds one line per call: duration, model, effort, token counts, whether the
  session was chained, and `equiv_usd`, the cost the CLI reports for that call.
- `transcripts/` holds **every prompt and reply in full** (image bytes are replaced by a note).
  Keep it out of git and out of anything you share, or set `CLAUDE_SHIM_TRANSCRIPTS=0`.
  `.gitignore` already covers the default paths.
- `python3 transcript_view.py <conv-id>` prints one conversation from the transcripts. The id is
  the `conv` field of a transcript line.

The shim also keeps Claude sessions for chaining under `~/.claude/projects/` (for the folder
`~/.cache/claude-shim/work`) and deletes its own sessions older than two days when it starts.
The map from conversations to sessions lives in memory, so after a restart the next call of each
conversation sends the full transcript once.

## Things to know before you use it

- **It uses your Claude Code login.** Every call counts against your plan's usage limits (the
  5-hour and weekly windows), which you share with your own interactive sessions. When a limit
  is reached, calls fail with 429 until the window resets. You are responsible for using it
  within the terms of your plan.
- **Do not expose it.** The default bind address is `0.0.0.0` so that Docker containers on the
  same machine can reach it. Anyone who can reach the port and knows the key can spend your
  usage. Set `CLAUDE_SHIM_HOST=127.0.0.1` when you do not need container access, and never put
  the port on the public internet.
- **It is not the API.** Tool calls travel as JSON text, there is no token-by-token streaming,
  and sampling parameters are ignored. Results can differ from the same model behind the API.

## License

MIT. See [LICENSE](LICENSE).
