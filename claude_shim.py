"""OpenAI-compatible Chat Completions shim backed by `claude -p` (a Claude Code login).

For local development. Lets an agent harness, an eval judge or any OpenAI-style client talk to
Claude through the Claude Code CLI you are logged in to, instead of an API key. Each request
runs one `claude -p` call with every built-in tool, MCP server, plugin and skill turned off, so
Claude acts as a plain LLM; the client's tools are described in the system prompt, and Claude's
tool calls come back as JSON text and are returned in OpenAI format.

Env:
  CLAUDE_SHIM_KEY          bearer key clients must send (required)
  CLAUDE_SHIM_PORT         default 4100
  CLAUDE_SHIM_HOST         default 0.0.0.0 (so Docker containers can reach it; use 127.0.0.1 otherwise)
  CLAUDE_SHIM_MODEL        claude model when the request names none we map (default sonnet)
  CLAUDE_SHIM_EFFORT       default effort when the request sets none (default medium)
  CLAUDE_SHIM_CONCURRENCY  parallel claude calls (default 2)
  CLAUDE_SHIM_TIMEOUT      seconds per call (default 1200)
  CLAUDE_SHIM_CHAIN        1 (default) resumes the previous claude session of a conversation so the
                           prompt cache hits; 0 sends the full transcript every time
  CLAUDE_SHIM_TEXT_JSON    1 (default) asks for tool calls as one plain-text JSON turn; 0 always uses
                           --json-schema structured output (more turns, more tokens)
  CLAUDE_SHIM_MAX_TOOL_CALLS  most tool calls returned for one turn (default 64, 0 = no limit); see clean_calls
  CLAUDE_SHIM_THINKING     0 (default) drops Claude's thinking; 1 asks the CLI for thinking summaries and
                           returns them as `reasoning_content` on the assistant message (a summary,
                           not the raw reasoning; it costs a few extra tokens)
  CLAUDE_SHIM_LOG          JSONL usage log (no prompt content), default ./shim_calls.jsonl
  CLAUDE_SHIM_MISS_LOG     JSONL log of conversations that could not be chained (no prompt content),
                           default ./shim_misses.jsonl
  CLAUDE_SHIM_TRANSCRIPTS  1 (default) writes full per-call transcripts to CLAUDE_SHIM_TRANSCRIPT_DIR
                           (default ./transcripts, one JSONL per day). They hold every prompt and
                           reply: keep them out of git, or set 0.
"""

from __future__ import annotations

import asyncio
import collections
import hashlib
import json
import os
import re
import pathlib
import tempfile
import time
import uuid

from aiohttp import web

KEY = os.environ["CLAUDE_SHIM_KEY"]
DEFAULT_MODEL = os.environ.get("CLAUDE_SHIM_MODEL", "sonnet")
DEFAULT_EFFORT = os.environ.get("CLAUDE_SHIM_EFFORT", "medium")
TIMEOUT = float(os.environ.get("CLAUDE_SHIM_TIMEOUT", "1200"))
SEM = asyncio.Semaphore(int(os.environ.get("CLAUDE_SHIM_CONCURRENCY", "2")))
LOG = pathlib.Path(os.environ.get("CLAUDE_SHIM_LOG", "shim_calls.jsonl"))
# Run claude from an empty folder outside any project so no CLAUDE.md is loaded.
WORKDIR = pathlib.Path.home() / ".cache" / "claude-shim" / "work"
WORKDIR.mkdir(parents=True, exist_ok=True)

# Session chaining (prompt cache): after each tool-using reply the shim remembers which
# claude session holds the conversation so far. When the next request extends that same
# conversation, it resumes a fork of that session and sends only the new messages, so the
# history stays split into messages and the prompt cache hits. Anything else (first turn,
# compaction, edited history) starts a fresh session with the full transcript.
CHAIN = os.environ.get("CLAUDE_SHIM_CHAIN", "1") != "0"
SESSIONS: "collections.OrderedDict[str, str]" = collections.OrderedDict()
HISTORY: "collections.OrderedDict[str, list[str]]" = collections.OrderedDict()  # key -> per-message digests
# claude reports the cost of a resumed session cumulatively (the whole session lineage);
# the per-call cost is the difference from the parent session's total.
SESSION_COST: "collections.OrderedDict[str, float]" = collections.OrderedDict()
TEXT_JSON = os.environ.get("CLAUDE_SHIM_TEXT_JSON", "1") != "0"
THINKING = os.environ.get("CLAUDE_SHIM_THINKING", "0") == "1"
MAX_CALLS = int(os.environ.get("CLAUDE_SHIM_MAX_TOOL_CALLS", "64"))
MISS_LOG = pathlib.Path(os.environ.get("CLAUDE_SHIM_MISS_LOG", "shim_misses.jsonl"))
MAX_SESSIONS = 4000
SESSION_DIR = pathlib.Path.home() / ".claude" / "projects" / str(WORKDIR).replace("/", "-").replace(".", "-")


def digests(messages: list[dict]) -> list[str]:
  out = []
  for m in messages:
    if m.get("role") in ("system", "developer"):
      continue
    h = hashlib.sha256()
    h.update(message_part(m).encode())
    out.append(f"{m.get('role')}:{len(message_part(m))}:{h.hexdigest()[:12]}")
  return out


def message_part(m: dict) -> str:
  role = m.get("role")
  if role == "assistant":
    ids = ",".join(tc.get("id", "") for tc in m.get("tool_calls") or [])
    return f"A|{text_of(m.get('content')).strip()}|{ids}"
  if role == "tool":
    return f"T|{m.get('tool_call_id')}|{text_of(m.get('content'))}"
  return f"U|{text_of(m.get('content'))}"


def log_miss(system: str, messages: list[dict]) -> None:
  """Records where a conversation stopped matching the closest remembered one
  (roles, lengths and position only, no content)."""
  cur = digests(messages)
  best, best_n = None, -1
  for hist in list(HISTORY.values())[-200:]:
    n = 0
    while n < min(len(hist), len(cur)) and hist[n] == cur[n]:
      n += 1
    if n > best_n:
      best, best_n = hist, n
  rec = {"t": time.time(), "n_msgs": len(cur), "common": best_n}
  if best is not None and best_n < len(cur):
    rec["now"] = cur[best_n].rsplit(":", 1)[0]
    rec["was"] = best[best_n].rsplit(":", 1)[0] if best_n < len(best) else "end"
  with MISS_LOG.open("a") as f:
    f.write(json.dumps(rec) + "\n")


# Full transcripts for local dev runs (prompt content: never commit). One JSONL line per call with
# only the messages that are new since the conversation's last call (all of them on its first
# call, or when the history was rewritten, e.g. by compaction), plus the reply. `conv` identifies
# the conversation: sha1(system prompt + NUL + first user message)[:12].
TRANSCRIPT_DIR = pathlib.Path(os.environ.get("CLAUDE_SHIM_TRANSCRIPT_DIR", "transcripts"))
TRANSCRIPTS = os.environ.get("CLAUDE_SHIM_TRANSCRIPTS", "1") != "0"
SEEN: "collections.OrderedDict[str, list[str]]" = collections.OrderedDict()  # conv -> digests seen


def conv_key(messages: list[dict]) -> str:
  system = next((text_of(m.get("content")) for m in messages if m.get("role") in ("system", "developer")), "")
  first = next((text_of(m.get("content")) for m in messages if m.get("role") == "user"), "")
  return hashlib.sha1(f"{system}\x00{first}".encode("utf-8")).hexdigest()[:12]


def strip_images(m: dict) -> dict:
  """The message with each image's bytes replaced by a short note (transcripts keep text only)."""
  c = m.get("content")
  if not isinstance(c, list) or not any(isinstance(p, dict) and p.get("type") == "image_url" for p in c):
    return m
  parts = [{"type": "text", "text": f"[image, {len(str((p.get('image_url') or {}).get('url', '')))} base64 chars]"}
           if isinstance(p, dict) and p.get("type") == "image_url" else p for p in c]
  return {**m, "content": parts}


def log_transcript(t0: float, body: dict, messages: list[dict], content: str, calls: list[dict],
                   usage: dict | None, error: str = "") -> None:
  if not TRANSCRIPTS:
    return
  conv = conv_key(messages)
  cur = [d for d in digests(messages)]
  seen = SEEN.get(conv, [])
  body_msgs = [m for m in messages if m.get("role") not in ("system", "developer")]
  reset = not seen or cur[:len(seen)] != seen
  new = [strip_images(m) for m in (messages if reset else body_msgs[len(seen):])]
  rec = {"t": t0, "sec": round(time.time() - t0, 1), "conv": conv, "model": body.get("model"),
         "effort": body.get("reasoning_effort"), "tool_choice": body.get("tool_choice"),
         "tools": [t.get("function", {}).get("name") for t in body.get("tools") or []] if reset else None,
         "n_msgs": len(messages), "reset": reset, "new": new,
         "reply": {"content": content, "tool_calls": [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                                                       for c in calls]},
         "usage": usage, "error": error or None}
  reply = {"role": "assistant", "content": content, "tool_calls": [{"id": c["id"]} for c in calls]}
  SEEN[conv] = cur + digests([reply])
  SEEN.move_to_end(conv)
  while len(SEEN) > MAX_SESSIONS:
    SEEN.popitem(last=False)
  TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
  with (TRANSCRIPT_DIR / time.strftime("%Y%m%d.jsonl", time.localtime(t0))).open("a") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")


INVOKE = re.compile(r'<invoke name="([^"]+)">(.*?)</invoke>', re.S)
PARAM = re.compile(r'<parameter name="([^"]+)">(.*?)</parameter>', re.S)


def parse_invokes(text: str) -> dict | None:
  """Parses tool calls written in Claude's XML calling style."""
  calls = []
  for name, body in INVOKE.findall(text):
    args = {}
    for k, v in PARAM.findall(body):
      v = v.strip("\n")
      try:
        args[k] = json.loads(v) if v[:1] in "[{0123456789-" or v in ("true", "false", "null") else v
      except json.JSONDecodeError:
        args[k] = v
    calls.append({"name": name, "arguments": args})
  if not calls:
    return None
  content = INVOKE.sub("", text)
  content = re.sub(r"</?[a-z_:]*function_calls>", "", content).strip()
  return {"content": content, "tool_calls": calls}


def parse_turn(text: str) -> dict | None:
  """Parses the {content, tool_calls} object from a plain-text reply (or tool calls
  written in Claude's XML style)."""
  t = (text or "").strip()
  if "<invoke name=" in t and not t.startswith("{"):
    return parse_invokes(t)
  if t.startswith("```"):
    t = t.strip("`")
    t = t[t.find("{"):] if "{" in t else t
  a, b = t.find("{"), t.rfind("}")
  if a < 0 or b <= a:
    return None
  try:
    obj = json.loads(t[a:b + 1])
  except json.JSONDecodeError:
    return None
  if not isinstance(obj, dict) or not isinstance(obj.get("tool_calls", []), list):
    return None
  obj.setdefault("content", "")
  obj.setdefault("tool_calls", [])
  return obj


def fingerprint(system: str, messages: list[dict]) -> str:
  """Stable key for a conversation: role and text of each message; for assistant
  turns, the text and the ids of the tool calls this shim generated."""
  h = hashlib.sha256(system.encode())
  for m in messages:
    if m.get("role") in ("system", "developer"):
      continue
    h.update(b"\x00" + message_part(m).encode())
  return h.hexdigest()


def prune_sessions() -> None:
  """Deletes this shim's own saved sessions older than two days."""
  cutoff = time.time() - 2 * 86400
  for f in SESSION_DIR.glob("*.jsonl") if SESSION_DIR.is_dir() else []:
    try:
      if f.stat().st_mtime < cutoff:
        f.unlink()
    except OSError:
      pass


EFFORTS = {"minimal": "low", "low": "low", "medium": "medium", "high": "high",
           "xhigh": "xhigh", "max": "max"}

TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "content": {"type": "string"},
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}},
                "required": ["name", "arguments"],
            },
        },
    },
    "required": ["content", "tool_calls"],
}

SHIM_RULES = """You are the language model inside an autonomous agent harness. You never execute
anything yourself and you have NO callable tools in this session: any direct tool call fails
with "No such tool". Instead, the harness offers ACTIONS (listed under "# Actions" below). To
take an action, write it into the `tool_calls` field of your structured output; the harness
runs it in its environment and shows you the result in the next turn of the transcript.
Never claim an action is unavailable or failed unless the transcript shows its result.

The conversation so far is given as a transcript. Produce ONLY the next assistant turn, as one
JSON object and nothing else (no prose, no code fence):
{"content": "...", "tool_calls": [{"name": "...", "arguments": {...}}]}
- `content`: what the assistant says this turn (may be empty while working).
- `tool_calls`: actions to run now, each {"name": <an action name listed below>,
  "arguments": <an object matching that action's parameters>}. Leave it empty ONLY when the
  task is finished and `content` is your final answer.
Several independent actions may be requested in one turn. Never invent action names or results."""


def claude_model(name: str) -> str:
  n = (name or "").lower().removesuffix("-judge")
  for alias in ("opus", "sonnet", "haiku"):
    if alias in n:
      return alias
  return DEFAULT_MODEL


def image_block(part: dict) -> dict | None:
  """An Anthropic image block for an OpenAI image part given as a base64 data URL, else None."""
  url = part.get("image_url") if part.get("type") == "image_url" else part.get("url") or part.get("image_url")
  if isinstance(url, dict):
    url = url.get("url")
  m = re.match(r"data:(image/[a-z0-9.+-]+);base64,(.+)", url or "", re.S)
  if not m:
    return None
  return {"type": "image", "source": {"type": "base64", "media_type": m.group(1), "data": m.group(2)}}


def text_of(content, images: list | None = None) -> str:
  """The text of a message's content. With `images`, each image part is appended to that list (as an
  Anthropic image block) and marked in the text by its number; without it, images are only noted."""
  if content is None:
    return ""
  if isinstance(content, str):
    return content
  parts = []
  for p in content:
    if isinstance(p, dict) and p.get("type") == "text":
      parts.append(p.get("text", ""))
    elif isinstance(p, dict) and p.get("type") in ("image_url", "input_image", "image"):
      block = image_block(p) if images is not None else None
      if block:
        images.append(block)
        parts.append(f"[image {len(images)}: attached after this transcript]")
      else:
        parts.append("[image omitted: the shim cannot pass images]")
    else:
      parts.append(str(p))
  return "\n".join(parts)


def render(messages: list[dict], images: list | None = None) -> tuple[str, str]:
  """Returns (system text, transcript text) for the non-system messages. Images of user and tool
  messages are collected into `images` when it is given."""
  system, lines = [], []
  for m in messages:
    role = m.get("role")
    if role in ("system", "developer"):
      system.append(text_of(m.get("content")))
    elif role == "user":
      lines.append(f"### user\n{text_of(m.get('content'), images)}")
    elif role == "assistant":
      body = text_of(m.get("content"))
      for tc in m.get("tool_calls") or []:
        f = tc.get("function", {})
        body += f"\n[tool_call id={tc.get('id')} name={f.get('name')}] {f.get('arguments')}"
      lines.append(f"### assistant\n{body}")
    elif role == "tool":
      lines.append(f"### tool result (for {m.get('tool_call_id')})\n{text_of(m.get('content'), images)}")
  return "\n\n".join(system), "\n\n".join(lines)


async def run_claude(model: str, effort: str, system: str, prompt: str, schema: dict | None,
                     resume: str | None = None, persist: bool = False, images: list | None = None) -> dict:
  with tempfile.NamedTemporaryFile("w", suffix=".txt", dir=WORKDIR, delete=False) as f:
    f.write(system)
    sys_file = f.name
  cmd = ["claude", "-p", "--restricted", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
         "--disable-slash-commands", "--setting-sources", "", "--tools", "",
         "--output-format", "stream-json", "--verbose",
         "--system-prompt-file", sys_file, "--model", model, "--effort", effort]
  if THINKING:
    cmd += ["--settings", '{"showThinkingSummaries":true}']
  if resume:
    cmd += ["--resume", resume, "--fork-session"]
  elif not persist:
    cmd += ["--no-session-persistence"]
  if schema is not None:
    cmd += ["--json-schema", json.dumps(schema)]
  stdin = prompt.encode()
  if images:
    # A user message with content blocks: the transcript text, then the images in the order it numbers them.
    cmd += ["--input-format", "stream-json"]
    stdin = (json.dumps({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": prompt}]
                                                      + images}}) + "\n").encode()
  try:
    async with SEM:
      proc = await asyncio.create_subprocess_exec(
          *cmd, cwd=WORKDIR, stdin=asyncio.subprocess.PIPE,
          stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
      try:
        out, err = await asyncio.wait_for(proc.communicate(stdin), TIMEOUT)
      except asyncio.TimeoutError:
        proc.kill()
        raise web.HTTPGatewayTimeout(text="claude -p timed out")
  finally:
    os.unlink(sys_file)
  # stream-json: one event per line. The final "result" event carries only the LAST text block of
  # the reply; Claude can interleave several text blocks with thinking in one turn (e.g. one action
  # per block), so the reply text is rebuilt from every text block since the last user event.
  res, texts, thoughts = None, [], []
  for line in out.decode(errors="replace").splitlines():
    try:
      ev = json.loads(line)
    except json.JSONDecodeError:
      continue
    kind = ev.get("type")
    if kind == "user":
      texts, thoughts = [], []
    elif kind == "assistant":
      thoughts += [c.get("thinking", "") for c in (ev.get("message") or {}).get("content") or []
                   if isinstance(c, dict) and c.get("type") == "thinking" and c.get("thinking", "").strip()]
      texts += [c.get("text", "") for c in (ev.get("message") or {}).get("content") or []
                if isinstance(c, dict) and c.get("type") == "text" and c.get("text", "").strip()]
    elif kind == "result":
      res = ev
  if res is None:
    raise web.HTTPBadGateway(text=f"claude -p failed: {err.decode()[-800:]} {out.decode()[-800:]}")
  if thoughts:
    res["thinking"] = "\n\n".join(thoughts)
  if len(texts) > 1 and not res.get("is_error"):
    res["result_last"] = res.get("result")
    res["result"] = "\n".join(texts)
    res["text_blocks"] = len(texts)
    res["text_list"] = texts
  return res


def parse_reply(res: dict) -> dict | None:
  """parse_turn over the whole reply, or block by block (merging content and tool calls in
  order) when the turn came as several text blocks that do not parse as one object."""
  whole = parse_turn(res.get("result") or "")
  blocks = res.get("text_list") or []
  if len(blocks) < 2:
    return whole
  parts = [parse_turn(b) for b in blocks]
  if not any(parts):
    return whole
  calls = [c for p in parts if p for c in p.get("tool_calls") or []]
  if whole and len(whole.get("tool_calls") or []) >= len(calls):
    return whole
  content = "\n".join(p.get("content") or "" for p in parts if p and (p.get("content") or "").strip())
  return {"content": content, "tool_calls": calls}


def clean_calls(raw: list, tools: list[dict]) -> tuple[list[dict], int]:
  """The tool calls worth returning for one turn, and how many were dropped.

  Tool calls reach the shim as text, and a text reply can run into a loop: one real call followed by
  hundreds of repeats of it, or of calls with no arguments. The API's own tool calling does not do
  that, and every such call costs the client a tool run and a result in its context. Dropped here:
  calls to tools the client did not offer, a call identical to the one before it, a third or later
  copy of the same call in the turn (a second copy is kept: running a check again after another
  action is normal), calls that lack a required argument (the first one is kept when nothing else is
  left, so the client can answer it with its own error), and calls beyond CLAUDE_SHIM_MAX_TOOL_CALLS."""
  required = {t["name"]: (t.get("parameters") or {}).get("required") or [] for t in tools}
  seen, last, good, bad = collections.Counter(), None, [], []
  for c in raw:
    if not isinstance(c, dict) or c.get("name") not in required:
      continue
    args = c.get("arguments")
    if isinstance(args, str):
      try:
        args = json.loads(args)
      except json.JSONDecodeError:
        args = None
    if not isinstance(args, dict):
      args = {}
    key = (c["name"], json.dumps(args, sort_keys=True))
    if key == last or seen[key] >= 2:
      continue
    seen[key] += 1
    last = key
    (good if all(k in args for k in required[c["name"]]) else bad).append({"name": c["name"], "arguments": args})
  kept = good or bad[:1]
  if MAX_CALLS > 0:
    kept = kept[:MAX_CALLS]
  return kept, len(raw) - len(kept)


def err_json(status: int, msg: str) -> web.Response:
  return web.json_response({"error": {"message": msg, "type": "shim_error", "code": status}}, status=status)


async def chat(request: web.Request) -> web.StreamResponse:
  if request.headers.get("Authorization", "") != f"Bearer {KEY}":
    return err_json(401, "bad key")
  body = await request.json()
  model = claude_model(body.get("model", ""))
  effort = EFFORTS.get(str(body.get("reasoning_effort") or "").lower(), DEFAULT_EFFORT)
  tools = [t["function"] for t in body.get("tools") or [] if t.get("type") == "function"]
  use_tools = bool(tools) and body.get("tool_choice") != "none"
  messages = body.get("messages", [])
  imgs: list = []
  system, transcript = render(messages, imgs)
  tail_imgs: list = []
  schema = json_schema = None
  resume, delta = None, ""
  if use_tools:
    catalog = json.dumps([{k: t.get(k) for k in ("name", "description", "parameters")} for t in tools])
    system = f"{SHIM_RULES}\n\n# Actions\n{catalog}\n\n# Harness system prompt\n{system}"
    schema = json.loads(json.dumps(TOOL_SCHEMA))
    schema["properties"]["tool_calls"]["items"]["properties"]["name"]["enum"] = sorted({t["name"] for t in tools})
    json_schema = schema
    if TEXT_JSON:
      schema = None  # one plain-text turn; --json-schema adds turns that re-read the context
    prompt = f"{transcript}\n\n### (now produce the next assistant turn: one JSON object only)"
    last = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
    if CHAIN and last >= 0:
      sid = SESSIONS.get(fingerprint(system, messages[:last + 1]))
      if not sid:
        log_miss(system, messages[:last + 1])
      if sid:
        _, tail = render(messages[last + 1:], tail_imgs)
        resume, delta = sid, f"{tail}\n\n### (now produce the next assistant turn: one JSON object only)"
  else:
    rf = body.get("response_format") or {}
    if rf.get("type") == "json_schema":
      schema = (rf.get("json_schema") or {}).get("schema")
    prompt = transcript

  t0 = time.time()
  retries = 0
  chained = bool(resume)
  if resume:
    res = await run_claude(model, effort, system, delta, schema, resume=resume, images=tail_imgs)
    if res.get("is_error") and int(res.get("api_error_status") or 0) != 429:
      chained = False  # the saved session is unusable: fall back to the full transcript
      res = await run_claude(model, effort, system, prompt, schema, persist=CHAIN and use_tools, images=imgs)
  else:
    res = await run_claude(model, effort, system, prompt, schema, persist=CHAIN and use_tools, images=imgs)
  so = None
  if use_tools and schema is None and not res.get("is_error"):
    so = parse_reply(res)
    if so is None and os.environ.get("CLAUDE_SHIM_DEBUG_PARSE"):
      r = res.get("result") or ""
      with open("shim_parse_fail.txt", "a") as f:
        f.write(json.dumps({"len": len(r), "head": r[:200], "tail": r[-200:], "stop": res.get("stop_reason"), "sub": res.get("subtype")}) + "\n")
    if so is None and not (res.get("result") or "").strip():
      # an empty reply (a native tool call attempt the CLI dropped): ask once more as text
      retries += 1
      nudge = "\n\n(Your last reply was empty. Write the JSON object now.)"
      if chained:
        res = await run_claude(model, effort, system, delta + nudge, schema, resume=resume, images=tail_imgs)
      else:
        res = await run_claude(model, effort, system, prompt + nudge, schema, persist=CHAIN and use_tools, images=imgs)
      so = None if res.get("is_error") else parse_reply(res)
    if so is None and not res.get("is_error"):  # still no valid reply: use the schema-enforced (multi-turn) mode
      retries += 1
      schema = json_schema
      if chained:
        res = await run_claude(model, effort, system, delta, schema, resume=resume, images=tail_imgs)
      else:
        res = await run_claude(model, effort, system, prompt, schema, persist=CHAIN and use_tools, images=imgs)
  # In schema mode Claude sometimes tries a native call to an action name ("No such tool")
  # and then gives up with no tool_calls; re-ask (at most twice) when that happened.
  while (use_tools and schema is not None and not res.get("is_error") and res.get("num_turns", 2) > 2
         and not (res.get("structured_output") or {}).get("tool_calls") and retries < 3):
    retries += 1
    if chained:
      res = await run_claude(model, effort, system, delta, schema, resume=resume, images=tail_imgs)
    else:
      res = await run_claude(model, effort, system, prompt, schema, persist=CHAIN and use_tools, images=imgs)
  if res.get("is_error"):
    status = int(res.get("api_error_status") or 502)
    log_transcript(t0, body, messages, "", [], None, error=f"{status}: {str(res.get('result'))[:300]}")
    return err_json(429 if status == 429 else 502, str(res.get("result"))[:1000])

  content, calls, dropped = res.get("result") or "", [], 0
  if use_tools:
    if so is None:
      so = res.get("structured_output") or {}
    content = so.get("content", "") or ""
    kept, dropped = clean_calls(so.get("tool_calls") or [], tools)
    calls = [{"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
              "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in kept]
  elif schema is not None and res.get("structured_output") is not None:
    content = json.dumps(res["structured_output"])

  if CHAIN and use_tools and res.get("session_id"):
    reply = {"role": "assistant", "content": content, "tool_calls": calls}
    key = fingerprint(system, messages + [reply])
    SESSIONS[key] = res["session_id"]
    HISTORY[key] = digests(messages + [reply])
    while len(SESSIONS) > MAX_SESSIONS:
      SESSIONS.popitem(last=False)
    while len(HISTORY) > 300:
      HISTORY.popitem(last=False)

  total_cost = res.get("total_cost_usd") or 0.0
  call_cost = total_cost - (SESSION_COST.get(resume, 0.0) if chained else 0.0)
  if res.get("session_id"):
    SESSION_COST[res["session_id"]] = total_cost
    while len(SESSION_COST) > MAX_SESSIONS:
      SESSION_COST.popitem(last=False)
  u = res.get("usage", {})
  prompt_tokens = u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0)
  usage = {"prompt_tokens": prompt_tokens, "completion_tokens": u.get("output_tokens", 0),
           "total_tokens": prompt_tokens + u.get("output_tokens", 0),
           "prompt_tokens_details": {"cached_tokens": u.get("cache_read_input_tokens", 0)}}
  with LOG.open("a") as f:
    f.write(json.dumps({"t": t0, "sec": round(time.time() - t0, 1), "model": model, "effort": effort,
                        "tools": use_tools, "chained": chained, "n_calls": len(calls), "dropped_calls": dropped, "retries": retries, "turns": res.get("num_turns"),
                        "text_blocks": res.get("text_blocks", 1), **usage,
                        "equiv_usd": round(call_cost, 6)}) + "\n")

  log_transcript(t0, body, messages, content, calls, usage)

  finish = "tool_calls" if calls else "stop"
  rid, created, name = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(t0), body.get("model", model)
  if not body.get("stream"):
    msg = {"role": "assistant", "content": content or None}
    if res.get("thinking"):
      msg["reasoning_content"] = res["thinking"]
    if calls:
      msg["tool_calls"] = calls
    return web.json_response({"id": rid, "object": "chat.completion", "created": created, "model": name,
                              "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                              "usage": usage})

  resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
  await resp.prepare(request)

  async def send(delta: dict, finish_reason=None, extra=None):
    chunk = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": name,
             "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}
    if extra:
      chunk.update(extra)
    await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())

  first = {"role": "assistant", "content": content or ""}
  if res.get("thinking"):
    first["reasoning_content"] = res["thinking"]
  await send(first)
  for i, c in enumerate(calls):
    await send({"tool_calls": [{"index": i, **c}]})
  await send({}, finish)
  if (body.get("stream_options") or {}).get("include_usage"):
    await resp.write(f"data: {json.dumps({'id': rid, 'object': 'chat.completion.chunk', 'created': created, 'model': name, 'choices': [], 'usage': usage})}\n\n".encode())
  await resp.write(b"data: [DONE]\n\n")
  await resp.write_eof()
  return resp


async def models(_request: web.Request) -> web.Response:
  return web.json_response({"object": "list", "data": [
      {"id": m, "object": "model"} for m in ("claude-opus-5-5", "sonnet", "haiku", "claude-shim")]})


def main() -> None:
  prune_sessions()
  app = web.Application(client_max_size=64 * 2**20)
  app.router.add_post("/v1/chat/completions", chat)
  app.router.add_post("/chat/completions", chat)
  app.router.add_get("/v1/models", models)
  app.router.add_get("/health", lambda _r: web.json_response({"ok": True}))
  web.run_app(app, host=os.environ.get("CLAUDE_SHIM_HOST", "0.0.0.0"),
              port=int(os.environ.get("CLAUDE_SHIM_PORT", "4100")))


if __name__ == "__main__":
  main()
