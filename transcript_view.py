#!/usr/bin/env python3
"""Print conversations from the shim's transcripts (local dev runs only).

  python3 transcript_view.py <conv-id | client log file> ... [--dir transcripts] [--full]

A conversation id is the `conv` field of a transcript line: sha1(system prompt + NUL + first user
message)[:12]. Instead of ids you can pass a client's log file: every line of the form
`[role] start t=<seconds>s conv=<id>` in it names a conversation to print. Each conversation is
printed in order: the messages sent to the model (tool results, client messages) and each reply
(text and tool calls). Tool results are cut to 600 characters unless --full.
"""

import argparse
import glob
import json
import os
import re


def load(dirname: str) -> dict[str, list[dict]]:
  convs: dict[str, list[dict]] = {}
  for f in sorted(glob.glob(os.path.join(dirname, "*.jsonl"))):
    for line in open(f, encoding="utf-8"):
      rec = json.loads(line)
      convs.setdefault(rec["conv"], []).append(rec)
  return convs


def text(content) -> str:
  if isinstance(content, list):
    return "\n".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
  return content or ""


def show(conv: str, recs: list[dict], full: bool) -> None:
  cut = (lambda s: s) if full else (lambda s: s if len(s) <= 600 else s[:300] + f"\n[... {len(s) - 600} chars ...]\n" + s[-300:])
  for n, r in enumerate(recs, 1):
    tag = " (history rewritten)" if r["reset"] and n > 1 else ""
    print(f"\n----- call {n}  conv={conv}  {r['sec']}s  {r.get('usage') or ''}{tag}")
    for m in r["new"]:
      role = m.get("role")
      if role in ("system", "developer") and n > 1 and not full:
        continue
      body = text(m.get("content"))
      if role == "assistant" and m.get("tool_calls"):
        body += "\n" + "\n".join(f"-> {c['function']['name']}({c['function']['arguments'][:300]})" for c in m["tool_calls"])
      print(f"[{role}] {cut(body)}")
    rep = r["reply"]
    if r.get("error"):
      print(f"[ERROR] {r['error']}")
    print(f"[assistant] {rep['content']}")
    for c in rep["tool_calls"]:
      print(f"  -> {c['name']}({c['arguments'] if full else c['arguments'][:400]})")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("targets", nargs="+")
  ap.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "transcripts"))
  ap.add_argument("--full", action="store_true")
  a = ap.parse_args()
  convs = load(a.dir)
  order: list[tuple[str, str]] = []
  for t in a.targets:
    if os.path.isfile(t):
      for line in open(t, encoding="utf-8", errors="replace"):
        m = re.search(r"\[(\w+)\] start t=(\d+)s conv=([0-9a-f]{12})", line)
        if m and (m.group(3), m.group(1)) not in order:
          order.append((m.group(3), m.group(1)))
    else:
      order.append((t, "?"))
  for conv, role in order:
    recs = convs.get(conv)
    print(f"\n========== {role} conv={conv}: {len(recs or [])} call(s)")
    if recs:
      show(conv, recs, a.full)


if __name__ == "__main__":
  main()
