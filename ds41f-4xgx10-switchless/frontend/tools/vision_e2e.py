#!/usr/bin/env python3
"""Images end to end, through dsfront and the engine (docs/vision.md, "End to end"); stdlib only.

    vision_e2e.py URL KEY_FILE SCREENSHOT.png

URL is dsfront's (http://127.0.0.1:8888). SCREENSHOT.png is tools/vision_golden.py's test screenshot
(a window titled "Terminal - build log", lines of a build log, a red rectangle's outline and a green
disc); the other images are made here. Greedy answers; each check looks for a word in the answer.
"""
import base64
import http.client
import json
import struct
import sys
import time
import urllib.parse
import zlib

BASE = urllib.parse.urlparse(sys.argv[1])
KEY = open(sys.argv[2]).read().strip()
SHOT = "data:image/png;base64," + base64.b64encode(open(sys.argv[3], "rb").read()).decode()
FAILS = []


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def png(w, h, rgb):
    row = b"\x00" + bytes(rgb) * w
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    b = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(row * h)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(b).decode()


def chat(messages, **kw):
    body = dict({"messages": messages, "temperature": 0, "max_tokens": 300}, **kw)
    c = http.client.HTTPConnection(BASE.hostname, BASE.port, timeout=900)
    t = time.time()
    c.request("POST", "/v1/chat/completions", body=json.dumps(body),
              headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    r = c.getresponse()
    b = json.loads(r.read())
    c.close()
    if r.status != 200:
        return r.status, b, "", time.time() - t
    m = b["choices"][0]["message"]
    return r.status, b, (m.get("content") or "") + json.dumps(m.get("tool_calls") or ""), time.time() - t


def img(u):
    return {"type": "image_url", "image_url": {"url": u}}


def usage(b):
    u = b.get("usage", {})
    return f"prompt {u.get('prompt_tokens')}, cached {u.get('prompt_tokens_details', {}).get('cached_tokens')}"


def main():
    for name, rgb in [("red", (230, 20, 20)), ("blue", (20, 40, 230)), ("green", (20, 200, 40))]:
        s, b, a, t = chat([{"role": "user", "content": [img(png(64, 64, rgb)), {"type": "text", "text": "What colour is this image? Answer in one word."}]}])
        check(s == 200 and name in a.lower(), f"a {name} square: {a.strip()[:60]!r} ({t:.1f} s, {usage(b)})")

    q = [{"role": "user", "content": [img(SHOT), {"type": "text", "text": "What is the title of the window in this screenshot? Quote it exactly."}]}]
    s, b, a, t = chat(q)
    check(s == 200 and "terminal" in a.lower() and "build log" in a.lower(), f"the screenshot's title: {a.strip()[:80]!r} ({t:.1f} s, {usage(b)})")
    q2 = q + [{"role": "assistant", "content": a}, {"role": "user", "content": "What colour is the filled circle on the right?"}]
    s, b, a2, t = chat(q2)
    cached = b.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0) if s == 200 else 0
    check(s == 200 and "green" in a2.lower(), f"a follow-up about the same screenshot: {a2.strip()[:60]!r} ({t:.1f} s, {usage(b)})")
    check(cached >= b.get("usage", {}).get("prompt_tokens", 1) - 64, "the follow-up reuses the turn with the image")

    # computer use: the screenshot comes back as a tool result
    tools = [{"type": "function", "function": {"name": "screenshot", "description": "Take a screenshot of the screen",
              "parameters": {"type": "object", "properties": {}}}}]
    msgs = [{"role": "system", "content": "You operate a computer. Use the screenshot tool to see the screen."},
            {"role": "user", "content": "Take a screenshot, then tell me which module the build log's \"line 6\" compiles."}]
    s, b, a, t = chat(msgs, tools=tools)
    calls = b["choices"][0]["message"].get("tool_calls") if s == 200 else None
    check(bool(calls) and calls[0]["function"]["name"] == "screenshot", f"asks for a screenshot ({t:.1f} s)")
    if calls:
        msgs += [b["choices"][0]["message"], {"role": "tool", "tool_call_id": calls[0]["id"], "content": [img(SHOT)]}]
        s, b, a, t = chat(msgs, tools=tools)
        check(s == 200 and "module_6" in a, f"reads the screenshot in the tool result: {a.strip()[:90]!r} ({t:.1f} s, {usage(b)})")

    s, b, a, t = chat([{"role": "user", "content": "What is 17 * 23? Answer with the number."}])
    check(s == 200 and "391" in a, f"text alone still works: {a.strip()[:40]!r}")
    print(f"{len(FAILS)} failures")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
