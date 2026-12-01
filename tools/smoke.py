#!/usr/bin/env python3
"""Quick end-to-end smoke test (chat, tool call, and 64x64 PNG image) against the local server."""
import argparse
import base64
import json
import struct
import urllib.request
import zlib


def make_test_png() -> str:
    """Generate a tiny 64x64 red square with a blue center square (no Pillow required)."""
    w, h = 64, 64
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            if 16 <= x < 48 and 16 <= y < 48:
                row.extend((0, 0, 255))
            else:
                row.extend((255, 0, 0))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}/v1/chat/completions"

    r1 = post(url, {
        "model": a.model,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 16,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    print("1) Chat:", repr(r1["choices"][0]["message"]["content"]))

    r2 = post(url, {
        "model": a.model,
        "messages": [{"role": "user", "content": "What is the weather in Tokyo? Use the tool."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }],
        "max_tokens": 128,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    print("2) Tool:", r2["choices"][0]["message"].get("tool_calls"))

    r3 = post(url, {
        "model": a.model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": make_test_png()}},
                {"type": "text", "text": "Describe the two colors and shapes in this image in one sentence."},
            ],
        }],
        "max_tokens": 64,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    print("3) Image:", repr(r3["choices"][0]["message"]["content"]))


if __name__ == "__main__":
    main()
