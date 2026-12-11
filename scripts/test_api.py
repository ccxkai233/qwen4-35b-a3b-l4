#!/usr/bin/env python3
"""Qwen4-35B-A3B OpenAI 兼容 API 冒烟测试与长上下文测速工具。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request


def request_json(url: str, api_key: str, payload: dict | None = None, timeout: int = 120) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_chat(base_url: str, api_key: str, model: str, prompt: str, max_tokens: int, reasoning_effort: str) -> None:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "reasoning_effort": reasoning_effort,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    in_thinking = False
    usage: dict = {}

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content")
            ct = delta.get("content")
            if (rc or ct) and first_tok_t is None:
                first_tok_t = time.perf_counter() - t0
            if rc:
                if not in_thinking:
                    print("\n--- [Thinking] ---", flush=True)
                    in_thinking = True
                print(rc, end="", flush=True)
            if ct:
                if in_thinking:
                    print("\n--- [Answer] ---", flush=True)
                    in_thinking = False
                print(ct, end="", flush=True)

    total = time.perf_counter() - t0
    print("\n")
    print(f"[Timing] TTFT: {first_tok_t:.2f}s | Total: {total:.2f}s" if first_tok_t else f"[Timing] Total: {total:.2f}s")
    if usage:
        print(f"[Usage]  {json.dumps(usage, ensure_ascii=False)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="测试 Qwen4-35B-A3B OpenAI 兼容接口")
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:18080/v1"))
    parser.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    parser.add_argument("--model", default=os.environ.get("MODEL_ALIAS", "qwen4-35b-a3b"))
    parser.add_argument("--prompt", default="用三句话解释为什么 Qwen4 的混合注意力（30层线性注意力 + 10层稀疏注意力）适合在 24GB 显存上跑 256K 长上下文。")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--reasoning-effort", default="low", choices=["off", "low", "high", "xhigh"])
    parser.add_argument("--long-ctx-kb", type=int, default=0, help="可选：填充 N KB 合成上下文做大海捞针长文本测试（如 64 表示 ~20K tokens）")
    args = parser.parse_args()

    root = args.base_url.rstrip("/")
    if root.endswith("/v1"):
        health_url = root[:-3] + "/health"
    else:
        health_url = root + "/health"
        root = root + "/v1"

    print(f"[1/3] 检查健康状态: {health_url}")
    health = request_json(health_url, args.api_key)
    print("      ->", health)

    print(f"[2/3] 拉取模型列表: {root}/models")
    models = request_json(f"{root}/models", args.api_key)
    ids = [m.get("id") for m in models.get("data", [])]
    print("      ->", ids)

    prompt = args.prompt
    if args.long_ctx_kb > 0:
        needle = "SECRET_NEEDLE_CODE = L4-256K-QWEN4-OK-9981"
        filler = "这是一段用于长上下文吞吐与 KV 缓存显存稳定性测试的背景填充文本，不包含关键密码。\n"
        half_bytes = (args.long_ctx_kb * 1024) // 2
        pad = filler * max(1, half_bytes // len(filler.encode("utf-8")))
        prompt = f"{pad}\n重要记录：{needle}\n{pad}\n请仅输出上面背景文本中的 SECRET_NEEDLE_CODE 的值。"
        print(f"[3/3] 执行长上下文大海捞针测试 (~{len(prompt.encode('utf-8')) / 1024:.1f} KB)...")
    else:
        print("[3/3] 执行流式对话测试...")

    stream_chat(root, args.api_key, args.model, prompt, args.max_tokens, args.reasoning_effort)
    return 0


if __name__ == "__main__":
    sys.exit(main())
