#!/usr/bin/env python3
"""Colab 空闲自动释放看门狗。

通过周期性轮询 llama-server 的 /slots 接口检查是否存在活跃推理任务；
当所有 slot 持续空闲超过设定分钟数后，自动调用 google.colab.runtime.unassign() 释放 L4 算力。
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request


def _has_active_slot(port: int, api_key: str) -> bool:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/slots")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=5) as resp:
        slots = json.loads(resp.read().decode("utf-8"))
    return any(bool(s.get("is_processing")) for s in slots)


def start_watchdog_thread(
    port: int,
    api_key: str,
    idle_minutes: int,
    stop_event: threading.Event,
    poll_interval_sec: int = 30,
) -> threading.Thread:
    def _loop() -> None:
        print(f"[Watchdog] 已启用空闲自动释放：连续空闲 {idle_minutes} 分钟将自动释放 Colab 运行时。")
        idle_since = time.time()
        threshold = idle_minutes * 60
        while not stop_event.is_set():
            stop_event.wait(poll_interval_sec)
            if stop_event.is_set():
                break
            try:
                if _has_active_slot(port, api_key):
                    idle_since = time.time()
                    continue
            except Exception:
                continue

            elapsed = time.time() - idle_since
            if elapsed >= threshold:
                print(f"[Watchdog] 连续空闲已达 {elapsed / 60:.1f} 分钟，正在释放 Colab 算力...")
                try:
                    from google.colab import runtime

                    runtime.unassign()
                except Exception as exc:
                    print(f"[Watchdog] 非 Colab 环境或释放失败: {exc}")
                return

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t
