#!/usr/bin/env python3
"""启动 Qwen4-35B-A3B (256K 上下文) llama-server 与 Cloudflare Tunnel 内网穿透。

功能：
1. 自动加载 llama.cpp 二进制及 CUDA 动态库路径 (runtime_meta.json)。
2. 针对 NVIDIA L4 24GB VRAM 默认配置：256K 上下文 (-c 262144)、Flash Attention (-fa on)、
   KV 缓存 q8_0 量化 (-ctk q8_0 -ctv q8_0)、单并发独占 256K (-np 1)、mmap + lazy-mode on。
3. 等待 /health 就绪后自动拉起 Cloudflare Tunnel：
   - Quick Tunnel（默认）：免配置、强制 HTTP2 协议，自动输出 https://xxxx.trycloudflare.com 并支持断线自动重连。
   - Named Tunnel（提供 CF_TUNNEL_TOKEN）：绑定自定义固定域名，无需每次修改客户端 Base URL。
4. 可选启动空闲看门狗（Colab 场景无请求满 N 分钟自动释放算力）。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from download_model import MMPROJ_FILE, NGRAM_FILES, QUANT_FILES


def resolve_llama_runtime(bin_dir: Path) -> tuple[Path, dict[str, str]]:
    env = os.environ.copy()
    meta_file = bin_dir / "runtime_meta.json"
    server_bin: Path | None = None
    ld_paths: list[str] = []

    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        cand = Path(meta.get("llama_server", ""))
        if cand.is_file():
            server_bin = cand
        if meta.get("ld_library_path"):
            ld_paths.append(meta["ld_library_path"])

    if not server_bin:
        for p in bin_dir.rglob("llama-server"):
            if p.is_file() and os.access(p, os.X_OK):
                server_bin = p.resolve()
                break

    if not server_bin:
        which_bin = shutil.which("llama-server")
        if which_bin:
            server_bin = Path(which_bin)

    if not server_bin:
        raise FileNotFoundError(
            f"未找到 llama-server（检查目录: {bin_dir}）。请先运行 scripts/install_llamacpp.py"
        )

    if not ld_paths and bin_dir.exists():
        dirs = sorted({str(p.parent.resolve()) for p in bin_dir.rglob("*.so*") if p.is_file() or p.is_symlink()})
        if dirs:
            ld_paths.append(":".join(dirs))

    if ld_paths:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(ld_paths + ([existing] if existing else []))

    return server_bin, env


def is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", port))
            return False
        except OSError:
            return True


def pick_available_port(preferred: int, allow_fallback: bool) -> int:
    if not is_port_in_use(preferred):
        return preferred
    if not allow_fallback:
        raise RuntimeError(
            f"端口 {preferred} 已被占用（Google Colab 默认占用 8080 端口）。"
            " 请将 --port 改为未占用端口（如 18080）并同步更新 Cloudflare Named Tunnel 指向端口。"
        )
    for cand in range(preferred + 1, preferred + 50):
        if not is_port_in_use(cand):
            print(f"[Warn] 端口 {preferred} 已被系统占用（例如 Colab 内部服务），自动切换至空闲端口 {cand}。", flush=True)
            return cand
    raise RuntimeError(f"无法在 {preferred}..{preferred + 49} 范围内找到空闲端口。")


def wait_for_health(port: int, api_key: str, proc: subprocess.Popen, timeout_sec: int = 600) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout_sec
    last_status = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"\n❌ llama-server 提前退出 (exit code={proc.returncode})，请检查上方日志。")
            return False
        req = urllib.request.Request(url)
        if api_key:
            req.add_header("Authorization", f"Bearer {api_key}")
        try:
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except urllib.error.HTTPError as e:
            if e.code == 503 and last_status != "loading":
                print("[Health] 模型正在加载权重与分配 256K KV 缓存，请稍候...")
                last_status = "loading"
        except Exception:
            pass
        time.sleep(2)
    print(f"\n❌ 等待 llama-server 就绪超时 ({timeout_sec}s)。")
    return False


def print_connection_banner(public_url: str, port: int, alias: str, api_key: str, ctx_size: int) -> None:
    base_url = f"{public_url.rstrip('/')}/v1" if public_url else f"http://127.0.0.1:{port}/v1"
    auth_header = f' \\\n  -H "Authorization: Bearer {api_key}"' if api_key else ""
    print("\n" + "=" * 72)
    print("🚀 Qwen4-35B-A3B (GSQ-RCO) OpenAI 兼容 API 已就绪！")
    print("=" * 72)
    if public_url:
        print(f"🌐 公网 WebUI 聊天页 : {public_url}")
        print(f"🔌 OpenAI Base URL  : {base_url}")
    else:
        print(f"🔌 本地 Base URL    : {base_url}")
    print(f"🧠 Model ID         : {alias}")
    print(f"📏 Context Window   : {ctx_size:,} tokens ({ctx_size // 1024}K)")
    print(f"🔑 API Key          : {api_key if api_key else '(未开启鉴权)'}")
    print("-" * 72)
    print("📋 快速测试命令 (curl):")
    print(
        f'curl {base_url}/chat/completions \\\n'
        f'  -H "Content-Type: application/json"{auth_header} \\\n'
        f"  -d '{{\"model\":\"{alias}\",\"messages\":[{{\"role\":\"user\",\"content\":\"你好，请用一句话介绍你自己\"}}],\"max_tokens\":256}}'"
    )
    print("=" * 72 + "\n", flush=True)


def run_cloudflared_loop(
    port: int,
    protocol: str,
    cf_token: str,
    alias: str,
    api_key: str,
    ctx_size: int,
    url_file: Path | None,
    stop_event: threading.Event,
) -> None:
    cf_bin = shutil.which("cloudflared") or "/usr/local/bin/cloudflared"
    if not shutil.which(cf_bin) and not Path(cf_bin).exists():
        print("⚠️ 未检测到 cloudflared，跳过内网穿透。请先运行 scripts/install_llamacpp.py。")
        return

    cf_env = os.environ.copy()
    if cf_token:
        cf_env["TUNNEL_TOKEN"] = cf_token
        cmd = [
            cf_bin,
            "tunnel",
            "--no-autoupdate",
            "--protocol",
            protocol,
            "run",
        ]
        print(f"[CF Tunnel] 启动固定域名 Named Tunnel (protocol={protocol})...")
    else:
        cmd = [
            cf_bin,
            "tunnel",
            "--no-autoupdate",
            "--protocol",
            protocol,
            "--http-host-header",
            f"localhost:{port}",
            "--url",
            f"http://127.0.0.1:{port}",
        ]
        print(f"[CF Tunnel] 启动临时 Quick Tunnel (protocol={protocol})...")

    while not stop_event.is_set():
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=cf_env,
        )
        printed_url = False
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                if stop_event.is_set():
                    break
                if cf_token:
                    if "Registered tunnel connection" in line and not printed_url:
                        printed_url = True
                        print("✅ [CF Tunnel] Named Tunnel 已连接到 Cloudflare 边缘节点！")
                        print("   请使用你在 Cloudflare Zero Trust 中绑定的自定义域名访问（目标应指向 http://127.0.0.1:%d）。" % port)
                        print_connection_banner("", port, alias, api_key, ctx_size)
                else:
                    m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
                    if m and not printed_url:
                        printed_url = True
                        public_url = m.group(0)
                        if url_file:
                            url_file.parent.mkdir(parents=True, exist_ok=True)
                            url_file.write_text(
                                f"PUBLIC_URL={public_url}\nBASE_URL={public_url}/v1\nMODEL={alias}\n",
                                encoding="utf-8",
                            )
                        print_connection_banner(public_url, port, alias, api_key, ctx_size)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

        if stop_event.is_set():
            break
        print("⚠️ [CF Tunnel] 隧道连接中断，5 秒后自动重启...", flush=True)
        stop_event.wait(5)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="启动 Qwen4-35B-A3B (256K) llama-server + CF 内网穿透")
    parser.add_argument("--models-dir", default=os.environ.get("MODELS_DIR", "./models"))
    parser.add_argument("--bin-dir", default=os.environ.get("LLAMA_BIN_DIR", "./bin/llama.cpp"))
    parser.add_argument("--quant", default=os.environ.get("QUANT", "IQ3_XXS"), choices=list(QUANT_FILES.keys()))
    parser.add_argument("--ngram", default=os.environ.get("NGRAM_PRECISION", "BF16"), choices=list(NGRAM_FILES.keys()))
    parser.add_argument("--ctx-size", type=int, default=int(os.environ.get("CTX_SIZE", "262144")))
    parser.add_argument("--kv-cache-type", default=os.environ.get("KV_CACHE_TYPE", "q8_0"), choices=["q8_0", "q4_0", "f16"])
    parser.add_argument("--parallel", type=int, default=int(os.environ.get("PARALLEL", "1")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("BATCH_SIZE", "2048")))
    parser.add_argument("--ubatch-size", type=int, default=int(os.environ.get("UBATCH_SIZE", "512")))
    parser.add_argument("--reasoning-effort", default=os.environ.get("REASONING_EFFORT", "high"), choices=["xhigh", "high", "low", "off"])
    parser.add_argument("--enable-mtp", action="store_true", default=os.environ.get("ENABLE_MTP", "false").lower() == "true")
    parser.add_argument("--mtp-draft-max", type=int, default=int(os.environ.get("MTP_DRAFT_MAX", "3")))
    parser.add_argument("--enable-vision", action="store_true", default=os.environ.get("ENABLE_VISION", "false").lower() == "true")
    parser.add_argument("--alias", default=os.environ.get("MODEL_ALIAS", "qwen4-35b-a3b"))
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "18080")))
    parser.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    parser.add_argument("--no-tunnel", action="store_true", help="仅本地监听，不启动 cloudflared")
    parser.add_argument("--cf-token", default=os.environ.get("CF_TUNNEL_TOKEN", ""), help="可选：Cloudflare Named Tunnel Token")
    parser.add_argument("--cf-protocol", default=os.environ.get("CF_PROTOCOL", "http2"), choices=["http2", "quic", "auto"])
    parser.add_argument("--url-file", default=os.environ.get("TUNNEL_URL_FILE", "./tunnel_url.txt"))
    parser.add_argument("--idle-unassign-minutes", type=int, default=0, help="Colab 空闲 N 分钟自动停表（0=关闭）")
    parser.add_argument("--extra-args", default="", help="附加传给 llama-server 的原始参数")
    args = parser.parse_args()

    models_dir = Path(args.models_dir).resolve()
    bin_dir = Path(args.bin_dir).resolve()

    model_file = models_dir / QUANT_FILES[args.quant][0]
    ngram_file = models_dir / NGRAM_FILES[args.ngram][0]
    if not model_file.exists():
        raise FileNotFoundError(f"未找到模型文件: {model_file}，请先运行 scripts/download_model.py")
    if not ngram_file.exists():
        raise FileNotFoundError(f"未找到 N-gram 文件: {ngram_file}，请先运行 scripts/download_model.py")

    # 确保 -00002-of-00002.gguf 软链指向当前选择的 N-gram 精度，兼顾新旧版 llama.cpp
    shard2 = model_file.parent / model_file.name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf")
    rel_ngram = os.path.relpath(ngram_file, model_file.parent)
    if shard2.is_symlink() or shard2.exists():
        shard2.unlink()
    os.symlink(rel_ngram, shard2)

    server_bin, env = resolve_llama_runtime(bin_dir)

    # Colab 默认会占用 8080 端口；Quick Tunnel 模式下若端口被占自动切到空闲端口
    args.port = pick_available_port(args.port, allow_fallback=not bool(args.cf_token.strip()))

    raw_key = args.api_key.strip()
    if raw_key.lower() in {"none", "off", "disable"}:
        api_key = ""
    elif raw_key:
        api_key = raw_key
    else:
        api_key = f"sk-qwen4-{secrets.token_urlsafe(18)}"

    cmd = [
        str(server_bin),
        "-m",
        str(model_file),
        "--ple",
        str(ngram_file),
        "--alias",
        args.alias,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "-ngl",
        "99",
        "-c",
        str(args.ctx_size),
        "-np",
        str(args.parallel),
        "-b",
        str(args.batch_size),
        "-ub",
        str(args.ubatch_size),
        "-fa",
        "on",
        "-ctk",
        args.kv_cache_type,
        "-ctv",
        args.kv_cache_type,
        "--load-mode",
        "mmap",
        "--lazy-mode",
        "on",
        "--jinja",
        "--reasoning-effort",
        args.reasoning_effort,
        "--temp",
        "1.0",
        "--top-p",
        "0.95",
        "--top-k",
        "20",
        "--metrics",
        "--slots",
    ]

    if api_key:
        cmd += ["--api-key", api_key]

    if args.enable_mtp:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.mtp_draft_max)]

    if args.enable_vision:
        mmproj_path = models_dir / MMPROJ_FILE[0]
        if not mmproj_path.exists():
            raise FileNotFoundError(f"已启用视觉但未找到 {mmproj_path}，请加 --vision 重新下载。")
        cmd += ["--mmproj", str(mmproj_path)]

    if args.extra_args.strip():
        cmd += args.extra_args.strip().split()

    # 打印脱敏启动命令
    redacted_cmd = []
    skip_next = False
    for tok in cmd:
        if skip_next:
            redacted_cmd.append("***")
            skip_next = False
        elif tok == "--api-key":
            redacted_cmd.append(tok)
            skip_next = True
        else:
            redacted_cmd.append(tok)
    print("[Launch]", " ".join(redacted_cmd), flush=True)

    stop_event = threading.Event()
    server_proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def stream_server_logs() -> None:
        assert server_proc.stdout is not None
        for line in server_proc.stdout:
            print(line, end="", flush=True)

    log_thread = threading.Thread(target=stream_server_logs, daemon=True)
    log_thread.start()

    def handle_signal(signum, _frame):
        print(f"\n[Signal] 收到退出信号 ({signum})，正在优雅停止服务与隧道...", flush=True)
        stop_event.set()
        if server_proc.poll() is None:
            server_proc.terminate()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    if not wait_for_health(args.port, api_key, server_proc):
        stop_event.set()
        if server_proc.poll() is None:
            server_proc.terminate()
        log_thread.join(timeout=3)
        return 1

    # 启动空闲看门狗（可选，Colab 省算力）
    if args.idle_unassign_minutes > 0:
        from idle_unassign import start_watchdog_thread

        start_watchdog_thread(
            port=args.port,
            api_key=api_key,
            idle_minutes=args.idle_unassign_minutes,
            stop_event=stop_event,
        )

    # 启动 Cloudflare 内网穿透
    tunnel_thread: threading.Thread | None = None
    if args.no_tunnel:
        print_connection_banner("", args.port, args.alias, api_key, args.ctx_size)
    else:
        url_file = Path(args.url_file).resolve() if args.url_file else None
        tunnel_thread = threading.Thread(
            target=run_cloudflared_loop,
            args=(
                args.port,
                args.cf_protocol,
                args.cf_token.strip(),
                args.alias,
                api_key,
                args.ctx_size,
                url_file,
                stop_event,
            ),
            daemon=True,
        )
        tunnel_thread.start()

    try:
        rc = server_proc.wait()
    finally:
        stop_event.set()
        if tunnel_thread and tunnel_thread.is_alive():
            tunnel_thread.join(timeout=6)
    return rc


if __name__ == "__main__":
    sys.exit(main())
