#!/usr/bin/env python3
"""自动安装支持 Qwen4 架构的 llama.cpp (NVIDIA CUDA / L4 sm_89)。

安装策略：
1. 优先从 ggml-org/llama.cpp GitHub Releases 自动拉取最新预编译 Ubuntu CUDA 二进制与 cudart 运行库（~15 秒完成）。
2. 自动执行 `llama-server --list-devices` 验证 CUDA GPU 是否可用。
3. 若宿主机驱动版本过低导致预编译包无法初始化 CUDA，自动回退至源码编译（-DGGML_CUDA=ON，针对 L4 sm_89 优化）。
4. 支持指定缓存目录（如 Google Drive），二次启动免重复下载/编译。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15"
LLAMA_REPO_URL = "https://github.com/ggml-org/llama.cpp.git"
USER_AGENT = "qwen4-35b-a3b-l4-installer/1.0"


def detect_gpu_and_cuda() -> tuple[str, tuple[int, int] | None, str]:
    """返回 (gpu_name, (cuda_major, cuda_minor), compute_cap_digits)。"""
    gpu_name = "Unknown"
    compute_cap = "89"  # NVIDIA L4 Ada Lovelace 默认 sm_89
    cuda_ver: tuple[int, int] | None = None

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            gpu_name = parts[0]
            if len(parts) > 1 and parts[1]:
                compute_cap = parts[1].replace(".", "")
    except Exception:
        pass

    try:
        smi = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.DEVNULL)
        m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", smi)
        if m:
            cuda_ver = (int(m.group(1)), int(m.group(2)))
    except Exception:
        pass

    return gpu_name, cuda_ver, compute_cap


def collect_lib_dirs(root: Path) -> list[str]:
    dirs: set[str] = set()
    for p in root.rglob("*.so*"):
        if p.is_file() or p.is_symlink():
            dirs.add(str(p.parent.resolve()))
    return sorted(dirs)


def find_llama_server(root: Path) -> Path | None:
    for p in root.rglob("llama-server"):
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()
    return None


def verify_cuda_binary(server_bin: Path, bin_root: Path) -> bool:
    """运行 llama-server --list-devices 确认能识别 CUDA 设备且版本支持 Qwen4 (--ple)。"""
    env = os.environ.copy()
    lib_dirs = collect_lib_dirs(bin_root)
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([existing_ld] if existing_ld else []))

    try:
        help_res = subprocess.run(
            [str(server_bin), "--help"],
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
        )
        help_out = (help_res.stdout or "") + (help_res.stderr or "")
        if "--ple" not in help_out:
            print("[Warn] 检测到现有 llama-server 不包含 --ple 参数（版本可能早于 Qwen4 支持）。")
            return False

        dev_res = subprocess.run(
            [str(server_bin), "--list-devices"],
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
        )
        dev_out = (dev_res.stdout or "") + (dev_res.stderr or "")
        print("[Check] llama-server --list-devices 输出:")
        for line in dev_out.strip().splitlines()[:10]:
            print("  ", line)
        if dev_res.returncode == 0 and re.search(r"CUDA\d|NVIDIA", dev_out, re.IGNORECASE):
            return True
    except Exception as exc:
        print(f"[Warn] 验证二进制失败: {exc}")
    return False


def download_file(url: str, dst: Path) -> None:
    print(f"[Download] {url}")
    if shutil.which("curl"):
        subprocess.run(
            ["curl", "-fL", "--retry", "3", "--progress-bar", "-o", str(dst), url],
            check=True,
        )
        return
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dst, "wb") as f:
        shutil.copyfileobj(resp, f)


def parse_cuda_tuple(name: str) -> tuple[int, int]:
    m = re.search(r"cuda-(\d+)\.(\d+)", name)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def install_prebuilt(bin_dir: Path, cuda_ver: tuple[int, int] | None) -> Path | None:
    """下载最新 ggml-org/llama.cpp Ubuntu CUDA 预编译包与对应 cudart。"""
    req = urllib.request.Request(
        LLAMA_RELEASES_API,
        headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
    )
    gh_token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if gh_token:
        req.add_header("Authorization", f"Bearer {gh_token}")

    with urllib.request.urlopen(req, timeout=30) as resp:
        releases = json.loads(resp.read().decode("utf-8"))

    chosen_release = None
    bin_asset = None
    cudart_asset = None

    for rel in releases:
        assets = rel.get("assets", [])
        cuda_bins = [
            a
            for a in assets
            if re.match(r"^llama-b\d+-bin-ubuntu-cuda-\d+\.\d+-x64\.tar\.gz$", a["name"])
        ]
        if not cuda_bins:
            continue

        # 优先选择 <= 宿主机驱动支持的最高 CUDA 版本；未知时优先较低版本（如 12.8）兼容性最好
        cuda_bins.sort(key=lambda a: parse_cuda_tuple(a["name"]))
        if cuda_ver:
            compatible = [a for a in cuda_bins if parse_cuda_tuple(a["name"]) <= cuda_ver]
            picked = compatible[-1] if compatible else cuda_bins[0]
        else:
            picked = cuda_bins[0]

        picked_cuda = parse_cuda_tuple(picked["name"])
        cudart_name_pat = f"cuda-{picked_cuda[0]}.{picked_cuda[1]}-x64.tar.gz"
        matching_cudart = next(
            (a for a in assets if a["name"].startswith("cudart-") and a["name"].endswith(cudart_name_pat)),
            None,
        )
        chosen_release = rel["tag_name"]
        bin_asset = picked
        cudart_asset = matching_cudart
        break

    if not bin_asset:
        print("[Warn] 未在 GitHub Releases 找到 Ubuntu CUDA x64 预编译包。")
        return None

    print(f"[Release] 选中 llama.cpp {chosen_release} | {bin_asset['name']}")
    if bin_dir.exists():
        shutil.rmtree(bin_dir)
    bin_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for asset in [bin_asset, cudart_asset]:
            if not asset:
                continue
            archive = tmp / asset["name"]
            download_file(asset["browser_download_url"], archive)
            with tarfile.open(archive, "r:gz") as tf:
                tf.extractall(bin_dir)

    server_bin = find_llama_server(bin_dir)
    if server_bin and verify_cuda_binary(server_bin, bin_dir):
        (bin_dir / ".version").write_text(f"{chosen_release}\n", encoding="utf-8")
        return server_bin

    print("[Warn] 预编译 CUDA 二进制未能通过本机驱动检测，将回退至源码编译。")
    return None


def build_from_source(bin_dir: Path, src_dir: Path, compute_cap: str) -> Path:
    print(f"[Build] 开始从源码编译 llama.cpp (GGML_CUDA=ON, sm_{compute_cap})...")
    if not src_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", LLAMA_REPO_URL, str(src_dir)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(src_dir), "pull", "--ff-only"], check=False)

    build_dir = src_dir / "build"
    cmake_cmd = [
        "cmake",
        "-B",
        str(build_dir),
        "-S",
        str(src_dir),
        "-DGGML_CUDA=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={compute_cap}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DLLAMA_CURL=OFF",
    ]
    subprocess.run(cmake_cmd, check=True)
    jobs = str(max(1, os.cpu_count() or 4))
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "llama-server", "llama-cli", "-j", jobs],
        check=True,
    )

    if bin_dir.exists():
        shutil.rmtree(bin_dir)
    bin_dir.mkdir(parents=True, exist_ok=True)

    built_bin_dir = build_dir / "bin"
    for item in built_bin_dir.iterdir():
        dst = bin_dir / item.name
        if item.is_symlink():
            os.symlink(os.readlink(item), dst)
        elif item.is_file():
            shutil.copy2(item, dst)

    server_bin = find_llama_server(bin_dir)
    if not server_bin:
        raise RuntimeError("源码编译完成但未找到 llama-server 可执行文件。")
    if not verify_cuda_binary(server_bin, bin_dir):
        raise RuntimeError("源码编译的 llama-server 仍无法识别 CUDA 设备，请检查 nvcc 与 NVIDIA 驱动。")
    (bin_dir / ".version").write_text("source-build\n", encoding="utf-8")
    return server_bin


def ensure_cloudflared() -> Path:
    existing = shutil.which("cloudflared")
    if existing:
        print(f"[Skip] cloudflared 已安装: {existing}")
        return Path(existing)

    print("[Install] 正在安装 cloudflared...")
    target = Path("/usr/local/bin/cloudflared")
    if os.geteuid() == 0:
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        download_file(url, target)
        target.chmod(0o755)
        return target

    local_bin = Path.home() / ".local" / "bin"
    local_bin.mkdir(parents=True, exist_ok=True)
    target = local_bin / "cloudflared"
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    download_file(url, target)
    target.chmod(0o755)
    return target


def write_env_helper(bin_dir: Path, server_bin: Path) -> None:
    lib_dirs = collect_lib_dirs(bin_dir)
    meta = {
        "llama_server": str(server_bin),
        "bin_dir": str(bin_dir.resolve()),
        "ld_library_path": ":".join(lib_dirs),
    }
    (bin_dir / "runtime_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="安装支持 Qwen4 的 llama.cpp (CUDA) 与 cloudflared")
    parser.add_argument("--bin-dir", default="./bin/llama.cpp", help="llama.cpp 二进制安装目录")
    parser.add_argument("--src-dir", default="/tmp/llama.cpp-src", help="回退源码编译时的临时源码目录")
    parser.add_argument("--cache-dir", default="", help="可选：持久化缓存目录（如 Google Drive）")
    parser.add_argument("--force-source", action="store_true", help="强制从源码编译（针对本机 sm 架构）")
    parser.add_argument("--force-reinstall", action="store_true", help="忽略已有安装，强制重新安装")
    parser.add_argument("--skip-cloudflared", action="store_true", help="跳过安装 cloudflared")
    args = parser.parse_args()

    bin_dir = Path(args.bin_dir).resolve()
    gpu_name, cuda_ver, compute_cap = detect_gpu_and_cuda()
    cuda_str = f"{cuda_ver[0]}.{cuda_ver[1]}" if cuda_ver else "未知"
    print(f"[GPU] {gpu_name} | Compute Cap: sm_{compute_cap} | Driver CUDA: {cuda_str}")

    server_bin = None if args.force_reinstall else find_llama_server(bin_dir)
    if server_bin and verify_cuda_binary(server_bin, bin_dir):
        print(f"[Skip] 已检测到可用的 llama-server: {server_bin}")
    else:
        # 尝试从缓存目录恢复
        cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else None
        if cache_dir and cache_dir.exists() and find_llama_server(cache_dir) and not args.force_reinstall:
            print(f"[Cache] 尝试从缓存恢复: {cache_dir}")
            if bin_dir.exists():
                shutil.rmtree(bin_dir)
            shutil.copytree(cache_dir, bin_dir, symlinks=True)
            cand = find_llama_server(bin_dir)
            if cand and verify_cuda_binary(cand, bin_dir):
                server_bin = cand
                print(f"[Cache] 缓存恢复成功: {server_bin}")

        if not server_bin:
            if not args.force_source:
                try:
                    server_bin = install_prebuilt(bin_dir, cuda_ver)
                except Exception as exc:
                    print(f"[Warn] 预编译包拉取异常 ({exc})，将回退至源码编译。")
            if not server_bin:
                server_bin = build_from_source(bin_dir, Path(args.src_dir), compute_cap)

            if cache_dir:
                print(f"[Cache] 保存二进制缓存到: {cache_dir}")
                if cache_dir.exists():
                    shutil.rmtree(cache_dir)
                cache_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(bin_dir, cache_dir, symlinks=True)

    write_env_helper(bin_dir, server_bin)
    print(f"✅ llama-server 就绪: {server_bin}")

    if not args.skip_cloudflared:
        cf_bin = ensure_cloudflared()
        print(f"✅ cloudflared 就绪: {cf_bin}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
