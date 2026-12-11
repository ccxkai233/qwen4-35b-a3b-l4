#!/usr/bin/env python3
"""高速下载 ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF 模型及配套 N-gram 表。

特性：
- 默认拉取 IQ3_XXS (3.25 bpw, 15.54 GB 文件 / 14.03 GB VRAM，官方基准平均分 100.2% 恢复率)。
- 支持选择 BF16 (40.96 GB, 官方基准原精度) 或 Q8_0 (21.76 GB, 省空间/更快下载) N-gram 表。
- 自动维护 llama.cpp 所需的分片软链接 `*-00002-of-00002.gguf`（不占用双倍磁盘）。
- 可选下载视觉投影模块 `mmproj-Qwen4-35B-A3B-BF16.gguf` (0.90 GB)。
- 下载前自动校验可用磁盘空间并启用 HF 高速传输。
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"

QUANT_FILES = {
    "IQ2_S": ("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", 13.4),
    "Q2_K_XL": ("Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf", 14.5),
    "IQ3_XXS": ("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 15.6),
    "IQ3_S": ("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 16.7),
}

NGRAM_FILES = {
    "BF16": ("ngram/Qwen4-35B-A3B-ngram-BF16.gguf", 41.0),
    "Q8_0": ("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 21.8),
}

MMPROJ_FILE = ("mmproj-Qwen4-35B-A3B-BF16.gguf", 0.9)


def ensure_hf_hub() -> None:
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        print("[Install] 安装 huggingface_hub 与 hf_transfer...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub[hf_transfer]"],
            check=True,
        )


def check_disk_space(target_dir: Path, required_gb: float) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    free_gb = usage.free / (1024**3)
    print(f"[Disk] 目标目录 {target_dir} 剩余空间: {free_gb:.1f} GiB | 预计需下载: ~{required_gb:.1f} GB")
    if free_gb < required_gb + 3.0:
        print(
            f"[Warn] 磁盘剩余空间偏紧（剩余 {free_gb:.1f} GiB，需求 ~{required_gb:.1f} GB）。"
            " 若空间不足，可切换 --ngram Q8_0 节省 ~19 GB 磁盘。"
        )


def download_hf_file(repo_id: str, filename: str, local_dir: Path, token: str | None) -> Path:
    from huggingface_hub import hf_hub_download

    dest = local_dir / filename
    if dest.exists() and dest.stat().st_size > 100 * 1024 * 1024:
        size_gb = dest.stat().st_size / 1e9
        print(f"[Skip] 已存在: {dest} ({size_gb:.2f} GB)")
        return dest

    print(f"[Download] {repo_id} :: {filename}")
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(local_dir),
        token=token or None,
    )
    out = Path(path)
    print(f"[Done] {out} ({out.stat().st_size / 1e9:.2f} GB)")
    return out


def link_ngram_shard(model_path: Path, ngram_path: Path) -> Path:
    shard2_name = model_path.name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf")
    shard2_path = model_path.parent / shard2_name
    rel_target = os.path.relpath(ngram_path, model_path.parent)

    if shard2_path.is_symlink() or shard2_path.exists():
        shard2_path.unlink()
    os.symlink(rel_target, shard2_path)
    print(f"[Link] {shard2_path.name} -> {rel_target}")
    return shard2_path


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="下载 Qwen4-35B-A3B GSQ-RCO GGUF 模型与 N-gram 表")
    parser.add_argument("--repo", default=os.environ.get("MODEL_REPO", DEFAULT_REPO), help="HuggingFace 仓库")
    parser.add_argument(
        "--quant",
        default=os.environ.get("QUANT", "IQ3_XXS"),
        choices=list(QUANT_FILES.keys()),
        help="量化档位（默认 IQ3_XXS）",
    )
    parser.add_argument(
        "--ngram",
        default=os.environ.get("NGRAM_PRECISION", "BF16"),
        choices=list(NGRAM_FILES.keys()),
        help="N-gram 查表精度（BF16 或 Q8_0）",
    )
    parser.add_argument("--models-dir", default=os.environ.get("MODELS_DIR", "./models"), help="模型保存目录")
    parser.add_argument("--vision", action="store_true", help="同时下载多模态视觉投影器 mmproj (0.90 GB)")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""), help="可选 HuggingFace Token")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_hf_hub()

    models_dir = Path(args.models_dir).resolve()
    model_file, model_gb = QUANT_FILES[args.quant]
    ngram_file, ngram_gb = NGRAM_FILES[args.ngram]
    need_gb = 0.0
    if not (models_dir / model_file).exists():
        need_gb += model_gb
    if not (models_dir / ngram_file).exists():
        need_gb += ngram_gb
    if args.vision and not (models_dir / MMPROJ_FILE[0]).exists():
        need_gb += MMPROJ_FILE[1]

    check_disk_space(models_dir, need_gb)

    token = args.hf_token.strip() or None
    model_path = download_hf_file(args.repo, model_file, models_dir, token)
    ngram_path = download_hf_file(args.repo, ngram_file, models_dir, token)
    link_ngram_shard(model_path, ngram_path)

    if args.vision:
        mmproj_path = download_hf_file(args.repo, MMPROJ_FILE[0], models_dir, token)
        print(f"✅ 视觉投影器就绪: {mmproj_path}")

    print("\n✅ 模型与 N-gram 表准备完成！")
    print(f"   主模型: {model_path}")
    print(f"   N-gram: {ngram_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
