# Qwen4-35B-A3B (GSQ-RCO-IQ3_XXS · 256K 上下文) NVIDIA L4 一键部署 + Cloudflare 内网穿透

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ccxkai233/qwen4-35b-a3b-l4/blob/main/Qwen4_35B_L4_Colab.ipynb)

面向 **Google Colab L4（24GB VRAM）** 与 **独立 Linux NVIDIA L4 服务器** 的一键部署仓库：基于最新原生支持 Qwen4 架构的 [`llama.cpp`](https://github.com/ggml-org/llama.cpp)，运行 ISTA-DASLab 的非均匀混合精度量化版 **[`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)（`IQ3_XXS`）**，稳定开启 **256K (`262,144` tokens)** 超长上下文 OpenAI 兼容 API 与 WebUI，并内置 **Cloudflare Tunnel (`cloudflared`)** 内网穿透（同时支持零配置临时域名与自定义固定域名）。

---

## 核心特性

- **24GB L4 满跑 256K 上下文**：`IQ3_XXS`（3.25 bpw）权重仅占 **14.03 GB VRAM**（AIME25 / GPQA-D / LCB v6 / TB 2.1 / DeepSWE 1.1 五项均值达原版 BF16 的 **100.2%**），结合 Qwen4 混合注意力（仅 10/40 层需 KV 缓存）+ Flash Attention + `q8_0` KV 缓存量化，整机显存控制在 **~18.5–19.5 GB**。
- **零显存 N-gram 查表**：自动下载 `ngram` 表并维护 `*-00002-of-00002.gguf` 软链 + `--ple` 挂载，通过 `--load-mode mmap --lazy-mode on` 直接从本地高速 SSD 按需查表，**0 VRAM 占用**。支持 **BF16（40.96 GB，官方基准精度）** 与 **Q8_0（21.76 GB，更快下载/省盘）** 自由切换。
- **极速安装 llama.cpp**：优先自动匹配并下载 `ggml-org/llama.cpp` 最新 Ubuntu CUDA 预编译包 + `cudart`（约 15 秒就绪），驱动不兼容时自动回退至 `sm_89`（L4 Ada Lovelace）源码编译。
- **双模式 Cloudflare Tunnel 内网穿透**：
  - **Quick Tunnel（默认）**：无需任何账号与配置，强制 `--protocol http2` 防 Colab UDP/QUIC 断连，自动打印 `https://xxxx.trycloudflare.com/v1` 并支持断线自动重连。
  - **Named Tunnel（固定域名）**：填入 `CF_TUNNEL_TOKEN` 即可绑定自己的 Cloudflare 域名，客户端无需每次改地址。
- **默认 API Key 保护 & 省算力看门狗**：暴露公网前默认自动生成随机 `sk-qwen4-...` 鉴权密钥；Colab 支持按 `/slots` 空闲时长自动 `runtime.unassign()` 停表省算力。

---

## NVIDIA L4 (24GB VRAM) 显存预算参考

| 显存组件 | 参数配置 | 预计显存占用 |
| :--- | :--- | ---: |
| 模型主权重 (`GSQ-RCO-IQ3_XXS`) | `-ngl 99`（Token Embedding 自动留 CPU） | `14.03 GB` |
| 256K KV 缓存（10 层稀疏注意力 + 索引器） | `-c 262144 -np 1 -fa on -ctk q8_0 -ctv q8_0` | `~3.2–3.5 GB` |
| 30 层线性注意力状态 + 计算缓冲 | `-b 2048 -ub 512` | `~1.3–1.8 GB` |
| **基础合计（纯文本 256K）** | **默认推荐配置** | **~18.5–19.3 GB** |
| 可选：MTP 投机解码加速 | `--enable-mtp` (`--spec-type draft-mtp`) | `+0.49 GB` |
| 可选：多模态视觉输入 | `--enable-vision` (`mmproj-BF16`) | `+0.90 GB` |
| N-gram 查表 (`BF16` 40.96GB / `Q8_0` 21.76GB) | `--load-mode mmap --lazy-mode on` | **`0 GB`（常驻 SSD）** |

---

## 目录结构

```text
qwen4-35b-a3b-l4/
├── Qwen4_35B_L4_Colab.ipynb   # Google Colab L4 一键启动 Notebook（表单化配置）
├── start_l4.sh                # 独立 Linux L4 服务器一键启动入口
├── .env.example               # 环境变量配置模板
└── scripts/
    ├── install_llamacpp.py    # 自动拉取最新 CUDA 预编译 llama.cpp（失败回退 sm_89 编译）+ cloudflared
    ├── download_model.py      # 高速下载 GSQ-RCO GGUF + N-gram 表（BF16/Q8_0）+ 可选 mmproj，自动软链分片
    ├── start_server.py        # 启动 llama-server (256K) + Cloudflare Tunnel 守护循环 + 健康检查
    ├── idle_unassign.py       # Colab 空闲看门狗（监控 /slots 自动释放算力）
    └── test_api.py            # 冒烟测试、reasoning_content 流式输出与长上下文大海捞针测速
```

---

## 快速开始

### 方式一：Google Colab L4 一键启动（推荐）

1. 点击上方 **Open In Colab** 徽章，或直接打开：
   ```text
   https://colab.research.google.com/github/ccxkai233/qwen4-35b-a3b-l4/blob/main/Qwen4_35B_L4_Colab.ipynb
   ```
2. 菜单栏切换显卡：**代码执行程序 → 更改运行时类型 → L4 GPU（建议勾选高 RAM）**。
3. 依次运行 **第 1 步 → 第 4 步**：
   - 第 3 步默认下载 `IQ3_XXS`（15.54 GB）+ `BF16` N-gram 表（40.96 GB）；想更快开机可把 `NGRAM_PRECISION` 改成 `Q8_0`（21.76 GB）。
   - 第 4 步启动后等待模型加载完成，终端会自动输出 **公网 WebUI 链接**、**OpenAI Base URL** 与 **API Key**。

### 方式二：独立 Linux NVIDIA L4 服务器 / 云算力机

```bash
git clone https://github.com/ccxkai233/qwen4-35b-a3b-l4.git
cd qwen4-35b-a3b-l4

# 可选：复制并编辑配置（自定义 API_KEY、CF_TUNNEL_TOKEN、NGRAM_PRECISION 等）
cp .env.example .env

# 一键安装 llama.cpp + cloudflared、下载模型并启动 256K API 与穿透
chmod +x start_l4.sh
./start_l4.sh
```

---

## Cloudflare Tunnel 固定域名配置（可选）

如果不想每次重启都更换 `trycloudflare.com` 临时链接，可以使用 Cloudflare 免费 **Named Tunnel**：

1. 登录 [Cloudflare Zero Trust Dashboard](https://one.dash.cloudflare.com/) → **Networks → Tunnels → Create a tunnel → Cloudflared**。
2. 在 **Public Hostname** 中绑定你的自定义域名（例如 `qwen4.example.com`），Service 填写：
   - Type: `HTTP`
   - URL: `127.0.0.1:18080`
3. 复制生成的 **Tunnel Token**，填入 Colab 第 4 步的 `CF_TUNNEL_TOKEN`（推荐存入 Colab 左侧钥匙图标 **Secrets** 中，键名 `CF_TUNNEL_TOKEN`，切勿提交到公开仓库），或写入本地 `.env`。

---

## API 调用示例

服务完全兼容 OpenAI Chat Completions 协议，可直接接入 **Cherry Studio / Cursor / Cline / OpenCode / SillyTavern / OpenAI Python SDK**。

### 1. Python OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://xxxx.trycloudflare.com/v1",
    api_key="sk-qwen4-xxxxxxxx",
)

resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "请帮我写一个 Python 异步限流器。"}],
    extra_body={"reasoning_effort": "high"},  # 可选: off / low / high / xhigh
)
print("思考过程:", getattr(resp.choices[0].message, "reasoning_content", ""))
print("最终回答:", resp.choices[0].message.content)
```

### 2. 使用内置测试脚本验证（含长上下文大海捞针）

```bash
# 基础流式对话测试
python3 scripts/test_api.py \
  --base-url https://xxxx.trycloudflare.com/v1 \
  --api-key sk-qwen4-xxxxxxxx

# 合成 128 KB 长上下文大海捞针测试
python3 scripts/test_api.py \
  --base-url https://xxxx.trycloudflare.com/v1 \
  --api-key sk-qwen4-xxxxxxxx \
  --long-ctx-kb 128
```

---

## 常见问题

- **启动时提示显存不足（OOM）？**
  1. 确认没有同时开启过多高耗显存选项（如 `KV_CACHE_TYPE=f16` + `ENABLE_MTP` + `ENABLE_VISION`）。
  2. L4 24GB 跑 256K 请确保 `KV_CACHE_TYPE=q8_0` 且 `PARALLEL=1`；如需更宽裕显存可改用 `KV_CACHE_TYPE=q4_0` 或将 `CTX_SIZE` 调整为 `131072`。
- **为什么 N-gram 表有 21–41 GB 但不占显存？**
  Qwen4-35B-A3B 的 N-gram 嵌入表仅做逐 token 查表而非矩阵乘法，`llama.cpp` 通过 `--load-mode mmap --lazy-mode on` 按需从 SSD 读取对应行，不会加载进 GPU VRAM。
- **公网穿透安全提示**
  不要将 `API_KEY` 设为 `none` 后长期暴露在公网；Colab 场景建议把 `API_KEY`、`HF_TOKEN`、`CF_TUNNEL_TOKEN` 统一保存在 Colab Secrets 中。

## 致谢与参考

- 模型与量化：[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- 推理引擎：[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- 内网穿透：[cloudflare/cloudflared](https://github.com/cloudflare/cloudflared)
