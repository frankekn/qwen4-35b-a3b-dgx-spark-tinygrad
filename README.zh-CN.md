# 在 NVIDIA DGX Spark (GB10) 上以纯 TinyGrad 运行 Qwen4-35B-A3B

[English](README.md) | [繁體中文](README.zh-TW.md) | 简体中文 | [日本語](README.ja.md)

![Qwen4-35B-A3B：零寄存器溢出，跑满内存带宽](assets/banner.png)

[![单台 DGX Spark 实测（v0.12.0）：ab_bench.py 单流解码 65.72 tok/s、4 路并发 154.16 tok/s、约 9K 冷缓存首 token 延迟 3.52 秒；40 层混合精度 L0..L13 MXFP8+NVFP4 亮点（较纯 MXFP8 省 9.14 GiB）：P4 231.6 tok/s（+16.7%）、P1 169.2 tok/s（+28.4%）、8K Prefill 2,901 tok/s、B=2 138.8 tok/s（+25.6%）、Needlefish low-x3 召回 83.06% / 0.00% 误报 / 91.53% 平衡（较纯 MXFP8 +4.37 pp）、269/269 sm_121a 0B/0B 溢出、1,578 张量 SHA-256 位一致、混合 40L 3/3 + 门禁 3 PASS。](assets/hero.zh-CN.png)](docs/BENCHMARKS.md#8c-unmodified-tonyd2wildab_benchpy-512-tok-thinkingoff-dropped_cachestrue--published-single-spark-references)

面向单台 NVIDIA DGX Spark（GB10，128 GiB 统一 LPDDR5X 内存，理论峰值带宽 273 GB/s）打造的 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) 原生 `sm_121a` 推理引擎，直接构建于未修改 HCQ 运行时的上游原版 TinyGrad（`tinygrad/tinygrad@bbb064c`）、NumPy 和 Python 3.12 标准库之上。零 PyTorch、零 `transformers`、零 `tiktoken`、零 `safetensors`、零 vLLM、零 SGLang——通过 **269/269** 个经审计的 `sm_121a` CUDA/PTX 内核实现 **`0B/0B` PTXAS 寄存器溢出（register spills）**（`v0.12.0` 修改后 `test_mxfp8_moe_qwen4.py` **7/7**、`test_packed_reader_qwen4.py` **2/2**、`test_server_qwen4.py` **14/14**、`eval_gb10.py --mode static` **25/25**，及混合精度 `L0..L13` 40 层 `test_parity_real_qwen4.py` **3/3** 与门禁 3 `verify_bf16_ref_40l.py` PASS，`0` 跳过；`v0.11.1` 含 `test_dflash2_qwen4.py` **19/19**、`test_context_copy_dflash2_qwen4.py` **5/5**、40L MXFP8 **3/3**；基线含 `3bf4dac` 14 套 **99/99**、`v0.10.1` 40L NVFP4 **3/3** 及 `compute-sanitizer` 0 错误 / 0 竞争风险），并在已捕获的 CUDA Graph 中达到最高 **GB10 理论 DRAM 带宽的 89.2%（`243.6 / 273 GB/s`）**。

## 核心基准测试（单台 GB10 完整 40 层模型）

所有测试均在单台 NVIDIA DGX Spark（`sm_121a`，实际 DRAM 带宽上限约 235–244 GB/s）上完成，使用无损 FP16 QSA KV 缓存、完整 248,320 词表，且 Linux 操作系统页缓存零泄漏（`PLE mincore_pages = 0`）。

| 工作负载 / 模式 | 上下文窗口（FP16 KV） | 吞吐量 | 说明与验证 |
|---|---:|---:|---|
| **纯 `B=1` Decode**（Stage 2C exact-FP32） | 4K / 长序列 | **52.7–54.3 tok/s** | `52.7–53.2 tok/s`（4K）、`53.7–54.3 tok/s`（长序列诊断）；`256K` FP16 KV：**`51.4 tok/s`** |
| **内置 1L Hybrid MTP（`K=2`）** | 32K / 256K | **68–96 tok/s** | 5 题 CLI 平均 **`83.8 tok/s`**；`256K` `PY_code`：**`95.6 tok/s`**（`acc=1.75/2`） |
| **Batched MTP（`K=2`）HTTP 服务器** | 256K | **134.3 / 144.6 tok/s** | `B=1`: `74.7 tok/s`，`B=2`: **`134.3 tok/s`**，`B=4`: **`144.6 tok/s`**（`avg_acc=1.28`） |
| **纯 TinyGrad DFlash2（`B=1`, 自适应 `T_v`）** | 4K / 32K | **最高 187.3 tok/s** | 4K CLI：`PY_code` **`187.3 tok/s`**（`AL=6.33`）、`EN_math` `110.1`、`ZHTW_dgx` `67.9`；0-ULP `B=1 == T_v=4 == T_v=8` |
| **Batched DFlash2 HTTP 服务器（`--dflash2`, `--dflash2-tree`）** | 32K（`B=4`，`fp16` / 可选 `nvfp4`） | **180.3 / 217.4 / 223.9 tok/s** | `v0.5.0` Hybrid Tree+Block（`DFLASH2_TREE=1`）：`B=1` 贪婪 `79.04–141.01`、`T=0.9` `90.10` prose / `89.24` code；`B=4` `214.07` 贪婪 / `215.78` `T=0.9`（`tree4`/`tree8`）；线性 `v6 device_accept` `217.40`（`fp16`） / `223.85`（`nvfp4`，KV 显存节省 `3.56x`） |
| **`v0.7.0` DFlash2 Tree（`B=1..4`，原生 `B=3`）** | 40L 实机（`4K` `fp16` KV） | **102.8 / 233.9 / 287.0 tok/s** | `UNCENSORED-NVFP4` 无损 A/B（`PLE mincore=0`、`spec_prefetched=27,648`）：`1x4` **`102.8`**（`+3.7%`）、`2x4` **`167.4`**、原生 `3x4` **`233.9`**（`41.15 ms`、`78.0`/路）、`4x4` **`287.0`**（`+7.7%`、`45.74 ms`）、`4x8` **`251.6 tok/s`**（`+7.7%`、`61.61 ms`）；Target Verify **`-4.1%` 至 `-20.8%`** |
| **`v0.8.0` 无损 DFlash2 Tree + TC Attention** | 40L 实机（`4K` `fp16` KV） | **104.85 / 228.59 / 245.01 tok/s** | `Cyber-Frost-35B` 对比 `v0.7.0` 无损 A/B（`PLE mincore=0`、`0-ULP` `B=1`）：`1x4` **`104.85`**（**`+8.2%`**、`29.09 ms`）、`2x4` **`161.94`**（`+2.9%`）、`4x4` **`228.59`**（`+2.1%`）、`4x8` **`245.01 tok/s`**（**`+3.4%`**）；草稿 5L Attention **`3.1x–5.4x`**（`0.082–0.115 ms`），冷权重 40L `80-HC M=32` **`+25.3%`**（`-1.083 ms`） |
| **`v0.9.0` `--ple-resident`、Conv1D 环形缓冲与 `--gguf`** | 40L 实机（`2K` `fp16` KV） | **55.33 / 475.98 / 383.75 tok/s** | 可选 `--ple-resident` 对比 NVMe 默认（`PLE mincore=0`）：`decode_b1` `54.11 -> 55.33`（`+2.3%`）、`blk_1x8` `133.89 -> 136.31`（`+1.8%`）、`blk_4x8` `465.48 -> 475.98`（`+2.3%`）；`tree_4x4`/`4x8` 仍以 NVMe 默认更快（`383.75` / `366.52 tok/s`）。环形 `conv1d`（`0-ULP` `pos=33` ckpt）+ `--gguf` 数值对照 `cos 0.9974–0.9986`（`166777c` 与 `bbb064c`） |
| **`v0.10.0` MXFP8 MoE、Context Copy 与思考 Token 上限** | 40L 实机 `:8892`（`PLE mincore=0`） | **189.62 / 106.58 / 7.73 ms/L** | 原生 `--expert-fmt mxfp8` MoE + `S=4` 条带化 Prefill（`7.9362 -> 7.7310 ms/L`，`+2.59%` `0-ULP`；`7.3K` TTFT `-47.3 ms`）、无损 Context Copy DFlash2（逐字改码 `temp=0/1` **`189.62`/`189.21 tok/s`**、命中 `81.0%`；贪婪改码 `102.08 -> 106.58 tok/s`）、全路径思考 token 上限 |
| **`v0.10.1` 40L MXFP8/NVFP4 一致性、`split_k=24` 与 4K–195K 压测** | 40L MXFP8 & NVFP4（`PLE mincore=0`） | **`cos 1.000000` / `0.9927` vs BF16** | 统一 `BT<=12` QSA `split_k=24`（`B=1/2/3/4` 批处理 MTP `0-ULP` 双格式均 `iso_cos=1.000000` & `vs_B1=1.000000`；`ctx=1024` `1.647 -> 1.343 ms`）、`checkpoint.py` HTTP Range 重试、MXFP8（`B=1 cos 0.9927, KL 0.0134, top10 10/10`）与 NVFP4（`0.9898, KL 0.0300`）门禁 1/2/2b/3 全过，`:8892` `4K–195K` `low`/`high` 重测 `0/14` 循环 & `100%` 召回 |
| **`v0.11.0` V2 MXFP8 MoE Prefill/Verify、6-gram Context Copy 与 NVMe PLE** | 40L MXFP8 + DFlash2（`MAX_BATCH=2`，内置 NVMe PLE，`PLE mincore=0`） | **8K Prefill `2,637.1 tok/s`（`+36.31%`）**；**`P4 199.26` / `P1 132.66` / `P6 112.98 tok/s`** | V2 寄存器权重 MXFP8 MoE Prefill（`TILE_M=128, K_STEP=128, S=8`，`@TinyJit` `M=1024` 偏斜 `7.003->4.066 ms` `1.72x`、`0-ULP`）与 Verify `64L R=2`（`M=32 +16.8%`），强化 `6-gram` 全槽旁路 Context Copy（移除 Mode B），`--ple-dir` 迁移 `ple_packed_mxfp8.bin` 至内置 PCIe NVMe + `PREFIX_SSD_GB=32` + `PREFILL_DECODE_STEPS=2`；`P5` prefill `4.63->3.39s` |
| **`v0.11.1` 无损动态 DFlash2 树、`t128` 守卫与 40L 离线 MXFP8 一致性** | 40L 离线与 `:8892`（`PLE mincore=0`） | **8K Prefill `2,664.7 tok/s`**；**`P2 T=1.0 76.60`（`+9.88%`） / `P4 198.47 tok/s`** | 移除动态树 `is_chain` Block-Verify 捷径（`df2_accept_tree_*` smem 降至 `928B` `0B/0B` 溢出、TVD `0.0309->0.0033` / `0.0344->0.0028`；固定链 `accept_block` 保留），补全非 Qwen4 `t128+s4` 守卫、清除 14 行死码、接入 `QWEN4_PLE_DIR`；`:8892` `P1/P3/P4/P6/8.6K` **EXACT**；40L MXFP8 **`3/3` PASS**；Needlefish `low-x1` `0.00%` 误报 / `54.15 tok/s` + `c=1/c=4` 方差审计 |
| **`v0.12.0` 混合精度 `L0..L13` MXFP8+NVFP4 MoE**（省 `9.14 GiB`） | 40L 混合与 `:8892`（`PLE mincore=0`） | **`2,901.2` PF / `231.6` `P4` / `169.2` `P1` / `138.8` `B=2`** | 逐层混合 `L0..L13` MXFP8 + `L14..L39` NVFP4（`expert_fmt="mixed(14mxfp8/26nvfp4)"`、`26.269 GiB` GPU、`--expert-fmt mixed` / `--mix-from-*`）：`P5 8K PF` **`+8.88%`**、`P1` **`+28.37%`**、`P3` **`+15.52%`**、`P4` **`+16.69%`**、`P6 B=2` **`+25.57%`**、`P7 B=2` **`+22.71%`**（`MemAvail 58.93->57.69 GiB`）；14 轮 `4K–195K` `low` **`0/14` 循环**、`100%` 召回、**`70.31 tok/s`**（较纯 MXFP8 `+22.9%`）；门禁 3（`cos 0.9920 / KL 0.0220`）与 40L 一致性 **`3/3` PASS**；Needlefish `low-x3` **`83.06%` / `0.00%` 误报** |
| **Prefill（`chunk=1024`, `S=8` 条带 MoE BF16-TC）** | 32K / 64K | **3,398.6 / 3,199.1 tok/s**（`1K / 9K`） | `v0.5.1` `S=8` 列条带 MoE（基于 `v0.4.0` QSA TQ4 与 `t128`/`O128`）：`real_1k` **`301.30 ms`**（`3,398.6 tok/s`）、`syn_1k` **`286.97 ms`**（`3,568.3 tok/s`）、`real_9k` **`2,860.22 ms`**（`3,199.1 tok/s`，wall `2,861.56 ms`）、`syn_9k` **`2,719.82 ms`**（`3,364.2 tok/s`），比特级无损 `cos=1.0, max_abs=0.0` |
| **共享前缀分割点检查点（`align=64`）** | HTTP E2E（`max_checkpoints=48`） | **344.18 ms TTFT（`3.45x`）** | `v0.5.1`（`3,072 + 768` tok，DFlash2 tree，`PLE mincore=0`）：warm 分割命中 **`344.18 ms`** 对比冷启动 `1,186.65 ms`（`-842.47 ms`，捕获 `10.39 ms` / 恢复 `7.74 ms`，`32/32` 精确一致） |
| **原生视觉（`Qwen4VisionModel`, 27L ViT）** | `--vision`（`851.8 MiB` BF16） | **88.4–101.7 tok/s** decode | 3D 交错 MRoPE（`ROPE_SLOT_STRIDE`）、零外部依赖 JPEG/PNG/WebP/BMP/PPM 解码、图文并发多槽、`6/6` E2E 与 `10/10` 单元测试通过（`PLE mincore=0`） |
| **多路并发 `B=1..8 × 256K` Decode** | 每槽 256K（共 2M KV） | **51.3 -> 192.1 tok/s** | `B=1: 51.3`、`B=2: 87.9`、`B=4: 131.8`、`B=8: 192.1 tok/s`（剩余 `16.24 GiB` MemAvail） |
| **完整 `256K` 与原生 `1M` 上下文** | 262K / 1,048,576 | **1,951.5 / 2,831.5 tok/s** prefill | `256K`（`45.1 tok/s` decode）与 `1M`（`369.96s`、`1.73x`；`pos=1M` 纯解码 `42.99` / DFlash2 Tree `79.07 tok/s`，`1%..97%` 高难度多针 NIAH PASS） |
| **Graph 内峰值内核内存带宽** | 40L CUDA Graph | **243.6 GB/s（89.2% 峰值）** | GDN `out_proj` `243.6`、`bf16x` LM head `230.3`、GDN `in_proj` `214.2`、MoE `compact_gu` `212.3 GB/s` |
| **内核与 Sanitizer 审计** | `sm_121a` | **0B/0B 溢出（`269/269` `sm_121a`）** | `269/269` `test_m0_qwen4.py` 内核均 `0B/0B` 溢出；`v0.12.0` 修改后 `test_mxfp8_moe_qwen4.py` **7/7**、`test_packed_reader_qwen4.py` **2/2**、`test_server_qwen4.py` **14/14**、`eval_gb10.py --mode static` **25/25**、混合 `L0..L13` 40L `test_parity_real_qwen4.py` **3/3** 与门禁 3 `verify_bf16_ref_40l.py` PASS（`0` 跳过），且独立包 `1,578/1,578` 张量 SHA-256 位一致；`v0.11.1` `test_dflash2_qwen4.py` **19/19**、`test_context_copy_dflash2_qwen4.py` **5/5**、MXFP8 40L **3/3**；基线 `3bf4dac` **99/99** 与 `v0.10.1` NVFP4 **3/3** |
| **Needlefish `public87`（`high-x3`, 261 次采样）** | 256K（`B=4` MTP `K=2`） | **92.86% 平衡得分 / 0.00% 误报** | 召回率 `86.89%`（`T1 95.24% / T2 88.89% / T3 79.63%`），均值 `121.6s`，总耗时 `2h14m55s`，`1,385/1,385` 请求 |
| **Needlefish `public87`（`high-x3`, 261 次采样）** | 256K（`B=4` DFlash2 v5） | **92.90% 平衡得分 / 0.00% 误报** | 召回率 `85.79%`（`T1 90.48% / T2 88.89% / T3 77.78%`），均值 `100.3s` / 中位 `73.7s`，**`1h49m26s`**（较 MTP 快 `25m29s`），`1,803/1,803` 请求（`37.69 tok/s`、`avg_acc=1.770`、`81.3%` 前缀命中） |
| **Needlefish `public87`（`low-x3`, 261 次采样）** | 256K（`B=2` 混合 `L0..L13` DFlash2 Tree） | **91.53% 平衡得分 / 0.00% 误报** | 召回率 **`83.06%`**（`152/183`, CI `77.0–87.8%`；**较汇总纯 MXFP8 `low` `78.69%` 高 `+4.37 pp`**），`T1 90.48% / T2 87.04% / T3 72.22%`、`verdictMatch = 91.19%`、均值 `101.6s` / 中位 `82.8s`、加权解码 **`61.37 tok/s`**、前缀命中 `76.24%`、`PLE mincore=0` |
| **AIME 2024 / 2025（`30/30` 全量，`B=4` DFlash2）** | 256K（`fp16` KV） | **28/30 (93.33%) / 265.66 tok/s** | `AIME 2025`（`bf16+bf16x`, `temp=1.0`）：`28/30`（`93.33%`, `225.65 tok/s`）；`v0.2.0`（`MXFP8+nvfp4`, `high`）：`AIME 2024` **`28/30`**（`246.59` `u0.6` / `245.72 tok/s` `think=0.9/out=0.6`）、`AIME 2025`（`0.9/0.6`）`27/30`（`265.66 tok/s`），`0` 题错误 |
| **MATH-500（分层 `100` 题，`B=4` `bf16+bf16x`）** | 256K（`fp16` KV） | **92% 严格 (99% 等价) / 220.93 tok/s** | `0` 题错误（`1` 题于 `16K` 截断），`103,758` 输出 token，`avg_acc=3.081`，`PLE mincore=0` |
| **公开 `sparkDash` / `ab_bench` / `sxuff` 题库** | 64K–256K（`fp16` KV） | **196.2 / 154.2 / 98.6 tok/s** | `v0.2.0`（`MXFP8+nvfp4`）：`ab_bench` **`65.72 / 154.16 tok/s`**、`9K` 冷 TTFT **`3.52 s`**（较 `v0.1.0` `5.21 s` 降 `32.4%`）；`sxuff` **`98.62 tok/s`**（`+6.9%`、比特级一致 `sha256`、`5/5` QA）；详见 [docs/BENCHMARKS.md#8-public-third-party-benchmarks--standard-math-accuracy](docs/BENCHMARKS.md#8-public-third-party-benchmarks--standard-math-accuracy) |

完整拆解、屋顶线（Roofline）表、一致性门禁及扫描实测详见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

## 效果展示

Qwen4 生成了六个独立可运行的 HTML 动画。模型为每个场景输出 HTML 代码，随后由浏览器运行该代码渲染出视觉画面。

![由 Qwen4 生成的 HTML 渲染而成的锦鲤池动画](assets/showcase/koi-pond.gif)

在 2026 年 12 月 6 日的单次实测中，单台 NVIDIA DGX Spark 使用 MTP `K=2`、4 路并发、高强度推理（`high` reasoning）、`temperature=1`、`top-p=0.95`、`top-k=20`，在 **490.3 秒**内完成了全部六个请求。

[观看全部六段动画（MP4）](assets/showcase/qwen4-japan-six.mp4) · [查看提示词（JSON）](assets/showcase/prompts.json)

视频中的新干线片段为便于观看做了裁切与放大；以下生成的 HTML 文件均未经人工修改。

- [锦鲤池](assets/showcase/koi-pond.html)
- [富士山与鸟居](assets/showcase/fuji-torii.html)
- [伏见稻荷](assets/showcase/fushimi-inari.html)
- [秋日金阁寺](assets/showcase/kinkakuji-momiji.html)
- [大阪樱花](assets/showcase/osaka-sakura.html)
- [新干线与富士山](assets/showcase/shinkansen-fuji.html)

## 关键工程亮点

1. **Roofline 级 `sm_121a` 内核套件（`0B/0B` PTXAS 溢出）**：所有稠密投影（MXFP8）、路由 MoE 专家栈（NVFP4）、Hyper-Connection 变换（`bf16x`）、GDN 递推/分块 WY、QSA 稀疏注意力 + 基数 Top-K、原生 NVFP4 QSA KV 量化/反量化，以及 DFlash2 块扩散草稿器与设备端验证，均通过定制 `sm_121a` PTX/CUDA 内核在 `cuGraphLaunch` 图中执行，零寄存器溢出（`141/141` `test_m0_qwen4.py`、`25/25` `eval_gb10.py --mode static`、`6/6` `test_hibana_ideas_qwen4.py`；架构可通过 `QWEN4_NVCC_ARCH` 覆盖）。详见 [docs/ARCHITECTURE.md#3-kernel-suite-map](docs/ARCHITECTURE.md#3-kernel-suite-map)。
2. **比特级无损 12-Bit `bf16x` 压缩（`230.3 GB/s` LM Head）**：采用指数基打包与内联 PTX `bf16x_dec` / `ld.global.nc.L1::no_allocate` 流式加载，将 BF16 权重（`lm_head` 与 80 个 Hyper-Connection 投影）零量化误差压缩 25%，在 40 层 CUDA Graph 内达到 `230.3 GB/s`。详见 [docs/ARCHITECTURE.md#4-lossless-12-bit-bf16x-compression](docs/ARCHITECTURE.md#4-lossless-12-bit-bf16x-compression)。
3. **零页缓存 NVMe PLE 卸载（`O_DIRECT` + `io_uring` + S3-FIFO）**：通过按页合并排序的 `io_uring` `O_DIRECT` 读取，直接从 NVMe 流式加载 160,003,584 行（`19.670 GiB` 打包 MXFP8）的 Per-Layer N-gram Embedding 表，配合有界 `2 GiB` S3-FIFO 热缓存和两阶段 CUDA Graph 重叠执行（第 0 层计算与第 1 层 PLE I/O 并行），经 `mincore_pages = 0` 验证绝不污染统一 LPDDR5X 内存。详见 [docs/ARCHITECTURE.md#5-nvme-ple-pipeline-and-two-stage-graph-overlap](docs/ARCHITECTURE.md#5-nvme-ple-pipeline-and-two-stage-graph-overlap)。
4. **0-ULP 统一精确 FP32 Small-M 累加 + 两阶段只读 GDN 验证**：将 `M=1..12` 的 MXFP8 投影统一至 256B 合并的精确 FP32 归约调度（`M=1 == T_v=4 == T_v=8` 达 0 ULP 一致），并以只读投机验证（`gdn_recurrence_verify_ro`）与 `0.663 ms` 紧凑状态提交（`gdn_recurrence_commit`）取代冗余的 GDN 回滚状态拷贝。详见 [docs/ARCHITECTURE.md#6-zero-ulp-small-m-unification-and-two-phase-gdn-verify](docs/ARCHITECTURE.md#6-zero-ulp-small-m-unification-and-two-phase-gdn-verify)。
5. **纯 TinyGrad DFlash2 + 设备端常驻验证与可选 NVFP4 KV**：实现 5 层块扩散草稿模型（`RadixArk/Qwen4-35B-A3B-Dflash2`，`block_size=8`，5L `draft_graph` 耗时 `2.931 ms`，含 `1.369 ms` NVFP4 草稿 LM head），搭配直接在 GPU 上运行的无损 Sun et al. 整块验证 + Leviathan `min(1, p/q)` 投机采样（`cuda_dflash2_accept_block` 与 Philox-4x32-10 PRNG），并与 GPU 驱动的 DFlash2 tap 注入重叠执行（`B=4, T_v=4` 下 `46.46 ms/step`，较主机端往返快 `1.66 ms/step`；50k 次采样 `L1=0.0200`、`memcheck` 0 错误）；除默认无损 `fp16` KV（`262K` `public87` `92.90%` 平衡得分、`37.69 tok/s`）外，还支持可选 `--kv-format nvfp4` 原生 block-16 QSA KV（KV 内存减少 `3.56x`，`B=4 × 32K` 最高可达 `223.85 tok/s`）。详见 [docs/ARCHITECTURE.md#7-speculative-decoding-hybrid-mtp--multi-way-batched-dflash2](docs/ARCHITECTURE.md#7-speculative-decoding-hybrid-mtp--multi-way-batched-dflash2)。
6. **生产级 OpenAI HTTP 服务器：256-Token Radix 前缀缓存与可选 `O_DIRECT` SSD 分层**：`server_qwen4.py` 提供连续分块 Prefill 交错调度、GPU 精确 Top-64 采样（`cuda_topk_batch_f32`）、控制 token 隔离的 `<think>` / `<tool_call>` SSE 流式输出，以及基于 `32 MiB` 锁页主机缓冲区（捕获 `9.5–30.7 ms`、恢复 `17.2 ms`、`max_abs = 0.0`）的 256-token 去重 Radix `PrefixCheckpointCache`（`prefix_radix.py`），并可选配带 CRC32 校验的 `O_DIRECT` NVMe SSD 卸载（`--prefix-ssd-dir`、`--prefix-ssd-gb`，`fp16` 与 `nvfp4` KV 下均实测 `mincore = 0`、`max_abs = 0.0`）。详见 [docs/ARCHITECTURE.md#8-execution-contracts-and-prefix-checkpoint-cache](docs/ARCHITECTURE.md#8-execution-contracts-and-prefix-checkpoint-cache)。
7. **`v0.2.0` 原生视觉（27 层 ViT + 3D MRoPE）、`1.5x` Prefill 流水线与思考/输出双温度**：新增 `vision_qwen4.py`（零外部依赖 JPEG/PNG/WebP/BMP/PPM 解码、Catmull-Rom 双立方预处理、27 层 `Qwen4VisionModel` 搭配 `q4_vit_qkv_rope` / `q4_vit_flash_attn`、每槽独立 3D 交错 MRoPE 及多模态前缀缓存隔离）、`sm_121a` BF16-TC Prefill 内核与双缓冲异步 DFlash2/MTP Prefill 重叠将 Prefill 提升 **`1.52x–1.59x`**（`9K` 冷启动 HTTP TTFT 从 `5.21 s` 降至 `3.52 s`），并支持思考/输出双温度（`serve.sh` 默认 `DEFAULT_THINKING_TEMPERATURE=0.9`、`DEFAULT_TEMPERATURE=0.6`，支持每请求 `"thinking_temperature"` 指定或关闭，且绝不覆盖 `temperature=0` / `top_k=1` 贪婪解码）。
8. **`v0.3.0` 可选 DFlash2 树状验证（`--dflash2-tree`）与 `v0.4.0` 无损 `1.26x` 9K Prefill**：`v0.3.0` 新增可选且无损的概率引导 `T_v=8` 树状验证（`--dflash2-tree`：`B=1` 散文贪婪解码 `+19.8%`，`B=4` 较线性 `T_v=8` `+9.4%`）。`v0.4.0` 通过 4-query 共享并集 QSA（`q4_qsa_fp_gqa_tc_tq4` 配 shared-memory bitonic 排序与精确 `sum8` 归约，单内核加速 `4.30x–6.72x`）、快速 256E MoE 排序 + BF16 激活 `t128` GU 与零原子 `O128` Down（MoE Prefill `1.31x`）及 `M>512` Hyper-Connections（`bf16x_hc_di_pf` `NT=2`、`bf16x_hc_up_64x128`）加速确定性大 `M` Prefill，实现 `1K` `+14.8%`（`311.18 ms`）和 `9K` `+25.9%`（`2,934.82 ms`，`3,117.7 tok/s`）加速，同时保持 `175/175` 内核 `0B/0B` 溢出及 `chunk=256/1024` 精确等价。详见 [docs/BENCHMARKS.md#d-v040-lossless-1k9k-prefill-optimization-115x126x-over-v030-deterministic-sm_121a](docs/BENCHMARKS.md#d-v040-lossless-1k9k-prefill-optimization-115x126x-over-v030-deterministic-sm_121a)。
9. **`v0.5.0` 无损 Hybrid Tree+Block DFlash2 验证（`--dflash2-tree`、`DFLASH2_TREE=1`）**：将树状投机解码升级为自适应 `T_v ∈ {4, 8}`（`tree4` 与 `tree8`）、无放回 Gumbel-Top-K 随机树展开与不依赖 Gumbel key 的概率引导父节点选择，并以 GPU 常驻 `cuda_dflash2_accept_tree` 执行 Hybrid Tree+Block 验证（分支节点顺序无放回残差验证 + 单链子树应用 Sun et al. 整块验证），重叠 GPU 驱动 `tree_commit_dev`、`run_ingest_taps_batch_dev` 与 C 加速 `q4_ple_batch_tree_row_ids` + `col0_buf` 预取。实测 `B=1` 贪婪达 `79.04 / 81.60 / 141.01 / 140.79 tok/s`（较线性自适应快 `+2.0%` 至 `+19.8%`），将 `v0.3.0` 在 `T=0.9` 的 `-6.3%` 至 `-11.8%` 退化反转为 **`+9.3%` 至 `+17.8%`**（`pp0` `tree_adaptive`：prose `90.10`、code `89.24`）和 **`+3.1%` 至 `+12.5%`**（`pp15` `tree_adaptive`：`80.38` / `80.85`），`B=4` 亦达贪婪 `214.07 tok/s`（`tree4`、`+5.9%`、`48.18 ms/step`）与 `T=0.9` `215.78 tok/s`（`tree8`）；`186/186` 内核均为 `0B/0B` 溢出，5 万次 CPU/GPU 蒙特卡洛无偏验证 `L1 < 0.025`，`>2048` 稀疏 QSA 精确等价且 `PLE mincore_pages=0`。详见 [docs/BENCHMARKS.md#e-v050-lossless-hybrid-treeblock-dflash2-verification-adaptive-t_v-in-4-8](docs/BENCHMARKS.md#e-v050-lossless-hybrid-treeblock-dflash2-verification-adaptive-t_v-in-4-8)。
10. **`v0.5.1` 共享前缀分割点检查点 & `S=8` 条带 MoE 与 `v0.6.0` 无损 `0-ULP` 单路 `1M` QSA 加速**：`v0.5.1` 新增 64-token 对齐共享前缀分割点捕获与恢复（HTTP 流式 TTFT `1,186.65 -> 344.18 ms`，`3.45x`）与 L2 常驻 `S=8` 列条带 MoE Prefill（`9K` `2,860.22 ms`、`3,199.1 tok/s`）。`v0.6.0` 针对 `B=1` 原生 `1M` 上下文进一步引入 256-thread shared-K 8-shfl `bfly` + 并行 radix top-k（`T<=8` decode/verify `10L` `2.82x–3.42x`）以及 2-pass pilot-threshold FP16-TC 过滤 + 确定性 fallback（`1M T=1024` `10L` `466.4 -> 66.03 ms`，**`7.06x`**，真实文本 fallback 率 `0%`），将 40 层原生 `1M fp16` 冷 Prefill 从 `1,638.9`（`639.7s`）提升至 **`2,831.5 tok/s`**（**`369.96s`**、**`1.73x`**），`pos=1M` 纯解码达 **`42.99 tok/s`**（`23.22 ms`）/ DFlash2 Tree 达 **`79.07 tok/s`**，并在非重复 61 文件 `1M` 高难度 NIAH（含 `1%` 最远端、`>50%` 三针与 `15/54/72/91/97%` 四版覆写链）全部通过，同时实现 `208/208` 内核 `0B/0B` 溢出、`41/41` 单元测试通过与 `compute-sanitizer` 0 错误/0 竞争风险（含修复 `_QSA_IDX_SCORE_TREE_EXTRA_TMPL` RoPE shared-memory WAR race）。详见 [docs/BENCHMARKS.md#g-v060-native-1m-single-stream-b1-qsa-indexer--top-k-acceleration-lossless-0-ulp](docs/BENCHMARKS.md#g-v060-native-1m-single-stream-b1-qsa-indexer--top-k-acceleration-lossless-0-ulp)。
11. **`v0.7.0` 无损 DFlash2 Tree 与小 `M` Verify 加速（`B=1..4`、原生 `B=3`）与服务健壮性强化**：通过 `M=3` NVFP4 `shx` 草稿头、原生 `B=3`（`3x4, M=12`）图与 `prefer_bf16tc=use_ro_gdn`、128-thread TC Split-K Union QSA、Dual-BF16 流水线化 `cuda_bf16_router_tc` + 0-ULP 融合路由排序、`bf16x_hc_down_inj` K-split（`17 <= M <= 32`）+ `_MXFP8_GEMM_SMALLM_BF16TC_SHX_TMPL`（`M <= 32`）、GDN tree SMEM staging 以及树状感知投机 PLE 预取（`q4_ple_spec_build_rids_tree`），将 40 层 DFlash2 Tree 端到端推升至 `1x4` `102.8`、原生 `3x4` **`233.9`**、`4x4` **`287.0`**、`4x8` **`251.6 tok/s`**（Target Verify **`-4.1%` 至 `-20.8%`**，`PLE mincore_pages=0`，`spec_prefetched_total=27,648`）。同步修复多项正确性与服务稳定性问题：设置 `stop` 时在进入 `<think>` 与 `finish()` 前刷新缓冲正文；全 6 条 CPU/C/CUDA 采样路径支持 `min_p <= 1.0`；窗口化/按需增长每槽 mRoPE（`512` 尾段/`2048` 增长/dirty HWM 重置）；前缀检查点默认上限提升至 `6.0 GiB` 并纳入 `capture_limit_bytes` SSD 计量；decode 后失效 `_slot_last_hyper_x`；多模态检查点保存 `rope_delta` 与尾段 mRoPE；修复 `generate_batch_greedy`/`generate_mtp` 容量边界；并涵盖 PLE 超时隔离、thinking 中途切换输出温度及 worker 致命错误退出（`226/226` `sm_121a` `0B/0B` spills，8 套共 `68/68` 单元测试通过）。详见 [docs/BENCHMARKS.md#h-v070-lossless-dflash2-tree--small-m-verify-acceleration-native-b3-qsa-tc-union-fused-router-speculative-ple](docs/BENCHMARKS.md#h-v070-lossless-dflash2-tree--small-m-verify-acceleration-native-b3-qsa-tc-union-fused-router-speculative-ple)。
12. **`v0.8.0` 无损 DFlash2 草稿 TC Attention、零同步 GPU 串接与小 `M` HC81 加速**：在因果模式 `T_v=4` 下为草稿器引入 `blk_eff = d_eff + 1` 截断（`dflash2_qwen4.py`）并搭配 Shared-KV BF16 Tensor Core DFlash2 Attention（`_DFLASH2_ATTN_TC_PART_TMPL`，5 层草稿注意力 **`3.1x–5.4x`** 加速、`0.082–0.115 ms`）；在单 CUDA stream 上零同步串接 `draft_graph -> vpre`（`chain_vpre_dst`、`_ev_draft_done`、`vpre_already_launched` 及 `sync_commit` prefetch 收尾）；于 `17 <= M <= 32` 串通 BF16 `xn` 至 `bf16x_hc_down_inj_ks` 与 `bf16x_hc_up_mix`（`KT == 8` 使用 `w=8, tc=8`，冷权重 40 层 `80-HC M=32` 实测 **`+25.3%`** / `-1.083 ms`），同时保持 `M <= 16` FP32 `xn` 与 `B=1`（`M <= 8`）`0-ULP` FP32 等价性；Prefill 融合 `cuda_router_topk_xbf16`（`0-ULP`）并重新校准 Tree `{4, 8}` 自适应 `T_v` 阈值。40 层实测 `1x4` **`+8.2%`**（`96.92 -> 104.85 tok/s`）、`2x4` `+2.9%`、`4x4` `+2.1%`、`4x8` **`+3.4%`**（`237.06 -> 245.01 tok/s`）；`239/239` `sm_121a` `0B/0B` 溢出、核心 **47/47**（8 套共 **70/70**）单元测试全数通过。详见 [docs/BENCHMARKS.md#i-v080-lossless-dflash2-drafter-tc-attention-zero-sync-gpu-chaining--small-m-hc81-acceleration](docs/BENCHMARKS.md#i-v080-lossless-dflash2-drafter-tc-attention-zero-sync-gpu-chaining--small-m-hc81-acceleration)。
13. **`v0.9.0` 可选 GPU 常驻 PLE（`--ple-resident`）、Conv1D 环形状态与直接 GGUF 转换（`pack_qwen4.py --gguf`）**：新增可选 GPU 常驻 PLE（`--ple-resident` / `PLE_RESIDENT=1`，通过分块 `O_DIRECT` 加载并保持 `ple_mincore_pages=0`、`cuda_ple_resident_gather`、零同步 GPU 串接，并共用 `generate_greedy` 单 token／多 token 与 DFlash2 block/tree 入口；`decode_b1` 升至 `55.33` `+2.3%`、`blk_1x8` `136.31` `+1.8%`、`blk_4x8` `475.98 tok/s` `+2.3%`，同时保留 `tree_4x4`/`4x8` 领先的 NVMe `O_DIRECT` + `io_uring` 默认路径）、`R=16`（GDN `D=1`）/ `R=32`（PLE `D=3`）环形缓冲 `conv1d_ring_*` 10 个内核（在 `pos=33` 保持 `0-ULP` 标准 `(s_len, C)` `PrefixCheckpoint` 兼容性），以及 `pack_qwen4.py --gguf` 直接流式打包（`--ple-fmt`、`--tokenizer-dir`、PR `#19722`/`#19530`、`_untile_gdn_v_heads` GDN V-head 解交错、原子 `.staging` 切换与回滚、NextN/MTP 导出、`qwen4exp.attention.recurrent_layers` 切片与预检 `tiktoken.model` 校验），配合 `test_gguf_oracle_qwen4.py` 在 `166777c` 与固定版 `bbb064c` 上均 `5/5` 通过（`256/256` `sm_121a` `0B/0B` 溢出、11 套离线/合成共 `82/82` 通过且 `0` 跳过）。详见 [docs/BENCHMARKS.md#j-v090-opt-in-gpu-resident-ple-ring-buffer-conv1d-state--direct-gguf-compatibility](docs/BENCHMARKS.md#j-v090-opt-in-gpu-resident-ple-ring-buffer-conv1d-state--direct-gguf-compatibility)。
14. **`v0.10.0` 原生 `sm_121a` MXFP8 路由 MoE、无损 Context Copy DFlash2 与思考 Token 上限**：新增原生 `sm_121a` MXFP8 路由 MoE（`--expert-fmt mxfp8`、`MXFP8ExpertStack`、融合 Gate+Up+SiLU 量化 `cuda_mxfp8_moe_grouped_tc_gu_q` 与预填充 `S=4` 列条带化 Down `cuda_mxfp8_moe_grouped_tc_down_wsum_striped`：`7.9362 -> 7.7310 ms/L`、`+2.59%`、`0-ULP`，`7.3K` 实机 TTFT `-47.3 ms`）、DFlash2 Tree 无损 Context Copy 投机（增量 3-gram `ContextCopyIndex`、Mode A 8-token 线性旁路 + Mode B 4+4 Hybrid Tree 嫁接与 `has_q=2` GPU 隔离、host fallback 一致性、`/health` 指标与 `--no-context-copy` / `CONTEXT_COPY=0`，逐字改码 `temp=0/1` 达 **`189.62`/`189.21 tok/s`**、命中 `81.0%`，贪婪改码 `102.08 -> 106.58 tok/s`）、全解码/投机路径思考 token 上限（`--default-max-thinking-tokens`、`DEFAULT_MAX_THINKING_TOKENS` 与单次请求 `"max_thinking_tokens"`）、常驻 PLE 批处理 MTP 及 GGUF 原子发布锁（`266/266` `sm_121a` `0B/0B` 溢出、核心 **52/52** / 14 套离线与合成共 **94/94** 通过且 `0` 跳过）。详见 [docs/BENCHMARKS.md#k-v0100-native-sm_121a-mxfp8-routed-moe-prefill-striped-quantdown-lossless-context-copy-dflash2--thinking-token-budget](docs/BENCHMARKS.md#k-v0100-native-sm_121a-mxfp8-routed-moe-prefill-striped-quantdown-lossless-context-copy-dflash2--thinking-token-budget)。
15. **`v0.10.1` 统一 `BT<=12` QSA `split_k=24`、检查点 HTTP 重试、MXFP8/NVFP4 实机 40 层全量一致性与 `4K–195K` 压测验证**：将 `cuda_qsa_flash_attn` 与 `cuda_qsa_flash_attn_tree` 统一为 `split_k = 24 if BT <= 12 else 4`（并同步 `get_kernel_sources()` 中 `bmtp_qsa_fd_s1_bm_t3` / `qsa_fd_s1_nvfp4_bm_t4` 为 `SPLIT_K=24`），消除 `B=4, T=3` 批处理 MTP 稠密 QSA 的 online-softmax 归约偏差，使 40 层 MXFP8 与 NVFP4 均实现 `iso_cos >= 1.000000` 与 `vs_B1_GEMV min_cos = 1.000000`（`ctx=1024` 单层由 `1.647 -> 1.343 ms`、`memcheck` 0 错误）；在 `checkpoint.py` 增加有界指数退避 HTTP Range 重试（瞬态断连/超时/5xx/短读重试 `5` 次，非瞬态 `4xx` 快速失败）；在 `test_parity_real_qwen4.py` 将临界 top-2 互换严格限定于 MXFP8 W8A8 prefill 对比 W8A32 decode；并在实机 `:8892` 通过 `4K–195K` 过度思考／重复循环重测（`low` 与 `high` 均 `0/14` 循环、`100.0%` 召回，`low` `0/14`、`high` `5/14` 强制思考上限），全库 **53/53** 核心、**96/96** 离线/合成测试与 **3/3** MXFP8 + **3/3** NVFP4 实机 40 层一致性全部通过（`0` 跳过）。详见 [docs/BENCHMARKS.md#l-v0101-unified-qsa-split_k24-checkpoint-http-retries--full-mxfp8nvfp4-40l-parity](docs/BENCHMARKS.md#l-v0101-unified-qsa-split_k24-checkpoint-http-retries--full-mxfp8nvfp4-40l-parity)。
16. **`v0.11.0` V2 寄存器权重 MXFP8 MoE Prefill/Verify、强化 `6-gram` Context Copy 与 `--ple-dir` 内置 NVMe 迁移**：新增 V2 寄存器权重 MXFP8 MoE Prefill 内核（`TILE_M=128, K_STEP=128, stripes=8`，`0B/0B` 溢出，`@TinyJit` `M=1024` 偏斜 `7.003 -> 4.066 ms` `1.72x`、`174.7 GB/s`，近均匀 256E `4.547 ms`、`182.6 GB/s`，`0-ULP` 一致）与 Verify 64-lane `R=2` 内核（`1024 < I <= 2048`，偏斜 `M=32 +16.8%`、`0.920 ms`，`0-ULP`）；将 DFlash2 Context Copy 强化为 `6-gram / bucket=16 / mlen>=10 / cont>=4` 全槽旁路并移除死代码 Mode B 混接；修复 `--no-warmup` 编译池保留问题、新增 `--max-reasoning-effort` 与 `--prefill-decode-steps=2`；并通过 `--ple-dir`（`PLE_DIR`）将 `20.1 GB` 热 `ple_packed_mxfp8.bin` 及 `PREFIX_SSD_GB=32` 迁至内置 PCIe NVMe（保留静态权位于 `MODEL_DIR`）。`:8892` 端到端实测 8K Prefill 由 `4.63 -> 3.39s`（`2,637.1 tok/s`，**`+36.31%`**），`P1` `132.66 tok/s`（**`+4.03%`**, EXACT）、`P6` `112.98 tok/s`（**`+5.51%`**, EXACT）、`P7` `99.86 tok/s`（**`+6.06%`**），`ple_mincore_pages=0`；`269/269` `sm_121a` 零溢出审计、`test_mxfp8_moe_qwen4.py`（`5/5`）、`test_server_qwen4.py`（`14/14`）与 `eval_gb10.py --mode static`（`25/25`）全部通过。详见 [docs/BENCHMARKS.md#m-v0110-v2-register-weight-mxfp8-moe-prefillverify-hardened-context-copy--nvme-ple](docs/BENCHMARKS.md#m-v0110-v2-register-weight-mxfp8-moe-prefillverify-hardened-context-copy--nvme-ple)。
17. **`v0.11.1` 无损动态 DFlash2 树验证、非 Qwen4 `t128` 守卫与全量 40 层离线 MXFP8 一致性**：从 `_DFLASH2_ACCEPT_TREE_TMPL`（`smem -> 928B`、`0B/0B` 溢出）和 `_verify_dflash2_tree_step` 中移除动态树 `is_chain` / `len(ch_list) == 1` Block-Verify 捷径，消除动态展开树因依赖已采样草稿 token 而导致的约 `3%` TVD 边际偏差（TVD 降至 `0.0033`/`0.0028`，固定链 `cuda_dflash2_accept_block` 保持不变）；在 `_moe_forward_mxfp8` 增加 `(tile_m <= 64 or (D // 4) % 128 == 0)` 非条带化 V2 安全回退，清理 `_NVFP4_SEP_DOT_HW` 中重复 14 行死码，并在 `test_parity_real_qwen4.py` 接入 `QWEN4_PLE_DIR`。在 `v0.11.1` 上通过 **269/269** `0B/0B` 溢出、`eval_gb10.py --mode static`、`test_dflash2_qwen4.py`（`19/19`）、`test_context_copy_dflash2_qwen4.py`（`5/5`）、`test_mxfp8_moe_qwen4.py`（`6/6`）、实机 40 层离线 MXFP8 一致性（`3/3`, `393.0s`, `PLE mincore_pages=0`），实机 `:8892` `P2 (T=1.0)` 达 `76.60 tok/s`（`+9.88%`）、`P5 8K Prefill` 达 `2,664.7 tok/s`（`+1.05%` vs `v0.11.0` / `+37.73%` vs Arm A）、贪婪 `EXACT` 一致，并完成 Needlefish `public87` `low-x1`（`0.00%` 误报、`54.15 tok/s` 加权 decode）及 `c=1/c=4` 方差审计。详见 [docs/BENCHMARKS.md#n-v0111-lossless-dynamic-dflash2-tree-non-qwen4-mxfp8-guard--full-40l-offline-mxfp8-parity](docs/BENCHMARKS.md#n-v0111-lossless-dynamic-dflash2-tree-non-qwen4-mxfp8-guard--full-40l-offline-mxfp8-parity)。
18. **`v0.12.0` 原生逐层混合 `MXFP8 + NVFP4` MoE（`L0..L13` MXFP8 / `L14..L39` NVFP4）**：通过 40 层逐层敏感度扫描（`779.8s`，`mixed_moe_sensitivity_40l.json`）证实量化敏感度呈深度前载特性（`L00..L13` `mp_mean_kl = 0.0130–0.0184`，`L26..L39` 降至 `0.0009–0.0040`，与 QSA/GDN 层类型无关）；将 `L0..L13` 保留为 MXFP8、`L14..L39` 使用 NVFP4（较纯 MXFP8 **节省 `9.14 GiB`**、`26.269 GiB` GPU 权重），仍保持顶级门禁 3 精度（`B=1 cos 0.991952 / KL 0.0220`、`11-pos mean_KL 0.0432`）并通过 40 层 `test_parity_real_qwen4.py`（`3/3`, `304.1s`）。同时为 `pack_qwen4.py` 新增 `--expert-fmt mixed`、`--mxfp8-layers`、无损混合重打包（`--mix-from-mxfp8` + `--mix-from-nvfp4`）、GGUF/HF 混合打包与 `--skip-ple`（零 symlink 独立包通过 `1,578/1,578` 张量 SHA-256 位一致验证），为 `model_qwen4.py` 补全全层 `expert_fmt` 检测（`"mixed(14mxfp8/26nvfp4)"`）、为 `verify_bf16_ref_40l.py` 新增 `--ple-dir`、更新 `test_parity_real_qwen4.py` `mixed(` 守卫，并在 `test_mxfp8_moe_qwen4.py` 新增 `test_06`（`7/7` PASS，连同 `test_packed_reader_qwen4` `2/2`、`test_server_qwen4` `14/14`、`eval_gb10.py --mode static` PASS）。实机 `:8892`（`PLE mincore=0`）8K Prefill 达 **`2,901.2 tok/s`**（`+8.88%`）、decode 提升 **`+15.5%–28.4%`**（`P1 169.18`、`P3 224.04`、`P4 231.60 tok/s`）、`B=2` 提升 **`+22.7%–25.6%`**（`138.75`/`118.23 agg`），14 轮 `4K–195K` `low` 压测 `0/14` 循环 / `100%` 召回 / **`70.31 tok/s`**（`+22.9%`），Needlefish `public87 low-x3`（261 次）达 **`83.06%`** 召回、**`0.00%`** 误报、**`91.53%`** 平衡（较汇总纯 MXFP8 `low` 高 `+4.37 pp`，加权解码 **`61.37 tok/s`**）。详见 [docs/BENCHMARKS.md#o-v0120-per-layer-mixed-mxfp8-nvfp4-moe-l0l13-mxfp8-l14l39-nvfp4](docs/BENCHMARKS.md#o-v0120-per-layer-mixed-mxfp8-nvfp4-moe-l0l13-mxfp8-l14l39-nvfp4)。

## 快速开始

### 1. 环境要求

- **硬件**：NVIDIA DGX Spark（GB10，`sm_121a`，128 GiB 统一内存），安装有 CUDA Toolkit（`nvcc` 在 `PATH` 中）及 NVMe 存储（打包权重需 `>= 45 GiB` 可用空间；若保留原始分片峰值需 `>= 150 GiB`）。
- **软件**：Python 3.12、NumPy 以及上游原版 [TinyGrad](https://github.com/tinygrad/tinygrad)（已在未修改 HCQ 的 `bbb064c` 上验证）。可选：`urllib3` 仅在运行 `verify_bf16_ref_40l.py` 时需要。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# 可选：仅运行 verify_bf16_ref_40l.py 时需要
# pip install urllib3

export DEV=CUDA
export HCQ_RUNTIME_DEV=CPU:CLANG
export PATH=/usr/local/cuda/bin:$PATH
# 可选：覆盖目标 SM 架构（GB10 默认为 sm_121a）
# export QWEN4_NVCC_ARCH=sm_121a
```

### 2. 可选：免大文件下载的硬件探测

在下载任何权重分片之前，先验证 `sm_121a` NVFP4/MXFP8/`bf16x` 编译、Tensor Core 执行及 Hugging Face HTTP Range 精度：

```bash
python probe_gb10.py
```

### 3. 打包 `Qwen/Qwen4-35B-A3B`（`105.84 GiB` BF16 -> `41.02 GiB` 打包权重）

`pack_qwen4.py` 从 Hugging Face 流式拉取原始 BF16 分片、量化 GPU 权重（共 23 个分片合计 `21.347 GiB`：NVFP4 路由专家、MXFP8 稠密投影、无损 `bf16x` LM head + HC 投影以及 1 层 Hybrid MTP）、写入 NVMe PLE 平面表（`ple_packed_mxfp8.bin`，`19.670 GiB`），并在未传入 `--keep-raw` 时边处理边删除原始分片。

```bash
export QWEN4_MODEL_DIR=/path/to/qwen4-35b-a3b/packed
python pack_qwen4.py --out-dir "$QWEN4_MODEL_DIR" --raw-dir /path/to/qwen4-35b-a3b/raw

# 可选：通过 HTTP Range 追加打包 851.8 MiB BF16 视觉塔（visual.safetensors，333 个张量）
python pack_qwen4.py --pack-vision --out-dir "$QWEN4_MODEL_DIR"

# 也支持 `--repo <hf_owner/model>`（`--revision <rev>`）读取自定义 BF16 分支或预量化 ModelOpt `NVFP4` + `F8_E4M3` PLE 检查点（专家层无损直接堆叠，不做二次量化）：
# python pack_qwen4.py --repo <owner/model> --out-dir "$QWEN4_MODEL_DIR" --raw-dir /path/to/raw
# python pack_qwen4.py --repo <owner/model> --pack-vision --out-dir "$QWEN4_MODEL_DIR"

# 或打包／无损重组逐层混合精度 MXFP8+NVFP4（v0.12.0，L0..L13 MXFP8 + L14..L39 NVFP4，26.269 GiB GPU）：
# python pack_qwen4.py --expert-fmt mixed --mxfp8-layers 0-13 --out-dir "$QWEN4_MODEL_DIR" --raw-dir /path/to/raw
# python pack_qwen4.py --mix-from-mxfp8 /path/to/mxfp8/packed --mix-from-nvfp4 /path/to/nvfp4/packed \
#   --mxfp8-layers 0-13 --out-dir "$QWEN4_MODEL_DIR" --skip-ple
```

`pack_report.json` 中已验证的量化精度下限：NVFP4 路由专家（`123/123`）`min cos = 0.995468`、MXFP8 稠密层（`328/328`）`min cos = 0.999611`、MXFP8 PLE `min cos = 0.999645`。

#### 支持且实测可无痛直上的 Hugging Face 权重

本仓库仅托管推理引擎与打包代码（不重新上传任何权重）；所有检查点均按原仓库许可证直接从上游 Hugging Face 拉取。其他基于 `Qwen4-35B-A3B` 的 BF16 或 NVIDIA ModelOpt `NVFP4`（+ `F8_E4M3` PLE）衍生版本，同样可通过 `pack_qwen4.py --repo <owner/model>`（含视觉权重时加 `--pack-vision`）配合 `QWEN4_MODEL_DIR=<packed_dir> ./serve.sh start` 无痛直上：

| Hugging Face 权重 | 来源格式与组成 | 打包后体积 | 打包参数与实测说明 |
|---|---|---|---|
| [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 官方 BF16（`105.84 GiB`）+ Vision + MTP | `21.347 GiB` GPU（`1,620` 张量）+ `19.670 GiB` MXFP8 PLE | 默认来源（可省略 `--repo`）；完整 40 层一致性与性能基准参照 |
| [`dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4) | 社区预量化 ModelOpt `NVFP4` + `F8_E4M3` PLE + Vision + MTP | `21.347 GiB` GPU（`1,620` 张量）+ `19.670 GiB` MXFP8 PLE | `--repo dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`（+ `--pack-vision`）；40 层路由 NVFP4 专家无损直接堆叠、零二次量化；实测 Vision、`B=4` 与 DFlash2 Tree 端到端通过 |
| [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) | 社区 BF16 + Vision（无 MTP 层） | `20.855 GiB` GPU（`1,574` 张量）+ `19.670 GiB` MXFP8 PLE | `--repo OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`（+ `--pack-vision`）；`nvfp4_experts min cos = 0.995468`；实测 Vision 与 DFlash2 Tree 通过（无 MTP 层时自动禁用 `mtp`） |
| [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | 配套 5 层 DFlash2 投机解码草稿模型 | `config.json` + `model.safetensors` | 可通过 `--dflash2` / `--dflash2-tree` 跨上述所有目标权重直接复用 |

### 4. 可选：下载 DFlash2 草稿模型权重

如需启用块扩散投机解码（`180–187 tok/s`），请下载 [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)（`config.json` + `model.safetensors`）：

```bash
export QWEN4_DFLASH2_DIR=/path/to/qwen4-35b-a3b-dflash2
pip install huggingface_hub
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$QWEN4_DFLASH2_DIR"
```

### 5. 离线合成单元测试与 `sm_121a` 零溢出审计（无需权重文件）

运行量化测试、`sm_121a` PTXAS `0B/0B` 溢出审计、FP64 内核一致性、4 层合成端到端 MTP / DFlash2 / 多路并发批处理 / Radix+SSD `PrefixCheckpointCache` / NVFP4 KV / Device-Accept / HTTP 服务器测试，以及 Qwen4 BPE Golden 测试：

```bash
python -m unittest -v \
  test_m0_qwen4.py \
  test_model_qwen4.py \
  test_mtp_qwen4.py \
  test_dflash2_qwen4.py \
  test_batch_multiway_qwen4.py \
  test_server_qwen4.py \
  test_vision_qwen4.py \
  test_hibana_ideas_qwen4.py

# 或单独运行静态规范检查与 PTXAS 溢出审计（无需 GPU 推理负载）：
python test_hibana_ideas_qwen4.py --cpu-only
python scripts/eval_gb10.py --mode static
```

### 6. CLI 推理与基准测试（`run_qwen4.py`，Contract A）

```bash
# 纯 B=1 decode（默认契约：enable_mtp=False）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --max-context 32768 --ple-cache-mb 2048 --bench

# 内置 1 层 Hybrid MTP（K=2、紧凑分组 MoE、NVFP4 草稿 LM head）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --max-context 32768 --ple-cache-mb 2048 --mtp --bench

# 纯 TinyGrad DFlash2（block_size=8、自适应 T_v ∈ {4, 8}、0-ULP 无损；可选 --kv-format nvfp4）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --dflash2 "$QWEN4_DFLASH2_DIR" \
  --max-context 32768 --ple-cache-mb 2048 --bench

# 实验性节省 3.56x 空间的 NVFP4 QSA KV 缓存（CLI 显式启用）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --dflash2 "$QWEN4_DFLASH2_DIR" \
  --kv-format nvfp4 --max-context 262144 --ple-cache-mb 2048 --bench

# 256K FP16 KV 多路并发扩展测试（B=1, 2, 4, 8 x 256K = 共 2M KV）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --max-context 262144 --ple-cache-mb 2048 \
  --bench-batch 1,2,4,8 --max-tokens 128
```

### 7. OpenAI 兼容 HTTP 服务器（`server_qwen4.py` / `./serve.sh`，Contract B）

`server_qwen4.py` 提供 `GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（支持流式 SSE 与非流式、OpenAI `image_url` 图像输入、`reasoning_content`、`tool_calls`、单次请求 `"thinking_temperature"` 与 `"max_thinking_tokens"`）和 `POST /v1/completions`（默认端口 `8892`）。当存在 `visual.safetensors` 时自动加载原生视觉（`--vision` / `--no-vision`、`--allow-local-images`）；DFlash2 树状模式默认启用无损 Context Copy（可用 `--no-context-copy` 或 `CONTEXT_COPY=0` 关闭）；支持 `--ple-dir`（`PLE_DIR`，可将热 `ple_packed.json` + `ple_packed_mxfp8.bin` 独立置于内置 PCIe NVMe，而静态权保留在 `MODEL_DIR`）；`./serve.sh` 默认设置 `PREFILL_CHUNK=1024`、`PREFILL_DECODE_STEPS=1`（`--prefill-decode-steps`）、`DEFAULT_TEMPERATURE=0.6` 与 `DEFAULT_THINKING_TEMPERATURE=0.9`（设为 `""`、`none` 或 `off` 可禁用，且绝不覆盖 `temperature=0` / `top_k=1` 贪婪解码），并支持 `--default-max-thinking-tokens`（`DEFAULT_MAX_THINKING_TOKENS`）与 `--max-reasoning-effort`（`MAX_REASONING_EFFORT`）。

```bash
# 直接启动多路批处理 DFlash2 + Hybrid Tree+Block 验证（DFLASH2_TREE=1、max_checkpoints=48、分块预填充 1024）
python server_qwen4.py \
  --model "$QWEN4_MODEL_DIR" \
  --dflash2 "$QWEN4_DFLASH2_DIR" --dflash2-tree \
  --max-context 262144 --max-batch 4 --prefill-chunk 1024 --ple-cache-mb 2048

# 或通过 serve.sh 进程组管理脚本（默认 MAX_CHECKPOINTS=48、MAX_CHECKPOINT_GB=6.0、DEFAULT_THINKING_TEMPERATURE=0.9；支持 DFLASH2_TREE=1、KV_FORMAT=nvfp4、DEVICE_ACCEPT=1、PREFIX_SSD_DIR=...）
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" DFLASH2_TREE=1 ./serve.sh start
# 原生 1M 单路服务（B=1 × 1,048,576 fp16 KV）：
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" \
  MAX_CONTEXT=1048576 MAX_BATCH=1 KV_FORMAT=fp16 DFLASH2_TREE=1 ./serve.sh start
# 启用 O_DIRECT SSD Radix 前缀卸载：
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" \
  DFLASH2_TREE=1 PREFIX_SSD_DIR=./prefix_ssd PREFIX_SSD_GB=16 ./serve.sh start
./serve.sh status
./serve.sh stop

# Batched MTP K=2 服务器（不设置 QWEN4_DFLASH2_DIR）
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" ./serve.sh start

# 纯 B=1 服务器（关闭投机解码与前缀检查点）
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" MTP=0 MAX_BATCH=1 MAX_CHECKPOINTS=0 ./serve.sh start
```

### 8. 真实权重一致性门禁（完整 40 层模型）

请**先运行门禁 3（`verify_bf16_ref_40l.py`）**——它会通过 HTTP Range 从 Hugging Face 流式获取未量化的完整 40 层 BF16 权重（共流式传输 `13.807 GiB`，不写入大型本地文件），并生成 `test_parity_real_qwen4.py` 中门禁 2b 所需的约 11.7 MiB 本地参考 NPZ 缓存：

```bash
# 步骤 A：门禁 3 —— 独立 40 层流式未量化 HF BF16 参考前向计算（创建本地参考缓存）
python verify_bf16_ref_40l.py --reuse-cache

# 步骤 B：门禁 1、2 与 2b —— 单层 HF BF16 一致性、40 层 248K 词表 logits 一致性、
# Batched MTP / 紧凑 B=2 / GPU Top-64 / PrefixCheckpointCache 一致性
python -m unittest -v test_parity_real_qwen4.py
```

## 代码仓库结构

| 文件 | 行数 | 职责 |
|---|---:|---|
| [cuda_kernels_qwen4.py](cuda_kernels_qwen4.py) | 27,800 | `sm_121a` CUDA/PTX 内核（`269/269` 零溢出）：MXFP8/NVFP4 GEMM/GEMV、V2 寄存器权重 MXFP8 Prefill `gu_q` + `S=8` 条带 Down & Verify 64-lane `R=2`、Dual-BF16 router TC + 融合排序/`xbf16`、BF16-TC + `S=8` 条带 MoE Prefill、GDN、环形 `conv1d`、QSA（`1M`、128t TC Union、FP16/NVFP4 KV、MRoPE）、Top-K、TC DFlash2 Attn + 无损设备端验证（含 `has_q=2` Context Copy、`928B` tree smem）、GPU 常驻 PLE gather |
| [model_qwen4.py](model_qwen4.py) | 8,995 | 40 层 `Qwen4TinygradModel`、MXFP8 / NVFP4 / 混合精度（`mixed(n_mx mxfp8/n_nv nvfp4)`）MoE 加载器、异步 Prefill/Decode/MTP/DFlash2（`B=1..4`、6-gram 全槽 `ContextCopyIndex` 旁路）执行器、可选 GPU 常驻 PLE + 环形 `conv1d` 路径、窗口化 mRoPE、`PrefixCheckpointCache`（`align=64`） |
| [ple_nvme.py](ple_nvme.py) | 3,419 | NVMe `O_DIRECT` + `io_uring` 排序批量读取器 + S3-FIFO 热缓存 + 树状感知投机 PLE 预取 + 可选 `O_DIRECT` 分块 GPU 常驻 PLE 表（`mincore=0`） |
| [server_qwen4.py](server_qwen4.py) | 2,845 | OpenAI 兼容 HTTP/SSE 服务器、图像输入、thinking 温度切换与 `"max_thinking_tokens"`、`--max-reasoning-effort` 上限、`stop`+`<think>` 正文保护、Radix/SSD 前缀缓存（`6.0 GiB`）、`--ple-dir`、`--prefill-decode-steps`、`--dflash2-tree`、`--no-context-copy`、`--kv-format`、`--ple-resident` |
| [bf16x_qwen4.py](bf16x_qwen4.py) | 2,484 | 无损 12-bit `bf16x` 打包器 + Blackwell BF16 Tensor Core GEMM 与 HC（含 `17<=M<=32` K-split + BF16 `xn`）内核 |
| [cuda_runtime.py](cuda_runtime.py) | 2,146 | CUDA 编译（`sm_121a` / `QWEN4_NVCC_ARCH`）、`cuGraphLaunch` 捕获/剥离与零同步串接设备端验证及常驻 PLE 执行器 |
| [pack_qwen4.py](pack_qwen4.py) | 1,939 | 流式 BF16、ModelOpt `NVFP4`/`F8_E4M3`（`--repo`）、`--expert-fmt nvfp4|mxfp8|mixed`（`--mxfp8-layers`、无损 `--mix-from-*`、`--skip-ple`）与直接 GGUF v2/v3（`--gguf` + 原子发布锁）-> 打包构建器 |
| [vision_qwen4.py](vision_qwen4.py) | 1,825 | 零依赖图像解码、双立方缩放、27 层 `Qwen4VisionModel`、ViT FlashAttn/RoPE、3D 交错 MRoPE |
| [prefix_radix.py](prefix_radix.py) | 1,425 | 256-token + 64-aligned 分割 Radix 前缀缓存（默认 `6.0 GiB`、多模态 `rope_delta` 快照）+ 可选 CRC32 `O_DIRECT` NVMe SSD 分层 |
| [dflash2_qwen4.py](dflash2_qwen4.py) | 1,184 | 纯 TinyGrad 5 层 DFlash2 块扩散草稿器 + 因果 `blk_eff` 截断与 GPU 驱动异步 tap 注入/树状展开 |
| [encoding_qwen4.py](encoding_qwen4.py) | 867 | Qwen4 对话与多模态协议编码器（`EncodeSegment` 控制 token 隔离）与助理响应解析器 |
| [verify_bf16_ref_40l.py](verify_bf16_ref_40l.py) | 748 | 门禁 3：独立 40 层流式未量化 HF BF16 参考前向计算（支持 `--ple-dir`） |
| [scripts/eval_gb10.py](scripts/eval_gb10.py) | 505 | 单 GPU 静态规范 / PTXAS + fast/mid 40 层基准评测器 |
| [quant_sm121.py](quant_sm121.py) | 350 | NVFP4（`E2M1` + `E4M3` + FP32）与 MXFP8（`E4M3` + `UE8M0`）量化器及 FP64 反量化器 |
| [probe_gb10.py](probe_gb10.py) | 261 | 免大文件下载的 HF HTTP Range 硬件与内核健全性探测 |
| [tokenizer_qwen4.py](tokenizer_qwen4.py) | 241 | 零依赖纯 Python Qwen4 `tiktoken.model` BPE 分词器（`248,320` 词表） |
| [run_qwen4.py](run_qwen4.py) | 234 | CLI 入口（纯 `B=1`、`--mtp`、`--dflash2`、`--kv-format`、`--ple-resident`、`--bench`、`--bench-batch`） |
| [safetensors_io.py](safetensors_io.py) | 234 | 极简零依赖 safetensors 读写器 |
| [serve.sh](serve.sh) | 226 | 进程组管理的服务启动脚本（`run`/`start`/`stop`/`status`，支持 `PLE_DIR`、`PREFILL_DECODE_STEPS`、`DFLASH2_TREE`、`CONTEXT_COPY`、`PLE_RESIDENT`、`DEFAULT_MAX_THINKING_TOKENS`、`MAX_REASONING_EFFORT`、`MAX_CHECKPOINTS=48`） |
| [checkpoint.py](checkpoint.py) | 178 | Hugging Face 检查点清单与重试 HTTP Range 分片客户端（`4xx` 快速失败） |
| `test_*.py`（15 套测试，含 `test_mxfp8_moe_qwen4.py`、`test_context_copy_dflash2_qwen4.py`、`test_packed_reader_qwen4.py`） | 16,799 | 单元测试（`v0.12.0` 修改后 `test_mxfp8_moe_qwen4.py` **7/7**、`test_packed_reader_qwen4.py` **2/2**、`test_server_qwen4.py` **14/14**、`eval_gb10.py --mode static` **25/25**、混合 `L0..L13` 40L `test_parity_real_qwen4.py` **3/3** 与门禁 3 `verify_bf16_ref_40l.py` PASS，`0` 跳过；`v0.11.1` `test_dflash2_qwen4.py` **19/19**、`test_context_copy_dflash2_qwen4.py` **5/5**、40L MXFP8 **3/3**；基线 `3bf4dac` **99/99** 与 `v0.10.1` NVFP4 **3/3**）、**269/269** `sm_121a` 零溢出审计、`test_gguf_oracle_qwen4.py`（`166777c` 与 `bbb064c`）、合成 4L 与真实 40L（`test_parity_real_qwen4.py`）一致性门禁 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | — | 完整模型架构、内核套件对照表、`bf16x`、PLE `io_uring`、两阶段 GDN、DFlash2 与服务器内部实现 |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | — | GB10 roofline 分析、Prefill / MTP / DFlash2 / 256K / 1M / 批处理基准、一致性门禁与 Needlefish 评测 |

## 许可证与致谢

- 引擎源码：Apache-2.0 —— 详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
- 源模型权重：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（Apache-2.0）。
- 投机解码草稿权重：[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)。
- 运行时框架：上游原版 [TinyGrad](https://github.com/tinygrad/tinygrad)（`bbb064c`，MIT）。
