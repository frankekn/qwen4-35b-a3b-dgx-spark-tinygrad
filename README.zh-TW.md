# 在 NVIDIA DGX Spark (GB10) 上以純 TinyGrad 執行 Qwen4-35B-A3B

[English](README.md) | 繁體中文 | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

![Qwen4-35B-A3B：零暫存器溢出，滿載記憶體頻寬](assets/banner.png)

[![單台 DGX Spark 實測（v0.12.0）：ab_bench.py 單路解碼 65.72 tok/s、四路合計 154.16 tok/s、約 9K 冷快取首 token 延遲 3.52 秒；40 層混合精度 L0..L13 MXFP8+NVFP4 亮點（較純 MXFP8 省 9.14 GiB）：P4 231.6 tok/s（+16.7%）、P1 169.2 tok/s（+28.4%）、8K Prefill 2,901 tok/s、B=2 138.8 tok/s（+25.6%）、Needlefish low-x3 召回 83.06% / 0.00% 誤報 / 91.53% 平衡（較純 MXFP8 +4.37 pp）、269/269 sm_121a 0B/0B 溢出、1,578 張量 SHA-256 位元一致、混合 40L 3/3 + 關卡 3 通過。](assets/hero.zh-TW.png)](docs/BENCHMARKS.md#8c-unmodified-tonyd2wildab_benchpy-512-tok-thinkingoff-dropped_cachestrue--published-single-spark-references)

專為單台 NVIDIA DGX Spark（GB10，128 GiB 統一 LPDDR5X 記憶體，理論峰值頻寬 273 GB/s）打造的 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) 原生 `sm_121a` 推論引擎，直接建構於未修改 HCQ 執行時期的上游原版 TinyGrad（`tinygrad/tinygrad@bbb064c`）、NumPy 與 Python 3.12 標準函式庫之上。零 PyTorch、零 `transformers`、零 `tiktoken`、零 `safetensors`、零 vLLM、零 SGLang——透過 **269/269** 個經過審計的 `sm_121a` CUDA/PTX kernel 實現 **`0B/0B` PTXAS 暫存器溢出（register spills）**（`v0.12.0` 改動後 `test_mxfp8_moe_qwen4` **7/7**、`test_packed_reader_qwen4` **2/2**、`test_server_qwen4` **14/14**、`eval_gb10.py --mode static` **25/25**，以及混合精度 `L0..L13` 40 層 `test_parity_real_qwen4` **3/3** 與關卡 3 `verify_bf16_ref_40l.py` 通過，`0` 跳過；`v0.11.1` 含 `test_dflash2_qwen4` **19/19**、`test_context_copy_dflash2_qwen4` **5/5**、40L MXFP8 **3/3**；基線含 `3bf4dac` 14 套 **99/99**、`v0.10.1` 40L NVFP4 **3/3** 及 `compute-sanitizer` 0 錯誤 / 0 競爭風險），並在已擷取的 CUDA Graph 內達成高達 **GB10 理論 DRAM 頻寬的 89.2%（`243.6 / 273 GB/s`）**。

## 核心基準測試（單台 GB10 完整 40 層模型）

所有測試均於單台 NVIDIA DGX Spark（`sm_121a`，實際 DRAM 頻寬上限約 235–244 GB/s）執行，採用無損 FP16 QSA KV 快取、完整 248,320 詞表，且 Linux 作業系統頁面快取零洩漏（`PLE mincore_pages = 0`）。

| 工作負載 / 模式 | 上下文視窗（FP16 KV） | 吞吐量 | 說明與驗證 |
|---|---:|---:|---|
| **純 `B=1` Decode**（Stage 2C exact-FP32） | 4K / 長序列 | **52.7–54.3 tok/s** | `52.7–53.2 tok/s`（4K）、`53.7–54.3 tok/s`（長序列診斷）；`256K` FP16 KV：**`51.4 tok/s`** |
| **內建 1L Hybrid MTP（`K=2`）** | 32K / 256K | **68–96 tok/s** | 5 題 CLI 平均 **`83.8 tok/s`**；`256K` `PY_code`：**`95.6 tok/s`**（`acc=1.75/2`） |
| **Batched MTP（`K=2`）HTTP 伺服器** | 256K | **134.3 / 144.6 tok/s** | `B=1`: `74.7 tok/s`，`B=2`: **`134.3 tok/s`**，`B=4`: **`144.6 tok/s`**（`avg_acc=1.28`） |
| **純 TinyGrad DFlash2（`B=1`, 自適應 `T_v`）** | 4K / 32K | **最高 187.3 tok/s** | 4K CLI：`PY_code` **`187.3 tok/s`**（`AL=6.33`）、`EN_math` `110.1`、`ZHTW_dgx` `67.9`；0-ULP `B=1 == T_v=4 == T_v=8` |
| **Batched DFlash2 HTTP 伺服器（`--dflash2`, `--dflash2-tree`）** | 32K（`B=4`，`fp16` / 選用 `nvfp4`） | **180.3 / 217.4 / 223.9 tok/s** | `v0.5.0` Hybrid Tree+Block（`DFLASH2_TREE=1`）：`B=1` 貪婪 `79.04–141.01`、`T=0.9` `90.10` prose / `89.24` code；`B=4` `214.07` 貪婪 / `215.78` `T=0.9`（`tree4`/`tree8`）；線性 `v6 device_accept` `217.40`（`fp16`） / `223.85`（`nvfp4`，KV 省 `3.56x`） |
| **`v0.7.0` DFlash2 Tree（`B=1..4`，原生 `B=3`）** | 40L 實機（`4K` `fp16` KV） | **102.8 / 233.9 / 287.0 tok/s** | `UNCENSORED-NVFP4` 無損 A/B（`PLE mincore=0`、`spec_prefetched=27,648`）：`1x4` **`102.8`**（`+3.7%`）、`2x4` **`167.4`**、原生 `3x4` **`233.9`**（`41.15 ms`、`78.0`/路）、`4x4` **`287.0`**（`+7.7%`、`45.74 ms`）、`4x8` **`251.6 tok/s`**（`+7.7%`、`61.61 ms`）；Target Verify **`-4.1%` 至 `-20.8%`** |
| **`v0.8.0` 無損 DFlash2 Tree + TC Attention** | 40L 實機（`4K` `fp16` KV） | **104.85 / 228.59 / 245.01 tok/s** | `Cyber-Frost-35B` 對比 `v0.7.0` 無損 A/B（`PLE mincore=0`、`0-ULP` `B=1`）：`1x4` **`104.85`**（**`+8.2%`**、`29.09 ms`）、`2x4` **`161.94`**（`+2.9%`）、`4x4` **`228.59`**（`+2.1%`）、`4x8` **`245.01 tok/s`**（**`+3.4%`**）；草稿 5L Attention **`3.1x–5.4x`**（`0.082–0.115 ms`），冷權重 40L `80-HC M=32` **`+25.3%`**（`-1.083 ms`） |
| **`v0.9.0` `--ple-resident`、Conv1D 環形緩衝與 `--gguf`** | 40L 實機（`2K` `fp16` KV） | **55.33 / 475.98 / 383.75 tok/s** | 選用 `--ple-resident` 對比 NVMe 預設（`PLE mincore=0`）：`decode_b1` `54.11 -> 55.33`（`+2.3%`）、`blk_1x8` `133.89 -> 136.31`（`+1.8%`）、`blk_4x8` `465.48 -> 475.98`（`+2.3%`）；`tree_4x4`/`4x8` 維持 NVMe 預設較快（`383.75` / `366.52 tok/s`）。環形 `conv1d`（`0-ULP` `pos=33` ckpt）＋ `--gguf` 數值對照 `cos 0.9974–0.9986`（`166777c` 與 `bbb064c`） |
| **`v0.10.0` MXFP8 MoE、Context Copy 與思考 Token 上限** | 40L 實機 `:8892`（`PLE mincore=0`） | **189.62 / 106.58 / 7.73 ms/L** | 原生 `--expert-fmt mxfp8` MoE + `S=4` 條帶化 Prefill（`7.9362 -> 7.7310 ms/L`，`+2.59%` `0-ULP`；`7.3K` TTFT `-47.3 ms`）、無損 Context Copy DFlash2（逐字改碼 `temp=0/1` **`189.62`/`189.21 tok/s`**、命中 `81.0%`；貪婪改碼 `102.08 -> 106.58 tok/s`）、全路徑思考 token 上限 |
| **`v0.10.1` 40L MXFP8/NVFP4 等價、`split_k=24` 與 4K–195K 壓測** | 40L MXFP8 & NVFP4（`PLE mincore=0`） | **`cos 1.000000` / `0.9927` vs BF16** | 統一 `BT<=12` QSA `split_k=24`（`B=1/2/3/4` 批次 MTP `0-ULP` 雙格式皆 `iso_cos=1.000000` & `vs_B1=1.000000`；`ctx=1024` `1.647 -> 1.343 ms`）、`checkpoint.py` HTTP Range 重試、MXFP8（`B=1 cos 0.9927, KL 0.0134, top10 10/10`）與 NVFP4（`0.9898, KL 0.0300`）關卡 1/2/2b/3 全過，`:8892` `4K–195K` `low`/`high` 重測 `0/14` 迴圈 & `100%` 召回 |
| **`v0.11.0` V2 MXFP8 MoE Prefill/Verify 與 NVMe `--ple-dir`** | 40L 實機 `:8892`（`PLE mincore=0`） | **`2,637.1` PF / `199.3` `B=1` / `113.0` `B=2`** | 暫存器權重 `K_STEP=128, TILE_M=128, S=8` MXFP8 Prefill MoE（`M=1024` skewed `7.003 -> 4.066 ms/L` / 全 256E `4.547 ms/L`、`0-ULP`）與 64-lane `R=2` Verify `compact_gu_silu`（`+7.7%` `M=16` / `+16.8%` `M=32`）；實機 `:8892` 8K Prefill **`+36.3%`**（`4.63 -> 3.39 s`）、decode `+1.4%–4.2%`、`B=2` **`+5.5%–6.1%`**（貪婪 `EXACT` 一致、NVMe `--ple-dir` + 32 GB SSD） |
| **`v0.11.1` 無損動態 DFlash2 樹、`t128` 守衛與 40L 離線 MXFP8 等價** | 40L 離線與 `:8892`（`PLE mincore=0`） | **`2,664.7` PF / `76.60` `T=1` / `198.5` CC** | 移除動態樹 `is_chain` Block-Verify 捷徑（`df2_accept_tree_*` smem 降至 `928B` `0B/0B` 溢出、TVD `0.0309->0.0033` / `0.0344->0.0028`；固定單鏈 `accept_block` 保留），補上非 Qwen4 `t128+s4` 守衛、清除 14 行死碼、接線 `QWEN4_PLE_DIR`；`:8892` `P2 T=1.0` **`+9.88%`**（`acc 1.37->1.78`）、`P5 8K PF` **`+37.7%`** 對比 Arm A、`P1/P3/P4/P6/8.6K` **EXACT**；40L MXFP8 **`3/3` 通過**；Needlefish `low-x1` `0.00%` 誤報 / `54.15 tok/s`＋`c=1/c=4` 變異稽核 |
| **`v0.12.0` 混合精度 `L0..L13` MXFP8+NVFP4 MoE**（省 `9.14 GiB`） | 40L 混合與 `:8892`（`PLE mincore=0`） | **`2,901.2` PF / `231.6` `P4` / `169.2` `P1` / `138.8` `B=2`** | 逐層混合 `L0..L13` MXFP8 + `L14..L39` NVFP4（`expert_fmt="mixed(14mxfp8/26nvfp4)"`、`26.269 GiB` GPU、`--expert-fmt mixed` / `--mix-from-*`）：`P5 8K PF` **`+8.88%`**、`P1` **`+28.37%`**、`P3` **`+15.52%`**、`P4` **`+16.69%`**、`P6 B=2` **`+25.57%`**、`P7 B=2` **`+22.71%`**（`MemAvail 58.93->57.69 GiB`）；14 輪 `4K–195K` `low` **`0/14` 迴圈**、`100%` 召回、**`70.31 tok/s`**（較純 MXFP8 `+22.9%`）；關卡 3（`cos 0.9920 / KL 0.0220`）與 40L 等價 **`3/3` 通過**；Needlefish `low-x3` **`83.06%` / `0.00%` 誤報** |
| **Prefill（`chunk=1024`, `S=8` 條帶 MoE BF16-TC）** | 32K / 64K | **3,398.6 / 3,199.1 tok/s**（`1K / 9K`） | `v0.5.1` `S=8` 欄條帶 MoE（奠基於 `v0.4.0` QSA TQ4 與 `t128`/`O128`）：`real_1k` **`301.30 ms`**（`3,398.6 tok/s`）、`syn_1k` **`286.97 ms`**（`3,568.3 tok/s`）、`real_9k` **`2,860.22 ms`**（`3,199.1 tok/s`，wall `2,861.56 ms`）、`syn_9k` **`2,719.82 ms`**（`3,364.2 tok/s`），位元級無損 `cos=1.0, max_abs=0.0` |
| **共享前綴分割點檢查點（`align=64`）** | HTTP E2E（`max_checkpoints=48`） | **344.18 ms TTFT（`3.45x`）** | `v0.5.1`（`3,072 + 768` tok，DFlash2 tree，`PLE mincore=0`）：warm 分割命中 **`344.18 ms`** 對比冷啟動 `1,186.65 ms`（`-842.47 ms`，擷取 `10.39 ms` / 還原 `7.74 ms`，`32/32` 精確一致） |
| **原生視覺（`Qwen4VisionModel`, 27L ViT）** | `--vision`（`851.8 MiB` BF16） | **88.4–101.7 tok/s** decode | 3D 交錯 MRoPE（`ROPE_SLOT_STRIDE`）、零外部依賴 JPEG/PNG/WebP/BMP/PPM 解碼、圖文併發多槽、`6/6` E2E 與 `10/10` 單元測試通過（`PLE mincore=0`） |
| **多路併發 `B=1..8 × 256K` Decode** | 每槽 256K（總計 2M KV） | **51.3 -> 192.1 tok/s** | `B=1: 51.3`、`B=2: 87.9`、`B=4: 131.8`、`B=8: 192.1 tok/s`（剩餘 `16.24 GiB` MemAvail） |
| **完整 `256K` 與原生 `1M` 上下文** | 262K / 1,048,576 | **1,951.5 / 2,831.5 tok/s** prefill | `256K`（`45.1 tok/s` decode）與 `1M`（`369.96s`、`1.73x`；`pos=1M` 純解碼 `42.99` / DFlash2 Tree `79.07 tok/s`，`1%..97%` 高難度多針 NIAH PASS） |
| **Graph 內峰值 Kernel 記憶體頻寬** | 40L CUDA Graph | **243.6 GB/s（89.2% 峰值）** | GDN `out_proj` `243.6`、`bf16x` LM head `230.3`、GDN `in_proj` `214.2`、MoE `compact_gu` `212.3 GB/s` |
| **Kernel 與 Sanitizer 審計** | `sm_121a` | **0B/0B 溢出（`269/269` `sm_121a`）** | `269/269` `test_m0_qwen4.py` kernels 皆 `0B/0B` 溢出；`v0.12.0` 改動後 `test_mxfp8_moe_qwen4` **7/7**、`test_packed_reader_qwen4` **2/2**、`test_server_qwen4` **14/14**、`eval_gb10.py --mode static` **25/25**、混合 `L0..L13` 40L `test_parity_real_qwen4` **3/3** 與關卡 3 `verify_bf16_ref_40l.py` 通過（`0` 跳過），且獨立包 `1,578/1,578` 張量 SHA-256 位元一致；`v0.11.1` `test_dflash2_qwen4` **19/19**、`test_context_copy_dflash2_qwen4` **5/5**、MXFP8 40L **3/3**；基線 `3bf4dac` **99/99** 與 `v0.10.1` NVFP4 **3/3** |
| **Needlefish `public87`（`high-x3`, 261 次評測）** | 256K（`B=4` MTP `K=2`） | **92.86% 平衡分數 / 0.00% 誤報** | 召回率 `86.89%`（`T1 95.24% / T2 88.89% / T3 79.63%`），平均 `121.6s`，總耗時 `2h14m55s`，`1,385/1,385` 請求 |
| **Needlefish `public87`（`high-x3`, 261 次評測）** | 256K（`B=4` DFlash2 v5） | **92.90% 平衡分數 / 0.00% 誤報** | 召回率 `85.79%`（`T1 90.48% / T2 88.89% / T3 77.78%`），平均 `100.3s` / 中位數 `73.7s`，**`1h49m26s`**（較 MTP 快 `25m29s`），`1,803/1,803` 請求（`37.69 tok/s`、`avg_acc=1.770`、`81.3%` 前綴命中） |
| **Needlefish `public87`（`low-x3`, 261 次評測）** | 256K（`B=2` 混合 `L0..L13` DFlash2 Tree） | **91.53% 平衡分數 / 0.00% 誤報** | 召回率 **`83.06%`**（`152/183`, CI `77.0–87.8%`；**較匯總純 MXFP8 `low` `78.69%` 高 `+4.37 pp`**），`T1 90.48% / T2 87.04% / T3 72.22%`、`verdictMatch = 91.19%`、均 `101.6s` / 中位 `82.8s`、加權解碼 **`61.37 tok/s`**、前綴命中 `76.24%`、`PLE mincore=0` |
| **AIME 2024 / 2025（`30/30` 全量，`B=4` DFlash2）** | 256K（`fp16` KV） | **28/30 (93.33%) / 265.66 tok/s** | `AIME 2025`（`bf16+bf16x`, `temp=1.0`）：`28/30`（`93.33%`, `225.65 tok/s`）；`v0.2.0`（`MXFP8+nvfp4`, `high`）：`AIME 2024` **`28/30`**（`246.59` `u0.6` / `245.72 tok/s` `think=0.9/out=0.6`）、`AIME 2025`（`0.9/0.6`）`27/30`（`265.66 tok/s`），`0` 題錯誤 |
| **MATH-500（分層 `100` 題，`B=4` `bf16+bf16x`）** | 256K（`fp16` KV） | **92% 嚴格 (99% 等價) / 220.93 tok/s** | `0` 題錯誤（`1` 題於 `16K` 截斷），`103,758` 輸出 token，`avg_acc=3.081`，`PLE mincore=0` |
| **公開 `sparkDash` / `ab_bench` / `sxuff` 題庫** | 64K–256K（`fp16` KV） | **196.2 / 154.2 / 98.6 tok/s** | `v0.2.0`（`MXFP8+nvfp4`）：`ab_bench` **`65.72 / 154.16 tok/s`**、`9K` 冷 TTFT **`3.52 s`**（較 `v0.1.0` `5.21 s` 降 `32.4%`）；`sxuff` **`98.62 tok/s`**（`+6.9%`、位元級一致 `sha256`、`5/5` QA）；詳見 [docs/BENCHMARKS.md#8-public-third-party-benchmarks--standard-math-accuracy](docs/BENCHMARKS.md#8-public-third-party-benchmarks--standard-math-accuracy) |

完整拆解、屋頂線（Roofline）表格、等價性關卡與掃描實測詳見 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

## 展示

Qwen4 產生了六個獨立可執行的 HTML 動畫。模型為每個場景輸出 HTML 程式碼，再由瀏覽器執行該程式碼渲染出視覺畫面。

[![單台 DGX Spark 上生成的六段 Qwen4 HTML 動畫截圖](assets/showcase/six-scenes.zh-TW.png)](assets/showcase/six-scenes.zh-TW.png)

![由 Qwen4 產生的 HTML 渲染而成的錦鯉池動畫](assets/showcase/koi-pond.gif)

在 2026 年 12 月 6 日的單次實測中，單台 NVIDIA DGX Spark 以 MTP `K=2`、4 路併發、高強度推理（`high` reasoning）、`temperature=1`、`top-p=0.95`、`top-k=20` 設定，在 **490.3 秒**內完成全部六個請求。

[觀看全部六段動畫（MP4）](assets/showcase/qwen4-japan-six.mp4) · [檢視提示詞（JSON）](assets/showcase/prompts.json)

影片中的新幹線片段為了便於觀賞經過裁切與放大；以下產生的 HTML 檔案均未經人工修改。

- [錦鯉池](assets/showcase/koi-pond.html)
- [富士山與鳥居](assets/showcase/fuji-torii.html)
- [伏見稻荷](assets/showcase/fushimi-inari.html)
- [秋日金閣寺](assets/showcase/kinkakuji-momiji.html)
- [大阪櫻花](assets/showcase/osaka-sakura.html)
- [新幹線與富士山](assets/showcase/shinkansen-fuji.html)

## 關鍵工程亮點

1. **Roofline 等級 `sm_121a` Kernel 套件（`0B/0B` PTXAS 溢出）**：所有稠密投影（MXFP8）、路由 MoE 專家堆疊（NVFP4）、Hyper-Connection 轉換（`bf16x`）、GDN 遞迴/分塊 WY、QSA 稀疏注意力 + 基數 Top-K、原生 NVFP4 QSA KV 量化/反量化，以及 DFlash2 區塊擴散草稿器與裝置端驗證，全部以客製 `sm_121a` PTX/CUDA kernel 在 `cuGraphLaunch` 圖內執行，零暫存器溢出（`141/141` `test_m0_qwen4.py`、`25/25` `eval_gb10.py --mode static`、`6/6` `test_hibana_ideas_qwen4.py`；架構可透過 `QWEN4_NVCC_ARCH` 覆寫）。詳見 [docs/ARCHITECTURE.md#3-kernel-suite-map](docs/ARCHITECTURE.md#3-kernel-suite-map)。
2. **位元級無損 12-Bit `bf16x` 壓縮（`230.3 GB/s` LM Head）**：透過指數基底封裝與行內 PTX `bf16x_dec` / `ld.global.nc.L1::no_allocate` 串流，將 BF16 權重（`lm_head` 與 80 個 Hyper-Connection 投影）零量化誤差壓縮 25%，於 40 層 CUDA Graph 內達到 `230.3 GB/s`。詳見 [docs/ARCHITECTURE.md#4-lossless-12-bit-bf16x-compression](docs/ARCHITECTURE.md#4-lossless-12-bit-bf16x-compression)。
3. **零頁面快取 NVMe PLE 卸載（`O_DIRECT` + `io_uring` + S3-FIFO）**：以排序頁面合併的 `io_uring` `O_DIRECT` 讀取直接從 NVMe 串流 160,003,584 列（`19.670 GiB` 封裝 MXFP8）的 Per-Layer N-gram Embedding 表，搭配有界 `2 GiB` S3-FIFO 熱快取與雙階段 CUDA Graph 重疊執行（第 0 層運算與第 1 層 PLE I/O 並行），並經 `mincore_pages = 0` 驗證絕不污染統一 LPDDR5X 記憶體。詳見 [docs/ARCHITECTURE.md#5-nvme-ple-pipeline-and-two-stage-graph-overlap](docs/ARCHITECTURE.md#5-nvme-ple-pipeline-and-two-stage-graph-overlap)。
4. **0-ULP 統一精確 FP32 Small-M 累加 + 雙階段唯讀 GDN 驗證**：將 `M=1..12` 的 MXFP8 投影統一至 256B 合併的精確 FP32 歸約排程（`M=1 == T_v=4 == T_v=8` 達 0 ULP 一致），並以唯讀投機驗證（`gdn_recurrence_verify_ro`）加上 `0.663 ms` 緊湊狀態提交（`gdn_recurrence_commit`）取代冗餘的 GDN 回滾狀態拷貝。詳見 [docs/ARCHITECTURE.md#6-zero-ulp-small-m-unification-and-two-phase-gdn-verify](docs/ARCHITECTURE.md#6-zero-ulp-small-m-unification-and-two-phase-gdn-verify)。
5. **純 TinyGrad DFlash2 + 裝置端常駐驗證與選用 NVFP4 KV**：實作 5 層區塊擴散草稿模型（`RadixArk/Qwen4-35B-A3B-Dflash2`，`block_size=8`，5L `draft_graph` 僅 `2.931 ms`，含 `1.369 ms` NVFP4 草稿 LM head），搭配直接於 GPU 執行的無損 Sun et al. 整塊驗證 + Leviathan `min(1, p/q)` 投機取樣（`cuda_dflash2_accept_block` 結合 Philox-4x32-10 PRNG），並與 GPU 驅動的 DFlash2 tap 注入重疊執行（`B=4, T_v=4` 下 `46.46 ms/step`，較主機往返快 `1.66 ms/step`；50k 蒙地卡羅 `L1=0.0200`、`memcheck` 0 錯誤）；除預設無損 `fp16` KV（`262K` `public87` `92.90%` 平衡分數、`37.69 tok/s`）外，亦提供選用 `--kv-format nvfp4` 原生 block-16 QSA KV（KV 記憶體節省 `3.56x`，`B=4 × 32K` 最高達 `223.85 tok/s`）。詳見 [docs/ARCHITECTURE.md#7-speculative-decoding-hybrid-mtp--multi-way-batched-dflash2](docs/ARCHITECTURE.md#7-speculative-decoding-hybrid-mtp--multi-way-batched-dflash2)。
6. **生產級 OpenAI HTTP 伺服器：256-Token Radix 前綴快取與選用 `O_DIRECT` SSD 分層**：`server_qwen4.py` 提供連續分塊 Prefill 穿插排程、GPU 精確 Top-64 取樣（`cuda_topk_batch_f32`）、控制 token 隔離的 `<think>` / `<tool_call>` SSE 串流，以及基於 `32 MiB` 鎖頁主機緩衝區（擷取 `9.5–30.7 ms`、還原 `17.2 ms`、`max_abs = 0.0`）的 256-token 去重 Radix `PrefixCheckpointCache`（`prefix_radix.py`），並支援經 CRC32 校驗的 `O_DIRECT` NVMe SSD 卸載（`--prefix-ssd-dir`、`--prefix-ssd-gb`，`fp16` 與 `nvfp4` KV 皆驗證 `mincore = 0`、`max_abs = 0.0`）。詳見 [docs/ARCHITECTURE.md#8-execution-contracts-and-prefix-checkpoint-cache](docs/ARCHITECTURE.md#8-execution-contracts-and-prefix-checkpoint-cache)。
7. **`v0.2.0` 原生視覺（27 層 ViT + 3D MRoPE）、`1.5x` Prefill 管線與思考/輸出雙溫度**：新增 `vision_qwen4.py`（零外部依賴 JPEG/PNG/WebP/BMP/PPM 解碼、Catmull-Rom 雙立方前處理、27 層 `Qwen4VisionModel` 搭配 `q4_vit_qkv_rope` / `q4_vit_flash_attn`、每槽獨立 3D 交錯 MRoPE 與多模態前綴快取隔離）、`sm_121a` BF16-TC Prefill kernel 與雙緩衝非同步 DFlash2/MTP Prefill 重疊使 Prefill 提升 **`1.52x–1.59x`**（`9K` 冷啟動 HTTP TTFT 自 `5.21 s` 降至 `3.52 s`），並支援思考/輸出雙溫度（`serve.sh` 預設 `DEFAULT_THINKING_TEMPERATURE=0.9`、`DEFAULT_TEMPERATURE=0.6`，亦可用請求端 `"thinking_temperature"` 指定或停用，且絕不覆寫 `temperature=0` / `top_k=1` 貪婪解碼）。
8. **`v0.3.0` 選用 DFlash2 樹狀驗證（`--dflash2-tree`）與 `v0.4.0` 無損 `1.26x` 9K Prefill**：`v0.3.0` 新增選用且無損的機率引導 `T_v=8` 樹狀驗證（`--dflash2-tree`：`B=1` 散文貪婪解碼 `+19.8%`，`B=4` 較線性 `T_v=8` `+9.4%`）。`v0.4.0` 以 4-query 共享聯集 QSA（`q4_qsa_fp_gqa_tc_tq4` 搭配 shared-memory bitonic 排序與精確 `sum8` 歸約，單 kernel 加速 `4.30x–6.72x`）、快速 256E MoE 排序 + BF16 激活 `t128` GU 與零原子 `O128` Down（MoE Prefill `1.31x`）以及 `M>512` Hyper-Connections（`bf16x_hc_di_pf` `NT=2`、`bf16x_hc_up_64x128`）加速確定性大 `M` Prefill，達成 `1K` `+14.8%`（`311.18 ms`）與 `9K` `+25.9%`（`2,934.82 ms`，`3,117.7 tok/s`）加速，同時維持 `175/175` kernels `0B/0B` 溢出與 `chunk=256/1024` 精確等價。詳見 [docs/BENCHMARKS.md#d-v040-lossless-1k9k-prefill-optimization-115x126x-over-v030-deterministic-sm_121a](docs/BENCHMARKS.md#d-v040-lossless-1k9k-prefill-optimization-115x126x-over-v030-deterministic-sm_121a)。
9. **`v0.5.0` 無損 Hybrid Tree+Block DFlash2 驗證（`--dflash2-tree`、`DFLASH2_TREE=1`）**：將樹狀投機解碼升級為自適應 `T_v ∈ {4, 8}`（`tree4` 與 `tree8`）、無放回 Gumbel-Top-K 隨機樹展開與不偷看 Gumbel key 的機率導向父節點選擇，並以 GPU 常駐 `cuda_dflash2_accept_tree` 執行 Hybrid Tree+Block 驗證（分支節點循序無放回殘差驗證＋單鏈子樹套用 Sun et al. 整塊驗證），重疊 GPU 驅動 `tree_commit_dev`、`run_ingest_taps_batch_dev` 與 C 加速 `q4_ple_batch_tree_row_ids` + `col0_buf` 預取。實測 `B=1` 貪婪達 `79.04 / 81.60 / 141.01 / 140.79 tok/s`（較線性自適應快 `+2.0%` 至 `+19.8%`），將 `v0.3.0` 在 `T=0.9` 的 `-6.3%` 至 `-11.8%` 退化反轉為 **`+9.3%` 至 `+17.8%`**（`pp0` `tree_adaptive`：prose `90.10`、code `89.24`）與 **`+3.1%` 至 `+12.5%`**（`pp15` `tree_adaptive`：`80.38` / `80.85`），`B=4` 亦達貪婪 `214.07 tok/s`（`tree4`、`+5.9%`、`48.18 ms/step`）與 `T=0.9` `215.78 tok/s`（`tree8`）；`186/186` kernels 皆 `0B/0B` 溢出、5 萬次 CPU/GPU 蒙地卡羅無偏驗證 `L1 < 0.025`、`>2048` 稀疏 QSA 精確等價且 `PLE mincore_pages=0`。詳見 [docs/BENCHMARKS.md#e-v050-lossless-hybrid-treeblock-dflash2-verification-adaptive-t_v-in-4-8](docs/BENCHMARKS.md#e-v050-lossless-hybrid-treeblock-dflash2-verification-adaptive-t_v-in-4-8)。
10. **`v0.5.1` 共享前綴分割點檢查點 & `S=8` 條帶 MoE 與 `v0.6.0` 無損 `0-ULP` 單路 `1M` QSA 加速**：`v0.5.1` 新增 64-token 對齊共享前綴分割點擷取/還原（HTTP 串流 TTFT `1,186.65 -> 344.18 ms`，`3.45x`）與 L2 駐留 `S=8` 欄條帶化 MoE Prefill（`9K` `2,860.22 ms`、`3,199.1 tok/s`）。`v0.6.0` 針對 `B=1` 原生 `1M` 上下文進一步加入 256-thread shared-K 8-shfl `bfly` + 平行 radix top-k（`T<=8` decode/verify `10L` `2.82x–3.42x`）與 2-pass pilot-threshold FP16-TC 過濾 + 確定性 fallback（`1M T=1024` `10L` `466.4 -> 66.03 ms`，**`7.06x`**，真實語料 fallback 率 `0%`），將 40 層原生 `1M fp16` 冷 Prefill 自 `1,638.9`（`639.7s`）推升至 **`2,831.5 tok/s`**（**`369.96s`**、**`1.73x`**），`pos=1M` 純解碼達 **`42.99 tok/s`**（`23.22 ms`）／DFlash2 Tree 達 **`79.07 tok/s`**，並於非重複 61 檔 `1M` 高難度 NIAH（含 `1%` 最遠端、`>50%` 三針與 `15/54/72/91/97%` 四版覆寫鏈）全數通過，且達成 `208/208` kernels `0B/0B` 溢出、`41/41` 單元測試通過與 `compute-sanitizer` 0 錯誤/0 競爭風險（含修復 `_QSA_IDX_SCORE_TREE_EXTRA_TMPL` RoPE shared-memory WAR race）。詳見 [docs/BENCHMARKS.md#g-v060-native-1m-single-stream-b1-qsa-indexer--top-k-acceleration-lossless-0-ulp](docs/BENCHMARKS.md#g-v060-native-1m-single-stream-b1-qsa-indexer--top-k-acceleration-lossless-0-ulp)。
11. **`v0.7.0` 無損 DFlash2 Tree 與小 `M` Verify 加速（`B=1..4`、原生 `B=3`）與服務強韌度強化**：透過 `M=3` NVFP4 `shx` 草稿頭、原生 `B=3`（`3x4, M=12`）圖與 `prefer_bf16tc=use_ro_gdn`、128-thread TC Split-K Union QSA、Dual-BF16 管線化 `cuda_bf16_router_tc` + 0-ULP 融合路由排序、`bf16x_hc_down_inj` K-split（`17 <= M <= 32`）+ `_MXFP8_GEMM_SMALLM_BF16TC_SHX_TMPL`（`M <= 32`）、GDN tree SMEM staging 與樹狀感知投機 PLE 預取（`q4_ple_spec_build_rids_tree`），將 40 層 DFlash2 Tree 端到端推升至 `1x4` `102.8`、原生 `3x4` **`233.9`**、`4x4` **`287.0`**、`4x8` **`251.6 tok/s`**（Target Verify **`-4.1%` 至 `-20.8%`**，`PLE mincore_pages=0`，`spec_prefetched_total=27,648`）。同步補強多項正確性與服務穩定性：設定 `stop` 時於進入 `<think>` 與 `finish()` 前刷出緩衝正文；全 6 條 CPU/C/CUDA 取樣路徑支援 `min_p <= 1.0`；視窗化／延遲成長每槽 mRoPE（`512` 尾段／`2048` 成長／dirty HWM 重置）；前綴檢查點預設上限提高至 `6.0 GiB` 並納入 `capture_limit_bytes` SSD 計量；decode 後失效 `_slot_last_hyper_x`；多模態檢查點保存 `rope_delta` 與尾段 mRoPE；修正 `generate_batch_greedy`/`generate_mtp` 容量邊界；並涵蓋 PLE 逾時隔離、thinking 中途切換輸出溫度與 worker 致命錯誤退出（`226/226` `sm_121a` `0B/0B` spills，8 套共 `68/68` 單元測試通過）。詳見 [docs/BENCHMARKS.md#h-v070-lossless-dflash2-tree--small-m-verify-acceleration-native-b3-qsa-tc-union-fused-router-speculative-ple](docs/BENCHMARKS.md#h-v070-lossless-dflash2-tree--small-m-verify-acceleration-native-b3-qsa-tc-union-fused-router-speculative-ple)。
12. **`v0.8.0` 無損 DFlash2 草稿 TC Attention、零同步 GPU 串接與小 `M` HC81 加速**：針對因果模式 `T_v=4` 草稿加入 `blk_eff = d_eff + 1` 截斷（`dflash2_qwen4.py`）並搭配 Shared-KV BF16 Tensor Core DFlash2 Attention（`_DFLASH2_ATTN_TC_PART_TMPL`，5 層草稿注意力 **`3.1x–5.4x`** 加速、`0.082–0.115 ms`）；單 CUDA stream 零同步串接 `draft_graph -> vpre`（`chain_vpre_dst`、`_ev_draft_done`、`vpre_already_launched` 與 `sync_commit` prefetch 收尾）；於 `17 <= M <= 32` 串通 BF16 `xn` 至 `bf16x_hc_down_inj_ks` 與 `bf16x_hc_up_mix`（`KT == 8` 使用 `w=8, tc=8`，冷權重 40 層 `80-HC M=32` 實測 **`+25.3%`** / `-1.083 ms`），同時維持 `M <= 16` FP32 `xn` 與 `B=1`（`M <= 8`）`0-ULP` FP32 等價性；Prefill 融合 `cuda_router_topk_xbf16`（`0-ULP`）並重新校正 Tree `{4, 8}` 自適應 `T_v` 門檻。40 層實測 `1x4` **`+8.2%`**（`96.92 -> 104.85 tok/s`）、`2x4` `+2.9%`、`4x4` `+2.1%`、`4x8` **`+3.4%`**（`237.06 -> 245.01 tok/s`）；`239/239` `sm_121a` `0B/0B` 溢出、核心 **47/47**（8 套共 **70/70**）單元測試全數通過。詳見 [docs/BENCHMARKS.md#i-v080-lossless-dflash2-drafter-tc-attention-zero-sync-gpu-chaining--small-m-hc81-acceleration](docs/BENCHMARKS.md#i-v080-lossless-dflash2-drafter-tc-attention-zero-sync-gpu-chaining--small-m-hc81-acceleration)。
13. **`v0.9.0` 選用 GPU 常駐 PLE（`--ple-resident`）、Conv1D 環形狀態與直接 GGUF 轉檔（`pack_qwen4.py --gguf`）**：新增選用 GPU 常駐 PLE（`--ple-resident` / `PLE_RESIDENT=1`，透過分塊 `O_DIRECT` 載入並維持 `ple_mincore_pages=0`、`cuda_ple_resident_gather`、零同步 GPU 串接，並共用 `generate_greedy` 單 token／多 token 與 DFlash2 block/tree 入口；`decode_b1` 升至 `55.33` `+2.3%`、`blk_1x8` `136.31` `+1.8%`、`blk_4x8` `475.98 tok/s` `+2.3%`，同時保留 `tree_4x4`/`4x8` 領先的 NVMe `O_DIRECT` + `io_uring` 預設路徑）、`R=16`（GDN `D=1`）／`R=32`（PLE `D=3`）環形緩衝 `conv1d_ring_*` 10 個 kernel（於 `pos=33` 維持 `0-ULP` 標準 `(s_len, C)` `PrefixCheckpoint` 相容性），以及 `pack_qwen4.py --gguf` 直接串流轉包（`--ple-fmt`、`--tokenizer-dir`、PR `#19722`/`#19530`、`_untile_gdn_v_heads` GDN V-head 解交錯、原子 `.staging` 切換與失敗回滾、NextN/MTP 匯出、`qwen4exp.attention.recurrent_layers` 切片與開工前 `tiktoken.model` 檢查），搭配 `test_gguf_oracle_qwen4.py` 於 `166777c` 與釘選版 `bbb064c` 皆 `5/5` 通過（`256/256` `sm_121a` `0B/0B` 溢出、11 套離線/合成共 `82/82` 通過且 `0` 跳過）。詳見 [docs/BENCHMARKS.md#j-v090-opt-in-gpu-resident-ple-ring-buffer-conv1d-state--direct-gguf-compatibility](docs/BENCHMARKS.md#j-v090-opt-in-gpu-resident-ple-ring-buffer-conv1d-state--direct-gguf-compatibility)。
14. **`v0.10.0` 原生 `sm_121a` MXFP8 路由 MoE、無損 Context Copy DFlash2 與思考 Token 上限**：新增原生 `sm_121a` MXFP8 路由 MoE（`--expert-fmt mxfp8`、`MXFP8ExpertStack`、融合 Gate+Up+SiLU 量化 `cuda_mxfp8_moe_grouped_tc_gu_q` 與預填充 `S=4` 欄條帶化 Down `cuda_mxfp8_moe_grouped_tc_down_wsum_striped`：`7.9362 -> 7.7310 ms/L`、`+2.59%`、`0-ULP`，`7.3K` 實機 TTFT `-47.3 ms`）、DFlash2 Tree 無損 Context Copy 投機（增量 3-gram `ContextCopyIndex`、Mode A 8-token 線性旁路＋Mode B 4+4 Hybrid Tree 嫁接與 `has_q=2` GPU 隔離、host fallback 一致性、`/health` 指標與 `--no-context-copy` / `CONTEXT_COPY=0`，逐字改碼 `temp=0/1` 達 **`189.62`/`189.21 tok/s`**、命中 `81.0%`，貪婪改碼 `102.08 -> 106.58 tok/s`）、全解碼/投機路徑思考 token 上限（`--default-max-thinking-tokens`、`DEFAULT_MAX_THINKING_TOKENS` 與請求層級 `"max_thinking_tokens"`）、常駐 PLE 批次 MTP 與 GGUF 原子發布鎖（`266/266` `sm_121a` `0B/0B` 溢出、核心 **52/52**／14 套離線與合成共 **94/94** 通過且 `0` 跳過）。詳見 [docs/BENCHMARKS.md#k-v0100-native-sm_121a-mxfp8-routed-moe-prefill-striped-quantdown-lossless-context-copy-dflash2--thinking-token-budget](docs/BENCHMARKS.md#k-v0100-native-sm_121a-mxfp8-routed-moe-prefill-striped-quantdown-lossless-context-copy-dflash2--thinking-token-budget)。
15. **`v0.10.1` 統一 `BT<=12` QSA `split_k=24`、檢查點 HTTP 重試、MXFP8/NVFP4 實機 40 層全數等價與 `4K–195K` 壓測驗證**：將 `cuda_qsa_flash_attn` 與 `cuda_qsa_flash_attn_tree` 統一為 `split_k = 24 if BT <= 12 else 4`（並同步 `get_kernel_sources()` 內 `bmtp_qsa_fd_s1_bm_t3` / `qsa_fd_s1_nvfp4_bm_t4` 為 `SPLIT_K=24`），消除 `B=4, T=3` 批次 MTP 稠密 QSA 的 online-softmax 歸約誤差，使 40 層 MXFP8 與 NVFP4 皆達到 `iso_cos >= 1.000000` 與 `vs_B1_GEMV min_cos = 1.000000`（`ctx=1024` 單層由 `1.647 -> 1.343 ms`、`memcheck` 0 錯誤）；於 `checkpoint.py` 新增有界指數退避 HTTP Range 重試（暫時性斷線/逾時/5xx/短讀重試 `5` 次，非暫時性 `4xx` 立即失敗）；於 `test_parity_real_qwen4.py` 將臨界頂二互換嚴格限定於 MXFP8 W8A8 prefill 對比 W8A32 decode；並通過實機 `:8892` `4K–195K` 過度思考／重複迴圈重測（`low` 與 `high` 皆 `0/14` 迴圈、`100.0%` 召回，`low` `0/14`、`high` `5/14` 強制思考上限），全庫 **53/53** 核心、**96/96** 離線/合成測試及 **3/3** MXFP8 + **3/3** NVFP4 實機 40 層等價全數通過（`0` 跳過）。詳見 [docs/BENCHMARKS.md#l-v0101-unified-qsa-split_k24-checkpoint-http-retries--full-mxfp8nvfp4-40l-parity](docs/BENCHMARKS.md#l-v0101-unified-qsa-split_k24-checkpoint-http-retries--full-mxfp8nvfp4-40l-parity)。
16. **`v0.11.0` V2 暫存器權重 MXFP8 MoE Prefill/Verify、強化版 Context Copy 與內建 NVMe `--ple-dir`**：將 MXFP8 Prefill MoE 升級為暫存器權重 `K_STEP=128, TILE_M=128`（`_MXFP8_MOE_GROUPED_TC_GU_Q_V2_TMPL` 與 `_MXFP8_MOE_GROUPED_TC_DOWN_V2_TMPL`、`stripes=8`、`126–128 regs`、`0B/0B` 溢出，`M=1024` skewed `7.003 -> 4.066 ms/L`／全 256E `4.547 ms/L` `0-ULP`），並將 Verify `compact_gu_silu`（`1024 < I <= 2048`）換成 64-lane `ITERS=1` `R=2` `TB=2/1`（`179 regs`、`10,240B smem`、`0B/0B` 溢出、`M=1..32` `0-ULP` 一致，skewed `M=16` `+7.7%`／`M=32` `+16.8%`）；強化 `ContextCopyIndex` 為 6-gram／`max_bucket=16`／`min_match=10`／`B>=2` 全槽旁路門檻（移除無效的 Mode B 混接）；並於 `server_qwen4.py`／`serve.sh` 新增 `--max-reasoning-effort`、`--prefill-decode-steps`、SIGTERM 編譯池修復與 `--ple-dir`（`PLE_DIR`）將 20.1 GB PLE 卸載至內建 PCIe NVMe（維持 `ple_mincore_pages=0`），實機 `:8892` 8K Prefill 加速 **`+36.3%`**（`2,637.1 tok/s`）、decode/B=2 加速 **`+1.4%–6.1%`**，且 **269/269** `sm_121a` kernels 全數 `0B/0B` 溢出（`test_mxfp8_moe_qwen4` `5/5`、`test_server_qwen4` `14/14`、`eval_gb10.py --mode static` 通過）。詳見 [docs/BENCHMARKS.md#m-v0110-v2-register-weight-mxfp8-moe-prefillverify-hardened-context-copy--nvme-ple](docs/BENCHMARKS.md#m-v0110-v2-register-weight-mxfp8-moe-prefillverify-hardened-context-copy--nvme-ple)。
17. **`v0.11.1` 無損動態 DFlash2 樹狀驗證、非 Qwen4 `t128` 守衛與完整 40 層離線 MXFP8 等價**：自 `_DFLASH2_ACCEPT_TREE_TMPL`（`smem -> 928B`、`0B/0B` 溢出）與 `_verify_dflash2_tree_step` 移除動態樹 `is_chain` / `len(ch_list) == 1` Block-Verify 捷徑，消除動態展開樹因依賴已取樣草稿 token 而產生的約 `3%` TVD 邊際偏差（TVD 降至 `0.0033`/`0.0028`，同時保留固定單鏈 `cuda_dflash2_accept_block`）；於 `_moe_forward_mxfp8` 補上 `(tile_m <= 64 or (D // 4) % 128 == 0)` 非條帶化 V2 安全回退，清除 `_NVFP4_SEP_DOT_HW` 重複 14 行死碼，並為 `test_parity_real_qwen4.py` 接上 `QWEN4_PLE_DIR`。於 `v0.11.1` 全套通過 **269/269** `0B/0B` 溢出、`eval_gb10.py --mode static`、`test_dflash2_qwen4`（`19/19`）、`test_context_copy_dflash2_qwen4`（`5/5`）、`test_mxfp8_moe_qwen4`（`6/6`）、實機 40 層離線 MXFP8 等價（`3/3`, `393.0s`, `PLE mincore_pages=0`），實機 `:8892` `P2 (T=1.0)` 達 `76.60 tok/s`（`+9.88%`）、`P5 8K Prefill` 達 `2,664.7 tok/s`（`+1.05%` vs `v0.11.0` / `+37.73%` vs Arm A）、貪婪 `EXACT` 一致，並完成 Needlefish `public87` `low-x1`（`0.00%` 誤報、`54.15 tok/s` 加權 decode）與 `c=1/c=4` 變異稽核。詳見 [docs/BENCHMARKS.md#n-v0111-lossless-dynamic-dflash2-tree-non-qwen4-mxfp8-guard--full-40l-offline-mxfp8-parity](docs/BENCHMARKS.md#n-v0111-lossless-dynamic-dflash2-tree-non-qwen4-mxfp8-guard--full-40l-offline-mxfp8-parity)。
18. **`v0.12.0` 原生逐層混合 `MXFP8 + NVFP4` MoE（`L0..L13` MXFP8 / `L14..L39` NVFP4）**：透過 40 層逐層敏感度掃描（`779.8s`，`mixed_moe_sensitivity_40l.json`）證實量化敏感度呈深度前載特性（`L00..L13` `mp_mean_kl = 0.0130–0.0184`，`L26..L39` 降至 `0.0009–0.0040`，與 QSA/GDN 層類型無關）；將 `L0..L13` 保留為 MXFP8、`L14..L39` 改用 NVFP4（較純 MXFP8 **節省 `9.14 GiB`**、`26.269 GiB` GPU 權重），仍維持頂級關卡 3 精度（`B=1 cos 0.991952 / KL 0.0220`、`11-pos mean_KL 0.0432`）並通過 40 層 `test_parity_real_qwen4.py`（`3/3`, `304.1s`）。同步為 `pack_qwen4.py` 加入 `--expert-fmt mixed`、`--mxfp8-layers`、無損混合重封裝（`--mix-from-mxfp8` + `--mix-from-nvfp4`）、GGUF/HF 混合打包與 `--skip-ple`（零 symlink 獨立包通過 `1,578/1,578` 張量 SHA-256 位元等價驗證），為 `model_qwen4.py` 補上全層 `expert_fmt` 偵測（`"mixed(14mxfp8/26nvfp4)"`）、為 `verify_bf16_ref_40l.py` 新增 `--ple-dir`、更新 `test_parity_real_qwen4.py` `mixed(` 守衛，並於 `test_mxfp8_moe_qwen4.py` 新增 `test_06`（`7/7` 通過，連同 `test_packed_reader_qwen4` `2/2`、`test_server_qwen4` `14/14`、`eval_gb10.py --mode static` PASS）。實機 `:8892`（`PLE mincore=0`）8K Prefill 達 **`2,901.2 tok/s`**（`+8.88%`）、decode 提升 **`+15.5%–28.4%`**（`P1 169.18`、`P3 224.04`、`P4 231.60 tok/s`）、`B=2` 提升 **`+22.7%–25.6%`**（`138.75`/`118.23 agg`），14 輪 `4K–195K` `low` 壓測 `0/14` 迴圈 / `100%` 召回 / **`70.31 tok/s`**（`+22.9%`），Needlefish `public87 low-x3`（261 次）達 **`83.06%`** 召回、**`0.00%`** 誤報、**`91.53%`** 平衡（較匯總純 MXFP8 `low` 高 `+4.37 pp`，加權解碼 **`61.37 tok/s`**）。詳見 [docs/BENCHMARKS.md#o-v0120-per-layer-mixed-mxfp8-nvfp4-moe-l0l13-mxfp8-l14l39-nvfp4](docs/BENCHMARKS.md#o-v0120-per-layer-mixed-mxfp8-nvfp4-moe-l0l13-mxfp8-l14l39-nvfp4)。

## 快速上手

### 1. 環境需求

- **硬體**：NVIDIA DGX Spark（GB10，`sm_121a`，128 GiB 統一記憶體），具備 CUDA Toolkit（`PATH` 內含 `nvcc`）與 NVMe 儲存空間（封裝權重需 `>= 45 GiB` 可用空間；若保留原始分片峰值需 `>= 150 GiB`）。
- **軟體**：Python 3.12、NumPy 與上游原版 [TinyGrad](https://github.com/tinygrad/tinygrad)（已於未修改 HCQ 的 `bbb064c` 驗證）。選用：`urllib3` 僅在執行 `verify_bf16_ref_40l.py` 時需要。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# 選用：僅執行 verify_bf16_ref_40l.py 時需要
# pip install urllib3

export DEV=CUDA
export HCQ_RUNTIME_DEV=CPU:CLANG
export PATH=/usr/local/cuda/bin:$PATH
# 選用：覆寫目標 SM 架構（GB10 預設為 sm_121a）
# export QWEN4_NVCC_ARCH=sm_121a
```

### 2. 選用：免大檔案下載的硬體探測

在下載任何權重分片前，先驗證 `sm_121a` NVFP4/MXFP8/`bf16x` 編譯、Tensor Core 執行與 Hugging Face HTTP Range 準確度：

```bash
python probe_gb10.py
```

### 3. 封裝 `Qwen/Qwen4-35B-A3B`（`105.84 GiB` BF16 -> `41.02 GiB` 封裝檔案）

`pack_qwen4.py` 會從 Hugging Face 串流原始 BF16 分片、量化 GPU 權重（共 23 個分片合計 `21.347 GiB`：NVFP4 路由專家、MXFP8 稠密投影、無損 `bf16x` LM head + HC 投影，以及 1 層 Hybrid MTP）、寫入 NVMe PLE 平面表（`ple_packed_mxfp8.bin`，`19.670 GiB`），並在未指定 `--keep-raw` 時即時清理原始分片以節省空間。

```bash
export QWEN4_MODEL_DIR=/path/to/qwen4-35b-a3b/packed
python pack_qwen4.py --out-dir "$QWEN4_MODEL_DIR" --raw-dir /path/to/qwen4-35b-a3b/raw

# 選用：透過 HTTP Range 追加封裝 851.8 MiB BF16 視覺塔（visual.safetensors，333 個張量）
python pack_qwen4.py --pack-vision --out-dir "$QWEN4_MODEL_DIR"

# 亦支援 `--repo <hf_owner/model>`（`--revision <rev>`）讀取自訂 BF16 分支或預量化 ModelOpt `NVFP4` + `F8_E4M3` PLE 檢查點（直接堆疊專家層、零二次量化）：
# python pack_qwen4.py --repo <owner/model> --out-dir "$QWEN4_MODEL_DIR" --raw-dir /path/to/raw
# python pack_qwen4.py --repo <owner/model> --pack-vision --out-dir "$QWEN4_MODEL_DIR"

# 或封裝／無損重組逐層混合精度 MXFP8+NVFP4（v0.12.0，L0..L13 MXFP8 + L14..L39 NVFP4，26.269 GiB GPU）：
# python pack_qwen4.py --expert-fmt mixed --mxfp8-layers 0-13 --out-dir "$QWEN4_MODEL_DIR" --raw-dir /path/to/raw
# python pack_qwen4.py --mix-from-mxfp8 /path/to/mxfp8/packed --mix-from-nvfp4 /path/to/nvfp4/packed \
#   --mxfp8-layers 0-13 --out-dir "$QWEN4_MODEL_DIR" --skip-ple
```

已在 `pack_report.json` 驗證的量化下限：NVFP4 路由專家（`123/123`）`min cos = 0.995468`、MXFP8 稠密層（`328/328`）`min cos = 0.999611`、MXFP8 PLE `min cos = 0.999645`。

#### 支援且實測可無痛直上的 Hugging Face 權重

本 repository 僅提供推論引擎與打包程式（不重新上傳任何權重）；所有模型皆依原 repository 授權直接從上游 Hugging Face 拉取。其他基於 `Qwen4-35B-A3B` 的 BF16 或 NVIDIA ModelOpt `NVFP4`（+ `F8_E4M3` PLE）衍生權重，同樣可直接以 `pack_qwen4.py --repo <owner/model>`（含視覺權重時加 `--pack-vision`）搭配 `QWEN4_MODEL_DIR=<packed_dir> ./serve.sh start` 無痛直上：

| Hugging Face 權重 | 來源格式與組成 | 封裝後空間 | 打包參數與實測說明 |
|---|---|---|---|
| [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 官方 BF16（`105.84 GiB`）+ Vision + MTP | `21.347 GiB` GPU（`1,620` 張量）+ `19.670 GiB` MXFP8 PLE | 預設來源（可省略 `--repo`）；完整 40 層等價與效能基準對照組 |
| [`dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4) | 社群預量化 ModelOpt `NVFP4` + `F8_E4M3` PLE + Vision + MTP | `21.347 GiB` GPU（`1,620` 張量）+ `19.670 GiB` MXFP8 PLE | `--repo dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`（+ `--pack-vision`）；40 層路由 NVFP4 專家無損直接堆疊、零二次量化；實測 Vision、`B=4` 與 DFlash2 Tree 端到端通過 |
| [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) | 社群 BF16 + Vision（無 MTP 層） | `20.855 GiB` GPU（`1,574` 張量）+ `19.670 GiB` MXFP8 PLE | `--repo OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`（+ `--pack-vision`）；`nvfp4_experts min cos = 0.995468`；實測 Vision 與 DFlash2 Tree 通過（缺 MTP 層時自動停用 `mtp`） |
| [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | 配套 5 層 DFlash2 投機解碼草稿模型 | `config.json` + `model.safetensors` | 可透過 `--dflash2` / `--dflash2-tree` 跨上述所有目標權重直接共用 |

### 4. 選用：下載 DFlash2 草稿模型權重

若要啟用區塊擴散投機解碼（`180–187 tok/s`），請下載 [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)（`config.json` + `model.safetensors`）：

```bash
export QWEN4_DFLASH2_DIR=/path/to/qwen4-35b-a3b-dflash2
pip install huggingface_hub
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$QWEN4_DFLASH2_DIR"
```

### 5. 離線合成單元測試與 `sm_121a` 零溢出審計（無需權重）

執行量化測試、`sm_121a` PTXAS `0B/0B` 溢出審計、FP64 kernel 等價測試、4 層合成端到端 MTP / DFlash2 / 多路批次 / Radix+SSD `PrefixCheckpointCache` / NVFP4 KV / Device-Accept / HTTP 伺服器測試，以及 Qwen4 BPE Golden 測試：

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

# 或單獨執行靜態衛生檢核與 PTXAS 溢出審計（無需 GPU 推論負載）：
python test_hibana_ideas_qwen4.py --cpu-only
python scripts/eval_gb10.py --mode static
```

### 6. CLI 推論與基準測試（`run_qwen4.py`，Contract A）

```bash
# 純 B=1 decode（預設契約：enable_mtp=False）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --max-context 32768 --ple-cache-mb 2048 --bench

# 內建 1 層 Hybrid MTP（K=2、緊湊分組 MoE、NVFP4 草稿 LM head）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --max-context 32768 --ple-cache-mb 2048 --mtp --bench

# 純 TinyGrad DFlash2（block_size=8、自適應 T_v ∈ {4, 8}、0-ULP 無損；可選 --kv-format nvfp4）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --dflash2 "$QWEN4_DFLASH2_DIR" \
  --max-context 32768 --ple-cache-mb 2048 --bench

# 實驗性 3.56x 節省空間的 NVFP4 QSA KV 快取（CLI 顯式啟用）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --dflash2 "$QWEN4_DFLASH2_DIR" \
  --kv-format nvfp4 --max-context 262144 --ple-cache-mb 2048 --bench

# 256K FP16 KV 多路併發擴展測試（B=1, 2, 4, 8 x 256K = 總計 2M KV）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --max-context 262144 --ple-cache-mb 2048 \
  --bench-batch 1,2,4,8 --max-tokens 128
```

### 7. OpenAI 相容 HTTP 伺服器（`server_qwen4.py` / `./serve.sh`，Contract B）

`server_qwen4.py` 提供 `GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（支援串流 SSE 與非串流、OpenAI `image_url` 圖片輸入、`reasoning_content`、`tool_calls`、單次請求 `"thinking_temperature"` 與 `"max_thinking_tokens"`）及 `POST /v1/completions`（預設埠號 `8892`）。當 `visual.safetensors` 存在時會自動啟用原生視覺（`--vision` / `--no-vision`、`--allow-local-images`）；DFlash2 樹狀模式預設啟用無損 Context Copy（可用 `--no-context-copy` 或 `CONTEXT_COPY=0` 關閉）；`--ple-dir`（`PLE_DIR`）可將 PLE 讀取與 `/health` `ple_mincore_pages` 監控獨立指向本地 NVMe；`./serve.sh` 預設 `PREFILL_CHUNK=1024`、`PREFILL_DECODE_STEPS=1`（`--prefill-decode-steps`）、`DEFAULT_TEMPERATURE=0.6` 與 `DEFAULT_THINKING_TEMPERATURE=0.9`（設為 `""`、`none` 或 `off` 可關閉，且絕不覆寫 `temperature=0` / `top_k=1` 貪婪解碼），並支援 `--default-max-thinking-tokens`（`DEFAULT_MAX_THINKING_TOKENS`）與 `--max-reasoning-effort`（`MAX_REASONING_EFFORT`）。

```bash
# 直接啟動多路批次 DFlash2 + Hybrid Tree+Block 驗證（DFLASH2_TREE=1、max_checkpoints=48、分塊預填充 1024）
python server_qwen4.py \
  --model "$QWEN4_MODEL_DIR" \
  --dflash2 "$QWEN4_DFLASH2_DIR" --dflash2-tree \
  --max-context 262144 --max-batch 4 --prefill-chunk 1024 --ple-cache-mb 2048

# 或透過 serve.sh 行程組管理腳本（預設 MAX_CHECKPOINTS=48、MAX_CHECKPOINT_GB=6.0、DEFAULT_THINKING_TEMPERATURE=0.9；支援 DFLASH2_TREE=1、KV_FORMAT=nvfp4、DEVICE_ACCEPT=1、PREFIX_SSD_DIR=...）
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" DFLASH2_TREE=1 ./serve.sh start
# 原生 1M 單路服務（B=1 × 1,048,576 fp16 KV）：
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" \
  MAX_CONTEXT=1048576 MAX_BATCH=1 KV_FORMAT=fp16 DFLASH2_TREE=1 ./serve.sh start
# 啟用 O_DIRECT SSD Radix 前綴卸載：
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" \
  DFLASH2_TREE=1 PREFIX_SSD_DIR=./prefix_ssd PREFIX_SSD_GB=16 ./serve.sh start
./serve.sh status
./serve.sh stop

# Batched MTP K=2 伺服器（不設定 QWEN4_DFLASH2_DIR）
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" ./serve.sh start

# 純 B=1 伺服器（停用投機解碼與前綴檢查點）
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" MTP=0 MAX_BATCH=1 MAX_CHECKPOINTS=0 ./serve.sh start
```

### 8. 真實權重等價性關卡（完整 40 層模型）

請**先執行關卡 3（`verify_bf16_ref_40l.py`）**——它會透過 HTTP Range 從 Hugging Face 串流未量化的完整 40 層 BF16 權重（共串流 `13.807 GiB`，不落盤大型檔案），並產生 `test_parity_real_qwen4.py` 中關卡 2b 所需的約 11.7 MiB 本地參考 NPZ 快取：

```bash
# 步驟 A：關卡 3 —— 獨立 40 層串流未量化 HF BF16 參考基準（建立本地參考快取）
python verify_bf16_ref_40l.py --reuse-cache

# 步驟 B：關卡 1、2 與 2b —— 單層 HF BF16 等價性、40 層 248K 詞表 logits 等價性、
# Batched MTP / 緊湊 B=2 / GPU Top-64 / PrefixCheckpointCache 等價性
python -m unittest -v test_parity_real_qwen4.py
```

## 程式碼庫導覽

| 檔案 | 行數 | 用途 |
|---|---:|---|
| [cuda_kernels_qwen4.py](cuda_kernels_qwen4.py) | 27,800 | `sm_121a` CUDA/PTX kernels：V2 暫存器權重 `K_STEP=128, TILE_M=128` MXFP8 Prefill `gu_q`/`dn` 與 64-lane `R=2` Verify `compact_gu_silu`、NVFP4 GEMM/GEMV、Dual-BF16 router TC + 融合排序/`xbf16`、BF16-TC + `S=8` 條帶 MoE Prefill、GDN、環形 `conv1d`、QSA（`1M`、128t TC Union、FP16/NVFP4 KV、MRoPE）、Top-K、TC DFlash2 Attn + 無損裝置端驗證（6-gram Context Copy、`928B` tree smem）、GPU 常駐 PLE gather |
| [model_qwen4.py](model_qwen4.py) | 8,995 | 40 層 `Qwen4TinygradModel`、MXFP8 / NVFP4 / 混合精度（`mixed(n_mx mxfp8/n_nv nvfp4)`）MoE 載入器、非同步 Prefill/Decode/MTP/DFlash2（`B=1..4`、6-gram 全槽 `ContextCopyIndex` 旁路）執行器、選用 GPU 常駐 PLE + 環形 `conv1d` 路徑、視窗化 mRoPE、`PrefixCheckpointCache`（`align=64`） |
| [ple_nvme.py](ple_nvme.py) | 3,419 | NVMe `O_DIRECT` + `io_uring` 排序批次讀取器 + S3-FIFO 熱快取 + 樹狀感知投機 PLE 預取 + 選用 `O_DIRECT` 分塊 GPU 常駐 PLE 表（`mincore=0`） |
| [server_qwen4.py](server_qwen4.py) | 2,845 | OpenAI 相容 HTTP/SSE 伺服器、圖片輸入、thinking 溫度切換與 `"max_thinking_tokens"`、`--max-reasoning-effort` 上限、`stop`+`<think>` 正文保護、Radix/SSD 前綴快取（`6.0 GiB`）、`--prefill-decode-steps`、`--ple-dir`、`--dflash2-tree`、`--no-context-copy`、`--kv-format`、`--ple-resident` |
| [bf16x_qwen4.py](bf16x_qwen4.py) | 2,484 | 無損 12-bit `bf16x` 封裝器 + Blackwell BF16 Tensor Core GEMM 與 HC（含 `17<=M<=32` K-split + BF16 `xn`）kernels |
| [cuda_runtime.py](cuda_runtime.py) | 2,146 | CUDA 編譯（`sm_121a` / `QWEN4_NVCC_ARCH`）、`cuGraphLaunch` 擷取/剝離與零同步串接裝置端驗證及常駐 PLE 執行器 |
| [pack_qwen4.py](pack_qwen4.py) | 1,939 | 串流 BF16、ModelOpt `NVFP4`/`F8_E4M3`（`--repo`）、`--expert-fmt nvfp4|mxfp8|mixed`（`--mxfp8-layers`、無損 `--mix-from-*`、`--skip-ple`）與直接 GGUF v2/v3（`--gguf` + 原子發布鎖）-> 封裝建構器 |
| [vision_qwen4.py](vision_qwen4.py) | 1,825 | 零依賴影像解碼、雙立方縮放、27 層 `Qwen4VisionModel`、ViT FlashAttn/RoPE、3D 交錯 MRoPE |
| [prefix_radix.py](prefix_radix.py) | 1,425 | 256-token + 64-aligned 分割 Radix 前綴快取（預設 `6.0 GiB`、多模態 `rope_delta` 快照）+ 選用 CRC32 `O_DIRECT` NVMe SSD 分層 |
| [dflash2_qwen4.py](dflash2_qwen4.py) | 1,184 | 純 TinyGrad 5 層 DFlash2 區塊擴散草稿模型 + 因果 `blk_eff` 截斷與 GPU 驅動非同步 tap 注入/樹狀展開 |
| [encoding_qwen4.py](encoding_qwen4.py) | 867 | Qwen4 對話與多模態協定編碼器（`EncodeSegment` 控制 token 隔離）與助理回應解析器 |
| [verify_bf16_ref_40l.py](verify_bf16_ref_40l.py) | 748 | 關卡 3：獨立 40 層串流未量化 HF BF16 參考前向傳播（支援 `--ple-dir`） |
| [scripts/eval_gb10.py](scripts/eval_gb10.py) | 505 | 單 GPU 靜態衛生 / PTXAS + fast/mid 40 層基準評測器 |
| [quant_sm121.py](quant_sm121.py) | 350 | NVFP4（`E2M1` + `E4M3` + FP32）與 MXFP8（`E4M3` + `UE8M0`）量化器及 FP64 反量化器 |
| [probe_gb10.py](probe_gb10.py) | 261 | 免大檔案下載的 HF HTTP Range 硬體與 kernel 健全性探測 |
| [tokenizer_qwen4.py](tokenizer_qwen4.py) | 241 | 零外部相依純 Python Qwen4 `tiktoken.model` BPE 分詞器（`248,320` 詞表） |
| [run_qwen4.py](run_qwen4.py) | 234 | CLI 進入點（純 `B=1`、`--mtp`、`--dflash2`、`--kv-format`、`--ple-resident`、`--bench`、`--bench-batch`） |
| [safetensors_io.py](safetensors_io.py) | 234 | 極簡零相依 safetensors 讀寫模組 |
| [serve.sh](serve.sh) | 226 | 行程組管理的伺服器啟動腳本（`run`/`start`/`stop`/`status`，支援 `PLE_DIR`、`PREFILL_DECODE_STEPS`、`DFLASH2_TREE`、`CONTEXT_COPY`、`PLE_RESIDENT`、`DEFAULT_MAX_THINKING_TOKENS`、`MAX_REASONING_EFFORT`、`MAX_CHECKPOINTS=48`） |
| [checkpoint.py](checkpoint.py) | 178 | Hugging Face 檢查點清單與重試 HTTP Range 分片用戶端（`4xx` 立即失敗） |
| `test_*.py`（15 套測試，含 `test_mxfp8_moe_qwen4.py`、`test_context_copy_dflash2_qwen4.py`、`test_packed_reader_qwen4.py`） | 16,799 | 單元測試（`v0.12.0` 改動後 `test_mxfp8_moe_qwen4` **7/7**、`test_packed_reader_qwen4` **2/2**、`test_server_qwen4` **14/14**、`eval_gb10.py --mode static` **25/25**、混合 `L0..L13` 40L `test_parity_real_qwen4` **3/3** 與關卡 3 `verify_bf16_ref_40l.py` 通過，`0` 跳過；`v0.11.1` `test_dflash2_qwen4` **19/19**、`test_context_copy_dflash2_qwen4` **5/5**、40L MXFP8 **3/3**；基線 `3bf4dac` **99/99** 與 `v0.10.1` NVFP4 **3/3**）、**269/269** `sm_121a` 零溢出審計、`test_gguf_oracle_qwen4.py`（`166777c` 與 `bbb064c`）、合成 4L 與真實 40L（`test_parity_real_qwen4.py`）等價關卡 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | — | 完整模型架構、kernel 套件對照表、`bf16x`、PLE `io_uring`、雙階段 GDN、DFlash2 與伺服器內部實作 |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | — | GB10 roofline 分析、Prefill / MTP / DFlash2 / 256K / 1M / 批次基準測試、等價關卡與 Needlefish 評測 |

## 授權與致謝

- 引擎原始碼：Apache-2.0 —— 詳見 [LICENSE](LICENSE) 與 [NOTICE](NOTICE)。
- 原始模型權重：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（Apache-2.0）。
- 投機解碼草稿模型權重：[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)。
- 執行時期框架：上游原版 [TinyGrad](https://github.com/tinygrad/tinygrad)（`bbb064c`，MIT）。
