# Tuning Ledger — `qwen4-35b-a3b-dgx-spark-tinygrad`

Follows `1 Tune = 1 Hypothesis = 1 Commit + 1 Ledger Entry`. Keep entries reproducible and public-safe (no host-specific paths, hostnames, or local endpoints).

Status values: `ACCEPTED`, `ACCEPTED_OPTIN`, `REJECTED`, `QUEUED`, `IN_PROGRESS`, `DRIFT_FLAGGED`.

---

## Completed Entries (Branch: `feat/dflash2-conf-varlen`)

| ID | Status | Cross-Ref | Hypothesis & Change | Key Measured Evidence | Kernel Delta |
|---|---|---|---|---|---|
| `Q-0001` | `ACCEPTED_OPTIN` | `X-0004` | Opt-in per-step confidence-scheduled DFlash-2 variable-length verify (`--dflash2-sched conf` / `QWEN4_DFLASH2_SCHED=conf`, default stays `adaptive`; recommended for `B=1` interactive code/math workloads; incompatible `dflash2=None`, `--dflash2-tree`, and `--no-adaptive-tv` fail fast in `serve.sh`, CLI, engine, and `generate_dflash2`): copy canonical stdlib `spec_scheduler.py` verbatim, pass one validated optional `cand_buf` kwarg to existing `cuda_dflash2_top16_select` (0 CUDA C template edits, 0 new kernels), extract integer milli-nat margins (`_extract_draft_margins_milli`) **exclusively from pre-draw `cand_buf[:, 16:32]` unary logits** (scaled by `1/temp` in sampled mode, never reading drawn token probabilities so target sampling remains unbiased), add `DFlash2ConfidenceController` over `T_v in {4, 6, 8}` with per-slot greedy/sampled calibration isolation and accurate multi-slot per-bucket totals, and slice on-device proposal buffers via `copy_draft_proposal_slice_dev` when `cur_tv < draft_tv`. Also closes Round-1 review P1 (`chances_buf` selection bias) and P2 #1–#6 (`resize_batch()` pinned `cand_buf` cleanup, `serve.sh`/`generate_dflash2` fail-fast, warmup check across all candidate `T_v` and device-accept ingest graphs, multi-slot `spec_conf` totals, `cand_buf` shape/dtype/device/contiguous validation unwrap, and accurate `AGENTS.md` parity wording). | **Real 40L GB10 parity (all PASS, P1-fixed)**: `B=1` greedy `0B` across `101/101` target buffers (`gdn_conv`, `gdn_rec`, `ple_conv`, `kv_k`, `kv_v`, `idx_blk`, `idx_ring_tail` vs `decode_slot_step` `T=1`) and `31/31` prefix+`df.ring_bf16` buffers vs fixed `T_v=8` (`pos_cf=191`, `pos_t8=195`, `common_pos=191`, `tv4=11, tv6=1, tv8=4`); `B=1` sampled (`dev_acc=True/False`) finite + ring-synced (`n=64`); `B=2 max_tv=4 (M=8)` pure FP32 greedy exact vs `B=1` + ring-synced + finite; `B=2/4 (M>=9 BF16-TC)` finite + ring-synced (`b2_greedy` first diff at slot `1` idx `41`; `b4_greedy conf_vs_b1_exact=True`); `5/5` `B=1` greedy `ABBA` cases `EXACT`. **Micro GPU checks**: `cand_buf_top16_exact=True`, `cand_buf_nonincreasing=True`, `slice_copies` (`s1/s4 x d3/d5`) all `True`. **Throughput (`ABBA` `A,C,C,A` paired medians, `16` cells, P1-fixed unbiased sampled margins)**: **`9/16` overall wins — `8/10` on `B=1` (`5/5` greedy `EXACT` `+1.20%`..`+5.66%`; `3/5` sampled code/math `+8.40%`..`+19.69%`, 2 prose sampled regressions `-9.68%`, `-1.14%`) and `1/6` on `B>=2` (`b4_mixed` greedy `+8.54%`, 5 regressions `-13.23%` to `-1.39%`)**. `B>=2` regression root cause: `conf` currently always drafts `M_draft=7` (`4.70–5.26 ms`) and disables `_on_draft_launched` `prepare_meta` overlap even when picking `T_v=4`, plus `M>=9` BF16-TC trajectory divergence (`b2_mixed` greedy `acc_pct 47.4% -> 42.6%`). Online GB10 `est_verify_ms` (`4/6/8`): `B=1` `25.91/28.96/31.21 ms` (`band 1: 26.71/30.47/33.22`, `band 2: 26.98/30.25/33.62`, `draft_step0=3.47 ms`), `B=2` `33.07/38.43/44.32 ms` (`draft_step0=4.70 ms`), `B=3` `36.61/44.24/51.86 ms` (`draft_step0=5.26 ms`), `B=4` `45.21/54.75/62.22 ms` (`draft_step0=5.25 ms`). `total_blocks=4350`, `total_proposed=17154`, `total_accepted=8564` (exact sum of per-bucket `spec_conf` totals), `tv_hist={4:2164, 6:373, 8:477}`, `k0_skips=0`, `dropped_tail=0`. Gate 0: `7/7` `test_spec_scheduler_qwen4.py` offline CPU tests (including 20,000-trial MC unbiasedness check on the exact counterexample, `resize_batch` leak test, `serve.sh` fail-fast, multi-slot `spec_conf` symmetry, and real `Tensor.zeros().realize()` `cand_buf` validation), `11/11` `0B/0B` CPU kernel checks, `eval_gb10.py --mode static` PASS (`hygiene_total=0`, `25` ptxas audited, `0` failures), canonical `spec_scheduler.py` drift check `MATCH`. Prior pre-P1-fix `18/18` GPU regression suite passed (`220.2s`); post-P1-fix GB10 run executed `ab_qwen4_dflash2_conf.py` (micro + 40L parity + 16-cell ABBA). | `0` |

### `Q-0001` Full GB10 `ABBA (A,C,C,A)` Throughput Matrix (`kv_format=fp16`, `batch_size=4`, `dflash2_fmt=mxfp8`, `use_device_accept=True`, P1-fixed)

| Case | Batch | Order | Mode | Adaptive agg tok/s (`tok/blk`, `acc%`) | Conf agg tok/s (`tok/blk`, `acc%`) | Delta | `conf` `T_v` hist (first run) | Parity |
|---|---|---|---|---:|---:|---:|---|---|
| `b1_short_code` | `B=1` | `ABBA` | greedy | `123.46` (`3.98`, `54.5%`) | `124.94` (`3.81`, `64.9%`) | **`+1.20%`** | `{4:43, 6:2, 8:22}` (adp `{4:16, 6:15, 8:33}`) | `EXACT` |
| `b1_short_code` | `B=1` | `ABBA` | sampled | `113.80` (`3.70`, `45.7%`) | `123.36` (`3.75`, `64.5%`) | **`+8.40%`** | `{4:40, 6:8, 8:18}` (adp `{4:6, 6:25, 8:38}`) | sampled |
| `b1_short_math` | `B=1` | `ABBA` | greedy | `171.16` (`5.80`, `69.8%`) | `180.85` (`5.67`, `81.4%`) | **`+5.66%`** | `{4:11, 6:4, 8:30}` (adp `{8:44}`) | `EXACT` |
| `b1_short_math` | `B=1` | `ABBA` | sampled | `149.83` (`5.00`, `63.3%`) | `179.34` (`5.80`, `81.3%`) | **`+19.69%`** | `{4:7, 6:7, 8:30}` (adp `{4:4, 6:7, 8:40}`) | sampled |
| `b1_short_prose` | `B=1` | `ABBA` | greedy | `70.29` (`2.07`, `27.6%`) | `72.71` (`2.06`, `33.0%`) | **`+3.43%`** | `{4:108, 6:16}` (adp `{4:80, 6:31, 8:12}`) | `EXACT` |
| `b1_short_prose` | `B=1` | `ABBA` | sampled | `75.76` (`2.32`, `31.2%`) | `68.42` (`2.06`, `30.6%`) | `-9.68%` | `{4:105, 6:27, 8:9}` (adp `{4:58, 6:35, 8:17}`) | sampled |
| `b1_ctx8k_prose` | `B=1` | `ABBA` | greedy | `83.01` (`2.71`, `34.8%`) | `87.48` (`2.62`, `46.9%`) | **`+5.38%`** | `{4:80, 6:14, 8:4}` (adp `{4:30, 6:38, 8:26}`) | `EXACT` |
| `b1_ctx8k_prose` | `B=1` | `ABBA` | sampled | `81.67` (`2.71`, `35.1%`) | `80.74` (`2.52`, `42.3%`) | `-1.14%` | `{4:76, 6:19, 8:6}` (adp `{4:31, 6:35, 8:28}`) | sampled |
| `b1_ctx32k_code` | `B=1` | `ABBA` | greedy | `118.69` (`4.18`, `54.0%`) | `120.31` (`3.98`, `61.4%`) | **`+1.36%`** | `{4:34, 6:2, 8:28}` (adp `{4:8, 6:18, 8:35}`) | `EXACT` |
| `b1_ctx32k_code` | `B=1` | `ABBA` | sampled | `105.87` (`3.70`, `48.3%`) | `124.67` (`4.11`, `70.7%`) | **`+17.75%`** | `{4:40, 6:14, 8:14}` (adp `{4:19, 6:11, 8:39}`) | sampled |
| `b2_mixed` | `B=2` | `ABBA` | greedy | `132.25` (`2.50`, `47.4%`) | `114.76` (`2.10`, `42.6%`) | `-13.23%` | `{4:97, 6:14, 8:17}` (adp `{4:59, 6:33, 8:10}`) | `DIFF*` |
| `b2_mixed` | `B=2` | `ABBA` | sampled | `118.71` (`2.16`, `43.4%`) | `107.52` (`1.94`, `40.5%`) | `-9.42%` | `{4:95, 6:9, 8:26}` (adp `{4:66, 6:47, 8:5}`) | sampled |
| `b2_prose` | `B=2` | `ABBA` | greedy | `146.08` (`2.36`, `40.0%`) | `132.17` (`2.19`, `39.4%`) | `-9.52%` | `{4:103, 6:4, 8:1}` (adp `{4:86, 6:21, 8:1}`) | `DIFF*` |
| `b2_prose` | `B=2` | `ABBA` | sampled | `117.19` (`2.04`, `36.6%`) | `115.57` (`2.16`, `38.9%`) | `-1.39%` | `{4:102, 6:8, 8:2}` (adp `{4:105, 6:20}`) | sampled |
| `b4_mixed` | `B=4` | `ABBA` | greedy | `206.24` (`2.33`, `52.4%`) | `223.84` (`2.44`, `59.1%`) | **`+8.54%`** | `{4:47, 6:24, 8:12}` (adp `{4:40, 6:21, 8:21}`) | `DIFF*` |
| `b4_mixed` | `B=4` | `ABBA` | sampled | `206.57` (`2.36`, `50.9%`) | `188.23` (`2.07`, `53.8%`) | `-8.88%` | `{4:53, 6:29, 8:12}` (adp `{4:33, 6:26, 8:22}`) | sampled |

`*` For `M = B * T_v >= 9`, Qwen4 intentionally dispatches BF16-TC MoE/router kernels (`m_tc_min = 9 if prefer_bf16tc else 13`), which produce non-0-ULP rounding differences relative to `M <= 8` pure FP32 kernels. All `B=1` cases (`M <= 8`) and `B=2 max_tv=4 (M=8)` matched token-exact (`adaptive_self_exact=True` on all 8 greedy cases). Sampled mode derives both draft and accept seeds from the pre-existing request RNG; `conf` scheduling itself is strictly invariant to the drawn draft token.

---

## Ordered Optimization Queue

| Order | ID | Priority | Status | Depends On | Target Files | Hypothesis / Change | Expected Impact | Verification Gate |
|---:|---|---|---|---|---|---|---|---|
| 1 | `Q-0002` | P2 | `QUEUED` | `Q-0001` | `dflash2_qwen4.py`, `model_qwen4.py`, `test_spec_scheduler_qwen4.py` | Seed measured GB10 `est_verify_ms` curves (`B=1: 25.9/29.0/31.2 ms`, `B=2: 33.1/38.4/44.3 ms`, `B=3: 36.6/44.2/51.9 ms`, `B=4: 45.2/54.7/62.2 ms`) and `draft_step0_ms` (`3.47–5.26 ms`), add adaptive short-draft (`M_draft=3`) fallback for low-acceptance `B>=2` steps, re-enable speculative `prepare_meta` overlap, isolate draft RNG from target RNG in sampled mode, and audit sampled prose censoring (`censored_skipped`: `B=1` `2413` vs `2055` obs, `B=2` `1919` vs `1506`). | Eliminates the `M_draft=7` draft penalty and missing `prepare_meta` overlap on `B>=2` `T_v=4` steps, addresses `b1_short_prose` sampled (`-9.68%`), and informs default promotion. | Gate 0 + `B=1` `0B` parity + `B=2 M=8` exact + GB10 `ABBA` (16 cells) + direct Astra 6.3 PASS. |

---

## Governance Notes

- Standard gates apply per PR: `bash -n serve.sh`, `py_compile`, canonical `spec_scheduler.py` drift check (`MATCH`), offline CPU unittest suite, `test_hibana_ideas_qwen4.py --cpu-only`, `scripts/eval_gb10.py --mode static`, relevant GPU parity/regression tests, and direct Astra 6.3 read-only review (`VERDICT: PASS (0 P0/P1)`). Do NOT call Claude Opus in this repository.
- Keep `dflash2_sched="adaptive"` as default until `Q-0002` resolves the `B>=2` and prose sampled regressions and re-evaluates `ABBA` across all 16 cells.
