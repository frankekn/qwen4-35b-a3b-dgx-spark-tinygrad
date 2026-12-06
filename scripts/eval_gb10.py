"""Clean-room single-GPU static hygiene, PTXAS 0-spill, and 40L benchmark evaluator."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import py_compile
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from tinygrad import Device
from tinygrad.runtime.autogen import cuda
from tinygrad.runtime.ops_cuda import check

from bf16x_qwen4 import build_bf16x_hc_down_inj_src
from cuda_kernels_qwen4 import (
  build_dflash2_top16_srcs,
  build_gdn_recurrence_commit_src,
  build_gdn_recurrence_verify_ro_fused_src,
  build_mxfp8_dense_gemm_smallm_bf16tc_ksplit_src,
  build_mxfp8_dense_gemm_smallm_bf16tc_src,
  build_mxfp8_gu_silu_smallm_bf16tc_src,
  build_nvfp4_moe_tiled_bf16tc_down_src,
  build_nvfp4_moe_tiled_bf16tc_gu_src,
  build_nvfp4_smallm_bf16tc_gemm_src,
  build_qsa_idx_radix_topk_src,
)
from model_qwen4 import load_qwen4_packed
from ple_nvme import count_resident_pages
from tokenizer_qwen4 import load_qwen4_tokenizer

ALLOWLIST_PY = (
  "bf16x_qwen4.py",
  "cuda_kernels_qwen4.py",
  "cuda_runtime.py",
  "model_qwen4.py",
  "dflash2_qwen4.py",
  "ple_nvme.py",
  "prefix_radix.py",
  "server_qwen4.py",
  "vision_qwen4.py",
  "test_dflash2_qwen4.py",
  "test_hibana_ideas_qwen4.py",
  "test_server_qwen4.py",
  "test_vision_qwen4.py",
)

ALLOWLIST_DOCS = (
  "README.md",
  "docs/ARCHITECTURE.md",
  "docs/BENCHMARKS.md",
)

LOCALIZED_DOCS = (
  "README.zh-TW.md",
  "README.zh-CN.md",
  "README.ja.md",
)

REGRESSION_SUITES = (
  "test_m0_qwen4.py",
  "test_dflash2_qwen4.py",
  "test_batch_multiway_qwen4.py",
  "test_server_qwen4.py",
  "test_vision_qwen4.py",
)

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
SPILL_RE = re.compile(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads")
REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")

# Construct forbidden local-path patterns dynamically so this file stays clean under hygiene scans.
FORBIDDEN_PATTERNS = (
  "/" + "mnt" + "/" + "x10",
  "/" + "home" + "/" + "termtek",
  "fran" + "kekn",
  "/" + "tm" + "p/",
)

BENCH_PROMPTS = (
  (
    "You are a strict code reviewer. Review this git diff for correctness bugs, security issues, and regressions.\n"
    "```go\nfunc fetchPages(ctx context.Context, total, pageSize int) int {\n"
    "    if pageSize <= 0 { return 0 }\n"
    "    return total / pageSize // FIXME: should round up?\n"
    "}\n```\nProvide a structured JSON review with verdict and findings."
  ),
  (
    "You are a strict code reviewer. Review this Python PR diff for concurrency, resource leaks, and error handling.\n"
    "```python\nasync def process_jobs(queue):\n"
    "    try:\n"
    "        item = await queue.get()\n"
    "        await handle(item)\n"
    "    except Exception:\n"
    "        pass\n```\nExplain any subtle bugs and output JSON findings."
  ),
  (
    "You are a strict code reviewer. Audit this Dockerfile and CI workflow for supply-chain security risks.\n"
    "```dockerfile\nFROM python:3.12-slim\nRUN curl -fsSL https://example.com/install.sh | bash\n"
    "COPY . /app\nWORKDIR /app\nRUN pip install -r requirements.txt\n```\nIdentify concrete vulnerabilities in JSON."
  ),
  (
    "You are a strict code reviewer. Analyze this TypeScript authorization middleware change.\n"
    "```ts\nexport function requireAdmin(req: Request, res: Response, next: NextFunction) {\n"
    "  if (!req.user || req.user.role !== 'admin') {\n"
    "    res.status(403).json({ error: 'forbidden' });\n"
    "  }\n"
    "  next();\n"
    "}\n```\nReport the exact bug and fix in structured JSON."
  ),
)

PY_PROMPT = (
  "Write a clean, well-typed Python implementation of an LRU cache using collections.OrderedDict "
  "with get, put, and delete methods, plus a brief complexity comment."
)


def default_state_dir() -> Path:
  return Path.home() / ".local" / "state" / "qwen4-eval"


@contextlib.contextmanager
def gpu_mutex(lock_path: Path):
  lock_path.parent.mkdir(parents=True, exist_ok=True)
  with open(lock_path, "w", encoding="utf-8") as fh:
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    try:
      fh.write(f"pid={os.getpid()} ts={time.time():.3f}\n")
      fh.flush()
      yield
    finally:
      fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
  a64 = a.astype(np.float64).reshape(-1)
  b64 = b.astype(np.float64).reshape(-1)
  return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12))


def cuda_time_ms(fn, warmup: int = 3, iters: int = 10) -> float:
  dev = Device["CUDA"]
  stream = dev.streams[0]
  check(cuda.cuCtxSetCurrent(dev.context))
  for _ in range(warmup):
    fn()
  check(cuda.cuStreamSynchronize(stream))
  ev0 = cuda.CUevent()
  ev1 = cuda.CUevent()
  check(cuda.cuEventCreate(ev0, 0))
  check(cuda.cuEventCreate(ev1, 0))
  times: list[float] = []
  try:
    for _ in range(iters):
      check(cuda.cuEventRecord(ev0, stream))
      fn()
      check(cuda.cuEventRecord(ev1, stream))
      check(cuda.cuEventSynchronize(ev1))
      ms = cuda.ctypes.c_float(0.0)
      check(cuda.cuEventElapsedTime(cuda.ctypes.byref(ms), ev0, ev1))
      times.append(float(ms.value))
  finally:
    cuda.cuEventDestroy_v2(ev0)
    cuda.cuEventDestroy_v2(ev1)
  return statistics.median(times)


def check_syntax_and_hygiene() -> dict[str, Any]:
  syntax_errors: list[str] = []
  hygiene_hits: list[str] = []
  for rel in ALLOWLIST_PY:
    fp = REPO_ROOT / rel
    if not fp.exists():
      syntax_errors.append(f"missing: {rel}")
      continue
    try:
      py_compile.compile(str(fp), doraise=True)
    except py_compile.PyCompileError as e:
      syntax_errors.append(f"{rel}: {e}")
  for rel in (*ALLOWLIST_PY, *ALLOWLIST_DOCS, "scripts/eval_gb10.py"):
    fp = REPO_ROOT / rel
    if not fp.exists():
      syntax_errors.append(f"missing: {rel}")
      continue
    text = fp.read_text(encoding="utf-8")
    for lineno, line in enumerate(text.splitlines(), 1):
      if CJK_RE.search(line) and not (rel == "README.md" and "README.zh-TW.md" in line):
        hygiene_hits.append(f"{rel}:{lineno}: CJK")
      for pat in FORBIDDEN_PATTERNS:
        if pat in line:
          hygiene_hits.append(f"{rel}:{lineno}: forbidden_path({pat})")
  for rel in LOCALIZED_DOCS:
    fp = REPO_ROOT / rel
    if not fp.exists():
      syntax_errors.append(f"missing: {rel}")
      continue
    text = fp.read_text(encoding="utf-8")
    for lineno, line in enumerate(text.splitlines(), 1):
      for pat in FORBIDDEN_PATTERNS:
        if pat in line:
          hygiene_hits.append(f"{rel}:{lineno}: forbidden_path({pat})")
  return {
    "pass": (len(syntax_errors) == 0 and len(hygiene_hits) == 0),
    "syntax_errors": syntax_errors,
    "hygiene_hits": hygiene_hits[:30],
    "hygiene_total": len(hygiene_hits),
  }


def audit_ptxas_spills(arch: str, scratch_dir: Path) -> dict[str, Any]:
  run_dir = scratch_dir / f"pid_{os.getpid()}"
  run_dir.mkdir(parents=True, exist_ok=True)
  kernels: list[tuple[str, str]] = [
    build_bf16x_hc_down_inj_src(1, 144, 4, 8192, True, False),
    build_bf16x_hc_down_inj_src(8, 144, 4, 8192, True, False),
    build_bf16x_hc_down_inj_src(16, 144, 4, 8192, True, False),
    build_bf16x_hc_down_inj_src(32, 144, 4, 8192, True, False),
    build_mxfp8_dense_gemm_smallm_bf16tc_ksplit_src(16, 2048, 4096, False, kw=4),
    build_mxfp8_dense_gemm_smallm_bf16tc_ksplit_src(32, 2048, 4096, False, kw=4),
    build_mxfp8_dense_gemm_smallm_bf16tc_ksplit_src(16, 2048, 512, False, kw=4),
    build_mxfp8_dense_gemm_smallm_bf16tc_src(16, 12352, 2048, False, nt=2),
    build_mxfp8_dense_gemm_smallm_bf16tc_src(32, 12352, 2048, False, nt=2),
    build_mxfp8_gu_silu_smallm_bf16tc_src(16, 512, 2048, False, kw=8),
    build_mxfp8_gu_silu_smallm_bf16tc_src(32, 512, 2048, False, kw=8),
    build_nvfp4_moe_tiled_bf16tc_gu_src(512, 2048, 8, tile_m=16),
    build_nvfp4_moe_tiled_bf16tc_gu_src(512, 2048, 8, tile_m=32),
    build_nvfp4_moe_tiled_bf16tc_down_src(2048, 512, tile_m=16),
    build_nvfp4_moe_tiled_bf16tc_down_src(2048, 512, tile_m=32),
    build_nvfp4_smallm_bf16tc_gemm_src(12, 248320, 2048),
    build_nvfp4_smallm_bf16tc_gemm_src(28, 248320, 2048),
    build_gdn_recurrence_verify_ro_fused_src(4, 8, 16, 32, 12352, 12288, 12320),
    build_gdn_recurrence_verify_ro_fused_src(8, 8, 16, 32, 12352, 12288, 12320),
    build_gdn_recurrence_commit_src(8, 16, 32, banked=True),
    build_qsa_idx_radix_topk_src(2048, 32, 8192, T_SUB_OFF=0, batch_meta=True, T_per_req=4),
    build_qsa_idx_radix_topk_src(2048, 32, 8192, T_SUB_OFF=0, batch_meta=True, T_per_req=8),
  ]
  np_n, np_s, nm_n, nm_s, ns_n, ns_s = build_dflash2_top16_srcs(248320, 248320, cap=0.0, depth=7)
  kernels.extend(((np_n, np_s), (nm_n, nm_s), (ns_n, ns_s)))

  results: list[dict[str, Any]] = []
  failures: list[str] = []
  try:
    for item in kernels:
      name, src = str(item[0]), str(item[1])
      cu_path = run_dir / f"{name}.cu"
      cubin_path = run_dir / f"{name}.cubin"
      cu_path.write_text(src, encoding="utf-8")
      proc = subprocess.run(
        ["nvcc", "-cubin", f"-arch={arch}", "--ptxas-options=-v", "-o", str(cubin_path), str(cu_path)],
        capture_output=True,
        text=True,
        check=False,
      )
      out = proc.stdout + "\n" + proc.stderr
      if proc.returncode != 0:
        failures.append(f"{name}: nvcc rc={proc.returncode}")
        results.append({"name": name, "ok": False, "error": out.strip()[-400:]})
        continue
      m_sp = SPILL_RE.search(out)
      m_rg = REGS_RE.search(out)
      sp_st = int(m_sp.group(1)) if m_sp else 0
      sp_ld = int(m_sp.group(2)) if m_sp else 0
      regs = int(m_rg.group(1)) if m_rg else -1
      ok = (sp_st == 0 and sp_ld == 0)
      if not ok:
        failures.append(f"{name}: spills=({sp_st}B,{sp_ld}B)")
      results.append({"name": name, "ok": ok, "regs": regs, "spill_store_b": sp_st, "spill_load_b": sp_ld})
  finally:
    shutil.rmtree(run_dir, ignore_errors=True)

  return {
    "pass": len(failures) == 0,
    "arch": arch,
    "audited": len(results),
    "failures": failures,
    "max_regs": max((r.get("regs", 0) for r in results), default=0),
  }


def run_fast_gpu_bench(model_dir: Path, dflash2_dir: Path) -> dict[str, Any]:
  tok = load_qwen4_tokenizer(model_dir)
  prompt_ids = [tok.encode(p) for p in BENCH_PROMPTS]
  py_ids = tok.encode(PY_PROMPT)

  t0 = time.perf_counter()
  model = load_qwen4_packed(
    model_dir,
    max_context=32768,
    ple_cache_mb=2048,
    device="CUDA",
    use_cuda_graph=True,
    enable_mtp=False,
    draft_lm_head_mode="nvfp4",
    batch_size=4,
    dflash2_dir=dflash2_dir,
    dflash2_weight_fmt="mxfp8",
  )
  load_s = time.perf_counter() - t0
  df = model.dflash2
  assert df is not None
  dev = Device["CUDA"]
  stream = dev.streams[0]

  try:
    # 1. B=1 reference vs B=4 target logit parity (check non-tie slots s=0, s=2 >= 0.9999)
    ref_lg1: list[np.ndarray] = []
    pends: list[int] = []
    for s in range(4):
      lg0 = model.prefill_slot(s, prompt_ids[s], reset_slot=True, sync_dflash2=False).numpy().reshape(-1)
      t0_s = int(np.argmax(lg0))
      pends.append(t0_s)
      _, lg_dec = model.decode_slot_step(s, t0_s, return_logits=True)
      assert lg_dec is not None
      ref_lg1.append(lg_dec.reshape(-1).copy())

    parity: dict[str, Any] = {}
    for tv in (4, 8):
      sids = [0, 1, 2, 3]
      for s in sids:
        model.prefill_slot(s, prompt_ids[s], reset_slot=True, sync_dflash2=True)
      last_t = list(pends)
      for _ in range(3):
        em, _, _ = model.dflash2_decode_batch_step(sids, last_t, cur_tv=tv, sync_commit=True)
        last_t = [em[s][-1] for s in sids]
      for s in sids:
        model.prefill_slot(s, prompt_ids[s], reset_slot=True, sync_dflash2=True)
      model.dflash2_decode_batch_step(sids, list(pends), cur_tv=tv, sync_commit=True)
      v_runner = model._dflash2_verify_runners[(4, tv)][0]
      vlg = v_runner.read_vlogits()
      coss = [round(cos_sim(vlg[s, 0], ref_lg1[s]), 6) for s in range(4)]
      parity[f"tv{tv}"] = {
        "slot_cos": coss,
        "nontie_min_cos": min(coss[0], coss[2]),
        "pass": min(coss[0], coss[2]) >= 0.9999,
      }

    # 2. 40-step B=4 E2E speed (tv=4 and tv=8)
    b4_metrics: dict[str, Any] = {}
    model.verify_moe_grouped = False
    for tv in (4, 8):
      sids = [0, 1, 2, 3]
      last_toks: list[int] = []
      for s in sids:
        lg_last = model.prefill_slot(s, prompt_ids[s], reset_slot=True, sync_dflash2=True)
        last_toks.append(int(np.argmax(lg_last.numpy().reshape(-1))))
      params_by_slot = {
        s: {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "rng": np.random.default_rng(1000 + s)}
        for s in sids
      }
      for _ in range(5):
        em, _, _ = model.dflash2_decode_batch_step(sids, last_toks, cur_tv=tv, params_by_slot=params_by_slot, sync_commit=True)
        last_toks = [em[s][-1] for s in sids]

      n_steps = 40
      tot_acc = 0
      tot_emit = 0
      t_w0 = time.perf_counter()
      for _ in range(n_steps):
        em, acc, _ = model.dflash2_decode_batch_step(sids, last_toks, cur_tv=tv, params_by_slot=params_by_slot, sync_commit=False)
        last_toks = [em[s][-1] for s in sids]
        tot_acc += sum(acc.values())
        tot_emit += sum(len(em[s]) for s in sids)
      dev.synchronize()
      wall_s = time.perf_counter() - t_w0

      d_st = df._draft_states[4] if tv == 8 else df._draft_states_short[(4, tv - 1)]
      v_runner = model._dflash2_verify_runners[(4, tv)][0]
      igraph = df._ingest_batch_states[(4, tv)][0]
      t_dg = cuda_time_ms(d_st[0].run)
      t_vpre = cuda_time_ms(lambda: check(cuda.cuGraphLaunch(v_runner.gexec_verify_pre, stream)))
      t_vpost = cuda_time_ms(lambda: check(cuda.cuGraphLaunch(v_runner.gexec_verify_post, stream)))
      t_ig = cuda_time_ms(igraph.run)

      b4_metrics[f"tv{tv}"] = {
        "wall_ms_per_step": round(wall_s * 1000.0 / n_steps, 2),
        "avg_acc": round(tot_acc / (n_steps * 4.0), 3),
        "avg_emit": round(tot_emit / (n_steps * 4.0), 3),
        "per_stream_tok_s": round((tot_emit / 4.0) / wall_s, 2),
        "agg_tok_s": round(tot_emit / wall_s, 2),
        "cuda_draft_ms": round(t_dg, 2),
        "cuda_vpre_ms": round(t_vpre, 2),
        "cuda_vpost_ms": round(t_vpost, 2),
        "cuda_ingest_ms": round(t_ig, 2),
        "cuda_steady_gpu_ms": round(t_dg + t_vpre + t_vpost + t_ig, 2),
      }

    # 3. B=1 PY_code 64-tok 0-ULP parity gate
    model.generate_dflash2(py_ids, max_new_tokens=32, stop_ids=set(), adaptive_tv=True)
    model.generate_dflash2(py_ids, max_new_tokens=32, stop_ids=set(), adaptive_tv=False)
    ref_b1 = model.generate_greedy(py_ids, max_new_tokens=64, stop_ids=set())
    res_df8 = model.generate_dflash2(py_ids, max_new_tokens=96, stop_ids=set(), adaptive_tv=False)
    res_dfa = model.generate_dflash2(py_ids, max_new_tokens=96, stop_ids=set(), adaptive_tv=True)
    b1_gate = {
      "fixed8_exact64": (res_df8["tokens"][:64] == ref_b1["tokens"][:64]),
      "adaptive_exact64": (res_dfa["tokens"][:64] == ref_b1["tokens"][:64]),
      "exact96_8_eq_adapt": (res_df8["tokens"] == res_dfa["tokens"]),
      "fixed8_tok_s": round(float(res_df8["decode_steady_tok_s"]), 2),
      "adaptive_tok_s": round(float(res_dfa["decode_steady_tok_s"]), 2),
    }
    b1_gate["pass"] = bool(b1_gate["fixed8_exact64"] and b1_gate["adaptive_exact64"] and b1_gate["exact96_8_eq_adapt"])

    ple_bin_name = str(model.ple_meta.get("bin_file", "ple_packed_mxfp8.bin")) if model.ple_meta else "ple_packed_mxfp8.bin"
    ple_bin = model_dir / ple_bin_name
    ple_mincore = int(count_resident_pages(ple_bin)) if ple_bin.is_file() else -1
    all_pass = bool(
      parity["tv4"]["pass"]
      and parity["tv8"]["pass"]
      and b1_gate["pass"]
      and (ple_mincore == 0)
    )
    return {
      "pass": all_pass,
      "load_s": round(load_s, 2),
      "ple_mincore_pages": ple_mincore,
      "parity": parity,
      "b4": b4_metrics,
      "b1": b1_gate,
    }
  finally:
    model.close()


def run_regression_suites() -> dict[str, Any]:
  suite_results: dict[str, Any] = {}
  all_ok = True
  for suite in REGRESSION_SUITES:
    t0 = time.perf_counter()
    proc = subprocess.run(
      [sys.executable, str(REPO_ROOT / suite)],
      cwd=str(REPO_ROOT),
      capture_output=True,
      text=True,
      check=False,
    )
    dt = time.perf_counter() - t0
    ok = (proc.returncode == 0)
    if not ok:
      all_ok = False
    suite_results[suite] = {
      "pass": ok,
      "rc": proc.returncode,
      "elapsed_s": round(dt, 1),
      "tail": (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-8:],
    }
  return {"pass": all_ok, "suites": suite_results}


def main() -> int:
  ap = argparse.ArgumentParser(description="Clean-room single-GPU static hygiene, PTXAS audit, and 40L benchmark evaluator for Qwen4-35B-A3B.")
  ap.add_argument("--mode", choices=("static", "fast", "mid"), default="static")
  ap.add_argument("--arch", default=os.environ.get("QWEN4_NVCC_ARCH", "sm_121a"))
  ap.add_argument("--model-dir", default=os.environ.get("QWEN4_MODEL_DIR", ""))
  ap.add_argument("--dflash2-dir", default=os.environ.get("QWEN4_DFLASH2_DIR", ""))
  ap.add_argument("--lock-file", default=str(default_state_dir() / "gpu.lock"))
  ap.add_argument("--scratch-dir", default=str(default_state_dir() / "ptxas_scratch"))
  ap.add_argument("--json-out", default="")
  args = ap.parse_args()

  report: dict[str, Any] = {"mode": args.mode, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
  overall_pass = True

  if args.mode in ("static", "mid"):
    hy = check_syntax_and_hygiene()
    sp = audit_ptxas_spills(args.arch, Path(args.scratch_dir))
    report["static"] = {"hygiene": hy, "ptxas": sp, "pass": bool(hy["pass"] and sp["pass"])}
    overall_pass = overall_pass and report["static"]["pass"]

  if args.mode in ("fast", "mid"):
    if not args.model_dir or not args.dflash2_dir:
      raise SystemExit("--model-dir (or QWEN4_MODEL_DIR) and --dflash2-dir (or QWEN4_DFLASH2_DIR) are required for fast/mid modes.")
    with gpu_mutex(Path(args.lock_file)):
      fast_res = run_fast_gpu_bench(Path(args.model_dir), Path(args.dflash2_dir))
      report["fast"] = fast_res
      overall_pass = overall_pass and bool(fast_res["pass"])
      if args.mode == "mid":
        reg_res = run_regression_suites()
        report["regression"] = reg_res
        overall_pass = overall_pass and bool(reg_res["pass"])

  report["pass"] = overall_pass
  out_text = json.dumps(report, indent=2)
  print(out_text, flush=True)
  if args.json_out:
    out_p = Path(args.json_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(out_text + "\n", encoding="utf-8")
  return 0 if overall_pass else 1


if __name__ == "__main__":
  raise SystemExit(main())
