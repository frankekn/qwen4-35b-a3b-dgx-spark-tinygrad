"""CLI runner and benchmark suite for Qwen4-35B-A3B TinyGrad on DGX Spark (GB10 sm_121a)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import time

from model_qwen4 import load_qwen4_with_tokenizer, read_meminfo_gib
from ple_nvme import count_resident_pages


def _gpu_vram_mib() -> str:
  try:
    out = subprocess.check_output(
      ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
      text=True, timeout=5,
    ).strip()
    return f"{out} MiB"
  except Exception:
    return "n/a"


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-35b-a3b/packed")))
  ap.add_argument("--ple-dir", type=Path, default=None)
  ap.add_argument("--max-context", type=int, default=32768)
  ap.add_argument("--ple-cache-mb", type=int, default=2048)
  ap.add_argument("--ple-resident", action="store_true", default=False, help="Load entire packed PLE table into GPU memory via O_DIRECT chunks")
  ap.add_argument("--prefill-chunk", type=int, default=1024)
  ap.add_argument("--reasoning-effort", choices=("off", "low", "high", "xhigh"), default="off")
  ap.add_argument("--max-tokens", type=int, default=128)
  ap.add_argument("--prompt", type=str, default=None)
  ap.add_argument("--bench", action="store_true", default=False)
  ap.add_argument("--bench-batch", type=str, default=None, help="Comma-separated batch sizes to benchmark (e.g. '1,2,4,8')")
  ap.add_argument("--batch-size", type=int, default=1, help="Initial cache slot count (batch size)")
  ap.add_argument("--no-cuda-graph", action="store_true", default=False)
  ap.add_argument("--mtp", action="store_true", default=False, help="Enable built-in 1-layer Hybrid MTP speculative decoding")
  ap.add_argument("--mtp-k", type=int, default=2, help="Number of MTP draft tokens per speculative cycle")
  ap.add_argument("--dflash2", type=Path, default=None, help="Path to standalone DFlash2 drafter directory")
  ap.add_argument("--dflash2-fmt", choices=("mxfp8", "bf16"), default="mxfp8", help="DFlash2 projection weight format")
  ap.add_argument("--no-adaptive-tv", action="store_true", default=False, help="Disable adaptive T_v in {4, 8} for DFlash2")
  ap.add_argument("--dflash2-sched", choices=("adaptive", "conf"), default="adaptive", help="DFlash2 T_v scheduler: EMA adaptive (default) or opt-in per-step confidence")
  ap.add_argument("--dflash2-tree", action="store_true", default=False, help="Enable lossless T_v=8 probability-guided tree verification for DFlash2")
  ap.add_argument("--draft-lm-head", choices=("nvfp4", "bf16x"), default="nvfp4")
  ap.add_argument("--kv-format", choices=("fp16", "nvfp4"), default="fp16")
  ap.add_argument("--no-device-accept", action="store_true", default=False, help="Disable GPU device-resident DFlash2 acceptance")
  ap.add_argument("--verify-moe", choices=("grouped", "ungrouped"), default="grouped")
  args = ap.parse_args()
  env_sched = os.environ.get("QWEN4_DFLASH2_SCHED", "").strip().lower()
  want_conf = (args.dflash2_sched == "conf") or (args.dflash2_sched == "adaptive" and env_sched in ("conf", "deepinfer"))
  if want_conf:
    if args.dflash2 is None:
      ap.error("--dflash2-sched conf / QWEN4_DFLASH2_SCHED=conf requires --dflash2")
    if args.dflash2_tree:
      ap.error("--dflash2-sched conf / QWEN4_DFLASH2_SCHED=conf cannot be combined with --dflash2-tree")
    if args.no_adaptive_tv:
      ap.error("--dflash2-sched conf / QWEN4_DFLASH2_SCHED=conf cannot be combined with --no-adaptive-tv")

  mi0 = read_meminfo_gib()
  print(f"[sys] before load: VRAM={_gpu_vram_mib()} | MemAvail={mi0.get('MemAvailable', 0):.2f} GiB | Cached={mi0.get('Cached', 0):.2f} GiB", flush=True)

  tok, model = load_qwen4_with_tokenizer(
    args.model_dir,
    max_context=args.max_context,
    ple_cache_mb=args.ple_cache_mb,
    ple_dir=args.ple_dir,
    use_cuda_graph=not args.no_cuda_graph,
    prefill_chunk_size=args.prefill_chunk,
    enable_mtp=args.mtp,
    mtp_k=args.mtp_k,
    dflash2_dir=args.dflash2,
    dflash2_weight_fmt=args.dflash2_fmt,
    draft_lm_head_mode=args.draft_lm_head,
    verify_moe_grouped=(args.verify_moe == "grouped"),
    batch_size=args.batch_size,
    kv_format=args.kv_format,
    use_device_accept=(not args.no_device_accept),
    ple_resident=args.ple_resident,
    verbose=True,
  )
  try:
    mi1 = read_meminfo_gib()
    print(f"[sys] after load : VRAM={_gpu_vram_mib()} | MemAvail={mi1.get('MemAvailable', 0):.2f} GiB | Cached={mi1.get('Cached', 0):.2f} GiB", flush=True)
    stop_ids = {tok.eos_id, tok.eot_id}

    def _run_gen(ids: list[int], mt: int) -> dict:
      if args.dflash2 is not None:
        return model.generate_dflash2(
          ids, max_new_tokens=mt, stop_ids=stop_ids,
          adaptive_tv=not args.no_adaptive_tv, tree_mode=args.dflash2_tree,
          conf_sched=want_conf,
        )
      return (
        model.generate_mtp(ids, max_new_tokens=mt, stop_ids=stop_ids)
        if args.mtp else model.generate_greedy(ids, max_new_tokens=mt, stop_ids=stop_ids)
      )

    def _fmt_stats(res: dict) -> str:
      if args.dflash2 is not None:
        t_tag = ", tree=True" if res.get("tree_mode") else ""
        return (
          f"prefill={res['prefill_tok_s']:.1f} tok/s ({res['prefill_s']*1e3:.1f} ms) | "
          f"DFlash2(B={res['block_size']}{t_tag}, tv4={res['tv4_steps']}/tv6={res.get('tv6_steps', 0)}/tv8={res['tv8_steps']}) steady={res['decode_steady_tok_s']:.2f} tok/s "
          f"(avg_acc={res['steady_avg_accepted']:.2f}/{res['dflash2_depth']}, avg_emit={res['steady_avg_emitted']:.2f}, "
          f"draft+ci={res['draft_ms']:.2f} ms, ple={res['ple_overlap_ms']:.2f} ms, "
          f"vpost={res['verify_post_ms']:.2f} ms, step={res['step_ms']:.2f} ms med={res['step_med_ms']:.2f} ms) | "
          f"graphs=(d:{res['graph_nodes_draft']}, ig:{res['graph_nodes_ingest']}, gc:{res['graph_nodes_commit']}, "
          f"vp:{res['graph_nodes_vpre']}, vo:{res['graph_nodes_vpost']}, stripped:{res['stripped_nodes']})"
        )
      if args.mtp:
        return (
          f"prefill={res['prefill_tok_s']:.1f} tok/s ({res['prefill_s']*1e3:.1f} ms) | "
          f"MTP(K={res['mtp_k']}) steady={res['decode_steady_tok_s']:.2f} tok/s "
          f"(avg_acc={res['steady_avg_accepted']:.2f}/{res['mtp_k']}, avg_emit={res['steady_avg_emitted']:.2f}, "
          f"draft={res['draft_ms']:.2f} ms, ple={res['ple_overlap_ms']:.2f} ms, "
          f"vpost={res['verify_post_ms']:.2f} ms, step={res['step_ms']:.2f} ms med={res['step_med_ms']:.2f} ms) | "
          f"graphs=(d:{res['graph_nodes_draft']}, vp:{res['graph_nodes_vpre']}, vo:{res['graph_nodes_vpost']}, stripped:{res['stripped_nodes']})"
        )
      return (
        f"prefill={res['prefill_tok_s']:.1f} tok/s ({res['prefill_s']*1e3:.1f} ms) | "
        f"decode_steady={res['decode_steady_tok_s']:.2f} tok/s (ple={res['decode_steady_ple_ms']:.2f} ms, "
        f"gpu={res['decode_steady_gpu_ms']:.2f} ms, med={res['decode_steady_gpu_med_ms']:.2f} ms) | "
        f"graphs=(pre:{res['graph_nodes_pre']}, post:{res['graph_nodes_post']}, stripped:{res['stripped_nodes']})"
      )

    if args.prompt is not None:
      ids = tok.render_messages(
        [{"role": "user", "content": args.prompt}],
        reasoning_effort=args.reasoning_effort,
        preserve_thinking=True,
      )
      res = _run_gen(ids, args.max_tokens)
      parsed = tok.parse_assistant_ids([t for t in res["tokens"] if t not in stop_ids])
      print(f"\n[prompt ({len(ids)} toks, effort={args.reasoning_effort}, mtp={args.mtp}, dflash2={args.dflash2 is not None}, tree={args.dflash2_tree})]", flush=True)
      if parsed.get("reasoning_content"):
        print(f"<think>\n{parsed['reasoning_content']}\n</think>", flush=True)
      print(parsed.get("content") or tok.decode(res["tokens"], skip_special_tokens=True), flush=True)
      print(f"[stats] {_fmt_stats(res)}", flush=True)
      ple_path = (args.ple_dir or args.model_dir) / (model.ple_meta["bin_file"] if model.ple_meta else "ple_packed_mxfp8.bin")
      res_pages = count_resident_pages(ple_path) if ple_path.is_file() else -1
      mi2 = read_meminfo_gib()
      print(f"[sys] final: MemAvail={mi2.get('MemAvailable', 0):.2f} GiB | Cached={mi2.get('Cached', 0):.2f} GiB | PLE mincore_pages={res_pages}", flush=True)
      return

    if args.bench_batch is not None:
      bsizes = [int(x.strip()) for x in args.bench_batch.split(",") if x.strip()]
      pool_prompts = [
        ("EN_math", "What is 17 * 23? Answer with the number and one short explanation."),
        ("PY_code", "Write a concise Python function `is_prime(n: int) -> bool` using 6k+-1 optimization and explain why it works."),
        ("ZHTW_dgx", "請用繁體中文簡述 NVIDIA DGX Spark 統一記憶體架構對大型語言模型推論的優勢，約 100 字。"),
        ("GDN_arch", "Explain the key architectural differences between Gated DeltaNet and standard softmax attention in 120 words."),
        ("MOE_rout", "Explain how top-k sparse Mixture-of-Experts routing reduces FLOPs per token compared to dense transformers."),
        ("CUDA_grp", "Explain why CUDA Graphs reduce CPU launch overhead during autoregressive LLM decoding."),
        ("KV_cache", "Explain how grouped-query attention (GQA) reduces KV-cache memory bandwidth during long-context decoding."),
        ("FP4_quant", "Explain block-wise microscaling floating-point quantization (NVFP4 / MXFP8) and why shared exponents improve accuracy."),
      ]
      encoded_pool = [
        tok.render_messages([{"role": "user", "content": p}], reasoning_effort=args.reasoning_effort, preserve_thinking=True)
        for _, p in pool_prompts
      ]
      for B in bsizes:
        batch_prompts = [encoded_pool[i % len(encoded_pool)] for i in range(B)]
        res_b = model.generate_batch_greedy(batch_prompts, max_new_tokens=args.max_tokens, ignore_eos=True)
        mi_b = read_meminfo_gib()
        print(
          f"\n=== [Multi-Way B={B} (max_ctx={args.max_context})] "
          f"prompts={res_b['prompt_lens']} | prefill={res_b['prefill_tok_s']:.1f} tok/s ({res_b['prefill_s']*1e3:.1f} ms) ===\n"
          f"  total_steady={res_b['decode_steady_total_tok_s']:.2f} tok/s | "
          f"per_stream={res_b['decode_steady_per_stream_tok_s']:.2f} tok/s | "
          f"step={res_b['decode_steady_step_ms']:.2f} ms (med={res_b['decode_steady_step_med_ms']:.2f} ms, "
          f"ple={res_b['decode_steady_ple_ms']:.2f} ms, gpu={res_b['decode_steady_gpu_ms']:.2f} ms)\n"
          f"  graphs=(pre:{res_b['graph_nodes_pre']}, post:{res_b['graph_nodes_post']}, stripped:{res_b['stripped_nodes']}) | "
          f"MemAvail={mi_b.get('MemAvailable', 0):.2f} GiB",
          flush=True,
        )
      ple_path = (args.ple_dir or args.model_dir) / (model.ple_meta["bin_file"] if model.ple_meta else "ple_packed_mxfp8.bin")
      res_pages = count_resident_pages(ple_path) if ple_path.is_file() else -1
      mi2 = read_meminfo_gib()
      print(f"\n[sys] final: VRAM={_gpu_vram_mib()} | MemAvail={mi2.get('MemAvailable', 0):.2f} GiB | PLE mincore_pages={res_pages}", flush=True)
      return

    if args.bench:
      cases = [
        ("EN_math", "off", 64, "What is 17 * 23? Answer with the number and one short sentence."),
        ("PY_code", "off", 96, "Write a concise Python function `is_prime(n: int) -> bool` using 6k+-1 optimization."),
        ("ZHTW_dgx", "off", 96, "請用繁體中文簡述 NVIDIA DGX Spark 統一記憶體架構對大型語言模型推論的優勢，約 80 字。"),
        ("THINK_dice", "low", 256, "Three fair dice are rolled. What is the exact probability that the sum is divisible by 4? Show your derivation cleanly."),
      ]
      for name, eff, mt, prompt in cases:
        ids = tok.render_messages([{"role": "user", "content": prompt}], reasoning_effort=eff, preserve_thinking=True)
        res = _run_gen(ids, mt)
        clean_ids = [t for t in res["tokens"] if t not in stop_ids]
        parsed = tok.parse_assistant_ids(clean_ids)
        print(f"\n=== [{name}] effort={eff} prompt_toks={len(ids)} gen_toks={len(res['tokens'])} ===", flush=True)
        if parsed.get("reasoning_content"):
          rc = parsed["reasoning_content"].strip()
          print(f"[think] {rc[:240]}{'...' if len(rc) > 240 else ''}", flush=True)
        print(f"[content] {(parsed.get('content') or tok.decode(clean_ids)).strip()}", flush=True)
        print(f"[speed] {_fmt_stats(res)}", flush=True)

      # Steady-state 128-token decode benchmark (warm PLE & captured CUDA Graphs)
      warm_prompt = tok.render_messages(
        [{"role": "user", "content": "Explain the key architectural differences between Gated DeltaNet and standard softmax attention in 120 words."}],
        reasoning_effort="off",
      )
      res_w = _run_gen(warm_prompt, 128)
      print(f"\n=== [Steady 128-tok Decode] gen={len(res_w['tokens'])} toks | {_fmt_stats(res_w)} ===", flush=True)

      # Prefill throughput benchmark (1024 and 4096 tokens)
      base_ids = warm_prompt
      for pf_len in (1024, 4096):
        if pf_len + 8 > args.max_context:
          continue
        rep = (base_ids * (pf_len // len(base_ids) + 1))[:pf_len]
        # Warmup prefill graph on first run
        if pf_len == 1024:
          model.forward_tokens([rep[:256]], reset=True)
          model.forward_tokens([rep[:256]], reset=True)
        t0 = time.perf_counter()
        _ = model.forward_tokens([rep], reset=True)
        dt = time.perf_counter() - t0
        print(f"[prefill {pf_len:4d} toks] {dt*1e3:.1f} ms ({pf_len / dt:.1f} tok/s)", flush=True)

      mi2 = read_meminfo_gib()
      ple_path = (args.ple_dir or args.model_dir) / (model.ple_meta["bin_file"] if model.ple_meta else "ple_packed_mxfp8.bin")
      res_pages = count_resident_pages(ple_path) if ple_path.is_file() else -1
      hits = model.ple_storage.hits if model.ple_storage else 0
      misses = model.ple_storage.misses if model.ple_storage else 0
      disk_mb = (model.ple_storage.bytes_read_disk / 1024**2) if model.ple_storage else 0.0
      print(
        f"\n[sys] final: VRAM={_gpu_vram_mib()} | MemAvail={mi2.get('MemAvailable', 0):.2f} GiB | "
        f"Cached={mi2.get('Cached', 0):.2f} GiB | PLE mincore_pages={res_pages} | "
        f"PLE hits={hits} misses={misses} disk_read={disk_mb:.2f} MiB",
        flush=True,
      )
  finally:
    model.close()


if __name__ == "__main__":
  main()
