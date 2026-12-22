"""End-to-end HTTP, parser, Hybrid MTP, Multi-Way Batch, and Batched DFlash2 (test_04) tests for server_qwen4.py."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.client
import inspect
import io
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

import numpy as np
from tinygrad import Device, Tensor, dtypes

from cuda_kernels_qwen4 import cuda_dflash2_accept_block, cuda_dflash2_accept_tree
from encoding_qwen4 import IM_END, IM_START, THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O
from model_qwen4 import (
  ContextCopyIndex,
  PrefixCheckpointCache,
  Qwen4TinygradModel,
  _filtered_distribution,
  _filtered_distribution_from_topk,
  _filtered_lists_from_topk,
  _verify_dflash2_penalized_or_full_block,
  _verify_dflash2_topk_block,
  _verify_dflash2_tree_step,
)
from ple_nvme import _load_ple_fast_lib, count_resident_pages
from prefix_radix import RadixPrefixCache
from server_qwen4 import (
  Qwen4ServerEngine,
  Qwen4TokenStreamParser,
  _terminate_tinygrad_worker_pool,
  _validate_thinking_budget,
  clamp_reasoning_effort,
  create_http_server,
  normalize_reasoning_effort,
  serve_http_until_exit,
  strip_pi_model_section_from_messages,
)
from test_batch_multiway_qwen4 import _build_synthetic_4l
from test_dflash2_qwen4 import _make_synth_dflash2_dir
from tokenizer_qwen4 import Qwen4Tokenizer


def _build_synthetic_tokenizer(vocab_size: int = 1024) -> Qwen4Tokenizer:
  """Minimal Qwen4Tokenizer with exact control tokens fitting inside synthetic vocab_size=1024."""
  # Reserve 0..999 for byte/word BPE tokens, 1000..1023 for special control tokens
  ranks: dict[bytes, int] = {}
  for b in range(256):
    ranks[bytes([b])] = b
  special_list = [
    "<|endoftext|>",
    IM_START,
    IM_END,
    THINK_O,
    THINK_C,
    TOOL_CALL_O,
    TOOL_CALL_C,
  ]
  specials: dict[str, int] = {tag: 1000 + i for i, tag in enumerate(special_list)}
  # Fill remaining IDs up to vocab_size so decode() works for every token ID emitted by synthetic model
  for tid in range(256, 1000):
    ranks[f"t{tid}".encode("ascii")] = tid
  for tid in range(1000 + len(special_list), vocab_size):
    specials[f"<|reserved_{tid}|>"] = tid
  return Qwen4Tokenizer(
    ranks,
    specials,
    eos_id=specials["<|endoftext|>"],
    eot_id=specials[IM_END],
    pad_id=specials["<|endoftext|>"],
  )


def _http_json(port: int, method: str, path: str, body: dict | None = None, timeout: float = 30.0) -> tuple[int, dict]:
  conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
  try:
    headers = {"Content-Type": "application/json"} if body is not None else {}
    payload = json.dumps(body).encode("utf-8") if body is not None else None
    conn.request(method, path, body=payload, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8")
    return resp.status, json.loads(raw)
  finally:
    conn.close()


def _http_sse(port: int, path: str, body: dict, timeout: float = 30.0) -> tuple[int, list[dict | str]]:
  conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
  try:
    conn.request("POST", path, body=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    status = resp.status
    events: list[dict | str] = []
    for raw_line in resp.read().decode("utf-8").splitlines():
      if raw_line.startswith("data: "):
        val = raw_line[6:]
        events.append(val if val == "[DONE]" else json.loads(val))
    return status, events
  finally:
    conn.close()


class TestQwen4ServerUnit(unittest.TestCase):
  def test_01_normalize_reasoning_effort(self):
    self.assertEqual(normalize_reasoning_effort(None, None, "high"), "high")
    self.assertEqual(normalize_reasoning_effort("none", None), "off")
    self.assertEqual(normalize_reasoning_effort("minimal", None), "off")
    self.assertEqual(normalize_reasoning_effort("medium", None), "high")
    self.assertEqual(normalize_reasoning_effort("low", None), "low")
    self.assertEqual(normalize_reasoning_effort("xhigh", None), "xhigh")
    self.assertEqual(normalize_reasoning_effort("high", False), "off")
    self.assertEqual(normalize_reasoning_effort(None, True, "off"), "high")
    with self.assertRaises(ValueError):
      normalize_reasoning_effort("invalid_level", None)
    with self.assertRaises(ValueError):
      normalize_reasoning_effort("off", True)
    self.assertEqual(clamp_reasoning_effort("high", "low"), "low")
    self.assertEqual(clamp_reasoning_effort("xhigh", "low"), "low")
    self.assertEqual(clamp_reasoning_effort("low", "low"), "low")
    self.assertEqual(clamp_reasoning_effort("off", "low"), "off")
    self.assertEqual(clamp_reasoning_effort("high", None), "high")
    self.assertNotIn("max_effort", inspect.signature(normalize_reasoning_effort).parameters)
    self.assertEqual(clamp_reasoning_effort(normalize_reasoning_effort("high", None), "low"), "low")
    self.assertEqual(clamp_reasoning_effort(normalize_reasoning_effort("medium", None), "low"), "low")
    self.assertEqual(clamp_reasoning_effort(normalize_reasoning_effort("xhigh", None), "low"), "low")
    self.assertEqual(clamp_reasoning_effort(normalize_reasoning_effort(None, True, "off"), "low"), "low")
    self.assertEqual(clamp_reasoning_effort(normalize_reasoning_effort(None, None, "high"), "low"), "low")
    self.assertEqual(clamp_reasoning_effort(normalize_reasoning_effort("low", None), "low"), "low")
    self.assertEqual(clamp_reasoning_effort(normalize_reasoning_effort("off", None), "low"), "off")
    self.assertEqual(clamp_reasoning_effort(normalize_reasoning_effort("none", None), "low"), "off")
    self.assertEqual(clamp_reasoning_effort(normalize_reasoning_effort("minimal", None), "low"), "off")
    self.assertEqual(clamp_reasoning_effort(normalize_reasoning_effort("high", False), "low"), "off")
    self.assertEqual(clamp_reasoning_effort(normalize_reasoning_effort("high", None), "off"), "off")
    with self.assertRaises(ValueError):
      clamp_reasoning_effort("low", "invalid_cap")
    with self.assertRaises(ValueError):
      clamp_reasoning_effort("medium", "low")
    with self.assertRaises(ValueError):
      clamp_reasoning_effort(normalize_reasoning_effort("off", True), "low")

  def test_02_stream_parser_think_content_tool_calls_and_stop(self):
    tok = _build_synthetic_tokenizer(1024)
    # Full think + content + tool_call sequence using exact control token IDs
    ids = tok.encode(
      "step1</think>Hello world!"
      f"{TOOL_CALL_O}\n<function=read_file>\n<parameter=path>\n/etc/hosts\n</parameter>\n"
      f"<parameter=limit>\n42\n</parameter>\n</function>\n{TOOL_CALL_C}",
      allow_special=True,
    )
    parser = Qwen4TokenStreamParser(tok, expect_think=True, parse_protocol=True)
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_events: list[dict] = []
    for tid in ids:
      for k, v in parser.feed_token(tid):
        if k == "reasoning_content":
          reasoning_parts.append(v)
        elif k == "content":
          content_parts.append(v)
        elif k == "tool_call":
          tool_events.append(v)
    for k, v in parser.finish():
      if k == "reasoning_content":
        reasoning_parts.append(v)
      elif k == "content":
        content_parts.append(v)

    self.assertEqual("".join(reasoning_parts), "step1")
    self.assertEqual("".join(content_parts), "Hello world!")
    self.assertEqual(len(tool_events), 1)
    self.assertEqual(tool_events[0]["name"], "read_file")
    self.assertEqual(tool_events[0]["arguments"], {"path": "/etc/hosts", "limit": 42})

    # Stop sequence truncation on content
    ids2 = tok.encode("alpha STOP beta", allow_special=True)
    parser2 = Qwen4TokenStreamParser(tok, expect_think=False, stop_strs=["STOP"], parse_protocol=True)
    out2: list[str] = []
    for tid in ids2:
      for k, v in parser2.feed_token(tid):
        if k == "content":
          out2.append(v)
      if parser2.hit_stop:
        break
    for k, v in parser2.finish():
      if k == "content":
        out2.append(v)
    self.assertTrue(parser2.hit_stop)
    self.assertEqual("".join(out2), "alpha ")

    # Stop sequence held tail must be flushed before entering <think> (and not dropped if finish() in think)
    p_thk = Qwen4TokenStreamParser(tok, expect_think=False, stop_strs=["STOP"], parse_protocol=True)
    ev_thk: list[tuple[str, object]] = []
    for tid in tok.encode(f"abc{THINK_O}reason", allow_special=True):
      ev_thk.extend(p_thk.feed_token(tid))
    ev_thk.extend(p_thk.finish())
    self.assertEqual("".join(v for k, v in ev_thk if k == "content"), "abc")
    self.assertEqual("".join(v for k, v in ev_thk if k == "reasoning_content"), "reason")

    # Stop matched right across <think> boundary stops instead of entering think
    p_thk2 = Qwen4TokenStreamParser(tok, expect_think=False, stop_strs=["STOP"], parse_protocol=True)
    ev_thk2: list[tuple[str, object]] = []
    for piece in ("alpha STOP", THINK_O, "ignored"):
      for tid in tok.encode(piece, allow_special=True):
        ev_thk2.extend(p_thk2.feed_token(tid))
    ev_thk2.extend(p_thk2.finish())
    self.assertTrue(p_thk2.hit_stop)
    self.assertEqual("".join(v for k, v in ev_thk2 if k == "content"), "alpha ")
    self.assertEqual("".join(v for k, v in ev_thk2 if k == "reasoning_content"), "")


class TestQwen4ServerHTTP(unittest.TestCase):
  def test_03_live_synthetic_http_single_mtp_stream_and_concurrent_b4_parity(self):
    tok = _build_synthetic_tokenizer(1024)
    model, ple_bin = _build_synthetic_4l(seed=2031, max_context=256, prefill_chunk=32, with_mtp=True, mtp_k=2)
    engine = Qwen4ServerEngine(
      model,
      tok,
      model_alias="qwen4-synth-test",
      max_batch=4,
      use_mtp=True,
      ple_bin_path=ple_bin,
      default_reasoning_effort="off",
      default_max_tokens=16,
      default_temperature=0.0,
      min_prefix_cache_tokens=4,
    )
    srv = None
    srv_thread = None
    try:
      engine.warmup()
      engine.start()
      srv = create_http_server("127.0.0.1", 0, engine)
      port = int(srv.server_address[1])
      srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
      srv_thread.start()

      # 1. GET /health & GET /v1/models
      st, health = _http_json(port, "GET", "/health")
      self.assertEqual(st, 200)
      self.assertEqual(health["status"], "ok")
      self.assertEqual(health["max_batch"], 4)
      self.assertTrue(health["mtp"])
      self.assertEqual(health["ple_mincore_pages"], 0)
      self.assertTrue(health["graphs_captured"]["prefill"])
      self.assertTrue(health["graphs_captured"]["mtp"])
      self.assertTrue(health["graphs_captured"]["decode_b1"])
      self.assertTrue(health["graphs_captured"]["decode_batch"])

      st, models_resp = _http_json(port, "GET", "/v1/models")
      self.assertEqual(st, 200)
      self.assertEqual(models_resp["data"][0]["id"], "qwen4-synth-test")

      # 2. Single non-streaming Needlefish-style request (hits B=1 + MTP(K=2))
      st, resp1 = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 10,
        "temperature": 0.0,
      })
      self.assertEqual(st, 200)
      self.assertEqual(resp1["object"], "chat.completion")
      self.assertGreater(resp1["usage"]["completion_tokens"], 0)
      self.assertGreater(resp1["timings"]["mtp_steps"], 0)
      single_text_hello = resp1["choices"][0]["message"]["content"]

      # 3. Streaming SSE with include_usage=True and temperature > 0 (seed deterministic)
      st, sse_events = _http_sse(port, "/v1/chat/completions", {
        "model": "qwen4-synth-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
      })
      self.assertEqual(st, 200)
      self.assertEqual(sse_events[-1], "[DONE]")
      usage_chunks = [e for e in sse_events if isinstance(e, dict) and e.get("usage")]
      self.assertEqual(len(usage_chunks), 1)
      self.assertEqual(usage_chunks[0]["usage"]["completion_tokens"], 8)

      # 4. POST /v1/completions + HTTP 400 error handling on overlong prompt
      st, cmpl = _http_json(port, "POST", "/v1/completions", {
        "model": "qwen4-synth-test",
        "prompt": [11, 22, 33, 44, 55],
        "max_tokens": 6,
        "temperature": 0.0,
      })
      self.assertEqual(st, 200)
      self.assertEqual(cmpl["object"], "text_completion")
      self.assertEqual(cmpl["usage"]["completion_tokens"], 6)

      st, err_resp = _http_json(port, "POST", "/v1/completions", {
        "model": "qwen4-synth-test",
        "prompt": list(range(1, 300)),
        "max_tokens": 4,
      })
      self.assertEqual(st, 400)
      self.assertIn("error", err_resp)

      # 4b. ignore_eos=True & top_k=1 greedy canonicalization (temperature>=0 -> 0.0)
      ie_cancel = threading.Event()
      ie_req = engine.submit(
        [11, 22, 33, 44, 55], max_tokens=6, temperature=0.6, top_p=0.95, top_k=1, min_p=0.0,
        repetition_penalty=1.0, presence_penalty=0.0, seed=7,
        cancel_ev=ie_cancel, req_id="ie-greedy-check", expect_think=False, ignore_eos=True,
      )
      self.assertEqual(ie_req.temperature, 0.0)
      self.assertEqual(ie_req.stop_ids, set())
      ie_toks = []
      for _ in range(32):
        et, ev = ie_req.out_q.get(timeout=10.0)
        if et == "token":
          ie_toks.append(ev)
        elif et == "done":
          break
      st_ie, cmpl_ie = _http_json(port, "POST", "/v1/completions", {
        "model": "qwen4-synth-test",
        "prompt": [11, 22, 33, 44, 55],
        "max_tokens": 6,
        "temperature": 0.6,
        "top_k": 1,
        "ignore_eos": True,
      })
      self.assertEqual(st_ie, 200)
      self.assertEqual(cmpl_ie["usage"]["completion_tokens"], 6)
      self.assertEqual(cmpl_ie["choices"][0]["text"], cmpl["choices"][0]["text"])

      # 5. Concurrent 4-request HTTP batch -> exact parity against single-request reference!
      prompts = ["hello", "world test", "alpha beta gamma", "12345 67890"]
      single_refs = {}
      for p in prompts:
        st_r, r = _http_json(port, "POST", "/v1/chat/completions", {
          "model": "qwen4-synth-test",
          "messages": [{"role": "user", "content": p}],
          "max_tokens": 10,
          "temperature": 0.0,
        })
        self.assertEqual(st_r, 200)
        single_refs[p] = r["choices"][0]["message"]["content"]
      self.assertEqual(single_refs["hello"], single_text_hello)

      def _call(p: str) -> tuple[str, int, str, int]:
        st_c, r_c = _http_json(port, "POST", "/v1/chat/completions", {
          "model": "qwen4-synth-test",
          "messages": [{"role": "user", "content": p}],
          "max_tokens": 10,
          "temperature": 0.0,
        })
        return p, st_c, r_c["choices"][0]["message"]["content"], int(r_c["timings"]["mtp_steps"])

      with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_call, prompts))
      for p, st_c, txt_c, mtp_s in results:
        self.assertEqual(st_c, 200)
        self.assertEqual(txt_c, single_refs[p], f"Concurrent B=4 HTTP mismatch for prompt={p!r}")
        self.assertGreater(mtp_s, 0, f"Concurrent request {p!r} should use Batched MTP (mtp_steps={mtp_s})")

      # 6. Multi-turn Prefix Checkpoint Cache hit + exact cold parity + mid-chunked-prefill cancel reuse
      turn1_msgs = [
        {"role": "system", "content": "Helper"},
        {"role": "user", "content": "check code"},
      ]
      turn2_msgs = turn1_msgs + [
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "next"},
      ]
      # First get uncached cold reference for turn2 (cache doesn't contain turn1 yet)
      engine.prefix_cache.clear()
      st_t2_cold, r_t2_cold = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-test",
        "messages": turn2_msgs,
        "max_tokens": 6,
        "temperature": 0.0,
      })
      self.assertEqual(st_t2_cold, 200)
      self.assertEqual(int(r_t2_cold["usage"]["prompt_tokens_details"]["cached_tokens"]), 0)
      engine.prefix_cache.clear()

      st_t1, r_t1 = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-test",
        "messages": turn1_msgs,
        "max_tokens": 6,
        "temperature": 0.0,
      })
      self.assertEqual(st_t1, 200)
      st_t2, r_t2 = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-test",
        "messages": turn2_msgs,
        "max_tokens": 6,
        "temperature": 0.0,
      })
      self.assertEqual(st_t2, 200)
      cached_t2 = int(r_t2["usage"]["prompt_tokens_details"]["cached_tokens"])
      self.assertGreater(cached_t2, 0, f"Expected multi-turn prefix cache hit, got cached_tokens={cached_t2}")
      self.assertEqual(
        r_t2["choices"][0]["message"]["content"],
        r_t2_cold["choices"][0]["message"]["content"],
        "Multi-turn prefix cache hit output diverged from cold uncached reference",
      )

      # Mid-chunked-prefill cancel while another request decodes -> immediate slot reuse + prefix cache hit still exact
      cancel_ev = threading.Event()
      long_cancel_ids = list(range(10, 120))  # > prefill_chunk_size=64 -> spans 2 chunks
      slow_ev = threading.Event()
      slow_req = engine.submit(
        engine.tok.render_messages(turn1_msgs, add_generation_prompt=True, reasoning_effort="off"),
        max_tokens=16, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0,
        repetition_penalty=1.0, presence_penalty=0.0, seed=None,
        cancel_ev=slow_ev, req_id="keep-active", expect_think=False,
      )
      # Wait until slow_req emits first token (so it is actively decoding), then submit & cancel long_cancel_ids
      first_ev = slow_req.out_q.get(timeout=10.0)
      self.assertEqual(first_ev[0], "token")
      c_req = engine.submit(
        long_cancel_ids, max_tokens=4, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0,
        repetition_penalty=1.0, presence_penalty=0.0, seed=None,
        cancel_ev=cancel_ev, req_id="cancel-mid-pf", expect_think=False,
      )
      t_wait0 = time.perf_counter()
      while engine._prefilling_req is not c_req and (time.perf_counter() - t_wait0) < 5.0:
        time.sleep(0.002)
      self.assertIs(engine._prefilling_req, c_req, "Expected cancel-mid-pf to enter interleaved chunked prefill")
      cancel_ev.set()
      c_done = None
      for _ in range(32):
        et, ev = c_req.out_q.get(timeout=10.0)
        if et == "done":
          c_done = ev
          break
      self.assertIsNotNone(c_done)
      assert c_done is not None
      self.assertEqual(c_done["finish_reason"], "cancelled")
      slow_ev.set()
      for _ in range(32):
        et, _ = slow_req.out_q.get(timeout=10.0)
        if et == "done":
          break
      # Immediately follow with a Turn 2 prefix-cache-hit HTTP request -> must match cold output exactly
      st_after_c, r_after_c = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-test",
        "messages": turn2_msgs,
        "max_tokens": 6,
        "temperature": 0.0,
      })
      self.assertEqual(st_after_c, 200)
      self.assertGreater(int(r_after_c["usage"]["prompt_tokens_details"]["cached_tokens"]), 0)
      self.assertEqual(
        r_after_c["choices"][0]["message"]["content"],
        r_t2_cold["choices"][0]["message"]["content"],
        "Post-cancel slot reuse + prefix cache hit diverged from cold reference",
      )

      st_h2, health2 = _http_json(port, "GET", "/health")
      self.assertEqual(st_h2, 200)
      self.assertGreaterEqual(health2["prefix_cache"]["hits"], 1)
      self.assertGreater(health2["metrics"]["completed_requests"], 5)
      self.assertGreater(health2["metrics"]["total_cached_tokens"], 0)
      self.assertGreater(health2["metrics"]["mtp_steps"], 0)
      self.assertTrue(health2["graphs_captured"]["batch_mtp"].get("4"))

      self.assertEqual(count_resident_pages(ple_bin), 0)
      # 7. CLI --prefill-chunk flag parsing check + DFlash2 sliding-window gating in live server
      self.assertEqual(engine.model.prefill_chunk_size, 32)
    finally:
      if srv is not None:
        srv.shutdown()
        srv.server_close()
      if srv_thread is not None:
        srv_thread.join(timeout=5.0)
      engine.close()
      model.close()
      ple_bin.unlink(missing_ok=True)

  def test_04_live_synthetic_http_dflash2_stream_prefix_cache_and_concurrent_b2_fallback(self):
    tok = _build_synthetic_tokenizer(1024)
    model, ple_bin = _build_synthetic_4l(seed=2041, max_context=256, prefill_chunk=32, with_mtp=False)
    df_dir = Path(__file__).resolve().parent / ".test_scratch" / "synth_df2_server_test"
    if df_dir.exists():
      shutil.rmtree(df_dir)
    rng = np.random.default_rng(202612054)
    _make_synth_dflash2_dir(
      df_dir, rng, n_layers=2, hidden_size=2048, inter_size=6144,
      vocab_size=model.cfg.vocab_size, target_layer_ids=[0, 1, 2], sliding_window=64, is_causal=True,
    )
    model.attach_dflash2(df_dir, weight_fmt="mxfp8")

    # Standalone B=1 greedy reference before engine starts (clean single-slot parity baseline)
    ref_prompts = ["hello", "world test", "alpha beta gamma"]
    b1_ref_texts: dict[str, str] = {}
    for p in ref_prompts:
      pids = tok.render_messages([{"role": "user", "content": p}], add_generation_prompt=True, reasoning_effort="off")
      r_b1 = model.generate_greedy(pids, max_new_tokens=12, stop_ids={tok.eos_id, tok.eot_id})
      parser = Qwen4TokenStreamParser(tok, expect_think=False)
      parts: list[str] = []
      for tid in r_b1["tokens"]:
        if tid in {tok.eos_id, tok.eot_id}:
          break
        for kind, val in parser.feed_token(int(tid)):
          if kind == "content":
            parts.append(str(val))
      for kind, val in parser.finish():
        if kind == "content":
          parts.append(str(val))
      b1_ref_texts[p] = "".join(parts)

    engine = Qwen4ServerEngine(
      model,
      tok,
      model_alias="qwen4-synth-df2",
      max_batch=4,
      use_mtp=False,
      use_dflash2=True,
      dflash2_adaptive_tv=True,
      ple_bin_path=ple_bin,
      default_reasoning_effort="off",
      default_max_tokens=16,
      default_temperature=0.0,
      min_prefix_cache_tokens=4,
    )
    srv = None
    srv_thread = None
    try:
      engine.warmup()
      engine.start()
      srv = create_http_server("127.0.0.1", 0, engine)
      port = int(srv.server_address[1])
      srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
      srv_thread.start()

      # 1. GET /health verifies DFlash2 graphs (1x8 + 1x4), decode_b1, decode_batch, and 0 PLE page-cache pages
      st, health = _http_json(port, "GET", "/health")
      self.assertEqual(st, 200)
      self.assertTrue(health["dflash2"])
      self.assertFalse(health["mtp"])
      self.assertEqual(health["dflash2_block_size"], 8)
      self.assertEqual(health["prefill_chunk"], 32)
      self.assertTrue(health["dflash2_adaptive_tv"])
      self.assertEqual(health["ple_mincore_pages"], 0)
      self.assertTrue(health["graphs_captured"]["prefill"])
      self.assertTrue(health["graphs_captured"]["decode_b1"])
      self.assertTrue(health["graphs_captured"]["decode_batch"])
      df2_g = health["graphs_captured"]["dflash2"]
      self.assertTrue(df2_g["draft"].get("1"))
      self.assertTrue(df2_g["draft"].get("2"))
      self.assertTrue(df2_g["draft"].get("4"))
      self.assertTrue(df2_g["ingest"])
      self.assertTrue(df2_g["commit"].get("1"))
      self.assertTrue(df2_g["commit"].get("2"))
      self.assertTrue(df2_g["commit"].get("4"))
      self.assertTrue(df2_g["verify"].get("1x8"))
      self.assertTrue(df2_g["verify"].get("1x6"))
      self.assertTrue(df2_g["verify"].get("1x4"))
      self.assertTrue(df2_g["verify"].get("2x4"))
      self.assertTrue(df2_g["verify"].get("2x6"))
      self.assertTrue(df2_g["verify"].get("4x4"))
      self.assertTrue(df2_g["verify"].get("4x6"))

      # 2. Single-request greedy non-stream & SSE stream -> exact parity against standalone B=1 greedy
      st, r1 = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-df2",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 12,
        "temperature": 0.0,
      })
      self.assertEqual(st, 200)
      self.assertGreater(r1["timings"]["dflash2_steps"], 0)
      self.assertEqual(r1["choices"][0]["message"]["content"], b1_ref_texts["hello"])

      st, sse_ev = _http_sse(port, "/v1/chat/completions", {
        "model": "qwen4-synth-df2",
        "messages": [{"role": "user", "content": "world test"}],
        "max_tokens": 12,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
      })
      self.assertEqual(st, 200)
      self.assertEqual(sse_ev[-1], "[DONE]")
      sse_txt = "".join(
        str(e["choices"][0]["delta"].get("content", ""))
        for e in sse_ev
        if isinstance(e, dict) and e.get("choices")
      )
      self.assertEqual(sse_txt, b1_ref_texts["world test"])

      # 3. Non-greedy lossless speculative sampling (Top-64 + penalty full-logits paths)
      st, r_samp = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-df2",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 10,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "seed": 42,
      })
      self.assertEqual(st, 200)
      fr_s = r_samp["choices"][0]["finish_reason"]
      ct_s = int(r_samp["usage"]["completion_tokens"])
      self.assertIn(fr_s, ("length", "stop"))
      if fr_s == "length":
        self.assertEqual(ct_s, 10)
      else:
        self.assertGreaterEqual(ct_s, 1)
      self.assertGreater(r_samp["timings"]["dflash2_steps"], 0)

      st, r_pen = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-df2",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 10,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "repetition_penalty": 1.15,
        "presence_penalty": 0.2,
        "seed": 43,
      })
      self.assertEqual(st, 200)
      fr_p = r_pen["choices"][0]["finish_reason"]
      ct_p = int(r_pen["usage"]["completion_tokens"])
      self.assertIn(fr_p, ("length", "stop"))
      if fr_p == "length":
        self.assertEqual(ct_p, 10)
      else:
        self.assertGreaterEqual(ct_p, 1)
      self.assertGreater(r_pen["timings"]["dflash2_steps"], 0)

      # 4. Multi-turn Prefix Checkpoint Cache Hit + DFlash2 -> exact parity with uncached cold run
      turn1_msgs = [
        {"role": "system", "content": "Helper"},
        {"role": "user", "content": "check code"},
      ]
      turn2_msgs = turn1_msgs + [
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "next"},
      ]
      engine.prefix_cache.clear()
      st_cold, r_t2_cold = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-df2",
        "messages": turn2_msgs,
        "max_tokens": 10,
        "temperature": 0.0,
      })
      self.assertEqual(st_cold, 200)
      self.assertEqual(int(r_t2_cold["usage"]["prompt_tokens_details"]["cached_tokens"]), 0)
      engine.prefix_cache.clear()

      st_t1, _ = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-df2",
        "messages": turn1_msgs,
        "max_tokens": 6,
        "temperature": 0.0,
      })
      self.assertEqual(st_t1, 200)
      st_t2, r_t2_hit = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-df2",
        "messages": turn2_msgs,
        "max_tokens": 10,
        "temperature": 0.0,
      })
      self.assertEqual(st_t2, 200)
      self.assertGreater(int(r_t2_hit["usage"]["prompt_tokens_details"]["cached_tokens"]), 0)
      self.assertGreater(r_t2_hit["timings"]["dflash2_steps"], 0)
      self.assertEqual(
        r_t2_hit["choices"][0]["message"]["content"],
        r_t2_cold["choices"][0]["message"]["content"],
        "DFlash2 prefix cache hit diverged from cold uncached reference",
      )

      # 5. Dynamic B=1 -> B=2 (0-ULP exact) -> B=4 concurrent Batched DFlash2 -> follow-up B=1 DFlash2
      engine.prefix_cache.clear()

      def _call_staggered(item: tuple[str, float]) -> tuple[str, int, str, int]:
        p, delay_s = item
        if delay_s > 0:
          time.sleep(delay_s)
        st_c, r_c = _http_json(port, "POST", "/v1/chat/completions", {
          "model": "qwen4-synth-df2",
          "messages": [{"role": "user", "content": p}],
          "max_tokens": 12,
          "temperature": 0.0,
        })
        return p, st_c, r_c["choices"][0]["message"]["content"], int(r_c["timings"]["dflash2_steps"])

      # 2-way concurrent Batched DFlash2 (M=8, 0-ULP exact parity vs B=1)
      with ThreadPoolExecutor(max_workers=2) as pool:
        conc2_res = list(pool.map(_call_staggered, [("hello", 0.0), ("alpha beta gamma", 0.01)]))
      for p, st_c, txt_c, df_steps in conc2_res:
        self.assertEqual(st_c, 200)
        self.assertGreater(df_steps, 0, f"B=2 concurrent request {p!r} should use Batched DFlash2")
        self.assertEqual(txt_c, b1_ref_texts[p], f"B=2 Batched DFlash2 mismatch for {p!r}")

      # 4-way concurrent Batched DFlash2 (exercises B=1..4 transitions and B=3 padded to 4)
      engine.prefix_cache.clear()
      with ThreadPoolExecutor(max_workers=4) as pool:
        conc4_res = list(pool.map(_call_staggered, [
          ("hello", 0.0),
          ("world test", 0.005),
          ("alpha beta gamma", 0.01),
          ("hello", 0.015),
        ]))
      for p, st_c, txt_c, df_steps in conc4_res:
        self.assertEqual(st_c, 200)
        self.assertGreater(df_steps, 0, f"B=4 concurrent request {p!r} should use Batched DFlash2")
        self.assertGreater(len(txt_c), 0)

      # Follow-up single request must resume B=1 DFlash2 cleanly with exact B=1 parity
      st_post, r_post = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-df2",
        "messages": [{"role": "user", "content": "world test"}],
        "max_tokens": 12,
        "temperature": 0.0,
      })
      self.assertEqual(st_post, 200)
      self.assertGreater(r_post["timings"]["dflash2_steps"], 0)
      self.assertEqual(r_post["choices"][0]["message"]["content"], b1_ref_texts["world test"])

      # 6. Chunked prefill-decode interleaving (> prefill_chunk=32, > sliding_window=64) with async PLE prefetch
      long_prompt = "".join(chr(97 + (i % 26)) for i in range(110))
      lp_ids = tok.render_messages([{"role": "user", "content": long_prompt}], add_generation_prompt=True, reasoning_effort="off")
      engine.prefix_cache.clear()
      st_lp_cold, r_lp_cold = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-df2",
        "messages": [{"role": "user", "content": long_prompt}],
        "max_tokens": 12,
        "temperature": 0.0,
      })
      self.assertEqual(st_lp_cold, 200)
      self.assertGreater(len(lp_ids), 64)
      self.assertGreater(r_lp_cold["timings"]["dflash2_steps"], 0)
      engine.prefix_cache.clear()
      with ThreadPoolExecutor(max_workers=2) as pool:
        f_dec = pool.submit(_call_staggered, ("hello", 0.0))
        f_pf = pool.submit(_call_staggered, (long_prompt, 0.002))
        _, st_d, txt_d, _ = f_dec.result()
        _, st_p, txt_p, df_p = f_pf.result()
      self.assertEqual(st_d, 200)
      self.assertEqual(st_p, 200)
      self.assertGreater(df_p, 0)
      self.assertEqual(txt_d, b1_ref_texts["hello"])
      self.assertEqual(txt_p, r_lp_cold["choices"][0]["message"]["content"])

      st_h2, health2 = _http_json(port, "GET", "/health")
      self.assertEqual(st_h2, 200)
      self.assertGreater(health2["metrics"]["dflash2_steps"], 0)
      self.assertGreaterEqual(health2["prefix_cache"]["hits"], 1)
      self.assertEqual(health2["ple_mincore_pages"], 0)
      self.assertEqual(count_resident_pages(ple_bin), 0)
      # 7. CLI --prefill-chunk flag parsing check + DFlash2 sliding-window gating in live server
      self.assertEqual(engine.model.prefill_chunk_size, 32)
    finally:
      if srv is not None:
        srv.shutdown()
        srv.server_close()
      if srv_thread is not None:
        srv_thread.join(timeout=5.0)
      engine.close()
      model.close()
      ple_bin.unlink(missing_ok=True)
      shutil.rmtree(df_dir, ignore_errors=True)

  def test_05_thinking_temperature_state_and_http(self):
    tok = _build_synthetic_tokenizer(1024)
    model, ple_bin = _build_synthetic_4l(seed=2051, max_context=256, prefill_chunk=32, with_mtp=False)
    engine = Qwen4ServerEngine(
      model,
      tok,
      model_alias="qwen4-synth-thinktemp",
      max_batch=1,
      use_mtp=False,
      use_dflash2=False,
      ple_bin_path=ple_bin,
      default_reasoning_effort="high",
      default_temperature=0.6,
      default_thinking_temperature=0.9,
      max_checkpoints=0,
      max_checkpoint_gb=0.0,
    )
    srv = None
    srv_thread = None
    try:
      # 1. Unit checks for _GenRequest / _record_tok / _active_temperature & default suppression on greedy
      req_def = engine.submit(
        [10, 11],
        max_tokens=16,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        seed=1,
        cancel_ev=threading.Event(),
        req_id="tt-def",
        expect_think=True,
      )
      self.assertTrue(req_def.in_thinking)
      self.assertAlmostEqual(req_def.thinking_temperature or 0.0, 0.9)
      self.assertAlmostEqual(engine._active_temperature(req_def), 0.9)
      engine._record_tok(req_def, 42)
      self.assertTrue(req_def.in_thinking)
      self.assertAlmostEqual(engine._active_temperature(req_def), 0.9)
      self.assertIsNotNone(engine._think_close_id)
      self.assertIsNotNone(engine._think_open_id)
      engine._record_tok(req_def, int(engine._think_close_id))
      self.assertFalse(req_def.in_thinking)
      self.assertAlmostEqual(engine._active_temperature(req_def), 0.6)
      engine._record_tok(req_def, int(engine._think_open_id))
      self.assertTrue(req_def.in_thinking)
      self.assertAlmostEqual(engine._active_temperature(req_def), 0.9)

      req_greedy = engine.submit(
        [10, 11],
        max_tokens=8,
        temperature=0.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        seed=1,
        cancel_ev=threading.Event(),
        req_id="tt-greedy",
        expect_think=True,
      )
      self.assertIsNone(req_greedy.thinking_temperature)
      self.assertAlmostEqual(engine._active_temperature(req_greedy), 0.0)

      req_null = engine.submit(
        [10, 11],
        max_tokens=8,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        seed=1,
        cancel_ev=threading.Event(),
        req_id="tt-null",
        expect_think=True,
        thinking_temperature=None,
      )
      self.assertIsNone(req_null.thinking_temperature)
      self.assertAlmostEqual(engine._active_temperature(req_null), 0.6)

      # Drain queued unit test items before starting HTTP worker
      with engine._cond:
        engine._pending.clear()

      engine.start()
      srv = create_http_server("127.0.0.1", 0, engine)
      port = int(srv.server_address[1])
      srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
      srv_thread.start()

      st_h, health = _http_json(port, "GET", "/health")
      self.assertEqual(st_h, 200)
      self.assertAlmostEqual(float(health["default_thinking_temperature"]), 0.9)

      # Invalid thinking_temperature must return 400
      for bad_tt in (-0.1, True, "fast"):
        st_bad, _ = _http_json(port, "POST", "/v1/chat/completions", {
          "model": "qwen4-synth-thinktemp",
          "messages": [{"role": "user", "content": "hi"}],
          "max_tokens": 4,
          "thinking_temperature": bad_tt,
        })
        self.assertEqual(st_bad, 400)

      # Explicit override thinking_temperature=1.1 succeeds and reports in timings
      st_ov, r_ov = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-thinktemp",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4,
        "temperature": 0.6,
        "thinking_temperature": 1.1,
        "seed": 7,
      })
      self.assertEqual(st_ov, 200)
      self.assertAlmostEqual(float(r_ov["timings"]["thinking_temperature"]), 1.1)

      # Explicit null disables default_thinking_temperature
      st_dis, r_dis = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-thinktemp",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4,
        "temperature": 0.6,
        "thinking_temperature": None,
        "seed": 7,
      })
      self.assertEqual(st_dis, 200)
      self.assertNotIn("thinking_temperature", r_dis["timings"])
    finally:
      if srv is not None:
        srv.shutdown()
        srv.server_close()
      if srv_thread is not None:
        srv_thread.join(timeout=5.0)
      engine.close()
      model.close()
      ple_bin.unlink(missing_ok=True)

  def test_06_prefix_split_checkpoints_idle_and_concurrent_parity(self):
    tok = _build_synthetic_tokenizer(1024)
    model, ple_bin = _build_synthetic_4l(seed=2061, max_context=2048, prefill_chunk=256, with_mtp=False)
    df_dir = Path(__file__).resolve().parent / ".test_scratch" / "synth_df2_split_test"
    if df_dir.exists():
      shutil.rmtree(df_dir)
    rng = np.random.default_rng(202612061)
    # Use sliding_window=128 so prompts > 512 test split-point DFlash2 window gating across skipped chunks
    _make_synth_dflash2_dir(
      df_dir, rng, n_layers=2, hidden_size=2048, inter_size=6144,
      vocab_size=model.cfg.vocab_size, target_layer_ids=[0, 1, 2], sliding_window=128, is_causal=True,
    )
    model.attach_dflash2(df_dir, weight_fmt="mxfp8")

    # Build shared system prefix (>= 384 / >= 520 tokens) + distinct user suffixes (~160 tokens each)
    shared_sys_1 = " ".join(f"s{i % 19}" for i in range(115))
    suf_b = " ".join(f"b{i % 23}" for i in range(45))
    suf_c = " ".join(f"c{i % 29}" for i in range(45))
    suf_d = " ".join(f"d{i % 31}" for i in range(45))

    shared_sys_2 = " ".join(f"k{i % 17}" for i in range(160))
    suf_e = " ".join(f"e{i % 19}" for i in range(45))
    suf_f = " ".join(f"f{i % 23}" for i in range(45))
    suf_g = " ".join(f"g{i % 37}" for i in range(45))

    def _msg_pair(sys_txt: str, usr_txt: str) -> list[dict]:
      return [{"role": "system", "content": sys_txt}, {"role": "user", "content": usr_txt}]

    def _render_text(toks: list[int]) -> str:
      parser = Qwen4TokenStreamParser(tok, expect_think=False)
      out_s: list[str] = []
      for tid in toks:
        if tid in {tok.eos_id, tok.eot_id}:
          break
        for k, v in parser.feed_token(int(tid)):
          if k == "content":
            out_s.append(str(v))
      for k, v in parser.finish():
        if k == "content":
          out_s.append(str(v))
      return "".join(out_s)

    p_ab = tok.render_messages(_msg_pair(shared_sys_1, suf_b), add_generation_prompt=True, reasoning_effort="off")
    p_ac = tok.render_messages(_msg_pair(shared_sys_1, suf_c), add_generation_prompt=True, reasoning_effort="off")
    p_ad = tok.render_messages(_msg_pair(shared_sys_1, suf_d), add_generation_prompt=True, reasoning_effort="off")
    lcp_1 = next(i for i, (a, b) in enumerate(zip(p_ab, p_ac)) if a != b)
    expected_split_1 = (lcp_1 // 64) * 64
    self.assertGreaterEqual(expected_split_1, 384)
    self.assertEqual(next(i for i, (a, b) in enumerate(zip(p_ab, p_ad)) if a != b), lcp_1)
    cold_ad = _render_text(model.generate_greedy(p_ad, max_new_tokens=10, stop_ids={tok.eos_id, tok.eot_id})["tokens"])

    p_ae = tok.render_messages(_msg_pair(shared_sys_2, suf_e), add_generation_prompt=True, reasoning_effort="off")
    p_af = tok.render_messages(_msg_pair(shared_sys_2, suf_f), add_generation_prompt=True, reasoning_effort="off")
    p_ag = tok.render_messages(_msg_pair(shared_sys_2, suf_g), add_generation_prompt=True, reasoning_effort="off")
    lcp_2 = next(i for i, (a, b) in enumerate(zip(p_ae, p_af)) if a != b)
    expected_split_2 = (lcp_2 // 64) * 64
    self.assertGreaterEqual(expected_split_2, 512)  # Spans multiple 256-tok chunks
    self.assertEqual(next(i for i, (a, b) in enumerate(zip(p_ae, p_ag)) if a != b), lcp_2)
    cold_ag = _render_text(model.generate_greedy(p_ag, max_new_tokens=10, stop_ids={tok.eos_id, tok.eot_id})["tokens"])

    engine = Qwen4ServerEngine(
      model,
      tok,
      model_alias="qwen4-synth-split",
      max_batch=2,
      use_mtp=False,
      use_dflash2=True,
      dflash2_adaptive_tv=True,
      ple_bin_path=ple_bin,
      default_reasoning_effort="off",
      default_max_tokens=12,
      default_temperature=0.0,
      min_prefix_cache_tokens=64,
    )
    srv = None
    srv_thread = None
    try:
      engine.warmup()
      engine.start()
      srv = create_http_server("127.0.0.1", 0, engine)
      port = int(srv.server_address[1])
      srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
      srv_thread.start()

      # 1. Idle path: A+B (cold, no split) -> A+C (triggers split at lcp_1) -> A+D (hits lcp_1, exact parity)
      st, r_ab = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-split", "messages": _msg_pair(shared_sys_1, suf_b),
        "max_tokens": 10, "temperature": 0.0,
      })
      self.assertEqual(st, 200)
      self.assertEqual(int(r_ab["usage"]["prompt_tokens_details"]["cached_tokens"]), 0)
      self.assertEqual(engine.prefix_cache.stats()["split_checkpoints_captured"], 0)

      st, r_ac = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-split", "messages": _msg_pair(shared_sys_1, suf_c),
        "max_tokens": 10, "temperature": 0.0,
      })
      self.assertEqual(st, 200)
      self.assertEqual(int(r_ac["usage"]["prompt_tokens_details"]["cached_tokens"]), 0)
      self.assertEqual(engine.prefix_cache.stats()["split_checkpoints_captured"], 1)

      st, r_ad = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-split", "messages": _msg_pair(shared_sys_1, suf_d),
        "max_tokens": 10, "temperature": 0.0,
      })
      self.assertEqual(st, 200)
      self.assertEqual(int(r_ad["usage"]["prompt_tokens_details"]["cached_tokens"]), expected_split_1)
      self.assertEqual(r_ad["choices"][0]["message"]["content"], cold_ad)

      # 2. Concurrent prefill_slot_one_chunk path (A2+E, active short decode + A2+F split -> A2+G hit)
      engine.prefix_cache.clear()
      splits_before = engine.prefix_cache.stats()["split_checkpoints_captured"]
      st, r_ae = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-split", "messages": _msg_pair(shared_sys_2, suf_e),
        "max_tokens": 8, "temperature": 0.0,
      })
      self.assertEqual(st, 200)
      self.assertEqual(engine.prefix_cache.stats()["split_checkpoints_captured"], splits_before)

      with ThreadPoolExecutor(max_workers=2) as pool:
        f_dec = pool.submit(_http_json, port, "POST", "/v1/chat/completions", {
          "model": "qwen4-synth-split", "messages": [{"role": "user", "content": "hi"}],
          "max_tokens": 64, "temperature": 0.0,
        })
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
          if engine._active:
            break
          time.sleep(0.002)
        f_split = pool.submit(_http_json, port, "POST", "/v1/chat/completions", {
          "model": "qwen4-synth-split", "messages": _msg_pair(shared_sys_2, suf_f),
          "max_tokens": 8, "temperature": 0.0,
        })
        st_d, _ = f_dec.result()
        st_f, r_af = f_split.result()
      self.assertEqual(st_d, 200)
      self.assertEqual(st_f, 200)
      self.assertEqual(int(r_af["usage"]["prompt_tokens_details"]["cached_tokens"]), 0)
      self.assertEqual(engine.prefix_cache.stats()["split_checkpoints_captured"], splits_before + 1)

      st, r_ag = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-synth-split", "messages": _msg_pair(shared_sys_2, suf_g),
        "max_tokens": 10, "temperature": 0.0,
      })
      self.assertEqual(st, 200)
      self.assertEqual(int(r_ag["usage"]["prompt_tokens_details"]["cached_tokens"]), expected_split_2)
      self.assertEqual(r_ag["choices"][0]["message"]["content"], cold_ag)

      st_h, health = _http_json(port, "GET", "/health")
      self.assertEqual(st_h, 200)
      self.assertEqual(health["prefix_cache"]["max_entries"], 48)
      self.assertEqual(health["ple_mincore_pages"], 0)
    finally:
      if srv is not None:
        srv.shutdown()
        srv.server_close()
      if srv_thread is not None:
        srv_thread.join(timeout=5.0)
      engine.close()
      model.close()
      ple_bin.unlink(missing_ok=True)
      if df_dir.exists():
        shutil.rmtree(df_dir, ignore_errors=True)

    # 3. Direct model-level MTP split checkpoint parity (prefill_slot + prefill_slot_one_chunk)
    model_mtp, ple_mtp = _build_synthetic_4l(seed=2062, max_context=768, prefill_chunk=128, with_mtp=True)
    try:
      p_mtp = [50 + (i % 180) for i in range(380)]
      lg_ref = model_mtp.prefill_slot(0, p_mtp, reset_slot=True, sync_mtp=True).numpy().reshape(-1).copy()
      tok0_ref = int(np.argmax(lg_ref))
      model_mtp.seed_mtp_slot(0, tok0_ref)
      gen_ref = [tok0_ref]
      while len(gen_ref) < 6:
        em_r, _, _ = model_mtp.mtp_decode_batch_step([0])
        gen_ref.extend(em_r[0])

      captured_cps: list[object] = []
      lg_split = model_mtp.prefill_slot(
        0, p_mtp, reset_slot=True, sync_mtp=True, checkpoint_positions=[192],
        on_checkpoint=lambda _cp: captured_cps.append(model_mtp.capture_slot_checkpoint(0)),
      ).numpy().reshape(-1).copy()
      self.assertEqual(len(captured_cps), 1)
      self.assertTrue(np.allclose(lg_split, lg_ref, atol=1e-5))
      self.assertEqual(int(np.argmax(lg_split)), tok0_ref)

      # Restore from split checkpoint at 192 and verify remaining suffix via prefill_slot_one_chunk + MTP decode
      ckpt_192 = captured_cps[0]
      suf_mtp = p_mtp[192:]
      model_mtp.restore_slot_checkpoint(0, ckpt_192, next_token=suf_mtp[0], sync_mtp=True)
      off_c, lg_c = model_mtp.prefill_slot_one_chunk(0, suf_mtp, 0, reset_slot=False, sync_mtp=True, max_end=128)
      self.assertEqual(off_c, 128)
      self.assertIsNone(lg_c)
      model_mtp.sync_prefill_slot_for_checkpoint(0, sync_mtp=True)
      off_c2, lg_c2 = model_mtp.prefill_slot_one_chunk(0, suf_mtp, off_c, reset_slot=False, sync_mtp=True)
      self.assertEqual(off_c2, len(suf_mtp))
      self.assertIsNotNone(lg_c2)
      self.assertTrue(np.allclose(lg_c2.numpy().reshape(-1), lg_ref, atol=1e-5))
      t0_c = int(np.argmax(lg_c2.numpy().reshape(-1)))
      model_mtp.seed_mtp_slot(0, t0_c)
      out_mtp = [t0_c]
      while len(out_mtp) < 6:
        em, _, _ = model_mtp.mtp_decode_batch_step([0])
        out_mtp.extend(em[0])
      self.assertEqual(out_mtp[:6], gen_ref[:6])
    finally:
      model_mtp.close()
      ple_mtp.unlink(missing_ok=True)

  def test_07_ple_prefetch_timeout_ownership_isolation(self):
    tok = _build_synthetic_tokenizer(1024)
    model, ple_bin = _build_synthetic_4l(seed=2071, max_context=256, prefill_chunk=32, with_mtp=False)
    engine = Qwen4ServerEngine(
      model,
      tok,
      model_alias="qwen4-synth-ple-race",
      max_batch=1,
      use_mtp=False,
      use_dflash2=False,
      ple_bin_path=ple_bin,
      max_checkpoints=0,
      max_checkpoint_gb=0.0,
    )
    engine._ple_prefetch_timeout_s = 0.04
    engine._ple_clear_timeout_s = 0.04
    orig_ple_storage = model.ple_storage
    assert orig_ple_storage is not None
    ple_rb = model.ple_row_bytes

    c1_entered = threading.Event()
    c1_release = threading.Event()
    c1_exited = threading.Event()
    c2_entered = threading.Event()
    c2_release = threading.Event()
    c3_entered = threading.Event()
    c3_release = threading.Event()
    c3_exited = threading.Event()
    call_idx = 0
    call_lock = threading.Lock()

    class _ControlledPleStorage:
      def lookup_rows_raw_bg(self, rids: np.ndarray) -> np.ndarray:
        nonlocal call_idx
        with call_lock:
          call_idx += 1
          cid = call_idx
        rshape = np.asarray(rids).shape
        if cid == 1:
          c1_entered.set()
          c1_release.wait(timeout=5.0)
          out = np.full((*rshape, ple_rb), 41, dtype=np.uint8)
          c1_exited.set()
          return out
        if cid == 2:
          c2_entered.set()
          c2_release.wait(timeout=5.0)
          return np.full((*rshape, ple_rb), 42, dtype=np.uint8)
        if cid == 3:
          c3_entered.set()
          c3_release.wait(timeout=5.0)
          out = np.full((*rshape, ple_rb), 43, dtype=np.uint8)
          c3_exited.set()
          return out
        return np.full((*rshape, ple_rb), 44, dtype=np.uint8)

    try:
      model.ple_storage = _ControlledPleStorage()  # type: ignore[assignment]
      req = engine.submit(
        [10 + (i % 50) for i in range(160)],
        max_tokens=4,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        seed=1,
        cancel_ev=threading.Event(),
        req_id="ple-race",
      )
      req.slot = 0
      req.prefill_suffix = list(req.prompt_ids)
      req.prefill_offset = 0

      # 1. Chunk 1 (offset=0, marker=41) times out in _take_chunk_ple_prefetch -> must return None
      engine._start_chunk_ple_prefetch(req)
      self.assertTrue(c1_entered.wait(timeout=2.0))
      got_c1 = engine._take_chunk_ple_prefetch(req, expected_len=32)
      self.assertIsNone(got_c1)

      # 2. Start chunk 2 (offset=32, marker=42); let chunk 1 finish while chunk 2 is running
      req.prefill_offset = 32
      engine._start_chunk_ple_prefetch(req)
      self.assertTrue(c2_entered.wait(timeout=2.0))
      c1_release.set()
      self.assertTrue(c1_exited.wait(timeout=2.0))
      c2_release.set()

      got_c2 = engine._take_chunk_ple_prefetch(req, expected_len=32)
      self.assertIsNotNone(got_c2)
      self.assertEqual(got_c2.shape, (1, 32, model.num_ple_heads, ple_rb))
      self.assertTrue(np.all(got_c2 == 42), f"Expected marker 42, got unique={np.unique(got_c2)}")

      # 3. _clear_chunk_ple_prefetch times out on chunk 3 (marker=43), then chunk 4 (marker=44) runs and completes
      #    before chunk 3 finishes -> req.ple_prefetch_job must stay isolated.
      req.prefill_offset = 64
      engine._start_chunk_ple_prefetch(req)
      self.assertTrue(c3_entered.wait(timeout=2.0))
      engine._clear_chunk_ple_prefetch(req)
      self.assertIsNone(req.ple_prefetch_job)

      req.prefill_offset = 96
      engine._start_chunk_ple_prefetch(req)
      got_c4 = engine._take_chunk_ple_prefetch(req, expected_len=32)
      self.assertIsNotNone(got_c4)
      self.assertTrue(np.all(got_c4 == 44), f"Expected marker 44, got unique={np.unique(got_c4)}")

      c3_release.set()
      self.assertTrue(c3_exited.wait(timeout=2.0))
      self.assertIsNone(req.ple_prefetch_job)

      # 4. Offset and expected_len mismatches reject stale prefetch cleanly
      req.prefill_offset = 96
      engine._start_chunk_ple_prefetch(req)
      self.assertIsNone(engine._take_chunk_ple_prefetch(req, expected_len=16))
      engine._start_chunk_ple_prefetch(req)
      req.prefill_offset = 128
      self.assertIsNone(engine._take_chunk_ple_prefetch(req, expected_len=32))
    finally:
      c1_release.set()
      c2_release.set()
      c3_release.set()
      model.ple_storage = orig_ple_storage
      engine.close()
      model.close()
      ple_bin.unlink(missing_ok=True)

  def test_08_speculative_thinking_temperature_cross_boundary(self):
    tok = _build_synthetic_tokenizer(1024)
    tc_id = int(tok.tokenize_segment(THINK_C, allow_special=True)[0])
    to_id = int(tok.tokenize_segment(THINK_O, allow_special=True)[0])

    # Shared synthetic target distribution at pos 1 (immediately after </think>)
    k_out, q_w = 64, 16
    cand_4_ids = np.array([20, 21, 22, 23], dtype=np.int32)
    topi_row_0 = np.arange(k_out, dtype=np.int32) + 300
    topi_row_0[0] = tc_id
    topv_row_0 = np.full((k_out,), -30.0, dtype=np.float32)
    topv_row_0[0] = 12.0

    topi_row_1 = np.arange(k_out, dtype=np.int32) + 400
    topi_row_1[:4] = cand_4_ids
    topv_row_1 = np.full((k_out,), -30.0, dtype=np.float32)
    topv_row_1[:4] = np.array([3.0, 2.5, 2.0, 1.5], dtype=np.float32)

    topi_row_open = topi_row_0.copy()
    topi_row_open[0] = to_id
    topv_row_open = topv_row_0.copy()

    def _ref_4(temp_v: float) -> np.ndarray:
      idx_r, pr_r = _filtered_distribution_from_topk(
        topv_row_1, topi_row_1, temperature=temp_v, top_p=1.0, top_k=20, min_p=0.0,
      )
      out = np.zeros((4,), dtype=np.float64)
      for ii, pp in zip(idx_r.tolist(), pr_r.tolist()):
        if 20 <= ii <= 23:
          out[ii - 20] = pp
      return out

    p_t04 = _ref_4(0.4)
    p_t20 = _ref_4(2.0)
    p_t15 = _ref_4(1.5)
    self.assertGreater(float(np.sum(np.abs(p_t04 - p_t20))), 0.40)

    # 1. CPU host block verification (_verify_dflash2_topk_block): 2.0 -> 0.4 across </think>
    rng = np.random.default_rng(202612081)
    q4 = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    topv_b = np.stack([topv_row_0, topv_row_1, topv_row_1, topv_row_1], axis=0)
    topi_b = np.stack([topi_row_0, topi_row_1, topi_row_1, topi_row_1], axis=0)
    q_ids_b = np.zeros((3, q_w), dtype=np.int32)
    q_probs_b = np.zeros((3, q_w), dtype=np.float32)
    q_ids_b[0, 0], q_probs_b[0, 0] = tc_id, 1.0
    q_ids_b[1, :4], q_probs_b[1, :4] = cand_4_ids, q4.astype(np.float32)
    q_ids_b[2, :4], q_probs_b[2, :4] = cand_4_ids, q4.astype(np.float32)

    cnt_cpu = np.zeros((4,), dtype=np.int64)
    n_cpu = 4000
    for _ in range(n_cpu):
      d_samp = np.array(
        [tc_id, int(rng.choice(cand_4_ids, p=q4)), int(rng.choice(cand_4_ids, p=q4))],
        dtype=np.int32,
      )
      em, _ = _verify_dflash2_topk_block(
        d_samp, topv_b, topi_b, q_ids_b, q_probs_b,
        2.0, 1.0, 20, 0.0, rng,
        alt_temperature=0.4, in_thinking=True, think_close_id=tc_id, think_open_id=to_id,
      )
      self.assertEqual(em[0], tc_id)
      cnt_cpu[em[1] - 20] += 1
    emp_cpu = cnt_cpu / float(n_cpu)
    self.assertLess(float(np.sum(np.abs(emp_cpu - p_t04))), 0.04)
    self.assertGreater(float(np.sum(np.abs(emp_cpu - p_t20))), 0.35)

    # 2. CPU penalized/full-logits block verification: >0 -> 0.0 and 0.0 -> 1.5 across </think>
    full_lg = np.full((4, 1024), -30.0, dtype=np.float32)
    full_lg[0, tc_id] = 12.0
    full_lg[1, 20:24] = np.array([3.0, 2.5, 2.0, 1.5], dtype=np.float32)
    full_lg[2, 20:24] = np.array([3.0, 2.5, 2.0, 1.5], dtype=np.float32)
    full_lg[3, 20:24] = np.array([3.0, 2.5, 2.0, 1.5], dtype=np.float32)
    for _ in range(128):
      d_pen = np.array(
        [tc_id, int(rng.choice(cand_4_ids, p=q4)), int(rng.choice(cand_4_ids, p=q4))],
        dtype=np.int32,
      )
      em_g, _ = _verify_dflash2_penalized_or_full_block(
        d_pen,
        topv_b, topi_b, lambda: full_lg, q_ids_b, q_probs_b,
        1.5, 1.0, 20, 0.0, 1.0, 1.5, {20}, k_out, rng,
        alt_temperature=0.0, in_thinking=True, think_close_id=tc_id, think_open_id=to_id,
      )
      # With presence_penalty=1.5 on token 20, penalized logits at pos 1 are [1.5, 2.5, 2.0, 1.5] -> greedy argmax=21
      self.assertEqual(em_g[:2], [tc_id, 21])

    cnt_0_to_15 = np.zeros((4,), dtype=np.int64)
    for _ in range(n_cpu):
      em_s, _ = _verify_dflash2_penalized_or_full_block(
        np.array([tc_id, 22, 20], dtype=np.int32),
        topv_b, topi_b, lambda: full_lg, None, None,
        0.0, 1.0, 20, 0.0, 1.0, 0.0, set(), k_out, rng,
        alt_temperature=1.5, in_thinking=True, think_close_id=tc_id, think_open_id=to_id,
      )
      cnt_0_to_15[em_s[1] - 20] += 1
    self.assertLess(float(np.sum(np.abs(cnt_0_to_15 / float(n_cpu) - p_t15))), 0.04)

    # 3. CPU tree verification (_verify_dflash2_tree_step) for chain AND branching
    # Tree: 0 -> 1 (</think>) -> {2, 3} sampled without replacement from q4 (branching at node 1)
    tr_par_br = np.array([-1, 0, 1, 1], dtype=np.int32)
    tr_cids_br = np.zeros((3, q_w), dtype=np.int32)
    tr_cprobs_br = np.zeros((3, q_w), dtype=np.float32)
    tr_cids_br[0, 0], tr_cprobs_br[0, 0] = tc_id, 1.0
    tr_cids_br[1, :4], tr_cprobs_br[1, :4] = cand_4_ids, q4.astype(np.float32)
    cnt_tr_br = np.zeros((4,), dtype=np.int64)
    for _ in range(n_cpu):
      ch_br = rng.choice(cand_4_ids, size=2, replace=False, p=q4)
      tr_toks_br = np.array([10, tc_id, int(ch_br[0]), int(ch_br[1])], dtype=np.int32)
      em_tb, _, _, _ = _verify_dflash2_tree_step(
        tr_toks_br, tr_par_br, topv_b, topi_b, lambda: full_lg,
        2.0, 1.0, 20, 0.0, 1.0, 0.0, None, k_out, rng,
        cand_ids=tr_cids_br, cand_probs=tr_cprobs_br,
        alt_temperature=0.4, in_thinking=True, think_close_id=tc_id, think_open_id=to_id,
      )
      self.assertEqual(em_tb[0], tc_id)
      cnt_tr_br[em_tb[1] - 20] += 1
    self.assertLess(float(np.sum(np.abs(cnt_tr_br / float(n_cpu) - p_t04))), 0.04)

    # Re-entering <think>: in_thinking=False, temp=0.0 -> alt_temp=1.5 across <think>
    topv_re = np.stack([topv_row_open, topv_row_1, topv_row_1, topv_row_1], axis=0)
    topi_re = np.stack([topi_row_open, topi_row_1, topi_row_1, topi_row_1], axis=0)
    tr_toks_ch = np.array([10, to_id, 22, 20], dtype=np.int32)
    tr_par_ch = np.array([-1, 0, 1, 2], dtype=np.int32)
    cnt_re = np.zeros((4,), dtype=np.int64)
    for _ in range(n_cpu):
      em_re, _, _, _ = _verify_dflash2_tree_step(
        tr_toks_ch, tr_par_ch, topv_re, topi_re, lambda: full_lg,
        0.0, 1.0, 20, 0.0, 1.0, 0.0, None, k_out, rng,
        alt_temperature=1.5, in_thinking=False, think_close_id=tc_id, think_open_id=to_id,
      )
      self.assertEqual(em_re[0], to_id)
      cnt_re[em_re[1] - 20] += 1
    self.assertLess(float(np.sum(np.abs(cnt_re / float(n_cpu) - p_t15))), 0.04)

    # 4. GPU device_accept kernels (block T_V in {4, 8} + tree T_V in {4, 8} chain & branch + 9-col compat)
    dev = "CUDA"
    b_mc, n_rounds = 2000, 3
    for tv in (4, 8):
      depth = tv - 1
      cand_blk = np.empty((b_mc, tv), dtype=np.int32)
      cand_blk[:, 0] = 99
      cand_blk[:, 1] = tc_id
      cand_blk[:, 2:] = rng.choice(cand_4_ids, size=(b_mc, tv - 2), p=q4).astype(np.int32)
      topv_blk = np.broadcast_to(topv_row_1[None, None, :], (b_mc, tv, k_out)).copy()
      topi_blk = np.broadcast_to(topi_row_1[None, None, :], (b_mc, tv, k_out)).copy()
      topv_blk[:, 0, :] = topv_row_0
      topi_blk[:, 0, :] = topi_row_0
      cids_blk = np.zeros((b_mc, depth, q_w), dtype=np.int32)
      cprobs_blk = np.zeros((b_mc, depth, q_w), dtype=np.float32)
      cids_blk[:, 0, 0], cprobs_blk[:, 0, 0] = tc_id, 1.0
      cids_blk[:, 1:, :4] = cand_4_ids
      cprobs_blk[:, 1:, :4] = 0.25

      cand_t = Tensor(cand_blk, dtype=dtypes.int32, device=dev).realize()
      tv_t = Tensor(topv_blk, device=dev).realize()
      ti_t = Tensor(topi_blk, dtype=dtypes.int32, device=dev).realize()
      ci_t = Tensor(cids_blk, dtype=dtypes.int32, device=dev).realize()
      cp_t = Tensor(cprobs_blk, device=dev).realize()
      pk_b = Tensor.zeros((b_mc, tv + 1), dtype=dtypes.int32, device=dev).realize()
      im_b = Tensor.zeros((b_mc, 4), dtype=dtypes.int32, device=dev).realize()

      # 4a. Block: 2.0 -> 0.4 across </think>
      cnt_gb = np.zeros((4,), dtype=np.int64)
      for rd in range(n_rounds):
        sds = rng.integers(1, (1 << 62), size=b_mc).tolist()
        p_blk = Qwen4TinygradModel._pack_dflash2_accept_params(
          [0] * b_mc, [10 + rd * 8] * b_mc,
          [2.0] * b_mc, [1.0] * b_mc, [0.0] * b_mc, [20] * b_mc, sds, [1] * b_mc,
          padded_alt_temps=[0.4] * b_mc, padded_in_thinking=[1] * b_mc,
          padded_think_close_ids=[tc_id] * b_mc, padded_think_open_ids=[to_id] * b_mc,
        )
        pk_b, im_b = cuda_dflash2_accept_block(
          cand_t, tv_t, ti_t, ci_t, cp_t, Tensor(p_blk, dtype=dtypes.int32, device=dev).realize(), pk_b, im_b,
        )
        Tensor.realize(pk_b, im_b)
        arr = pk_b.numpy()
        self.assertTrue(np.all(arr[:, 1] == tc_id))
        cnt_gb += np.bincount(arr[:, 2] - 20, minlength=4)[:4]
      emp_gb = cnt_gb / float(b_mc * n_rounds)
      self.assertLess(float(np.sum(np.abs(emp_gb - p_t04))), 0.04, f"GPU block tv={tv} 2.0->0.4 L1 mismatch")
      self.assertGreater(float(np.sum(np.abs(emp_gb - p_t20))), 0.35)

      # 4b. Block: >0 -> 0.0 (deterministic argmax=20) and 0.0 -> 1.5 (has_q=0) + 9-col backward compat
      p_g0 = Qwen4TinygradModel._pack_dflash2_accept_params(
        [0] * b_mc, [10] * b_mc, [1.5] * b_mc, [1.0] * b_mc, [0.0] * b_mc, [20] * b_mc,
        rng.integers(1, (1 << 62), size=b_mc).tolist(), [1] * b_mc,
        padded_alt_temps=[0.0] * b_mc, padded_in_thinking=[1] * b_mc,
        padded_think_close_ids=[tc_id] * b_mc, padded_think_open_ids=[to_id] * b_mc,
      )
      pk_b, im_b = cuda_dflash2_accept_block(
        cand_t, tv_t, ti_t, ci_t, cp_t, Tensor(p_g0, dtype=dtypes.int32, device=dev).realize(), pk_b, im_b,
      )
      Tensor.realize(pk_b)
      arr_g0 = pk_b.numpy()
      self.assertTrue(np.all(arr_g0[:, 1] == tc_id))
      self.assertTrue(np.all(arr_g0[:, 2] == 20))

      cnt_0_15 = np.zeros((4,), dtype=np.int64)
      for rd in range(n_rounds):
        p_015 = Qwen4TinygradModel._pack_dflash2_accept_params(
          [0] * b_mc, [50 + rd * 8] * b_mc, [0.0] * b_mc, [1.0] * b_mc, [0.0] * b_mc, [20] * b_mc,
          rng.integers(1, (1 << 62), size=b_mc).tolist(), [0] * b_mc,
          padded_alt_temps=[1.5] * b_mc, padded_in_thinking=[1] * b_mc,
          padded_think_close_ids=[tc_id] * b_mc, padded_think_open_ids=[to_id] * b_mc,
        )
        pk_b, im_b = cuda_dflash2_accept_block(
          cand_t, tv_t, ti_t, ci_t, cp_t, Tensor(p_015, dtype=dtypes.int32, device=dev).realize(), pk_b, im_b,
        )
        Tensor.realize(pk_b)
        arr_015 = pk_b.numpy()
        self.assertTrue(np.all(arr_015[:, 1] == tc_id))
        cnt_0_15 += np.bincount(arr_015[:, 2] - 20, minlength=4)[:4]
      self.assertLess(float(np.sum(np.abs(cnt_0_15 / float(b_mc * n_rounds) - p_t15))), 0.04)

      # 9-col backward compatibility smoke check on block
      pk_b9, im_b9 = cuda_dflash2_accept_block(
        cand_t, tv_t, ti_t, ci_t, cp_t,
        Tensor(p_g0[:, :9].copy(), dtype=dtypes.int32, device=dev).realize(), pk_b, im_b,
      )
      Tensor.realize(pk_b9, im_b9)
      self.assertEqual(int(pk_b9.numpy()[0, 1]), tc_id)

      # 4c. Tree (is_chain AND branching) with T_V in {4, 8}
      tmeta_chain = np.zeros((b_mc, tv, 4), dtype=np.int32)
      for t_i in range(tv):
        tmeta_chain[:, t_i, 0] = t_i - 1
      tt_chain = np.empty((b_mc, tv), dtype=np.int32)
      tt_chain[:, 0] = 99
      tt_chain[:, 1] = tc_id
      tt_chain[:, 2:] = rng.choice(cand_4_ids, size=(b_mc, tv - 2), p=q4).astype(np.int32)

      tmeta_br = np.zeros((b_mc, tv, 4), dtype=np.int32)
      tmeta_br[:, 0, 0] = -1
      tmeta_br[:, 1, 0] = 0
      tmeta_br[:, 2, 0] = 1
      tmeta_br[:, 3, 0] = 1
      for t_i in range(4, tv):
        tmeta_br[:, t_i, 0] = t_i - 1
      tt_br = np.empty((b_mc, tv), dtype=np.int32)
      tt_br[:, 0] = 99
      tt_br[:, 1] = tc_id
      for r_i in range(b_mc):
        tt_br[r_i, 2:4] = rng.choice(cand_4_ids, size=2, replace=False, p=q4).astype(np.int32)
      if tv > 4:
        tt_br[:, 4:] = rng.choice(cand_4_ids, size=(b_mc, tv - 4), p=q4).astype(np.int32)

      pk_tr = Tensor.zeros((b_mc, tv + 3), dtype=dtypes.int32, device=dev).realize()
      cm_tr = Tensor.zeros((b_mc, 4), dtype=dtypes.int32, device=dev).realize()
      im_tr = Tensor.zeros((b_mc, 4), dtype=dtypes.int32, device=dev).realize()

      for tag, tt_arr, tm_arr in (("chain", tt_chain, tmeta_chain), ("branch", tt_br, tmeta_br)):
        tt_t = Tensor(tt_arr, dtype=dtypes.int32, device=dev).realize()
        tm_t = Tensor(tm_arr, dtype=dtypes.int32, device=dev).realize()
        cnt_gt = np.zeros((4,), dtype=np.int64)
        for rd in range(n_rounds):
          p_tr = Qwen4TinygradModel._pack_dflash2_accept_params(
            [0] * b_mc, [100 + rd * 8] * b_mc, [2.0] * b_mc, [1.0] * b_mc, [0.0] * b_mc, [20] * b_mc,
            rng.integers(1, (1 << 62), size=b_mc).tolist(), [1] * b_mc,
            padded_alt_temps=[0.4] * b_mc, padded_in_thinking=[1] * b_mc,
            padded_think_close_ids=[tc_id] * b_mc, padded_think_open_ids=[to_id] * b_mc,
          )
          pk_tr, cm_tr, im_tr = cuda_dflash2_accept_tree(
            tt_t, tm_t, tv_t, ti_t, ci_t, cp_t, Tensor(p_tr, dtype=dtypes.int32, device=dev).realize(),
            pk_tr, cm_tr, im_tr,
          )
          Tensor.realize(pk_tr, cm_tr, im_tr)
          arr_t = pk_tr.numpy()
          self.assertTrue(np.all(arr_t[:, 3] == tc_id))
          cnt_gt += np.bincount(arr_t[:, 4] - 20, minlength=4)[:4]
        emp_gt = cnt_gt / float(b_mc * n_rounds)
        self.assertLess(float(np.sum(np.abs(emp_gt - p_t04))), 0.04, f"GPU tree {tag} tv={tv} mismatch")
        self.assertGreater(float(np.sum(np.abs(emp_gt - p_t20))), 0.35)

        # Also check 0.0 -> 1.5 (has_q=0) on tree branch & chain
        cnt_gt0 = np.zeros((4,), dtype=np.int64)
        for rd in range(n_rounds):
          p_tr0 = Qwen4TinygradModel._pack_dflash2_accept_params(
            [0] * b_mc, [200 + rd * 8] * b_mc, [0.0] * b_mc, [1.0] * b_mc, [0.0] * b_mc, [20] * b_mc,
            rng.integers(1, (1 << 62), size=b_mc).tolist(), [0] * b_mc,
            padded_alt_temps=[1.5] * b_mc, padded_in_thinking=[1] * b_mc,
            padded_think_close_ids=[tc_id] * b_mc, padded_think_open_ids=[to_id] * b_mc,
          )
          pk_tr, cm_tr, im_tr = cuda_dflash2_accept_tree(
            tt_t, tm_t, tv_t, ti_t, ci_t, cp_t, Tensor(p_tr0, dtype=dtypes.int32, device=dev).realize(),
            pk_tr, cm_tr, im_tr,
          )
          Tensor.realize(pk_tr)
          arr_t0 = pk_tr.numpy()
          self.assertTrue(np.all(arr_t0[:, 3] == tc_id))
          cnt_gt0 += np.bincount(arr_t0[:, 4] - 20, minlength=4)[:4]
        self.assertLess(float(np.sum(np.abs(cnt_gt0 / float(b_mc * n_rounds) - p_t15))), 0.04)

    # 5. Real Qwen4ServerEngine scheduler passes alt_temperature / boundaries on step 1 and flips after </think>
    recorded_params: list[dict] = []

    class _FakeDrafter:
      block_size = 8
      max_batch = 2

      def __init__(self):
        self.ring_end = [0, 0]

      def reset_slot(self, _slot: int) -> None:
        pass

    class _FakeModel:
      def __init__(self):
        self.cfg = type("Cfg", (), {"max_context": 256, "vocab_size": 1024})()
        self.batch_size = 2
        self.prefill_chunk_size = 32
        self.kv_format = "fp16"
        self.use_device_accept = True
        self.device = "CUDA"
        self.vision = None
        self.mtp = None
        self.mtp_k = 0
        self.t_v = 8
        self.dflash2 = _FakeDrafter()
        self.dflash2.ring_end = [0, 0]
        self.ple_storage = None
        self.ple_meta = None
        self.seq_positions = [0, 0]
        self.token_histories = [[], []]
        self._mtp_active_slots = [False, False]
        self._dflash2_active_slots = [False, False]
        self._mtp_slots = [0, 0]
        self._mtp_prev_emitted_slots = [[], []]
        self._slot_rope_dirty = [False, False]
        self._step_i = 0

      def reset(self, batch_size: int) -> None:
        self.batch_size = batch_size

      def _sync_cuda_safe(self) -> None:
        pass

      def _reset_slot_rope(self, _slot: int) -> None:
        pass

      def prefill_slot(self, slot: int, prompt_ids: list[int], **_kw) -> Tensor:
        self.seq_positions[slot] = len(prompt_ids)
        self.dflash2.ring_end[slot] = len(prompt_ids)
        logits = np.full((1024,), -20.0, dtype=np.float32)
        logits[42] = 20.0
        return Tensor(logits)

      def dflash2_decode_step(self, slot: int, _pending_tok: int, *, cur_tv: int = 8, params=None, **_kw):
        recorded_params.append(dict(params or {}))
        self._step_i += 1
        if self._step_i == 1:
          em = [tc_id, 43]
        else:
          em = [44, 45]
        self.seq_positions[slot] += len(em)
        self.dflash2.ring_end[slot] = self.seq_positions[slot]
        return em, len(em) - 1, {"step_s": 0.001}

    fake_m = _FakeModel()
    eng_sched = Qwen4ServerEngine(
      fake_m,  # type: ignore[arg-type]
      tok,
      model_alias="qwen4-sched-thinktemp",
      max_batch=2,
      use_mtp=False,
      use_dflash2=True,
      dflash2_tree=True,
      default_reasoning_effort="high",
      default_temperature=0.6,
      default_thinking_temperature=0.9,
      max_checkpoints=0,
      max_checkpoint_gb=0.0,
    )
    try:
      req_s = eng_sched.submit(
        [10, 11],
        max_tokens=5,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        seed=7,
        cancel_ev=threading.Event(),
        req_id="sched-tt",
        expect_think=True,
      )
      eng_sched._admit_and_prefill_tick()
      self.assertIn(0, eng_sched._active)
      self.assertTrue(req_s.in_thinking)
      eng_sched._step_active()
      self.assertFalse(req_s.in_thinking)
      eng_sched._step_active()
      self.assertEqual(len(recorded_params), 2)
      self.assertAlmostEqual(recorded_params[0]["temperature"], 0.9)
      self.assertAlmostEqual(recorded_params[0]["alt_temperature"], 0.6)
      self.assertTrue(recorded_params[0]["in_thinking"])
      self.assertEqual(recorded_params[0]["think_close_id"], tc_id)
      self.assertEqual(recorded_params[0]["think_open_id"], to_id)
      self.assertAlmostEqual(recorded_params[1]["temperature"], 0.6)
      self.assertAlmostEqual(recorded_params[1]["alt_temperature"], 0.9)
      self.assertFalse(recorded_params[1]["in_thinking"])
    finally:
      eng_sched.close()

    # 5b. MTP mid-step </think> temperature switch (top-K and full-logits/penalized branches)
    class _FakeMtpRunner:
      top_k_out = k_out

      def __init__(self, d1_tok: int):
        self.d1_tok = d1_tok
        self.topv_arr = np.stack([topv_row_0, topv_row_1, topv_row_1], axis=0)[None, :, :]
        self.topi_arr = np.stack([topi_row_0, topi_row_1, topi_row_1], axis=0)[None, :, :]

      def step(self, *_a, **_kw):
        cand_m = np.array([[99, tc_id, self.d1_tok]], dtype=np.int32)
        return cand_m, self.topv_arr, self.topi_arr, {"step_s": 0.001}

      def read_vlogits(self) -> np.ndarray:
        return full_lg[:3][None, :, :]

    mtp_stub = object.__new__(Qwen4TinygradModel)
    mtp_stub.batch_size = 1
    mtp_stub.mtp = object()
    mtp_stub.mtp_k = 2
    mtp_stub.t_v = 3
    mtp_stub.cfg = type("Cfg", (), {"max_context": 256, "vocab_size": 1024})()
    mtp_stub.mtp_v_hyper_x_slots = object()
    mtp_stub._mtp_active_slots = [True]
    mtp_stub.seq_positions = [10]
    mtp_stub.seq_pos = 10
    mtp_stub.token_histories = [[]]
    mtp_stub._mtp_slots = [0]
    mtp_stub._mtp_base_positions = [10]
    mtp_stub._mtp_prev_emitted_slots = [[0]]
    mtp_stub._slot_mtp_synced_pos = [-1]
    mtp_stub.flush_pending_gdn_commit = lambda **_kw: None  # type: ignore[method-assign]
    mtp_runner = _FakeMtpRunner(22)
    mtp_stub._ensure_batch_mtp_runner = lambda _b: (mtp_runner, None, None, None)  # type: ignore[method-assign]

    # Top-K branch: 1.5 -> 0.0 across </think> must deterministically emit argmax=20 at pos 1
    for _ in range(32):
      mtp_stub.seq_positions[0] = 10
      em_m, _, _ = mtp_stub.mtp_decode_batch_step(
        [0],
        params_by_slot={0: {
          "temperature": 1.5, "alt_temperature": 0.0, "in_thinking": True,
          "think_close_id": tc_id, "think_open_id": to_id, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "rng": rng,
        }},
      )
      self.assertEqual(em_m[0][:2], [tc_id, 20])

    # Full-logits/penalized branch: 1.5 -> 0.0 with presence_penalty=1.5 on {20} emits penalized argmax=21
    for _ in range(32):
      mtp_stub.seq_positions[0] = 10
      em_mp, _, _ = mtp_stub.mtp_decode_batch_step(
        [0],
        params_by_slot={0: {
          "temperature": 1.5, "alt_temperature": 0.0, "in_thinking": True,
          "think_close_id": tc_id, "think_open_id": to_id, "top_p": 1.0, "top_k": 20, "min_p": 0.0,
          "repetition_penalty": 1.0, "presence_penalty": 1.5, "seen_tokens": {20}, "rng": rng,
        }},
      )
      self.assertEqual(em_mp[0][:2], [tc_id, 21])

    # Top-K & full-logits branches: 2.0 -> 0.4 across </think> must match p_t04 over 4,000 draws
    for label, topk_val in (("topk", 20), ("full", 0)):
      cnt_mtp = np.zeros((4,), dtype=np.int64)
      n_mtp = 4000
      for _ in range(n_mtp):
        mtp_stub.seq_positions[0] = 10
        em_ms, _, _ = mtp_stub.mtp_decode_batch_step(
          [0],
          params_by_slot={0: {
            "temperature": 2.0, "alt_temperature": 0.4, "in_thinking": True,
            "think_close_id": tc_id, "think_open_id": to_id, "top_p": 1.0, "top_k": topk_val, "min_p": 0.0, "rng": rng,
          }},
        )
        self.assertEqual(em_ms[0][0], tc_id)
        cnt_mtp[em_ms[0][1] - 20] += 1
      emp_mtp = cnt_mtp / float(n_mtp)
      self.assertLess(float(np.sum(np.abs(emp_mtp - p_t04))), 0.04, f"MTP {label} L1 mismatch")
      self.assertGreater(float(np.sum(np.abs(emp_mtp - p_t20))), 0.35)

    # 6. End-to-end synthetic 4L DFlash2 tree + MTP with thinking_temperature=0.9 & temperature=0.6
    model_4l, ple_4l = _build_synthetic_4l(seed=2082, max_context=256, prefill_chunk=32, with_mtp=False)
    df_dir = Path(__file__).resolve().parent / ".test_scratch" / "synth_df2_thinktemp_test"
    if df_dir.exists():
      shutil.rmtree(df_dir)
    _make_synth_dflash2_dir(
      df_dir, np.random.default_rng(202612082), n_layers=2, hidden_size=2048, inter_size=6144,
      vocab_size=model_4l.cfg.vocab_size, target_layer_ids=[0, 1, 2], sliding_window=64, is_causal=True,
    )
    model_4l.attach_dflash2(df_dir, weight_fmt="mxfp8")
    eng_4l = Qwen4ServerEngine(
      model_4l,
      tok,
      model_alias="qwen4-4l-df2-tt",
      max_batch=2,
      use_mtp=False,
      use_dflash2=True,
      dflash2_tree=True,
      ple_bin_path=ple_4l,
      default_reasoning_effort="high",
      default_temperature=0.6,
      default_thinking_temperature=0.9,
      max_checkpoints=0,
      max_checkpoint_gb=0.0,
    )
    srv_4l = None
    srv_t = None
    try:
      eng_4l.warmup()
      eng_4l.start()
      srv_4l = create_http_server("127.0.0.1", 0, eng_4l)
      port_4l = int(srv_4l.server_address[1])
      srv_t = threading.Thread(target=srv_4l.serve_forever, daemon=True)
      srv_t.start()
      st, resp = _http_json(port_4l, "POST", "/v1/chat/completions", {
        "model": "qwen4-4l-df2-tt",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 12,
        "temperature": 0.6,
        "thinking_temperature": 0.9,
        "seed": 11,
      })
      self.assertEqual(st, 200)
      self.assertGreater(resp["timings"]["dflash2_steps"], 0)
    finally:
      if srv_4l is not None:
        srv_4l.shutdown()
        srv_4l.server_close()
      if srv_t is not None:
        srv_t.join(timeout=5.0)
      eng_4l.close()
      model_4l.close()
      ple_4l.unlink(missing_ok=True)
      if df_dir.exists():
        shutil.rmtree(df_dir, ignore_errors=True)

  def test_09_worker_fatal_error_triggers_nonzero_exit(self):
    tok = _build_synthetic_tokenizer(1024)
    model, ple_bin = _build_synthetic_4l(seed=2091, max_context=256, prefill_chunk=32, with_mtp=False)
    engine = Qwen4ServerEngine(
      model,
      tok,
      model_alias="qwen4-synth-fatal",
      max_batch=2,
      use_mtp=False,
      use_dflash2=False,
      ple_bin_path=ple_bin,
      max_checkpoints=0,
      max_checkpoint_gb=0.0,
    )
    srv = None
    orig_ple = model.ple_storage
    pf_release = threading.Event()
    boom_gate = threading.Event()
    try:
      # 1. Fatal error during active + prefilling + pending requests triggers serve_http_until_exit -> 1
      req_act = engine.submit(
        [10, 11], max_tokens=4, temperature=0.0, top_p=1.0, top_k=1, min_p=0.0,
        repetition_penalty=1.0, presence_penalty=0.0, seed=1, cancel_ev=threading.Event(), req_id="f-act",
      )
      req_pf = engine.submit(
        [12, 13], max_tokens=4, temperature=0.0, top_p=1.0, top_k=1, min_p=0.0,
        repetition_penalty=1.0, presence_penalty=0.0, seed=2, cancel_ev=threading.Event(), req_id="f-pf",
      )
      req_pend = engine.submit(
        [14, 15], max_tokens=4, temperature=0.0, top_p=1.0, top_k=1, min_p=0.0,
        repetition_penalty=1.0, presence_penalty=0.0, seed=3, cancel_ev=threading.Event(), req_id="f-pend",
      )

      pf_entered = threading.Event()

      class _SlowPle:
        def lookup_rows_raw_bg(self, rids: np.ndarray) -> np.ndarray:
          pf_entered.set()
          pf_release.wait(timeout=5.0)
          return np.zeros((*np.asarray(rids).shape, model.ple_row_bytes), dtype=np.uint8)

      model.ple_storage = _SlowPle()  # type: ignore[assignment]
      req_pf.slot = 1
      req_pf.prefill_suffix = [12, 13, 14, 15]
      req_pf.prefill_offset = 0
      engine._start_chunk_ple_prefetch(req_pf)
      self.assertTrue(pf_entered.wait(timeout=2.0))

      with engine._cond:
        engine._pending.clear()
        req_act.slot = 0
        engine._active[0] = req_act
        engine._prefilling_req = req_pf
        engine._pending.append(req_pend)

      def _boom() -> None:
        boom_gate.wait(timeout=5.0)
        raise RuntimeError("simulated GPU fault")

      engine._step_active = _boom  # type: ignore[method-assign]
      engine._admit_and_prefill_tick = lambda: None  # type: ignore[method-assign]
      engine.start()
      srv = create_http_server("127.0.0.1", 0, engine)

      close_called = threading.Event()
      rc_box: list[int] = []

      def _run_http() -> None:
        with mock.patch("sys.stderr", new=io.StringIO()):
          rc_box.append(
            serve_http_until_exit(
              srv, engine, install_signals=False, close_model=close_called.set, close_model_timeout_s=2.0,
            )
          )

      http_thread = threading.Thread(target=_run_http, daemon=True)
      http_thread.start()
      self.assertTrue(srv.serving_started.wait(timeout=3.0))
      boom_gate.set()
      pf_release.set()

      http_thread.join(timeout=5.0)
      self.assertFalse(http_thread.is_alive(), "serve_http_until_exit did not exit promptly after worker fatal")
      self.assertEqual(rc_box, [1])
      self.assertTrue(close_called.is_set())
      self.assertIn("RuntimeError: simulated GPU fault", engine.worker_error or "")
      self.assertIsNone(req_pf.ple_prefetch_job)
      for r_chk in (req_act, req_pf, req_pend):
        kind, payload = r_chk.out_q.get(timeout=2.0)
        self.assertEqual(kind, "error")
        self.assertIn("Worker fatal error: RuntimeError: simulated GPU fault", str(payload))
      model.ple_storage = orig_ple

      # 2. Pre-crashed worker: /health returns 503 when callback isn't installed,
      #    and serve_http_until_exit immediately exits with 1 when attached.
      eng2 = Qwen4ServerEngine(
        model, tok, model_alias="qwen4-synth-fatal2", max_batch=1,
        use_mtp=False, use_dflash2=False, ple_bin_path=ple_bin, max_checkpoints=0, max_checkpoint_gb=0.0,
      )
      eng2._admit_and_prefill_tick = lambda: (_ for _ in ()).throw(RuntimeError("early fatal"))  # type: ignore[method-assign]
      srv2 = create_http_server("127.0.0.1", 0, eng2)
      port2 = int(srv2.server_address[1])
      srv2_t = threading.Thread(target=srv2.serve_forever, daemon=True)
      srv2_t.start()
      try:
        self.assertTrue(srv2.serving_started.wait(timeout=3.0))
        eng2.start()
        eng2.submit(
          [10, 11], max_tokens=2, temperature=0.0, top_p=1.0, top_k=1, min_p=0.0,
          repetition_penalty=1.0, presence_penalty=0.0, seed=1, cancel_ev=threading.Event(), req_id="f-early",
        )
        deadline = time.monotonic() + 3.0
        while eng2.worker_alive and time.monotonic() < deadline:
          time.sleep(0.02)
        self.assertFalse(eng2.worker_alive)
        st_h, health = _http_json(port2, "GET", "/health")
        self.assertEqual(st_h, 503)
        self.assertEqual(health["status"], "error")
        self.assertFalse(health["worker_alive"])
        srv2.shutdown()
        srv2_t.join(timeout=3.0)
        with mock.patch("sys.stderr", new=io.StringIO()):
          rc2 = serve_http_until_exit(srv2, eng2, install_signals=False)
        self.assertEqual(rc2, 1)
      finally:
        srv2.server_close()
        eng2.close()

      # 3. Clean shutdown returns 0
      eng3 = Qwen4ServerEngine(
        model, tok, model_alias="qwen4-synth-clean", max_batch=1,
        use_mtp=False, use_dflash2=False, ple_bin_path=ple_bin, max_checkpoints=0, max_checkpoint_gb=0.0,
      )
      eng3.start()
      srv3 = create_http_server("127.0.0.1", 0, eng3)
      rc3_box: list[int] = []

      def _run_clean() -> None:
        rc3_box.append(serve_http_until_exit(srv3, eng3, install_signals=False))

      t_clean = threading.Thread(target=_run_clean, daemon=True)
      t_clean.start()
      self.assertTrue(srv3.serving_started.wait(timeout=3.0))
      srv3.shutdown()
      t_clean.join(timeout=3.0)
      self.assertFalse(t_clean.is_alive())
      self.assertEqual(rc3_box, [0])
    finally:
      boom_gate.set()
      pf_release.set()
      model.ple_storage = orig_ple
      if srv is not None:
        srv.server_close()
      engine.close()
      model.close()
      ple_bin.unlink(missing_ok=True)

  def test_10_min_p_one_and_prefix_cache_default_cap(self):
    import math

    logits = np.array([math.log(0.8), math.log(0.2)], dtype=np.float32)
    idx_f, probs_f = _filtered_distribution(logits, temperature=1.0, top_p=1.0, top_k=0, min_p=1.0)
    self.assertEqual(idx_f.tolist(), [0])
    self.assertAlmostEqual(float(probs_f[0]), 1.0, places=6)

    top_v = np.array([math.log(0.8), math.log(0.2)], dtype=np.float32)
    top_i = np.array([10, 20], dtype=np.int32)
    idx_tk, probs_tk = _filtered_distribution_from_topk(top_v, top_i, temperature=1.0, top_p=1.0, top_k=2, min_p=1.0)
    self.assertEqual(idx_tk.tolist(), [10])
    self.assertAlmostEqual(float(probs_tk[0]), 1.0, places=6)

    l_i, l_p = _filtered_lists_from_topk(top_v, top_i, temperature=1.0, top_p=1.0, top_k=2, min_p=1.0)
    self.assertEqual(l_i, [10])
    self.assertAlmostEqual(l_p[0], 1.0, places=6)

    lib = _load_ple_fast_lib()
    c_ids = np.empty((2,), dtype=np.int64)
    c_probs = np.empty((2,), dtype=np.float64)
    n_c = int(lib.q4_filtered_topk_probs(
      top_v.ctypes.data, top_i.ctypes.data, 2,
      1.0, 1.0, 1.0, c_ids.ctypes.data, c_probs.ctypes.data,
    ))
    self.assertEqual(n_c, 1)
    self.assertEqual(int(c_ids[0]), 10)

    # Exact tie keeps both tokens even at min_p=1.0
    tie_v = np.array([1.0, 1.0], dtype=np.float32)
    tie_l_i, tie_l_p = _filtered_lists_from_topk(tie_v, top_i, temperature=1.0, top_p=1.0, top_k=2, min_p=1.0)
    self.assertEqual(tie_l_i, [10, 20])
    self.assertAlmostEqual(sum(tie_l_p), 1.0, places=6)

    # Default prefix cache cap raised to 6 GiB (covers 256K FP16 KV + DFlash2 ~5.23 GiB)
    self.assertEqual(PrefixCheckpointCache(max_checkpoints=1).max_bytes, 6 * 1024**3)
    self.assertEqual(RadixPrefixCache(max_checkpoints=1).max_bytes, 6 * 1024**3)
    ssd_dir = Path(__file__).resolve().parent / ".test_scratch" / "test_server_ssd_cap"
    shutil.rmtree(ssd_dir, ignore_errors=True)
    pc_ssd = PrefixCheckpointCache(max_checkpoints=4, max_bytes=4 * 1024**3, ssd_dir=ssd_dir, ssd_max_bytes=8 * 1024**3)
    try:
      self.assertEqual(pc_ssd.capture_limit_bytes, 12 * 1024**3)
    finally:
      pc_ssd.close()
      shutil.rmtree(ssd_dir, ignore_errors=True)

  def test_11_dflash2_tree_adaptive_tv_thresholds(self):
    tok = _build_synthetic_tokenizer(1024)
    seen_b1: list[int] = []
    seen_batch: list[tuple[int, int]] = []
    next_acc_b1 = [0]
    next_acc_batch = [0]

    class _FakeDf2:
      block_size = 8
      max_batch = 4

      def __init__(self):
        self.ring_end = [0, 0, 0, 0]

      def reset_slot(self, _slot: int) -> None:
        pass

    class _FakeTreeModel:
      def __init__(self):
        self.cfg = type("Cfg", (), {"max_context": 256, "vocab_size": 1024})()
        self.batch_size = 4
        self.prefill_chunk_size = 32
        self.kv_format = "fp16"
        self.use_device_accept = True
        self.device = "CUDA"
        self.vision = None
        self.mtp = None
        self.mtp_k = 0
        self.t_v = 8
        self.dflash2 = _FakeDf2()
        self.ple_storage = None
        self.ple_meta = None
        self.seq_positions = [0, 0, 0, 0]
        self.token_histories = [[], [], [], []]
        self._mtp_active_slots = [False, False, False, False]
        self._dflash2_active_slots = [False, False, False, False]
        self._mtp_slots = [0, 0, 0, 0]
        self._mtp_prev_emitted_slots = [[], [], [], []]
        self._slot_rope_dirty = [False, False, False, False]

      def reset(self, batch_size: int) -> None:
        self.batch_size = batch_size

      def _sync_cuda_safe(self) -> None:
        pass

      def _reset_slot_rope(self, _slot: int) -> None:
        pass

      def prefill_slot(self, slot: int, prompt_ids: list[int], **_kw) -> Tensor:
        self.seq_positions[slot] = len(prompt_ids)
        self.dflash2.ring_end[slot] = len(prompt_ids)
        lg = np.full((1024,), -20.0, dtype=np.float32)
        lg[42] = 20.0
        return Tensor(lg)

      def prefill_slot_one_chunk(self, slot: int, prompt_ids: list[int], _offset: int, **_kw):
        return len(prompt_ids), self.prefill_slot(slot, prompt_ids)

      def dflash2_decode_step(self, slot: int, _pending_tok: int, *, cur_tv: int = 8, **_kw):
        seen_b1.append(cur_tv)
        n_acc = min(next_acc_b1[0], cur_tv - 1)
        em = [50] * (n_acc + 1)
        self.seq_positions[slot] += len(em)
        self.dflash2.ring_end[slot] = self.seq_positions[slot]
        return em, n_acc, {"step_s": 0.001}

      def dflash2_decode_batch_step(self, slots: list[int], _pending: list[int], *, cur_tv: int = 4, **_kw):
        seen_batch.append((len(slots), cur_tv))
        n_acc = min(next_acc_batch[0], cur_tv - 1)
        em_map = {s: [50] * (n_acc + 1) for s in slots}
        acc_map = {s: n_acc for s in slots}
        for s in slots:
          self.seq_positions[s] += n_acc + 1
          self.dflash2.ring_end[s] = self.seq_positions[s]
        return em_map, acc_map, {"step_s": 0.001}

    fake_m = _FakeTreeModel()
    eng = Qwen4ServerEngine(
      fake_m,  # type: ignore[arg-type]
      tok,
      model_alias="qwen4-adaptive-tv",
      max_batch=4,
      use_mtp=False,
      use_dflash2=True,
      dflash2_adaptive_tv=True,
      dflash2_tree=True,
      max_checkpoints=0,
      max_checkpoint_gb=0.0,
    )
    try:
      def _sub(rid: str):
        return eng.submit(
          [10, 11], max_tokens=64, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0,
          repetition_penalty=1.0, presence_penalty=0.0, seed=1,
          cancel_ev=threading.Event(), req_id=rid, expect_think=False,
        )

      # 1. B=1 Tree {4, 8}: starts at 8, demotes when ema < 1.50 (step>=2), promotes on ema >= 1.80 or n_acc == 3
      r0 = _sub("tv-b1")
      eng._admit_and_prefill_tick()
      r0.dflash2_ema_acc = 2.10
      next_acc_b1[0] = 0
      eng._step_active()  # ema -> 1.365 on step 1 (<2 stays 8)
      self.assertEqual(r0.dflash2_tv, 8)
      eng._step_active()  # ema -> 0.887 < 1.50 -> demotes to 4
      self.assertEqual(r0.dflash2_tv, 4)
      next_acc_b1[0] = 2
      eng._step_active()  # ema -> 1.277 (< 1.80 stays 4)
      self.assertEqual(r0.dflash2_tv, 4)
      eng._step_active()  # ema -> 1.530 (< 1.80 stays 4)
      self.assertEqual(r0.dflash2_tv, 4)
      next_acc_b1[0] = 3
      eng._step_active()  # n_acc == 3 triggers instant promotion to 8 and floors ema >= 2.20
      self.assertEqual(r0.dflash2_tv, 8)
      self.assertGreaterEqual(r0.dflash2_ema_acc, 2.20)
      self.assertEqual(seen_b1, [8, 8, 4, 4, 4])
      eng._finish_req(r0, "stop")

      # 2. B=2 Tree {4, 8}: promotes at >= 2.50, hysteresis stays 8 at [2.20, 2.50), demotes < 2.20
      r1, r2 = _sub("tv-b2-a"), _sub("tv-b2-b")
      eng._admit_and_prefill_tick()
      eng._admit_and_prefill_tick()
      self.assertEqual(len(eng._active), 2)
      eng._df2_batch_tv[2] = 4
      eng._df2_batch_ema_acc[2] = 2.40
      next_acc_batch[0] = 3  # ema -> 0.75*2.4 + 0.25*3 = 2.55 >= 2.50 -> promote 8
      eng._step_active()
      self.assertEqual(eng._df2_batch_tv[2], 8)
      next_acc_batch[0] = 2  # ema -> 0.75*2.55 + 0.25*2 = 2.4125 (>= 2.20 stays 8)
      eng._step_active()
      self.assertEqual(eng._df2_batch_tv[2], 8)
      next_acc_batch[0] = 1  # ema -> 0.75*2.4125 + 0.25*1 = 2.059 < 2.20 -> demote 4
      eng._step_active()
      self.assertEqual(eng._df2_batch_tv[2], 4)

      # 3. B=3 Tree {4, 8}: promotes at >= 2.75, demotes < 2.45
      r3 = _sub("tv-b3-c")
      eng._admit_and_prefill_tick()
      self.assertEqual(len(eng._active), 3)
      b3_key = 3
      eng._df2_batch_tv[b3_key] = 4
      eng._df2_batch_ema_acc[b3_key] = 2.70
      next_acc_batch[0] = 3  # ema -> 0.75*2.7 + 0.25*3 = 2.775 >= 2.75 -> promote 8
      eng._step_active()
      self.assertEqual(eng._df2_batch_tv[b3_key], 8)
      next_acc_batch[0] = 2  # ema -> 2.581 (>= 2.45 stays 8)
      eng._step_active()
      self.assertEqual(eng._df2_batch_tv[b3_key], 8)
      next_acc_batch[0] = 1  # ema -> 0.75*2.581 + 0.25*1 = 2.186 < 2.45 -> demote 4
      eng._step_active()
      self.assertEqual(eng._df2_batch_tv[b3_key], 4)
      self.assertIn((2, 8), seen_batch)
      self.assertIn((3, 8), seen_batch)
    finally:
      eng.close()

  def test_12_thinking_token_budget_all_paths(self):
    tok = _build_synthetic_tokenizer(1024)
    think_close_id = tok.tokenize_segment(THINK_C, allow_special=True)[0]
    eot_id = tok.eot_id

    # 1. Unit validation of _validate_thinking_budget
    self.assertIsNone(_validate_thinking_budget(None))
    self.assertIsNone(_validate_thinking_budget(-1))
    self.assertEqual(_validate_thinking_budget(0), 0)
    self.assertEqual(_validate_thinking_budget(4096), 4096)
    for bad in (-2, True, False, 1.5, "fast"):
      with self.assertRaises(ValueError):
        _validate_thinking_budget(bad)

    class _FakeDf2:
      block_size = 8
      max_batch = 4
      _draft_states: dict = {}
      _draft_states_short: dict = {}
      _ingest_batch_states: dict = {}
      _draft_tree_states: dict = {}
      _ingest_blk_graph = type("G", (), {"is_captured": False})()

      def __init__(self):
        self.ring_end = [0, 0, 0, 0]

      def reset_slot(self, _slot: int) -> None:
        pass

    class _FakeBudgetModel:
      def __init__(self, *, with_df2: bool = False, with_mtp: bool = False):
        self.cfg = type("Cfg", (), {"max_context": 256, "vocab_size": 1024})()
        self.batch_size = 4
        self.prefill_chunk_size = 32
        self.kv_format = "fp16"
        self.use_device_accept = True
        self.device = Device.DEFAULT
        self.vision = None
        self.mtp = object() if with_mtp else None
        self.mtp_k = 2 if with_mtp else 0
        self.t_v = 8 if with_df2 else (3 if with_mtp else 1)
        self.dflash2 = _FakeDf2() if with_df2 else None
        self.ple_storage = None
        self.ple_meta = None
        self._compact_decode_runners: dict = {}
        self._batch_mtp_runners: dict = {}
        self._gdn_commit_graphs: dict = {}
        self._dflash2_verify_runners: dict = {}
        self._prefill_runner = None
        self._decode_runner = None
        self.seq_positions = [0, 0, 0, 0]
        self.token_histories = [[], [], [], []]
        self._mtp_active_slots = [False, False, False, False]
        self._dflash2_active_slots = [False, False, False, False]
        self._mtp_slots = [0, 0, 0, 0]
        self._mtp_prev_emitted_slots = [[], [], [], []]
        self._slot_rope_dirty = [False, False, False, False]
        self._slot_last_hyper_x = [None, None, None, None]

        self.prefill_tok = 42
        self.decode_script: list[int] = []
        self.seen_decode_toks: list[int] = []
        self.df2_b1_calls: list[tuple[int, int, dict]] = []
        self.df2_b1_emits: list[tuple[list[int], int]] = []
        self.df2_batch_calls: list[tuple[list[int], list[int], int, dict]] = []
        self.df2_batch_emits: list[tuple[dict[int, list[int]], dict[int, int]]] = []
        self.mtp_calls: list[tuple[list[int], list[list[int]], dict]] = []
        self.mtp_emits: list[tuple[dict[int, list[int]], dict[int, int]]] = []

      def reset(self, batch_size: int) -> None:
        self.batch_size = batch_size

      def _sync_cuda_safe(self) -> None:
        pass

      def _reset_slot_rope(self, _slot: int) -> None:
        pass

      def prefill_slot(self, slot: int, prompt_ids: list[int], **_kw) -> Tensor:
        self.seq_positions[slot] = len(prompt_ids)
        if self.dflash2 is not None:
          self.dflash2.ring_end[slot] = len(prompt_ids)
        lg = np.full((1024,), -20.0, dtype=np.float32)
        lg[self.prefill_tok] = 20.0
        return Tensor(lg)

      def prefill_slot_one_chunk(self, slot: int, prompt_ids: list[int], _offset: int, **_kw):
        return len(prompt_ids), self.prefill_slot(slot, prompt_ids)

      def decode_slots_batch_step(self, slot_ids: list[int], token_ids: list[int], **_kw):
        assert len(slot_ids) == 1
        self.seen_decode_toks.append(int(token_ids[0]))
        self.seq_positions[slot_ids[0]] += 1
        nt = self.decode_script.pop(0) if self.decode_script else eot_id
        tv = np.full((1, 64), -20.0, dtype=np.float32)
        ti = np.zeros((1, 64), dtype=np.int32)
        tv[0, 0] = 30.0
        ti[0, 0] = nt
        return [nt], (tv, ti), None

      def dflash2_decode_step(self, slot: int, pending_tok: int, *, cur_tv: int = 8, params=None, **_kw):
        self.df2_b1_calls.append((int(pending_tok), int(cur_tv), dict(params or {})))
        em, n_acc = self.df2_b1_emits.pop(0)
        self.seq_positions[slot] += len(em)
        self.dflash2.ring_end[slot] = self.seq_positions[slot]
        self._dflash2_active_slots[slot] = True
        self._mtp_prev_emitted_slots[slot] = list(em)
        return em, n_acc, {"step_s": 0.001}

      def dflash2_decode_batch_step(self, slots: list[int], pending: list[int], *, cur_tv: int = 4, params_by_slot=None, **_kw):
        self.df2_batch_calls.append((list(slots), [int(x) for x in pending], int(cur_tv), dict(params_by_slot or {})))
        em_map, acc_map = self.df2_batch_emits.pop(0)
        for s in slots:
          em = em_map[s]
          self.seq_positions[s] += len(em)
          self.dflash2.ring_end[s] = self.seq_positions[s]
          self._dflash2_active_slots[s] = True
          self._mtp_prev_emitted_slots[s] = list(em)
        return em_map, acc_map, {"step_s": 0.001}

      def seed_mtp_slot(self, slot: int, first_tok: int) -> None:
        self._mtp_active_slots[slot] = True
        self._mtp_prev_emitted_slots[slot] = [int(first_tok)]

      def mtp_decode_batch_step(self, slots: list[int], params_by_slot=None):
        prevs = [list(self._mtp_prev_emitted_slots[s]) for s in slots]
        self.mtp_calls.append((list(slots), prevs, dict(params_by_slot or {})))
        em_map, acc_map = self.mtp_emits.pop(0)
        for s in slots:
          em = em_map[s]
          self.seq_positions[s] += len(em)
          self._mtp_prev_emitted_slots[s] = list(em)
        return em_map, acc_map, {"step_s": 0.001}

    # 2. HTTP validation, overrides, prefill budget=0, plain decode forced & natural close
    m_plain = _FakeBudgetModel()
    eng = Qwen4ServerEngine(
      m_plain,  # type: ignore[arg-type]
      tok,
      model_alias="qwen4-budget-test",
      max_batch=1,
      use_mtp=False,
      use_dflash2=False,
      default_reasoning_effort="high",
      default_temperature=0.6,
      default_thinking_temperature=0.9,
      default_max_thinking_tokens=3,
      max_checkpoints=0,
      max_checkpoint_gb=0.0,
    )
    srv = None
    srv_thread = None
    try:
      eng.start()
      srv = create_http_server("127.0.0.1", 0, eng)
      port = int(srv.server_address[1])
      srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
      srv_thread.start()

      st_h, health0 = _http_json(port, "GET", "/health")
      self.assertEqual(st_h, 200)
      self.assertEqual(health0["default_max_thinking_tokens"], 3)
      self.assertEqual(health0["metrics"]["thinking_budget_forced"], 0)

      # Invalid values and conflicting aliases -> 400
      for bad_payload in (
        {"thinking_token_budget": -2},
        {"thinking_token_budget": True},
        {"thinking_token_budget": 1.5},
        {"thinking_token_budget": "fast"},
        {"thinking_token_budget": 2, "max_thinking_tokens": 4},
        {"thinking_token_budget": None, "max_thinking_tokens": 4},
        {"chat_template_kwargs": {"thinking_token_budget": 2, "max_thinking_tokens": 3}},
      ):
        st_b, _ = _http_json(port, "POST", "/v1/chat/completions", {
          "model": "qwen4-budget-test",
          "messages": [{"role": "user", "content": "hi"}],
          "max_tokens": 4,
          **bad_payload,
        })
        self.assertEqual(st_b, 400, f"Expected 400 for {bad_payload}")

      # Forced plain decode with default budget=3: prefill=42, decode=[43, 44, 45, 46, EOT]
      m_plain.prefill_tok = 42
      m_plain.decode_script = [43, 44, 45, 46, eot_id]
      m_plain.seen_decode_toks.clear()
      st_f, r_f = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-budget-test",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 10,
        "temperature": 0.0,
      })
      self.assertEqual(st_f, 200)
      self.assertEqual(r_f["choices"][0]["message"]["reasoning_content"], tok.decode([42, 43, 44]))
      self.assertEqual(r_f["choices"][0]["message"]["content"], tok.decode([46]))
      self.assertEqual(r_f["usage"]["completion_tokens"], 5)
      self.assertEqual(r_f["timings"]["max_thinking_tokens"], 3)
      self.assertTrue(r_f["timings"]["thinking_budget_forced"])
      # Step after forced </think> must receive think_close_id
      self.assertIn(think_close_id, m_plain.seen_decode_toks)
      idx_tc = m_plain.seen_decode_toks.index(think_close_id)
      self.assertEqual(m_plain.seen_decode_toks[:idx_tc + 1], [42, 43, 44, think_close_id])

      _, h1 = _http_json(port, "GET", "/health")
      self.assertEqual(h1["metrics"]["thinking_budget_forced"], 1)
      self.assertEqual(h1["metrics"]["total_reasoning_tokens"], 3)

      # Natural </think> before budget=5 via chat_template_kwargs + max_thinking_tokens alias -> not forced
      m_plain.prefill_tok = 42
      m_plain.decode_script = [43, think_close_id, 44, eot_id]
      st_n, r_n = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-budget-test",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 10,
        "temperature": 0.0,
        "chat_template_kwargs": {"max_thinking_tokens": 5},
      })
      self.assertEqual(st_n, 200)
      self.assertEqual(r_n["choices"][0]["message"]["reasoning_content"], tok.decode([42, 43]))
      self.assertEqual(r_n["choices"][0]["message"]["content"], tok.decode([44]))
      self.assertEqual(r_n["timings"]["max_thinking_tokens"], 5)
      self.assertFalse(r_n["timings"]["thinking_budget_forced"])

      # Budget -1 and null both disable server default=3
      for disable_val in (-1, None):
        m_plain.prefill_tok = 42
        m_plain.decode_script = [43, 44, 45, think_close_id, 46, eot_id]
        st_u, r_u = _http_json(port, "POST", "/v1/chat/completions", {
          "model": "qwen4-budget-test",
          "messages": [{"role": "user", "content": "hi"}],
          "max_tokens": 10,
          "temperature": 0.0,
          "thinking_token_budget": disable_val,
        })
        self.assertEqual(st_u, 200)
        self.assertEqual(r_u["choices"][0]["message"]["reasoning_content"], tok.decode([42, 43, 44, 45]))
        self.assertEqual(r_u["choices"][0]["message"]["content"], tok.decode([46]))
        self.assertNotIn("max_thinking_tokens", r_u["timings"])
        self.assertNotIn("thinking_budget_forced", r_u["timings"])

      # Budget=0 forces </think> on prefill's first token (SSE stream) -> 0 reasoning tokens
      _, h_pre_z = _http_json(port, "GET", "/health")
      m_plain.prefill_tok = 42
      m_plain.decode_script = [43, 44, eot_id]
      m_plain.seen_decode_toks.clear()
      st_z, evs_z = _http_sse(port, "/v1/chat/completions", {
        "model": "qwen4-budget-test",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 10,
        "temperature": 0.0,
        "thinking_token_budget": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
      })
      self.assertEqual(st_z, 200)
      rc_z = "".join(
        e["choices"][0]["delta"].get("reasoning_content", "")
        for e in evs_z if isinstance(e, dict) and e.get("choices")
      )
      c_z = "".join(
        e["choices"][0]["delta"].get("content", "")
        for e in evs_z if isinstance(e, dict) and e.get("choices")
      )
      usage_evs = [e for e in evs_z if isinstance(e, dict) and e.get("usage")]
      self.assertEqual(rc_z, "")
      self.assertEqual(c_z, tok.decode([43, 44]))
      self.assertEqual(m_plain.seen_decode_toks[0], think_close_id)
      self.assertEqual(usage_evs[-1]["usage"]["completion_tokens"], 3)
      self.assertTrue(usage_evs[-1]["timings"]["thinking_budget_forced"])
      _, h_post_z = _http_json(port, "GET", "/health")
      self.assertEqual(h_post_z["metrics"]["total_reasoning_tokens"], h_pre_z["metrics"]["total_reasoning_tokens"])
      self.assertEqual(h_post_z["metrics"]["thinking_budget_forced"], 2)

      # /v1/completions ignores server default unless explicitly specified
      m_plain.prefill_tok = 42
      m_plain.decode_script = [43, 44, 45, eot_id]
      st_c, r_c = _http_json(port, "POST", "/v1/completions", {
        "model": "qwen4-budget-test",
        "prompt": "hi",
        "max_tokens": 10,
        "temperature": 0.0,
      })
      self.assertEqual(st_c, 200)
      self.assertNotIn("max_thinking_tokens", r_c["timings"])
      self.assertEqual(r_c["choices"][0]["text"], tok.decode([42, 43, 44, 45]))
    finally:
      if srv is not None:
        srv.shutdown()
        srv.server_close()
      if srv_thread is not None:
        srv_thread.join(timeout=5.0)
      eng.close()

    # 3. DFlash2 B=1 & Batched B=2: cur_tv local cap + </think> tail injection + state continuity
    m_df2 = _FakeBudgetModel(with_df2=True)
    eng_df2 = Qwen4ServerEngine(
      m_df2,  # type: ignore[arg-type]
      tok,
      model_alias="qwen4-df2-budget",
      max_batch=4,
      use_mtp=False,
      use_dflash2=True,
      dflash2_adaptive_tv=True,
      dflash2_tree=True,
      default_temperature=0.6,
      default_thinking_temperature=0.9,
      max_checkpoints=0,
      max_checkpoint_gb=0.0,
    )
    try:
      # B=1 near-budget: prefill gives 42 (reasoning_tokens=1), budget=4 -> rem=3 <= 4
      m_df2.prefill_tok = 42
      r0 = eng_df2.submit(
        [10, 11], max_tokens=20, temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
        repetition_penalty=1.0, presence_penalty=0.0, seed=1,
        cancel_ev=threading.Event(), req_id="df2-b1-cap", expect_think=True, max_thinking_tokens=4,
      )
      eng_df2._admit_and_prefill_tick()
      self.assertEqual(r0.dflash2_tv, 8)
      m_df2.df2_b1_emits = [
        ([50, 51, 52, 53], 3),
        ([60, eot_id], 1),
      ]
      eng_df2._step_active()
      # cur_tv locally capped to 4, emitted[-1] replaced with </think>, r0.dflash2_tv preserved at 8
      self.assertEqual(m_df2.df2_b1_calls[0][1], 4)
      self.assertAlmostEqual(float(m_df2.df2_b1_calls[0][2]["temperature"]), 0.9)
      self.assertEqual(r0.dflash2_tv, 8)
      self.assertFalse(r0.in_thinking)
      self.assertTrue(r0.thinking_budget_forced)
      self.assertTrue(r0.dflash2_eligible)
      self.assertEqual(r0.last_tok, think_close_id)
      self.assertEqual(m_df2._mtp_prev_emitted_slots[r0.slot][-1], think_close_id)
      self.assertEqual(r0.reasoning_tokens, 4)

      # Next B=1 step uses pending_tok == </think>, answer temperature 0.6, and cur_tv restored to 8
      eng_df2._step_active()
      self.assertEqual(m_df2.df2_b1_calls[1][0], think_close_id)
      self.assertEqual(m_df2.df2_b1_calls[1][1], 8)
      self.assertAlmostEqual(float(m_df2.df2_b1_calls[1][2]["temperature"]), 0.6)

      # B=2 batched: r1 has budget=4, r2 has no budget
      r1 = eng_df2.submit(
        [10, 11], max_tokens=20, temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
        repetition_penalty=1.0, presence_penalty=0.0, seed=1,
        cancel_ev=threading.Event(), req_id="df2-b2-cap", expect_think=True, max_thinking_tokens=4,
      )
      r2 = eng_df2.submit(
        [12, 13], max_tokens=20, temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
        repetition_penalty=1.0, presence_penalty=0.0, seed=2,
        cancel_ev=threading.Event(), req_id="df2-b2-free", expect_think=True, max_thinking_tokens=None,
      )
      eng_df2._admit_and_prefill_tick()
      eng_df2._admit_and_prefill_tick()
      s1, s2 = r1.slot, r2.slot
      eng_df2._df2_batch_tv[2] = 8
      m_df2.df2_batch_emits = [
        ({s1: [50, 51, 52, 53], s2: [54, 55]}, {s1: 3, s2: 1}),
        ({s1: [60, eot_id], s2: [56, eot_id]}, {s1: 1, s2: 1}),
      ]
      eng_df2._step_active()
      self.assertEqual(m_df2.df2_batch_calls[0][2], 4)
      self.assertEqual(eng_df2._df2_batch_tv[2], 8)
      self.assertFalse(r1.in_thinking)
      self.assertTrue(r1.thinking_budget_forced)
      self.assertEqual(r1.last_tok, think_close_id)
      self.assertTrue(r2.in_thinking)
      self.assertFalse(r2.thinking_budget_forced)
      eng_df2._step_active()
      idx_s1 = m_df2.df2_batch_calls[1][0].index(s1)
      self.assertEqual(m_df2.df2_batch_calls[1][1][idx_s1], think_close_id)
      self.assertAlmostEqual(float(m_df2.df2_batch_calls[1][3][s1]["temperature"]), 0.6)
      self.assertAlmostEqual(float(m_df2.df2_batch_calls[1][3][s2]["temperature"]), 0.9)
    finally:
      eng_df2.close()

    # 4. MTP: tail replacement updates _mtp_prev_emitted_slots[-1] for next draft
    m_mtp = _FakeBudgetModel(with_mtp=True)
    eng_mtp = Qwen4ServerEngine(
      m_mtp,  # type: ignore[arg-type]
      tok,
      model_alias="qwen4-mtp-budget",
      max_batch=2,
      use_mtp=True,
      use_dflash2=False,
      default_temperature=0.6,
      default_thinking_temperature=0.9,
      max_checkpoints=0,
      max_checkpoint_gb=0.0,
    )
    try:
      m_mtp.prefill_tok = 42
      rm = eng_mtp.submit(
        [10, 11], max_tokens=20, temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
        repetition_penalty=1.0, presence_penalty=0.0, seed=1,
        cancel_ev=threading.Event(), req_id="mtp-cap", expect_think=True, max_thinking_tokens=2,
      )
      eng_mtp._admit_and_prefill_tick()
      sm = rm.slot
      m_mtp.mtp_emits = [
        ({sm: [50, 51]}, {sm: 1}),
        ({sm: [60, eot_id]}, {sm: 1}),
      ]
      eng_mtp._step_active()
      self.assertAlmostEqual(float(m_mtp.mtp_calls[0][2][sm]["temperature"]), 0.9)
      self.assertFalse(rm.in_thinking)
      self.assertTrue(rm.thinking_budget_forced)
      self.assertEqual(rm.reasoning_tokens, 2)
      self.assertEqual(rm.last_tok, think_close_id)
      self.assertEqual(m_mtp._mtp_prev_emitted_slots[sm][-1], think_close_id)
      eng_mtp._step_active()
      self.assertEqual(m_mtp.mtp_calls[1][1][0][-1], think_close_id)
      self.assertAlmostEqual(float(m_mtp.mtp_calls[1][2][sm]["temperature"]), 0.6)
    finally:
      eng_mtp.close()

  def test_13_max_reasoning_effort_cap_http(self):
    tok = _build_synthetic_tokenizer(1024)
    eot_id = tok.eot_id

    class _FakeEffortModel:
      def __init__(self):
        self.cfg = type("Cfg", (), {"max_context": 256, "vocab_size": 1024})()
        self.batch_size = 1
        self.prefill_chunk_size = 64
        self.kv_format = "fp16"
        self.use_device_accept = True
        self.device = Device.DEFAULT
        self.vision = None
        self.mtp = None
        self.mtp_k = 0
        self.t_v = 1
        self.dflash2 = None
        self.ple_storage = None
        self.ple_meta = None
        self._compact_decode_runners: dict = {}
        self._batch_mtp_runners: dict = {}
        self._gdn_commit_graphs: dict = {}
        self._dflash2_verify_runners: dict = {}
        self._prefill_runner = None
        self._decode_runner = None
        self.seq_positions = [0]
        self.token_histories = [[]]
        self._mtp_active_slots = [False]
        self._dflash2_active_slots = [False]
        self._mtp_slots = [0]
        self._mtp_prev_emitted_slots = [[]]
        self._slot_rope_dirty = [False]
        self._slot_last_hyper_x = [None]
        self.seen_prompts: list[str] = []

      def reset(self, batch_size: int) -> None:
        self.batch_size = batch_size

      def _sync_cuda_safe(self) -> None:
        pass

      def _reset_slot_rope(self, _slot: int) -> None:
        pass

      def prefill_slot(self, slot: int, prompt_ids: list[int], **_kw) -> Tensor:
        self.seq_positions[slot] = len(prompt_ids)
        self.seen_prompts.append(tok.decode(list(prompt_ids)))
        lg = np.full((1024,), -20.0, dtype=np.float32)
        lg[42] = 20.0
        return Tensor(lg)

      def prefill_slot_one_chunk(self, slot: int, prompt_ids: list[int], _offset: int, **_kw):
        return len(prompt_ids), self.prefill_slot(slot, prompt_ids)

      def decode_slots_batch_step(self, slot_ids: list[int], _token_ids: list[int], **_kw):
        self.seq_positions[slot_ids[0]] += 1
        tv = np.full((1, 64), -20.0, dtype=np.float32)
        ti = np.zeros((1, 64), dtype=np.int32)
        tv[0, 0] = 30.0
        ti[0, 0] = eot_id
        return [eot_id], (tv, ti), None

      def close(self) -> None:
        pass

    m = _FakeEffortModel()
    eng = Qwen4ServerEngine(
      m,  # type: ignore[arg-type]
      tok,
      model_alias="qwen4-effort-cap-test",
      max_batch=1,
      use_mtp=False,
      use_dflash2=False,
      default_reasoning_effort="high",
      max_reasoning_effort="low",
      default_temperature=0.0,
      max_checkpoints=0,
      max_checkpoint_gb=0.0,
    )
    srv = None
    srv_thread = None
    try:
      eng.start()
      srv = create_http_server("127.0.0.1", 0, eng)
      port = int(srv.server_address[1])
      srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
      srv_thread.start()

      st_h, health0 = _http_json(port, "GET", "/health")
      self.assertEqual(st_h, 200)
      self.assertEqual(health0["default_reasoning_effort"], "high")
      self.assertEqual(health0["max_reasoning_effort"], "low")
      self.assertEqual(health0["metrics"]["reasoning_effort_capped"], 0)

      # high / medium / xhigh / omitted (default high) -> all clamped to low
      for idx, (extra, capped_from) in enumerate(
        (
          ({"reasoning_effort": "high"}, "high"),
          ({"reasoning_effort": "medium"}, "high"),
          ({"reasoning_effort": "xhigh"}, "xhigh"),
          ({}, "high"),
        ),
        1,
      ):
        st, resp = _http_json(port, "POST", "/v1/chat/completions", {
          "model": "qwen4-effort-cap-test",
          "messages": [{"role": "user", "content": "hi"}],
          "max_tokens": 4,
          "temperature": 0.0,
          **extra,
        })
        self.assertEqual(st, 200)
        self.assertIn("Reasoning effort is set to low.", m.seen_prompts[-1])
        self.assertNotIn("Reasoning effort is set to high.", m.seen_prompts[-1])
        self.assertNotIn("Reasoning effort is set to xhigh.", m.seen_prompts[-1])
        self.assertEqual(resp["timings"]["reasoning_effort"], "low")
        self.assertEqual(resp["timings"]["reasoning_effort_capped_from"], capped_from)
        _, hk = _http_json(port, "GET", "/health")
        self.assertEqual(hk["metrics"]["reasoning_effort_capped"], idx)

      # explicit low stays low without incrementing capped counter
      st_l, resp_l = _http_json(port, "POST", "/v1/chat/completions", {
        "model": "qwen4-effort-cap-test",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4,
        "temperature": 0.0,
        "reasoning_effort": "low",
      })
      self.assertEqual(st_l, 200)
      self.assertIn("Reasoning effort is set to low.", m.seen_prompts[-1])
      self.assertEqual(resp_l["timings"]["reasoning_effort"], "low")
      self.assertNotIn("reasoning_effort_capped_from", resp_l["timings"])

      # explicit off and enable_thinking=False remain off (lower than cap)
      for extra in (
        {"reasoning_effort": "off"},
        {"reasoning_effort": "high", "enable_thinking": False},
      ):
        st_o, resp_o = _http_json(port, "POST", "/v1/chat/completions", {
          "model": "qwen4-effort-cap-test",
          "messages": [{"role": "user", "content": "hi"}],
          "max_tokens": 4,
          "temperature": 0.0,
          **extra,
        })
        self.assertEqual(st_o, 200)
        self.assertIn("Reasoning effort is set to off.", m.seen_prompts[-1])
        self.assertEqual(resp_o["timings"]["reasoning_effort"], "off")
        self.assertNotIn("reasoning_effort_capped_from", resp_o["timings"])

      _, h_end = _http_json(port, "GET", "/health")
      self.assertEqual(h_end["metrics"]["reasoning_effort_capped"], 4)

      # invalid effort or conflicting off+enable_thinking=True -> 400
      for bad_payload in (
        {"reasoning_effort": "bogus"},
        {"reasoning_effort": "off", "enable_thinking": True},
      ):
        st_b, _ = _http_json(port, "POST", "/v1/chat/completions", {
          "model": "qwen4-effort-cap-test",
          "messages": [{"role": "user", "content": "hi"}],
          "max_tokens": 4,
          **bad_payload,
        })
        self.assertEqual(st_b, 400)
    finally:
      if srv is not None:
        srv.shutdown()
        srv.server_close()
      if srv_thread is not None:
        srv_thread.join(timeout=5)
      eng.close()
      m.close()

  def test_14_pool_termination_slot_index_clear_serve_sh_and_prefill_interleave(self):
    tok = _build_synthetic_tokenizer(1024)
    eot_id = tok.eot_id

    # 1. serve_http_until_exit terminates TinyGrad worker pool on shutdown & pg SIGTERM exits cleanly
    class _StubModel:
      def __init__(self):
        self.cfg = type("Cfg", (), {"max_context": 256, "vocab_size": 1024})()
        self.batch_size = 2
        self.prefill_chunk_size = 4
        self.kv_format = "fp16"
        self.use_device_accept = True
        self.device = Device.DEFAULT
        self.vision = None
        self.mtp = None
        self.mtp_k = 0
        self.t_v = 1
        self.dflash2 = None
        self.ple_storage = None
        self.ple_meta = None
        self._compact_decode_runners: dict = {}
        self._batch_mtp_runners: dict = {}
        self._gdn_commit_graphs: dict = {}
        self._dflash2_verify_runners: dict = {}
        self._prefill_runner = None
        self._decode_runner = None
        self.seq_positions = [0, 0]
        self.token_histories = [[], []]
        self._mtp_active_slots = [False, False]
        self._dflash2_active_slots = [False, False]
        self._mtp_slots = [0, 0]
        self._mtp_prev_emitted_slots = [[], []]
        self._slot_rope_dirty = [False, False]
        self._slot_last_hyper_x = [None, None]
        self._copy_indices = {0: ContextCopyIndex()}
        self.cleared_slots: list[int] = []

      def reset(self, batch_size: int) -> None:
        self.batch_size = batch_size

      def _sync_cuda_safe(self) -> None:
        pass

      def _reset_slot_rope(self, _slot: int) -> None:
        pass

      def clear_context_copy_index(self, slot: int) -> None:
        self.cleared_slots.append(int(slot))
        self._copy_indices.pop(int(slot), None)

      def prefill_slot(self, slot: int, prompt_ids: list[int], **_kw) -> Tensor:
        self.seq_positions[slot] = len(prompt_ids)
        self.token_histories[slot] = list(prompt_ids)
        lg = np.full((1024,), -20.0, dtype=np.float32)
        lg[eot_id] = 20.0
        return Tensor(lg)

      def prefill_slot_one_chunk(self, slot: int, prompt_ids: list[int], offset: int, **_kw):
        nxt = min(len(prompt_ids), offset + self.prefill_chunk_size)
        self.seq_positions[slot] = nxt
        if nxt >= len(prompt_ids):
          lg = np.full((1024,), -20.0, dtype=np.float32)
          lg[eot_id] = 20.0
          return nxt, Tensor(lg)
        return nxt, None

      def decode_slots_batch_step(self, slot_ids: list[int], _token_ids: list[int], **_kw):
        for s in slot_ids:
          self.seq_positions[s] += 1
        tv = np.full((len(slot_ids), 64), -20.0, dtype=np.float32)
        ti = np.zeros((len(slot_ids), 64), dtype=np.int32)
        tv[:, 0] = 30.0
        ti[:, 0] = eot_id
        return [eot_id for _ in slot_ids], (tv, ti), None

      def close(self) -> None:
        pass

    m_pool = _StubModel()
    eng_pool = Qwen4ServerEngine(
      m_pool,  # type: ignore[arg-type]
      tok,
      model_alias="pool-test",
      max_batch=1,
      use_mtp=False,
      use_dflash2=False,
      max_checkpoints=0,
      max_checkpoint_gb=0.0,
    )
    eng_pool.start()
    srv_p = create_http_server("127.0.0.1", 0, eng_pool)
    with mock.patch("server_qwen4._terminate_tinygrad_worker_pool") as m_term:
      th_s = threading.Thread(target=lambda: serve_http_until_exit(srv_p, eng_pool, install_signals=False), daemon=True)
      th_s.start()
      t_wait0 = time.perf_counter()
      while eng_pool._on_worker_fatal is None and (time.perf_counter() - t_wait0) < 2.0:
        time.sleep(0.01)
      self.assertIsNotNone(eng_pool._on_worker_fatal)
      eng_pool._on_worker_fatal("test_shutdown")  # type: ignore[misc]
      th_s.join(timeout=5.0)
      self.assertFalse(th_s.is_alive())
      self.assertGreaterEqual(m_term.call_count, 1)

    sub_code = (
      "import os, signal, threading\n"
      "from tinygrad.engine.worker import get_worker_pool\n"
      "from tinygrad.helpers import PARALLEL\n"
      "from server_qwen4 import _terminate_tinygrad_worker_pool\n"
      "p = get_worker_pool()\n"
      "if p is not None: p.apply(abs, (-1,))\n"
      "_terminate_tinygrad_worker_pool(disable_future=True)\n"
      "assert PARALLEL.value == 0, f'PARALLEL.value={PARALLEL.value}'\n"
      "assert get_worker_pool() is None, 'pool re-spawned after disable_future=True'\n"
      "ev = threading.Event()\n"
      "signal.signal(signal.SIGTERM, lambda *_: ev.set())\n"
      "print('READY', flush=True)\n"
      "ev.wait(timeout=10)\n"
    )
    repo_dir = Path(__file__).resolve().parent
    sub = subprocess.Popen(
      [sys.executable, "-c", sub_code],
      cwd=str(repo_dir),
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
      text=True,
      start_new_session=True,
    )
    try:
      assert sub.stdout is not None
      ready_line = sub.stdout.readline().strip()
      self.assertEqual(ready_line, "READY")
      os.killpg(sub.pid, signal.SIGTERM)
      rc_sub = sub.wait(timeout=5.0)
      self.assertEqual(rc_sub, 0, f"Isolated pool SIGTERM failed: {sub.stderr.read() if sub.stderr else ''}")
    finally:
      if sub.poll() is None:
        os.killpg(sub.pid, signal.SIGKILL)
        sub.wait(timeout=5.0)

    # 1b. Process-group SIGTERM with a LIVE pool must tear down without _help_stuff_finish deadlock (#2)
    sub_live_code = (
      "import signal, threading\n"
      "from tinygrad.engine.worker import get_worker_pool\n"
      "from server_qwen4 import _terminate_tinygrad_worker_pool\n"
      "p = get_worker_pool()\n"
      "if p is not None: p.apply(abs, (-1,))\n"
      "ev = threading.Event()\n"
      "signal.signal(signal.SIGTERM, lambda *_: ev.set())\n"
      "print('LIVE_READY', flush=True)\n"
      "ev.wait(timeout=10)\n"
      "_terminate_tinygrad_worker_pool(force_no_lock=True)\n"
    )
    sub_live = subprocess.Popen(
      [sys.executable, "-c", sub_live_code],
      cwd=str(repo_dir),
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
      text=True,
      start_new_session=True,
    )
    try:
      assert sub_live.stdout is not None
      ready_live = sub_live.stdout.readline().strip()
      self.assertEqual(ready_live, "LIVE_READY")
      os.killpg(sub_live.pid, signal.SIGTERM)
      rc_live = sub_live.wait(timeout=5.0)
      self.assertEqual(rc_live, 0, f"Live pool pg SIGTERM deadlocked/failed: {sub_live.stderr.read() if sub_live.stderr else ''}")
    finally:
      if sub_live.poll() is None:
        os.killpg(sub_live.pid, signal.SIGKILL)
        sub_live.wait(timeout=5.0)

    # 2. Finishing a request clears slot ContextCopyIndex (#3)
    m_clr = _StubModel()
    eng_clr = Qwen4ServerEngine(
      m_clr,  # type: ignore[arg-type]
      tok,
      model_alias="clr-test",
      max_batch=1,
      use_mtp=False,
      use_dflash2=False,
      max_checkpoints=0,
      max_checkpoint_gb=0.0,
    )
    req_c = eng_clr.submit(
      [10, 11], max_tokens=2, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0,
      repetition_penalty=1.0, presence_penalty=0.0, seed=1,
      cancel_ev=threading.Event(), req_id="clr-req", expect_think=False,
    )
    eng_clr._admit_and_prefill_tick()
    if req_c.slot >= 0:
      eng_clr._step_active()
    self.assertNotIn(0, m_clr._copy_indices)
    self.assertIn(0, m_clr.cleared_slots)

    # 3. serve.sh MAX_REASONING_EFFORT normalization (#4) & PREFILL_DECODE_STEPS (#5)
    serve_sh = repo_dir / "serve.sh"
    def _eval_serve_cmd(extra_env: dict[str, str]) -> list[str]:
      env_s = os.environ.copy()
      env_s.update({"MODEL": str(repo_dir), **extra_env})
      script = (
        f'eval "$(sed -n "1,/^cmd=/p" "{serve_sh}" | sed "/^cmd=/d; s|\\${{BASH_SOURCE\\[0\\]}}|{serve_sh}|g")"; '
        'build_cmd; printf "%s\\n" "${SERVER_CMD[@]}"'
      )
      out = subprocess.check_output(["bash", "-c", script], cwd=str(repo_dir), env=env_s, text=True)
      return out.splitlines()

    for val in ("none", "minimal", "off"):
      args_s = _eval_serve_cmd({"MAX_REASONING_EFFORT": val})
      idx_m = args_s.index("--max-reasoning-effort")
      self.assertEqual(args_s[idx_m + 1], "off")
    for val in ("", "unlimited"):
      args_s = _eval_serve_cmd({"MAX_REASONING_EFFORT": val})
      self.assertNotIn("--max-reasoning-effort", args_s)
    args_pd = _eval_serve_cmd({"PREFILL_DECODE_STEPS": "3"})
    idx_pd = args_pd.index("--prefill-decode-steps")
    self.assertEqual(args_pd[idx_pd + 1], "3")

    # 4. Qwen4ServerEngine prefill_decode_steps interleaving (#5)
    with self.assertRaises(ValueError):
      Qwen4ServerEngine(_StubModel(), tok, prefill_decode_steps=0)  # type: ignore[arg-type]

    m_ilv = _StubModel()
    eng_ilv = Qwen4ServerEngine(
      m_ilv,  # type: ignore[arg-type]
      tok,
      model_alias="ilv-test",
      max_batch=2,
      use_mtp=False,
      use_dflash2=False,
      prefill_decode_steps=3,
      max_checkpoints=0,
      max_checkpoint_gb=0.0,
    )
    self.assertEqual(eng_ilv.health_info()["prefill_decode_steps"], 3)
    steps_per_tick: list[int] = []
    tick_idx = 0

    def _spy_admit():
      nonlocal tick_idx
      tick_idx += 1
      # Ensure an active decode slot exists, with prefill active on tick 1 and finished on tick 2
      eng_ilv._active = {0: object()}  # type: ignore[dict-item]
      eng_ilv._prefilling_req = object() if tick_idx == 1 else None  # type: ignore[assignment]
      steps_per_tick.append(0)

    def _spy_step():
      steps_per_tick[-1] += 1
      if tick_idx >= 2:
        eng_ilv._stop_ev.set()

    eng_ilv._admit_and_prefill_tick = _spy_admit  # type: ignore[method-assign]
    eng_ilv._step_active = _spy_step  # type: ignore[method-assign]
    eng_ilv._pending.append(object())  # type: ignore[arg-type]
    eng_ilv._worker_loop()
    self.assertEqual(steps_per_tick, [3, 1])

    # 5. B=2 strict copy T_v=8 promotion and hybrid total acceptance metric (#1)
    class _StubDF2BatchModel(_StubModel):
      def __init__(self):
        super().__init__()
        self.dflash2 = type(
          "DF2",
          (),
          {
            "max_batch": 2,
            "block_size": 8,
            "ring_end": [10, 10],
            "reset_slot": staticmethod(lambda _s: None),
            "_draft_states": {},
            "_draft_states_short": {},
            "_ingest_batch_states": {},
            "_draft_tree_states": {},
            "_ingest_blk_graph": type("G", (), {"is_captured": False})(),
          },
        )()
        self.strict_slots = {0: True, 1: False}
        self.batch_tv_calls: list[int] = []
        self.next_emit_tok = 42

      def prefill_slot(self, slot: int, prompt_ids: list[int], **_kw) -> Tensor:
        self.seq_positions[slot] = 10
        self.token_histories[slot] = list(prompt_ids)
        self.dflash2.ring_end[slot] = 10
        lg = np.full((1024,), -20.0, dtype=np.float32)
        lg[42] = 20.0
        return Tensor(lg)

      def prefill_slot_one_chunk(self, slot: int, prompt_ids: list[int], offset: int, **_kw):
        nxt = min(len(prompt_ids), offset + self.prefill_chunk_size)
        self.seq_positions[slot] = 10
        self.dflash2.ring_end[slot] = 10
        if nxt >= len(prompt_ids):
          lg = np.full((1024,), -20.0, dtype=np.float32)
          lg[42] = 20.0
          return nxt, Tensor(lg)
        return nxt, None

      def peek_context_copy_tv(self, slot: int, _anchor: int, *, strict: bool = False) -> int:
        if not strict:
          return 8
        return 8 if self.strict_slots.get(int(slot), False) else 4

      def dflash2_decode_batch_step(self, slot_ids: list[int], _pending_toks: list[int], *, cur_tv: int = 4, **_kw):
        self.batch_tv_calls.append(int(cur_tv))
        for s in slot_ids:
          self.seq_positions[s] += 1
        return {s: [self.next_emit_tok] for s in slot_ids}, {s: 0 for s in slot_ids}, {}

    m_b2 = _StubDF2BatchModel()
    eng_b2 = Qwen4ServerEngine(
      m_b2,  # type: ignore[arg-type]
      tok,
      model_alias="b2-cc-test",
      max_batch=2,
      use_mtp=False,
      use_dflash2=True,
      dflash2_adaptive_tv=True,
      dflash2_tree=True,
      max_checkpoints=0,
      max_checkpoint_gb=0.0,
    )
    hm_b2 = eng_b2.health_info()["metrics"]
    self.assertIn("context_copy_bypass_steps", hm_b2)
    self.assertIn("context_copy_accepted", hm_b2)
    self.assertNotIn("context_copy_hybrid_steps", hm_b2)
    self.assertNotIn("context_copy_hybrid_total_accepted", hm_b2)
    for i_r in range(2):
      eng_b2.submit(
        [10 + i_r, 11 + i_r], max_tokens=4, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0,
        repetition_penalty=1.0, presence_penalty=0.0, seed=1,
        cancel_ev=threading.Event(), req_id=f"b2-req-{i_r}", expect_think=False,
      )
    eng_b2._admit_and_prefill_tick()
    eng_b2._admit_and_prefill_tick()
    self.assertEqual(sorted(eng_b2._active.keys()), [0, 1])

    # Slot 0 strict=True -> 8, Slot 1 strict=False -> 8 / strict=True -> 4: batch must stay T_v=4
    eng_b2._step_active()
    self.assertEqual(m_b2.batch_tv_calls, [4])

    # Both slots strict=True -> 8: batch promotes to T_v=8
    m_b2.strict_slots[1] = True
    m_b2.next_emit_tok = eot_id
    eng_b2._step_active()
    self.assertEqual(m_b2.batch_tv_calls, [4, 8])

    # 6. _terminate_tinygrad_worker_pool(disable_future=False) preserves PARALLEL and main() passes bool(args.warmup)
    sub_nofut_code = (
      "import tinygrad.engine.worker as tg_worker\n"
      "from tinygrad.engine.worker import get_worker_pool\n"
      "from tinygrad.helpers import PARALLEL\n"
      "from server_qwen4 import _terminate_tinygrad_worker_pool\n"
      "p = get_worker_pool()\n"
      "if p is not None: p.apply(abs, (-1,))\n"
      "_terminate_tinygrad_worker_pool(disable_future=False)\n"
      "assert tg_worker.worker_pool is None, 'pool still active after terminate'\n"
      "assert PARALLEL.value > 0, f'PARALLEL.value disabled unexpectedly: {PARALLEL.value}'\n"
    )
    sub_nf = subprocess.Popen(
      [sys.executable, "-c", sub_nofut_code],
      cwd=str(repo_dir),
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
      text=True,
      start_new_session=True,
    )
    try:
      rc_nf = sub_nf.wait(timeout=5.0)
      self.assertEqual(rc_nf, 0, f"disable_future=False test failed: {sub_nf.stderr.read() if sub_nf.stderr else ''}")
    finally:
      if sub_nf.poll() is None:
        os.killpg(sub_nf.pid, signal.SIGKILL)
        sub_nf.wait(timeout=5.0)

    import server_qwen4 as srv_mod
    for cli_flag, exp_disable in (("--no-warmup", False), ("--warmup", True)):
      fake_model = _StubModel()
      fake_eng = mock.MagicMock()
      fake_eng.use_mtp = False
      fake_eng.use_dflash2 = False
      fake_eng.dflash2_adaptive_tv = False
      fake_eng.dflash2_tree = False
      fake_eng.prefill_decode_steps = 1
      fake_eng.max_reasoning_effort = None
      fake_eng.default_max_thinking_tokens = None
      with (
        mock.patch.object(sys, "argv", ["server_qwen4.py", "--model", str(repo_dir), cli_flag]),
        mock.patch.object(srv_mod, "load_qwen4_with_tokenizer", return_value=(tok, fake_model)),
        mock.patch.object(srv_mod, "Qwen4ServerEngine", return_value=fake_eng),
        mock.patch.object(srv_mod, "create_http_server", return_value=mock.MagicMock()),
        mock.patch.object(srv_mod, "serve_http_until_exit", return_value=0),
        mock.patch.object(srv_mod, "_terminate_tinygrad_worker_pool") as m_term_main,
      ):
        srv_mod.main()
      m_term_main.assert_called_once_with(disable_future=exp_disable)

  def test_15_strip_pi_model_section_opt_in_and_telemetry(self):
    model_sec_id = (
      "<model>\n"
      "You are powered by the model qwen4-35b-a3b (FP4-Local DGX Spark TinyGrad) "
      "(id: qwen4-35b-a3b, provider: local-qwen4-tinygrad).\n"
      "</model>"
    )
    model_sec_same = (
      "<model>\n"
      "You are powered by the model qwen4-35b-a3b (provider: local-qwen4-tinygrad).\n"
      "</model>"
    )

    # 1. Exact parity with pi 1.9.0 prompt across placements, formats, roles, and non-mutation
    base_sys = "<docs>\nPi docs\n</docs>\n\n<cwd>\n/work\n</cwd>"
    mid_sys = f"<docs>\nPi docs\n</docs>\n\n{model_sec_id}\n\n<cwd>\n/work\n</cwd>"
    msgs_mid = [{"role": "system", "content": mid_sys}, {"role": "user", "content": "hi"}]
    out_mid, n_mid = strip_pi_model_section_from_messages(msgs_mid)
    self.assertEqual(n_mid, 1)
    self.assertEqual(out_mid[0]["content"], base_sys)
    self.assertEqual(msgs_mid[0]["content"], mid_sys)
    self.assertIsNot(out_mid, msgs_mid)
    self.assertIsNot(out_mid[0], msgs_mid[0])

    # Start placement (name == id), end placement, and developer role
    out_start, n_start = strip_pi_model_section_from_messages(
      [{"role": "developer", "content": f"{model_sec_same}\n\n<cwd>\n/work\n</cwd>"}]
    )
    self.assertEqual((n_start, out_start[0]["content"]), (1, "<cwd>\n/work\n</cwd>"))

    out_end, n_end = strip_pi_model_section_from_messages(
      [{"role": "system", "content": f"<docs>\nPi docs\n</docs>\n\n{model_sec_same}"}]
    )
    self.assertEqual((n_end, out_end[0]["content"]), (1, "<docs>\nPi docs\n</docs>"))

    out_only, n_only = strip_pi_model_section_from_messages(
      [{"role": "system", "content": model_sec_same}]
    )
    self.assertEqual((n_only, out_only[0]["content"]), (1, ""))

    # Multipart content list
    mp_msg = {
      "role": "system",
      "content": [
        {"type": "text", "text": mid_sys},
        {"type": "text", "text": "untouched"},
      ],
    }
    mp_orig = mp_msg["content"][0]["text"]
    out_mp, n_mp = strip_pi_model_section_from_messages([mp_msg])
    self.assertEqual(n_mp, 1)
    self.assertEqual(out_mp[0]["content"][0]["text"], base_sys)
    self.assertEqual(out_mp[0]["content"][1]["text"], "untouched")
    self.assertEqual(mp_msg["content"][0]["text"], mp_orig)
    self.assertIs(out_mp[0]["content"][1], mp_msg["content"][1])

    # 2. Negative cases: non-system roles and custom <model> tags are untouched
    for role in ("user", "assistant", "tool"):
      src = [{"role": role, "content": f"keep\n\n{model_sec_id}\n\nend"}]
      res, n_res = strip_pi_model_section_from_messages(src)
      self.assertEqual(n_res, 0)
      self.assertIs(res, src)
    custom_sys = [{"role": "system", "content": "<docs>\nx\n</docs>\n\n<model>\ncustom\n</model>\n\n<cwd>\n/\n</cwd>"}]
    res_custom, n_custom = strip_pi_model_section_from_messages(custom_sys)
    self.assertEqual(n_custom, 0)
    self.assertIs(res_custom, custom_sys)

    # Empty fields rejected; nested valid block stripped cleanly; repeated delimiters stay O(N)
    for bad_line in (
      "You are powered by the model  (id: a, provider: b).",
      "You are powered by the model a (id: , provider: b).",
      "You are powered by the model a (id: a, provider: ).",
      "You are powered by the model a (provider: ).",
    ):
      bad_msgs = [{"role": "system", "content": f"<model>\n{bad_line}\n</model>"}]
      res_bad, n_bad = strip_pi_model_section_from_messages(bad_msgs)
      self.assertEqual(n_bad, 0, bad_line)
      self.assertIs(res_bad, bad_msgs)

    nested_msgs = [{"role": "system", "content": f"<model>\n{model_sec_same}\n\n<cwd>\n/\n</cwd>"}]
    res_nest, n_nest = strip_pi_model_section_from_messages(nested_msgs)
    self.assertEqual(n_nest, 1)
    self.assertEqual(res_nest[0]["content"], "<model>\n<cwd>\n/\n</cwd>")

    # Embedded delimiter tokens inside model name still match deterministically
    delim_name = (
      "<model>\n"
      "You are powered by the model foo (provider: inner) (id: foo, provider: bar).\n"
      "</model>"
    )
    res_delim, n_delim = strip_pi_model_section_from_messages(
      [{"role": "system", "content": f"<docs>\nx\n</docs>\n\n{delim_name}"}]
    )
    self.assertEqual((n_delim, res_delim[0]["content"]), (1, "<docs>\nx\n</docs>"))

    # Long malformed delimiter-heavy input (previously cubic regex backtracking) completes fast
    malformed = "<model>\nYou are powered by the model " + ("a (id: a, provider: " * 5000) + "tail\n</model>"
    t_dos = time.perf_counter()
    res_dos, n_dos = strip_pi_model_section_from_messages([{"role": "system", "content": malformed}])
    elapsed_dos = time.perf_counter() - t_dos
    self.assertEqual(n_dos, 0)
    self.assertLess(elapsed_dos, 0.5, f"pi model filter too slow on malformed input: {elapsed_dos:.3f}s")
    self.assertEqual(res_dos[0]["content"], malformed)

    # 3. Live synthetic HTTP parity & telemetry (default OFF vs opt-in ON)
    tok = _build_synthetic_tokenizer(1024)
    eot_id = tok.eot_id

    class _StubModel:
      def __init__(self):
        self.cfg = type("Cfg", (), {"max_context": 1024, "vocab_size": 1024})()
        self.batch_size = 1
        self.prefill_chunk_size = 64
        self.kv_format = "fp16"
        self.use_device_accept = True
        self.device = Device.DEFAULT
        self.vision = None
        self.mtp = None
        self.mtp_k = 0
        self.t_v = 1
        self.dflash2 = None
        self.ple_storage = None
        self.ple_meta = None
        self._compact_decode_runners: dict = {}
        self._batch_mtp_runners: dict = {}
        self._gdn_commit_graphs: dict = {}
        self._dflash2_verify_runners: dict = {}
        self._prefill_runner = None
        self._decode_runner = None
        self.seq_positions = [0]
        self.token_histories = [[]]
        self._mtp_active_slots = [False]
        self._dflash2_active_slots = [False]
        self._mtp_slots = [0]
        self._mtp_prev_emitted_slots = [[]]
        self._slot_rope_dirty = [False]
        self._slot_last_hyper_x = [None]

      def reset(self, batch_size: int) -> None:
        self.batch_size = batch_size

      def _sync_cuda_safe(self) -> None:
        pass

      def _reset_slot_rope(self, _slot: int) -> None:
        pass

      def prefill_slot(self, slot: int, prompt_ids: list[int], **_kw) -> Tensor:
        self.seq_positions[slot] = len(prompt_ids)
        self.token_histories[slot] = list(prompt_ids)
        lg = np.full((1024,), -20.0, dtype=np.float32)
        lg[eot_id] = 20.0
        return Tensor(lg)

      def prefill_slot_one_chunk(self, slot: int, prompt_ids: list[int], offset: int, **_kw):
        nxt = min(len(prompt_ids), offset + self.prefill_chunk_size)
        self.seq_positions[slot] = nxt
        if nxt >= len(prompt_ids):
          lg = np.full((1024,), -20.0, dtype=np.float32)
          lg[eot_id] = 20.0
          return nxt, Tensor(lg)
        return nxt, None

      def decode_slots_batch_step(self, slot_ids: list[int], _token_ids: list[int], **_kw):
        for s in slot_ids:
          self.seq_positions[s] += 1
        tv = np.full((len(slot_ids), 64), -20.0, dtype=np.float32)
        ti = np.zeros((len(slot_ids), 64), dtype=np.int32)
        tv[:, 0] = 30.0
        ti[:, 0] = eot_id
        return [eot_id for _ in slot_ids], (tv, ti), None

      def close(self) -> None:
        pass

    def _run_http_case(strip_enabled: bool):
      eng = Qwen4ServerEngine(
        _StubModel(),  # type: ignore[arg-type]
        tok,
        model_alias="pi-strip-test",
        max_batch=1,
        use_mtp=False,
        use_dflash2=False,
        max_checkpoints=0,
        max_checkpoint_gb=0.0,
        strip_pi_model_section=strip_enabled,
      )
      eng.start()
      srv = create_http_server("127.0.0.1", 0, eng)
      port = int(srv.server_address[1])
      th = threading.Thread(target=srv.serve_forever, daemon=True)
      th.start()
      try:
        def _req(method: str, path: str, payload: dict | None = None) -> dict:
          conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
          try:
            body = json.dumps(payload).encode("utf-8") if payload is not None else None
            hdrs = {"Content-Type": "application/json"} if body is not None else {}
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200, raw)
            return json.loads(raw)
          finally:
            conn.close()

        r_base = _req("POST", "/v1/chat/completions", {
          "model": "pi-strip-test",
          "messages": [{"role": "system", "content": base_sys}, {"role": "user", "content": "hi"}],
          "max_tokens": 4,
          "temperature": 0.0,
        })
        r_with = _req("POST", "/v1/chat/completions", {
          "model": "pi-strip-test",
          "messages": [{"role": "system", "content": mid_sys}, {"role": "user", "content": "hi"}],
          "max_tokens": 4,
          "temperature": 0.0,
        })
        health = _req("GET", "/health")
        return r_base, r_with, health
      finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5.0)
        eng.close()

    # Default OFF preserves <model>
    off_base, off_with, off_health = _run_http_case(False)
    self.assertFalse(off_health["strip_pi_model_section"])
    self.assertEqual(off_health["metrics"]["pi_model_section_stripped"], 0)
    self.assertGreater(off_with["usage"]["prompt_tokens"], off_base["usage"]["prompt_tokens"])
    self.assertNotIn("pi_model_section_stripped", off_with["timings"])

    # Opt-in ON strips <model> to exact pi 1.9.0 prompt_tokens and records telemetry
    on_base, on_with, on_health = _run_http_case(True)
    self.assertTrue(on_health["strip_pi_model_section"])
    self.assertEqual(on_health["metrics"]["pi_model_section_stripped"], 1)
    self.assertEqual(on_with["usage"]["prompt_tokens"], on_base["usage"]["prompt_tokens"])
    self.assertNotIn("pi_model_section_stripped", on_base["timings"])
    self.assertIs(on_with["timings"].get("pi_model_section_stripped"), True)

    # 4. serve.sh env-to-CLI wiring
    repo_dir = Path(__file__).resolve().parent
    serve_defs = (repo_dir / "serve.sh").read_text(encoding="utf-8").split('\ncmd="${1:-run}"', 1)[0]
    for env_val, expect_flag in (("0", False), ("1", True)):
      env = {**os.environ, "MODEL": str(repo_dir), "STRIP_PI_MODEL_SECTION": env_val}
      proc = subprocess.run(
        ["bash", "-c", f'{serve_defs}\nbuild_cmd\nprintf "%s\\n" "${{SERVER_CMD[@]}}"'],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
      )
      self.assertEqual(proc.returncode, 0, proc.stderr)
      lines = proc.stdout.splitlines()
      self.assertEqual("--strip-pi-model-section" in lines, expect_flag, proc.stdout)


if __name__ == "__main__":
  unittest.main(verbosity=2)
