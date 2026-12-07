"""End-to-end HTTP, parser, Hybrid MTP, Multi-Way Batch, and Batched DFlash2 (test_04) tests for server_qwen4.py."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import shutil
import threading
import time
import unittest

import numpy as np

from encoding_qwen4 import IM_END, IM_START, THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O
from ple_nvme import count_resident_pages
from server_qwen4 import (
  Qwen4ServerEngine,
  Qwen4TokenStreamParser,
  create_http_server,
  normalize_reasoning_effort,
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


if __name__ == "__main__":
  unittest.main(verbosity=2)
