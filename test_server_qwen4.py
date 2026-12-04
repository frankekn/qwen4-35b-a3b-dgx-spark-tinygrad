"""End-to-end HTTP, parser, and hybrid MTP/multi-way batch tests for server_qwen4.py."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.client
import json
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
    finally:
      if srv is not None:
        srv.shutdown()
        srv.server_close()
      if srv_thread is not None:
        srv_thread.join(timeout=5.0)
      engine.close()
      model.close()
      ple_bin.unlink(missing_ok=True)


if __name__ == "__main__":
  unittest.main(verbosity=2)
