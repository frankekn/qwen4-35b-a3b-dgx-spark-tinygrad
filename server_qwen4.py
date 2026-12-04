"""OpenAI-compatible HTTP server for Qwen4-35B-A3B on DGX Spark (GB10, pure tinygrad).

Hybrid dynamic serving architecture:
- Single active request on idle server -> B=1 + Built-in 1L Hybrid MTP(K=2) (~83-96 tok/s)
- Multiple concurrent requests (2..max_batch) -> zero-copy sync out of MTP + B=max_batch CUDA Graph (~92-135 tok/s)
- Tail single active request on any slot > 0 -> B=1 single-slot CUDA Graph (~51 tok/s)
- Lossless 256K FP16 KV (default max_context=262144, max_batch=4) + O_DIRECT io_uring NVMe PLE (mincore=0)

Endpoints:
- GET  /health
- GET  /v1/models
- POST /v1/chat/completions  (streaming SSE + non-streaming, reasoning_content, tool_calls, usage)
- POST /v1/completions       (streaming SSE + non-streaming)
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import select
import signal
import socket
import threading
import time
import typing
import uuid

import numpy as np

from encoding_qwen4 import (
  THINK_C,
  THINK_O,
  TOOL_CALL_C,
  TOOL_CALL_O,
  _TOOLCALL_RE,
  _parse_parameters,
)
from model_qwen4 import (
  PrefillCancelledError,
  Qwen4TinygradModel,
  load_qwen4_packed,
  sample_logits,
)
from ple_nvme import count_resident_pages
from tokenizer_qwen4 import Qwen4Tokenizer, load_qwen4_tokenizer


_REASONING_EFFORT_MAP: dict[str, str] = {
  "off": "off",
  "none": "off",
  "minimal": "off",
  "disabled": "off",
  "false": "off",
  "low": "low",
  "medium": "high",
  "high": "high",
  "xhigh": "xhigh",
  "max": "xhigh",
}


def normalize_reasoning_effort(
  reasoning_effort: typing.Any = None,
  enable_thinking: typing.Any = None,
  default_effort: str = "high",
) -> str:
  """Map OpenAI / Qwen reasoning parameters onto Qwen4ChatEncoder's {off, low, high, xhigh}."""
  if enable_thinking is False:
    return "off"
  if enable_thinking is not None and not isinstance(enable_thinking, bool):
    raise ValueError(f"Unsupported enable_thinking value: {enable_thinking!r}")
  if reasoning_effort is None:
    return "high" if (enable_thinking is True and default_effort == "off") else default_effort
  key = str(reasoning_effort).strip().lower()
  mapped = _REASONING_EFFORT_MAP.get(key)
  if mapped is None:
    raise ValueError(
      f"Unsupported reasoning_effort={reasoning_effort!r}; expected one of off/none/minimal/low/medium/high/xhigh"
    )
  if enable_thinking is True and mapped == "off":
    raise ValueError("Conflicting enable_thinking=True and reasoning_effort='off'")
  return mapped


def _mem_avail_gib() -> float | None:
  try:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
      if line.startswith("MemAvailable:"):
        return round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
  except Exception:
    pass
  return None


def _control_token_id(tok: Qwen4Tokenizer, tag: str) -> int | None:
  try:
    ids = tok.tokenize_segment(tag, allow_special=True)
    if len(ids) == 1:
      return int(ids[0])
  except Exception:
    pass
  return None


class Qwen4TokenStreamParser:
  """Control-token-ID streaming parser for Qwen4 <think>...</think> and <tool_call>...</tool_call>."""

  def __init__(
    self,
    tok: Qwen4Tokenizer,
    *,
    expect_think: bool = True,
    stop_strs: list[str] | None = None,
    parse_protocol: bool = True,
  ):
    self.tok = tok
    self.parse_protocol = bool(parse_protocol)
    self.think_open_id = _control_token_id(tok, THINK_O) if parse_protocol else None
    self.think_close_id = _control_token_id(tok, THINK_C) if parse_protocol else None
    self.tool_open_id = _control_token_id(tok, TOOL_CALL_O) if parse_protocol else None
    self.tool_close_id = _control_token_id(tok, TOOL_CALL_C) if parse_protocol else None

    self.in_think = bool(expect_think and self.parse_protocol and self.think_close_id is not None)
    self.in_tool_call = False
    self._tool_parts: list[str] = []
    self.tool_calls: list[dict[str, typing.Any]] = []
    self._dec = tok.stream_decoder()

    self.stop_strs = [s for s in (stop_strs or []) if isinstance(s, str) and len(s) > 0]
    self._max_stop_len = max((len(s) for s in self.stop_strs), default=0)
    self._stop_buf = ""
    self.hit_stop = False

  def _emit_content_with_stop(self, text: str, *, final: bool = False) -> list[tuple[str, typing.Any]]:
    if not self.stop_strs:
      return [("content", text)] if text else []
    buf = self._stop_buf + text
    earliest = -1
    for s in self.stop_strs:
      idx = buf.find(s)
      if idx != -1 and (earliest == -1 or idx < earliest):
        earliest = idx
    if earliest != -1:
      self.hit_stop = True
      self._stop_buf = ""
      head = buf[:earliest]
      return [("content", head)] if head else []
    if final:
      self._stop_buf = ""
      return [("content", buf)] if buf else []
    keep = max(0, self._max_stop_len - 1)
    if len(buf) <= keep:
      self._stop_buf = buf
      return []
    emit = buf[:-keep] if keep > 0 else buf
    self._stop_buf = buf[-keep:] if keep > 0 else ""
    return [("content", emit)] if emit else []

  def feed_token(self, tid: int) -> list[tuple[str, typing.Any]]:
    if self.hit_stop:
      return []
    out: list[tuple[str, typing.Any]] = []
    tid_i = int(tid)

    if self.parse_protocol:
      if self.in_think:
        if tid_i == self.think_close_id:
          rem = self._dec(None)
          if rem:
            out.append(("reasoning_content", rem))
          self._dec = self.tok.stream_decoder()
          self.in_think = False
          return out
        if tid_i == self.think_open_id:
          return out
        txt = self._dec(tid_i)
        if txt:
          out.append(("reasoning_content", txt))
        return out

      if self.in_tool_call:
        if tid_i == self.tool_close_id:
          rem = self._dec(None)
          if rem:
            self._tool_parts.append(rem)
          self._dec = self.tok.stream_decoder()
          self.in_tool_call = False
          body = "".join(self._tool_parts)
          self._tool_parts.clear()
          match = _TOOLCALL_RE.fullmatch(TOOL_CALL_O + body + TOOL_CALL_C)
          if match is not None:
            tc = {
              "name": match.group("name"),
              "arguments": _parse_parameters(match.group("body")),
            }
            self.tool_calls.append(tc)
            out.append(("tool_call", tc))
          else:
            raw = TOOL_CALL_O + body + TOOL_CALL_C
            out.extend(self._emit_content_with_stop(raw, final=False))
          return out
        txt = self._dec(tid_i)
        if txt:
          self._tool_parts.append(txt)
        return out

      if self.tool_open_id is not None and tid_i == self.tool_open_id:
        rem = self._dec(None)
        if rem:
          out.extend(self._emit_content_with_stop(rem, final=False))
        if not self.hit_stop:
          out.extend(self._emit_content_with_stop("", final=True))
          self._dec = self.tok.stream_decoder()
          self.in_tool_call = True
          self._tool_parts.clear()
        return out

      if self.think_open_id is not None and tid_i == self.think_open_id:
        rem = self._dec(None)
        if rem:
          out.extend(self._emit_content_with_stop(rem, final=False))
        self._dec = self.tok.stream_decoder()
        self.in_think = True
        return out

    txt = self._dec(tid_i)
    if txt:
      out.extend(self._emit_content_with_stop(txt, final=False))
    return out

  def finish(self) -> list[tuple[str, typing.Any]]:
    out: list[tuple[str, typing.Any]] = []
    rem = self._dec(None)
    if self.in_think:
      if rem:
        out.append(("reasoning_content", rem))
    elif self.in_tool_call:
      if rem:
        self._tool_parts.append(rem)
      if self._tool_parts and not self.hit_stop:
        raw = TOOL_CALL_O + "".join(self._tool_parts)
        out.extend(self._emit_content_with_stop(raw, final=True))
      self._tool_parts.clear()
    else:
      if not self.hit_stop:
        out.extend(self._emit_content_with_stop(rem, final=True))
    return out


@dataclass
class _GenRequest:
  req_id: str
  prompt_ids: list[int]
  max_tokens: int
  temperature: float
  top_p: float
  top_k: int
  min_p: float
  repetition_penalty: float
  presence_penalty: float
  rng: np.random.Generator
  stop_ids: set[int]
  cancel_ev: threading.Event
  out_q: queue.Queue[tuple[str, typing.Any]] = field(default_factory=queue.Queue)

  # Worker-owned state
  slot: int = -1
  last_tok: int = -1
  generated: int = 0
  seen_tokens: set[int] = field(default_factory=set)
  mtp_eligible: bool = False
  t_enqueue: float = field(default_factory=time.perf_counter)
  t_prefill_start: float = 0.0
  t_prefill_end: float = 0.0
  t_first_tok: float = 0.0
  mtp_steps: int = 0
  mtp_accepted: int = 0


class Qwen4ServerEngine:
  """Dynamic hybrid batch scheduler: B=1 MTP(K=2) on lone slot 0, B=2..max_batch concurrent CUDA Graph."""

  def __init__(
    self,
    model: Qwen4TinygradModel,
    tok: Qwen4Tokenizer,
    *,
    model_alias: str = "qwen4-35b-a3b",
    max_batch: int = 4,
    use_mtp: bool = True,
    ple_bin_path: Path | None = None,
    default_reasoning_effort: str = "high",
    default_max_tokens: int = 16384,
    default_temperature: float = 0.6,
    default_top_p: float = 0.95,
    default_top_k: int = 20,
    draft_lm_head_mode: str = "nvfp4",
  ):
    self.model = model
    self.tok = tok
    self.model_alias = model_alias
    self.max_batch = max(1, int(max_batch))
    self.use_mtp = bool(use_mtp and model.mtp is not None)
    self.ple_bin_path = ple_bin_path
    self.default_reasoning_effort = default_reasoning_effort
    self.default_max_tokens = int(default_max_tokens)
    self.default_temperature = float(default_temperature)
    self.default_top_p = float(default_top_p)
    self.default_top_k = int(default_top_k)
    self.draft_lm_head_mode = draft_lm_head_mode

    if self.model.batch_size != self.max_batch:
      self.model.reset(batch_size=self.max_batch)

    self._cond = threading.Condition()
    self._pending: deque[_GenRequest] = deque()
    self._active: dict[int, _GenRequest] = {}
    self._stop_ev = threading.Event()
    self._total_requests = 0
    self._active_count_view = 0
    self._worker = threading.Thread(target=self._worker_loop, name="qwen4-gpu-worker", daemon=True)
    self._worker_started = False

  def start(self) -> None:
    if not self._worker_started:
      self._worker_started = True
      self._worker.start()

  def close(self) -> None:
    self._stop_ev.set()
    with self._cond:
      while self._pending:
        req = self._pending.popleft()
        req.out_q.put(("error", "Server shutting down"))
      self._cond.notify_all()
    if self._worker_started:
      self._worker.join(timeout=10.0)

  def warmup(self) -> None:
    """Capture prefill, B=1 MTP, B=1 single-slot, and B=max_batch decode CUDA Graphs before serving."""
    assert not self._worker_started, "Call warmup() before start()"
    t0 = time.perf_counter()
    dummy = [1, 2, 3, 4]
    # 1. Warm prefill (+ MTP sync when enabled)
    for _ in range(3):
      self.model.prefill_slot(0, dummy, reset_slot=True, sync_mtp=self.use_mtp)
    # 2. Warm B=1 MTP graphs
    if self.use_mtp:
      self.model.seed_mtp(5)
      for _ in range(3):
        self.model.mtp_decode_step()
      self.model.sync_state_slot_to_zero()
    # 3. Warm B=1 single-slot decode graph
    self.model.prefill_slot(0, dummy, reset_slot=True, sync_mtp=False)
    tok_cur = 5
    for _ in range(3):
      tok_cur, _ = self.model.decode_slot_step(0, tok_cur, return_logits=False)
    # 4. Warm B=max_batch multi-way decode graph
    if self.max_batch > 1:
      for s in range(self.max_batch):
        self.model.prefill_slot(s, dummy, reset_slot=True, sync_mtp=False)
      toks = [5] * self.max_batch
      for _ in range(3):
        toks, _ = self.model.decode_batch_greedy(toks, active_mask=[True] * self.max_batch, return_logits=False)
    # Clear logical slot bookkeeping without destroying captured CUDA graphs
    self.model.seq_pos = 0
    self.model.seq_positions = [0 for _ in range(self.model.batch_size)]
    self.model.token_histories = [[] for _ in range(self.model.batch_size)]
    self.model._mtp_active = False
    self.model._mtp_slot = 0
    self.model._mtp_base_pos = 0
    self.model._mtp_prev_emitted = []
    self.model._last_hyper_x = None
    dt = time.perf_counter() - t0
    print(f"[server] warmup done in {dt:.2f}s (graphs={self.graphs_captured()})", flush=True)

  def graphs_captured(self) -> dict[str, bool]:
    return {
      "prefill": bool(self.model._prefill_runner is not None and self.model._prefill_runner.is_captured),
      "decode_b1": bool(self.model._decode_runner is not None and self.model._decode_runner.is_captured),
      "decode_batch": bool(self.model._batch_decode_runner is not None and self.model._batch_decode_runner.is_captured),
      "mtp": bool(self.model._mtp_runner is not None and self.model._mtp_runner.is_captured),
    }

  def health_info(self) -> dict[str, typing.Any]:
    with self._cond:
      queued = len(self._pending)
      active = self._active_count_view
      total = self._total_requests
    ple_pages: int | None = None
    if self.ple_bin_path is not None and self.ple_bin_path.is_file():
      try:
        ple_pages = count_resident_pages(self.ple_bin_path)
      except Exception:
        ple_pages = None
    return {
      "status": "ok",
      "model": self.model_alias,
      "max_context": self.model.cfg.max_context,
      "max_batch": self.max_batch,
      "mtp": self.use_mtp,
      "mtp_k": self.model.mtp_k if self.use_mtp else 0,
      "draft_lm_head": self.draft_lm_head_mode if self.use_mtp else "disabled",
      "active_requests": active,
      "queued_requests": queued,
      "total_requests": total,
      "mem_avail_gib": _mem_avail_gib(),
      "ple_mincore_pages": ple_pages,
      "graphs_captured": self.graphs_captured(),
    }

  def submit(
    self,
    prompt_ids: list[int],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    repetition_penalty: float,
    presence_penalty: float,
    seed: int | None,
    cancel_ev: threading.Event,
    req_id: str,
  ) -> _GenRequest:
    if not prompt_ids:
      raise ValueError("Prompt must contain at least 1 token")
    if len(prompt_ids) > self.model.cfg.max_context:
      raise ValueError(
        f"Prompt length {len(prompt_ids)} exceeds max_context={self.model.cfg.max_context}"
      )
    if max_tokens < 1:
      raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    if temperature < 0.0:
      raise ValueError(f"temperature must be >= 0, got {temperature}")
    if not (0.0 < top_p <= 1.0):
      raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    rng = np.random.default_rng(int(seed) if seed is not None else None)
    req = _GenRequest(
      req_id=req_id,
      prompt_ids=list(prompt_ids),
      max_tokens=int(max_tokens),
      temperature=float(temperature),
      top_p=float(top_p),
      top_k=int(top_k),
      min_p=float(min_p),
      repetition_penalty=float(repetition_penalty),
      presence_penalty=float(presence_penalty),
      rng=rng,
      stop_ids={self.tok.eos_id, self.tok.eot_id},
      cancel_ev=cancel_ev,
    )
    with self._cond:
      self._total_requests += 1
      self._pending.append(req)
      self._cond.notify_all()
    return req

  def _finish_req(self, req: _GenRequest, finish_reason: str) -> None:
    if req.slot >= 0 and self._active.get(req.slot) is req:
      del self._active[req.slot]
      if req.slot == 0 and self.model._mtp_active:
        self.model._mtp_active = False
      req.slot = -1
    t_now = time.perf_counter()
    pf_s = max(0.0, req.t_prefill_end - req.t_prefill_start) if req.t_prefill_end > 0.0 else 0.0
    dec_s = max(0.0, t_now - req.t_first_tok) if req.t_first_tok > 0.0 else 0.0
    dec_toks = max(0, req.generated - 1)
    req.out_q.put((
      "done",
      {
        "finish_reason": finish_reason,
        "prompt_tokens": len(req.prompt_ids),
        "completion_tokens": req.generated,
        "timings": {
          "queue_s": round(max(0.0, (req.t_prefill_start or t_now) - req.t_enqueue), 4),
          "prefill_s": round(pf_s, 4),
          "prefill_tok_s": round(len(req.prompt_ids) / pf_s, 2) if pf_s > 1e-6 else 0.0,
          "decode_s": round(dec_s, 4),
          "decode_tok_s": round(dec_toks / dec_s, 2) if dec_s > 1e-6 and dec_toks > 0 else 0.0,
          "mtp_steps": req.mtp_steps,
          "avg_accepted": round(req.mtp_accepted / req.mtp_steps, 3) if req.mtp_steps > 0 else 0.0,
        },
      },
    ))

  def _sample_for(self, req: _GenRequest, logits_1d: np.ndarray) -> int:
    return sample_logits(
      logits_1d,
      temperature=req.temperature,
      top_p=req.top_p,
      top_k=req.top_k,
      min_p=req.min_p,
      repetition_penalty=req.repetition_penalty,
      presence_penalty=req.presence_penalty,
      seen_tokens=req.seen_tokens if (req.repetition_penalty != 1.0 or req.presence_penalty != 0.0) else None,
      rng=req.rng,
    )

  def _needs_logits(self, req: _GenRequest) -> bool:
    return (req.temperature > 0.0) or (req.repetition_penalty != 1.0) or (req.presence_penalty != 0.0)

  def _admit_pending(self) -> None:
    while len(self._active) < self.max_batch:
      with self._cond:
        if not self._pending:
          break
        req = self._pending.popleft()
        more_pending = len(self._pending) > 0

      if req.cancel_ev.is_set():
        self._finish_req(req, "cancelled")
        continue

      # Pick lowest free slot (idle server always selects slot 0 -> enables B=1 + MTP!)
      slot = next(s for s in range(self.max_batch) if s not in self._active)
      want_mtp = bool(self.use_mtp and slot == 0 and len(self._active) == 0 and not more_pending)

      # If slot 0 was actively running MTP, sync it cleanly to slot 0 before touching any other slot
      if self.model._mtp_active:
        self.model.sync_state_slot_to_zero()
        r0 = self._active.get(0)
        if r0 is not None:
          r0.mtp_eligible = False

      req.slot = slot
      req.t_prefill_start = time.perf_counter()
      try:
        logits_t = self.model.prefill_slot(
          slot,
          req.prompt_ids,
          reset_slot=True,
          sync_mtp=want_mtp,
          cancel_check=req.cancel_ev.is_set,
        )
        logits_np = logits_t.numpy().reshape(-1)
      except PrefillCancelledError:
        req.slot = -1
        self._finish_req(req, "cancelled")
        continue
      except Exception as e:
        req.slot = -1
        req.out_q.put(("error", f"Prefill failed: {e}"))
        continue

      req.t_prefill_end = time.perf_counter()
      req.t_first_tok = req.t_prefill_end
      if req.repetition_penalty != 1.0 or req.presence_penalty != 0.0:
        req.seen_tokens.update(req.prompt_ids)
      first_tok = self._sample_for(req, logits_np)
      req.last_tok = first_tok
      req.mtp_eligible = want_mtp

      if first_tok in req.stop_ids:
        self._finish_req(req, "stop")
        continue

      req.generated = 1
      req.seen_tokens.add(first_tok)
      req.out_q.put(("token", first_tok))

      if req.cancel_ev.is_set():
        self._finish_req(req, "cancelled")
      elif req.generated >= req.max_tokens:
        self._finish_req(req, "length")
      elif self.model.seq_positions[slot] >= self.model.cfg.max_context:
        self._finish_req(req, "length")
      else:
        self._active[slot] = req

  def _step_active(self) -> None:
    # Prune any cancelled or context-exhausted requests before launching GPU step
    for slot in list(self._active.keys()):
      req = self._active[slot]
      if req.cancel_ev.is_set():
        self._finish_req(req, "cancelled")
      elif self.model.seq_positions[slot] >= self.model.cfg.max_context:
        self._finish_req(req, "length")

    n_active = len(self._active)
    if n_active == 0:
      return

    # Path A: Single active request on slot 0 -> B=1 + MTP(K=2) when eligible & context allows
    if n_active == 1 and 0 in self._active:
      req = self._active[0]
      can_mtp = (
        req.mtp_eligible
        and self.use_mtp
        and (self.model.seq_pos + self.model.t_v <= self.model.cfg.max_context)
      )
      if can_mtp:
        try:
          if not self.model._mtp_active:
            self.model.seed_mtp(req.last_tok)
          emitted, n_acc, _timing = self.model.mtp_decode_step(
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            min_p=req.min_p,
            repetition_penalty=req.repetition_penalty,
            presence_penalty=req.presence_penalty,
            seen_tokens=req.seen_tokens if (req.repetition_penalty != 1.0 or req.presence_penalty != 0.0) else None,
            rng=req.rng,
          )
          req.mtp_steps += 1
          req.mtp_accepted += n_acc
        except Exception as e:
          self._active.pop(0, None)
          req.slot = -1
          self.model._mtp_active = False
          req.out_q.put(("error", f"MTP decode failed: {e}"))
          return

        for tid in emitted:
          if tid in req.stop_ids:
            self._finish_req(req, "stop")
            return
          req.generated += 1
          req.last_tok = tid
          req.seen_tokens.add(tid)
          req.out_q.put(("token", tid))
          if req.cancel_ev.is_set():
            self._finish_req(req, "cancelled")
            return
          if req.generated >= req.max_tokens:
            self._finish_req(req, "length")
            return
        if self.model.seq_positions[0] >= self.model.cfg.max_context:
          self._finish_req(req, "length")
        return

    # Path B: Single active request on ANY slot (MTP disabled, slot > 0, or tail near max_context)
    if n_active == 1:
      slot, req = next(iter(self._active.items()))
      if self.model._mtp_active:
        self.model.sync_state_slot_to_zero()
      req.mtp_eligible = False
      need_logits = self._needs_logits(req)
      try:
        greedy_tok, logits_np = self.model.decode_slot_step(slot, req.last_tok, return_logits=need_logits)
      except Exception as e:
        self._active.pop(slot, None)
        req.slot = -1
        req.out_q.put(("error", f"Decode failed: {e}"))
        return
      next_tok = self._sample_for(req, logits_np) if (need_logits and logits_np is not None) else greedy_tok
      if next_tok in req.stop_ids:
        self._finish_req(req, "stop")
        return
      req.generated += 1
      req.last_tok = next_tok
      req.seen_tokens.add(next_tok)
      req.out_q.put(("token", next_tok))
      if req.cancel_ev.is_set():
        self._finish_req(req, "cancelled")
      elif req.generated >= req.max_tokens or self.model.seq_positions[slot] >= self.model.cfg.max_context:
        self._finish_req(req, "length")
      return

    # Path C: 2..max_batch concurrent active requests -> B=max_batch heterogeneous CUDA Graph
    if self.model._mtp_active:
      self.model.sync_state_slot_to_zero()
    for req in self._active.values():
      req.mtp_eligible = False

    B = self.model.batch_size
    tok_ids = [0] * B
    active_mask = [False] * B
    need_logits = False
    for slot, req in self._active.items():
      tok_ids[slot] = req.last_tok
      active_mask[slot] = True
      if self._needs_logits(req):
        need_logits = True

    try:
      greedy_toks, logits_batch = self.model.decode_batch_greedy(
        tok_ids, active_mask=active_mask, return_logits=need_logits,
      )
    except Exception as e:
      for slot in list(self._active.keys()):
        req = self._active.pop(slot)
        req.slot = -1
        req.out_q.put(("error", f"Batch decode failed: {e}"))
      return

    for slot in list(self._active.keys()):
      req = self._active[slot]
      if self._needs_logits(req) and logits_batch is not None:
        next_tok = self._sample_for(req, logits_batch[slot])
      else:
        next_tok = int(greedy_toks[slot])
      if next_tok in req.stop_ids:
        self._finish_req(req, "stop")
        continue
      req.generated += 1
      req.last_tok = next_tok
      req.seen_tokens.add(next_tok)
      req.out_q.put(("token", next_tok))
      if req.cancel_ev.is_set():
        self._finish_req(req, "cancelled")
      elif req.generated >= req.max_tokens or self.model.seq_positions[slot] >= self.model.cfg.max_context:
        self._finish_req(req, "length")

  def _worker_loop(self) -> None:
    while not self._stop_ev.is_set():
      with self._cond:
        self._active_count_view = len(self._active)
        if not self._active and not self._pending:
          self._cond.wait(timeout=0.2)
          continue
      self._admit_pending()
      with self._cond:
        self._active_count_view = len(self._active)
      if self._active:
        self._step_active()
        with self._cond:
          self._active_count_view = len(self._active)


def _format_openai_tool_calls(tool_calls: list[dict[str, typing.Any]]) -> list[dict[str, typing.Any]]:
  return [
    {
      "id": f"call_{uuid.uuid4().hex[:24]}",
      "type": "function",
      "function": {
        "name": tc["name"],
        "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
      },
    }
    for tc in tool_calls
  ]


def _make_handler(engine: Qwen4ServerEngine):
  class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
      print(f"[http] {self.address_string()} - {fmt % args}", flush=True)

    def _is_disconnected(self) -> bool:
      try:
        r, _, _ = select.select([self.connection], [], [], 0.0)
        if not r:
          return False
        data = self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
        return len(data) == 0
      except BlockingIOError:
        return False
      except OSError:
        return True

    def _send_cors_headers(self) -> None:
      self.send_header("Access-Control-Allow-Origin", "*")
      self.send_header("Access-Control-Allow-Headers", "*")
      self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send_json(self, code: int, obj: dict[str, typing.Any]) -> None:
      body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
      self.send_response(code)
      self.send_header("Content-Type", "application/json; charset=utf-8")
      self.send_header("Content-Length", str(len(body)))
      self._send_cors_headers()
      self.end_headers()
      self.wfile.write(body)
      self.wfile.flush()

    def _send_sse(self, payload: dict[str, typing.Any] | str) -> bool:
      data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
      try:
        self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
        self.wfile.flush()
        return True
      except (BrokenPipeError, ConnectionResetError, OSError):
        return False

    def _send_sse_comment(self, text: str = "keepalive") -> bool:
      try:
        self.wfile.write(f": {text}\n\n".encode("utf-8"))
        self.wfile.flush()
        return True
      except (BrokenPipeError, ConnectionResetError, OSError):
        return False

    def do_OPTIONS(self) -> None:
      self.send_response(204)
      self._send_cors_headers()
      self.send_header("Content-Length", "0")
      self.end_headers()

    def do_GET(self) -> None:
      path = self.path.split("?", 1)[0]
      if path == "/health":
        self._send_json(200, engine.health_info())
      elif path == "/v1/models":
        self._send_json(200, {
          "object": "list",
          "data": [{
            "id": engine.model_alias,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "qwen4-tinygrad",
            "max_model_len": engine.model.cfg.max_context,
          }],
        })
      else:
        self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})

    def do_POST(self) -> None:
      path = self.path.split("?", 1)[0]
      if path not in ("/v1/chat/completions", "/v1/completions"):
        self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})
        return

      try:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        body = json.loads(raw.decode("utf-8"))
        if not isinstance(body, dict):
          raise ValueError("Request body must be a JSON object")
      except Exception as e:
        self._send_json(400, {"error": {"message": f"Invalid JSON: {e}", "type": "invalid_request_error"}})
        return

      is_chat = path == "/v1/chat/completions"
      stream = bool(body.get("stream", False))
      stream_opts = body.get("stream_options") or {}
      include_usage = bool(isinstance(stream_opts, dict) and stream_opts.get("include_usage", False))

      raw_max = body.get("max_completion_tokens", body.get("max_tokens"))
      max_tokens = engine.default_max_tokens if raw_max is None else int(raw_max)
      temperature = float(engine.default_temperature if body.get("temperature") is None else body["temperature"])
      top_p = float(engine.default_top_p if body.get("top_p") is None else body["top_p"])
      top_k = int(engine.default_top_k if body.get("top_k") is None else body["top_k"])
      min_p = float(0.0 if body.get("min_p") is None else body["min_p"])
      repetition_penalty = float(1.0 if body.get("repetition_penalty") is None else body["repetition_penalty"])
      presence_penalty = float(0.0 if body.get("presence_penalty") is None else body["presence_penalty"])
      seed = body.get("seed")
      stop_raw = body.get("stop")
      if isinstance(stop_raw, str):
        stop_strs = [stop_raw]
      elif isinstance(stop_raw, list):
        stop_strs = [str(s) for s in stop_raw if isinstance(s, str) and s]
      else:
        stop_strs = []

      expect_think = False
      try:
        if is_chat:
          messages = body.get("messages")
          if not isinstance(messages, list) or not messages:
            raise ValueError("`messages` must be a non-empty list")
          tools = body.get("tools")
          ctk = body.get("chat_template_kwargs") or {}
          if not isinstance(ctk, dict):
            raise ValueError("`chat_template_kwargs` must be an object")
          en_think = body.get("enable_thinking", ctk.get("enable_thinking"))
          raw_effort = body.get("reasoning_effort", ctk.get("reasoning_effort"))
          effort = normalize_reasoning_effort(
            raw_effort, en_think, default_effort=engine.default_reasoning_effort,
          )
          preserve_thinking = bool(body.get("preserve_thinking", ctk.get("preserve_thinking", True)))
          prompt_ids = engine.tok.render_messages(
            messages,
            tools=tools,
            add_generation_prompt=True,
            reasoning_effort=effort,
            preserve_thinking=preserve_thinking,
          )
          expect_think = (effort != "off")
        else:
          prompt = body.get("prompt")
          if isinstance(prompt, list) and prompt and all(isinstance(x, int) for x in prompt):
            prompt_ids = [int(x) for x in prompt]
          elif isinstance(prompt, str) and prompt:
            prompt_ids = engine.tok.encode(prompt, allow_special=True)
          else:
            raise ValueError("`prompt` must be a non-empty string or list of token IDs")
      except Exception as e:
        self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        return

      req_id = f"{'chatcmpl' if is_chat else 'cmpl'}-{uuid.uuid4().hex[:24]}"
      created = int(time.time())
      cancel_ev = threading.Event()
      try:
        req = engine.submit(
          prompt_ids,
          max_tokens=max_tokens,
          temperature=temperature,
          top_p=top_p,
          top_k=top_k,
          min_p=min_p,
          repetition_penalty=repetition_penalty,
          presence_penalty=presence_penalty,
          seed=seed,
          cancel_ev=cancel_ev,
          req_id=req_id,
        )
      except Exception as e:
        self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        return

      parser = Qwen4TokenStreamParser(
        engine.tok,
        expect_think=expect_think,
        stop_strs=stop_strs,
        parse_protocol=is_chat,
      )

      if stream:
        self._handle_stream(req, parser, is_chat=is_chat, req_id=req_id, created=created, include_usage=include_usage)
      else:
        self._handle_non_stream(req, parser, is_chat=is_chat, req_id=req_id, created=created)

    def _handle_stream(
      self,
      req: _GenRequest,
      parser: Qwen4TokenStreamParser,
      *,
      is_chat: bool,
      req_id: str,
      created: int,
      include_usage: bool,
    ) -> None:
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream; charset=utf-8")
      self.send_header("Cache-Control", "no-cache")
      self.send_header("Connection", "close")
      self._send_cors_headers()
      self.end_headers()
      self.close_connection = True

      role_sent = False
      tool_call_idx = 0
      done_info: dict[str, typing.Any] = {}
      last_keepalive = time.perf_counter()

      def _emit_events(events: list[tuple[str, typing.Any]]) -> bool:
        nonlocal role_sent, tool_call_idx
        for ev_k, ev_v in events:
          if is_chat:
            if not role_sent:
              role_sent = True
              if not self._send_sse({
                "id": req_id, "object": "chat.completion.chunk", "created": created,
                "model": engine.model_alias,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
              }):
                return False
            if ev_k == "tool_call":
              tc_delta = {
                "index": tool_call_idx,
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                  "name": ev_v["name"],
                  "arguments": json.dumps(ev_v["arguments"], ensure_ascii=False),
                },
              }
              tool_call_idx += 1
              delta: dict[str, typing.Any] = {"tool_calls": [tc_delta]}
            else:
              delta = {ev_k: ev_v}
            if not self._send_sse({
              "id": req_id, "object": "chat.completion.chunk", "created": created,
              "model": engine.model_alias,
              "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }):
              return False
          else:
            if not self._send_sse({
              "id": req_id, "object": "text_completion", "created": created,
              "model": engine.model_alias,
              "choices": [{"index": 0, "text": str(ev_v), "finish_reason": None}],
            }):
              return False
        return True

      while True:
        try:
          ev_type, ev_val = req.out_q.get(timeout=0.5)
        except queue.Empty:
          if self._is_disconnected():
            req.cancel_ev.set()
            return
          now = time.perf_counter()
          if now - last_keepalive >= 2.0:
            last_keepalive = now
            if not self._send_sse_comment("keepalive"):
              req.cancel_ev.set()
              return
          continue

        if ev_type == "token":
          events = parser.feed_token(int(ev_val))
          if events and not _emit_events(events):
            req.cancel_ev.set()
            return
          if parser.hit_stop:
            req.cancel_ev.set()
        elif ev_type == "done":
          done_info = ev_val
          break
        elif ev_type == "error":
          self._send_sse({"error": {"message": str(ev_val), "type": "server_error"}})
          self._send_sse("[DONE]")
          return

      tail_events = parser.finish()
      if tail_events and not _emit_events(tail_events):
        return

      finish_reason = done_info.get("finish_reason", "stop")
      if parser.hit_stop:
        finish_reason = "stop"
      elif is_chat and parser.tool_calls and finish_reason == "stop":
        finish_reason = "tool_calls"

      if is_chat:
        if not role_sent:
          self._send_sse({
            "id": req_id, "object": "chat.completion.chunk", "created": created,
            "model": engine.model_alias,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
          })
        self._send_sse({
          "id": req_id, "object": "chat.completion.chunk", "created": created,
          "model": engine.model_alias,
          "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        })
      else:
        self._send_sse({
          "id": req_id, "object": "text_completion", "created": created,
          "model": engine.model_alias,
          "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
        })

      if include_usage:
        pt = int(done_info.get("prompt_tokens", len(req.prompt_ids)))
        ct = int(done_info.get("completion_tokens", 0))
        self._send_sse({
          "id": req_id,
          "object": "chat.completion.chunk" if is_chat else "text_completion",
          "created": created,
          "model": engine.model_alias,
          "choices": [],
          "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
          "timings": done_info.get("timings"),
        })
      self._send_sse("[DONE]")

    def _handle_non_stream(
      self,
      req: _GenRequest,
      parser: Qwen4TokenStreamParser,
      *,
      is_chat: bool,
      req_id: str,
      created: int,
    ) -> None:
      reasoning_parts: list[str] = []
      content_parts: list[str] = []
      done_info: dict[str, typing.Any] = {}

      def _collect(events: list[tuple[str, typing.Any]]) -> None:
        for ev_k, ev_v in events:
          if ev_k == "reasoning_content":
            reasoning_parts.append(str(ev_v))
          elif ev_k == "content":
            content_parts.append(str(ev_v))

      while True:
        try:
          ev_type, ev_val = req.out_q.get(timeout=0.5)
        except queue.Empty:
          if self._is_disconnected():
            req.cancel_ev.set()
            return
          continue

        if ev_type == "token":
          _collect(parser.feed_token(int(ev_val)))
          if parser.hit_stop:
            req.cancel_ev.set()
        elif ev_type == "done":
          done_info = ev_val
          break
        elif ev_type == "error":
          self._send_json(500, {"error": {"message": str(ev_val), "type": "server_error"}})
          return

      _collect(parser.finish())
      if req.cancel_ev.is_set() and not parser.hit_stop:
        return

      finish_reason = done_info.get("finish_reason", "stop")
      if parser.hit_stop:
        finish_reason = "stop"
      tool_calls_out = _format_openai_tool_calls(parser.tool_calls) if (is_chat and parser.tool_calls) else []
      if tool_calls_out and finish_reason == "stop":
        finish_reason = "tool_calls"

      pt = int(done_info.get("prompt_tokens", len(req.prompt_ids)))
      ct = int(done_info.get("completion_tokens", 0))
      usage_obj = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}

      if is_chat:
        content_str = "".join(content_parts)
        msg: dict[str, typing.Any] = {
          "role": "assistant",
          "content": content_str if content_str else (None if tool_calls_out else ""),
        }
        if reasoning_parts:
          msg["reasoning_content"] = "".join(reasoning_parts)
        if tool_calls_out:
          msg["tool_calls"] = tool_calls_out
        self._send_json(200, {
          "id": req_id,
          "object": "chat.completion",
          "created": created,
          "model": engine.model_alias,
          "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
          "usage": usage_obj,
          "timings": done_info.get("timings"),
        })
      else:
        self._send_json(200, {
          "id": req_id,
          "object": "text_completion",
          "created": created,
          "model": engine.model_alias,
          "choices": [{"index": 0, "text": "".join(content_parts), "finish_reason": finish_reason}],
          "usage": usage_obj,
          "timings": done_info.get("timings"),
        })

  return Handler


def create_http_server(host: str, port: int, engine: Qwen4ServerEngine) -> ThreadingHTTPServer:
  class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

  return ReusableThreadingHTTPServer((host, port), _make_handler(engine))


def main() -> None:
  ap = argparse.ArgumentParser(
    description="OpenAI-compatible HTTP server for Qwen4-35B-A3B NVFP4 + Hybrid MTP + Multi-way Batch (pure tinygrad)."
  )
  ap.add_argument("--model", type=Path, default=Path("/mnt/x10/qwen4-35b-a3b/packed"))
  ap.add_argument("--model-alias", type=str, default="qwen4-35b-a3b")
  ap.add_argument("--host", type=str, default="127.0.0.1")
  ap.add_argument("--port", type=int, default=8892)
  ap.add_argument("--max-context", "--max-ctx", dest="max_context", type=int, default=262144)
  ap.add_argument("--max-batch", type=int, default=4)
  ap.add_argument("--mtp", dest="mtp", action="store_true", default=True)
  ap.add_argument("--no-mtp", dest="mtp", action="store_false")
  ap.add_argument("--mtp-k", type=int, default=2)
  ap.add_argument("--draft-lm-head", choices=["nvfp4", "bf16x"], default="nvfp4")
  ap.add_argument("--ple-cache-mb", type=int, default=2048)
  ap.add_argument("--default-reasoning-effort", choices=["off", "low", "high", "xhigh"], default="high")
  ap.add_argument("--default-max-tokens", type=int, default=16384)
  ap.add_argument("--default-temperature", type=float, default=0.6)
  ap.add_argument("--default-top-p", type=float, default=0.95)
  ap.add_argument("--default-top-k", type=int, default=20)
  ap.add_argument("--warmup", dest="warmup", action="store_true", default=True)
  ap.add_argument("--no-warmup", dest="warmup", action="store_false")
  args = ap.parse_args()

  t0 = time.perf_counter()
  tok = load_qwen4_tokenizer(args.model)
  model = load_qwen4_packed(
    args.model,
    max_context=args.max_context,
    ple_cache_mb=args.ple_cache_mb,
    device="CUDA",
    use_cuda_graph=True,
    enable_mtp=args.mtp,
    mtp_k=args.mtp_k,
    draft_lm_head_mode=args.draft_lm_head,
    batch_size=args.max_batch,
  )
  ple_bin_path: Path | None = None
  if model.ple_meta is not None and "bin_file" in model.ple_meta:
    ple_bin_path = args.model / str(model.ple_meta["bin_file"])

  engine = Qwen4ServerEngine(
    model,
    tok,
    model_alias=args.model_alias,
    max_batch=args.max_batch,
    use_mtp=args.mtp,
    ple_bin_path=ple_bin_path,
    default_reasoning_effort=args.default_reasoning_effort,
    default_max_tokens=args.default_max_tokens,
    default_temperature=args.default_temperature,
    default_top_p=args.default_top_p,
    default_top_k=args.default_top_k,
    draft_lm_head_mode=args.draft_lm_head,
  )
  print(f"[server] loaded {args.model} in {time.perf_counter() - t0:.2f}s", flush=True)
  if args.warmup:
    engine.warmup()
  engine.start()

  srv = create_http_server(args.host, args.port, engine)

  def _handle_sigterm(_signum, _frame):
    threading.Thread(target=srv.shutdown, daemon=True).start()

  signal.signal(signal.SIGTERM, _handle_sigterm)

  print(
    f"[server] listening on http://{args.host}:{args.port} "
    f"(model={args.model_alias}, max_context={args.max_context}, max_batch={args.max_batch}, "
    f"mtp={engine.use_mtp}, mtp_k={args.mtp_k}, draft_lm_head={args.draft_lm_head}, "
    f"default_reasoning_effort={args.default_reasoning_effort}, default_max_tokens={args.default_max_tokens})",
    flush=True,
  )
  try:
    srv.serve_forever()
  except KeyboardInterrupt:
    pass
  finally:
    srv.server_close()
    engine.close()
    model.close()


if __name__ == "__main__":
  main()
