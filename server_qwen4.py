"""OpenAI-compatible HTTP server for Qwen4-35B-A3B on DGX Spark (GB10, pure tinygrad).

Dynamic serving architecture:
- Multi-Way Batched MTP (K=2) across B=1..max_batch concurrent requests
- Multi-Way Batched DFlash2 block-diffusion speculative decoding (B=1 adaptive T_v in {4, 8}; B=2..4 T_v=4)
- PrefixCheckpointCache with chunked prefill interleaving and GPU Top-64 sampling
- Lossless 256K FP16 KV cache (default max_context=262144, max_batch=4) and O_DIRECT + io_uring NVMe PLE (mincore=0)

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
import math
import os
from pathlib import Path
import queue
import select
import signal
import socket
import sys
import threading
import time
import traceback
import typing
from urllib.parse import parse_qs, urlsplit
import uuid

import numpy as np
from tinygrad import Device

from encoding_qwen4 import (
  THINK_C,
  THINK_O,
  TOOL_CALL_C,
  TOOL_CALL_O,
  _TOOLCALL_RE,
  _parse_parameters,
)
from model_qwen4 import (
  PrefixCheckpointCache,
  PrefillCancelledError,
  Qwen4TinygradModel,
  _certify_penalized_topk,
  load_qwen4_with_tokenizer,
  sample_from_topk,
  sample_logits,
)
from ple_nvme import batch_row_ids, count_resident_pages
from prefix_radix import BLOCK_TOKENS
from tokenizer_qwen4 import Qwen4Tokenizer
from vision_qwen4 import (
  compute_interleaved_mrope_cos_sin,
  compute_rope_index,
  expand_image_pad_ids,
  load_image_rgb,
  preprocess_images,
)

_UNSET = object()


def _validate_temperature(val: typing.Any, name: str = "temperature") -> float:
  if isinstance(val, bool) or not isinstance(val, (int, float)):
    raise ValueError(f"{name} must be a non-negative number, got {val!r}")
  fval = float(val)
  if not math.isfinite(fval) or fval < 0.0:
    raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
  return fval


def _validate_thinking_budget(val: typing.Any, name: str = "thinking_token_budget") -> int | None:
  """Validate a per-request or default thinking token budget (`>= 0` cap, or `-1`/`None` for unlimited)."""
  if val is None:
    return None
  if isinstance(val, bool) or not isinstance(val, int):
    raise ValueError(f"{name} must be an integer >= 0 or -1/null, got {val!r}")
  if val == -1:
    return None
  if val < -1:
    raise ValueError(f"{name} must be >= 0 or -1 (unlimited), got {val!r}")
  return int(val)


def _resolve_thinking_budget_pair(mapping: dict[str, typing.Any]) -> typing.Any:
  """Resolve `thinking_token_budget` / `max_thinking_tokens` from a request dict, or `_UNSET` if absent."""
  ttb = mapping.get("thinking_token_budget", _UNSET)
  mtt = mapping.get("max_thinking_tokens", _UNSET)
  if ttb is _UNSET and mtt is _UNSET:
    return _UNSET
  v_ttb = _validate_thinking_budget(ttb, "thinking_token_budget") if ttb is not _UNSET else _UNSET
  v_mtt = _validate_thinking_budget(mtt, "max_thinking_tokens") if mtt is not _UNSET else _UNSET
  if v_ttb is not _UNSET and v_mtt is not _UNSET and v_ttb != v_mtt:
    raise ValueError("Conflicting thinking_token_budget and max_thinking_tokens")
  return v_mtt if v_ttb is _UNSET else v_ttb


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

_REASONING_EFFORT_RANK: dict[str, int] = {
  "off": 0,
  "low": 1,
  "high": 2,
  "xhigh": 3,
}


def _validate_max_reasoning_effort(
  val: typing.Any, name: str = "max_reasoning_effort"
) -> str | None:
  if val is None:
    return None
  key = str(val).strip().lower()
  if key not in _REASONING_EFFORT_RANK:
    raise ValueError(
      f"Unsupported {name}={val!r}; expected one of off/low/high/xhigh"
    )
  return key


def clamp_reasoning_effort(effort: str, max_effort: str | None) -> str:
  if effort not in _REASONING_EFFORT_RANK:
    raise ValueError(
      f"Unsupported reasoning_effort={effort!r}; expected one of off/low/high/xhigh"
    )
  cap = _validate_max_reasoning_effort(max_effort)
  if cap is None:
    return effort
  return cap if _REASONING_EFFORT_RANK[effort] > _REASONING_EFFORT_RANK[cap] else effort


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


# Opt-in client compatibility filter (default OFF) for `pi >= 1.9.1`
# (`dist/core/system-prompt.js`), which appends a `<model>` section specifically
# so Qwen4 reasons more on agent turns:
#   <model>
#   You are powered by the model <name> (id: <id>, provider: <provider>).
#   </model>
# In strict review / low-effort workloads (e.g. Needlefish `effort=low`), that
# single section inflates Qwen4 reasoning tokens ~2.5x (~166 -> ~423 tok/req)
# and causes overthinking/timeouts. This filter is strictly opt-in via
# `--strip-pi-model-section` (`STRIP_PI_MODEL_SECTION=1`), only inspects
# `system` and `developer` messages, never mutates caller objects, and records
# every stripped request in `/health`, `[req]` logs, and response `timings`.
_PI_MODEL_OPEN = "<model>\n"
_PI_MODEL_CLOSE = "\n</model>"
_PI_MODEL_PREFIX = "You are powered by the model "


def _is_pi_model_line(line: str) -> bool:
  """Validate pi >= 1.9.1's single `<model>` line in linear time without regex backtracking."""
  if not (line.startswith(_PI_MODEL_PREFIX) and line.endswith(").")):
    return False
  inner = line[len(_PI_MODEL_PREFIX):-2]
  p_sep = inner.rfind(", provider: ")
  if p_sep != -1:
    id_sep = inner.rfind(" (id: ", 0, p_sep)
    if id_sep > 0:
      name_s = inner[:id_sep]
      id_s = inner[id_sep + 6:p_sep]
      prov_s = inner[p_sep + 12:]
      return bool(name_s and id_s and prov_s)
  p_only = inner.rfind(" (provider: ")
  if p_only > 0:
    name_s = inner[:p_only]
    prov_s = inner[p_only + 12:]
    return bool(name_s and prov_s)
  return False


def _strip_pi_model_section_text(text: str) -> tuple[str, int]:
  """Strip pi >= 1.9.1 `<model>...</model>` blocks in strict O(N) time."""
  if _PI_MODEL_OPEN not in text:
    return text, 0
  parts: list[str] = []
  cursor = 0
  scan = 0
  stripped = 0
  n_text = len(text)
  open_len = len(_PI_MODEL_OPEN)
  close_len = len(_PI_MODEL_CLOSE)
  while scan < n_text:
    idx = text.find(_PI_MODEL_OPEN, scan)
    if idx == -1:
      break
    body_start = idx + open_len
    body_end = text.find("\n", body_start)
    if body_end == -1:
      break
    if text.startswith(_PI_MODEL_CLOSE, body_end) and _is_pi_model_line(text[body_start:body_end]):
      rm_start = idx
      rm_end = body_end + close_len
      if rm_start >= 2 and text[rm_start - 2:rm_start] == "\n\n":
        rm_start -= 2
      elif rm_end + 2 <= n_text and text[rm_end:rm_end + 2] == "\n\n":
        rm_end += 2
      parts.append(text[cursor:rm_start])
      cursor = rm_end
      scan = rm_end
      stripped += 1
      continue
    # Handle nested `<model>\n<model>\n...` without rescanning past `body_end`.
    if text.startswith(_PI_MODEL_OPEN, body_start):
      scan = body_start
    else:
      scan = body_end + 1
  if stripped == 0:
    return text, 0
  parts.append(text[cursor:])
  return "".join(parts), stripped


def strip_pi_model_section_from_messages(
  messages: list[typing.Any],
) -> tuple[list[typing.Any], int]:
  """Return `(new_messages, stripped_count)` with pi >= 1.9.1's `<model>` section removed.

  Only inspects `system` and `developer` messages (string content or OpenAI
  text-part lists). Never mutates `messages` or its element dicts in place, and
  never touches `user`, `assistant`, or `tool` messages.
  """
  stripped_count = 0
  out_messages: list[typing.Any] = []
  for m in messages:
    if not isinstance(m, dict) or m.get("role") not in ("system", "developer"):
      out_messages.append(m)
      continue
    content = m.get("content")
    if isinstance(content, str):
      new_content, n = _strip_pi_model_section_text(content)
      if n > 0:
        out_messages.append({**m, "content": new_content})
        stripped_count += n
      else:
        out_messages.append(m)
    elif isinstance(content, list):
      msg_changed = False
      new_parts: list[typing.Any] = []
      for part in content:
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
          new_text, n = _strip_pi_model_section_text(part["text"])
          if n > 0:
            new_parts.append({**part, "text": new_text})
            stripped_count += n
            msg_changed = True
            continue
        new_parts.append(part)
      out_messages.append({**m, "content": new_parts} if msg_changed else m)
    else:
      out_messages.append(m)
  if stripped_count == 0:
    return messages, 0
  return out_messages, stripped_count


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
        if not self.hit_stop:
          out.extend(self._emit_content_with_stop("", final=True))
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
      if self._stop_buf and not self.hit_stop:
        out.extend(self._emit_content_with_stop("", final=True))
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
class _PlePrefetchJob:
  offset: int
  n_tokens: int
  cancel_ev: threading.Event = field(default_factory=threading.Event)
  done_ev: threading.Event = field(default_factory=threading.Event)
  thread: threading.Thread | None = None
  result: np.ndarray | None = None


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
  expect_think: bool = False
  thinking_temperature: float | None = None
  max_thinking_tokens: int | None = None
  reasoning_effort: str | None = None
  reasoning_effort_capped_from: str | None = None
  pi_model_section_stripped: bool = False
  out_q: queue.Queue[tuple[str, typing.Any]] = field(default_factory=queue.Queue)

  # Worker-owned state
  slot: int = -1
  last_tok: int = -1
  generated: int = 0
  reasoning_tokens: int = 0
  in_thinking: bool = False
  thinking_budget_forced: bool = False
  cached_tokens: int = 0
  prefill_tokens_run: int = 0
  prefill_suffix: list[int] | None = None
  prefill_offset: int = 0
  prefill_reset_slot: bool = True
  prefill_sync_mtp: bool = False
  prefill_sync_dflash2: bool = False
  prefill_split_offs: list[int] = field(default_factory=list)
  prefill_dflash2_ends: list[int] = field(default_factory=list)
  seen_tokens: set[int] = field(default_factory=set)
  mtp_eligible: bool = False
  dflash2_eligible: bool = False
  dflash2_tv: int = 8
  dflash2_ema_acc: float = 3.5
  mode: str = "dec_b1"
  t_enqueue: float = field(default_factory=time.perf_counter)
  t_prefill_start: float = 0.0
  t_prefill_end: float = 0.0
  t_first_tok: float = 0.0
  mtp_steps: int = 0
  mtp_accepted: int = 0
  dflash2_steps: int = 0
  dflash2_accepted: int = 0
  dflash2_tv4_steps: int = 0
  dflash2_tv6_steps: int = 0
  dflash2_tv8_steps: int = 0
  ple_prefetch_job: _PlePrefetchJob | None = None
  pixel_values: np.ndarray | None = None
  image_grid_thw: np.ndarray | None = None
  image_embeds: np.ndarray | None = None
  mrope_cos: np.ndarray | None = None
  mrope_sin: np.ndarray | None = None
  next_rope_pos: int | None = None
  is_multimodal: bool = False


class Qwen4ServerEngine:
  """Multi-way Batched MTP(K=2) + Prefix Checkpoint Cache + Chunked Prefill + GPU Top-64 scheduler."""

  def __init__(
    self,
    model: Qwen4TinygradModel,
    tok: Qwen4Tokenizer,
    *,
    model_alias: str = "qwen4-35b-a3b",
    max_batch: int = 4,
    use_mtp: bool = True,
    use_dflash2: bool = False,
    dflash2_adaptive_tv: bool = True,
    dflash2_tree: bool = False,
    dflash2_sched: str = "adaptive",
    ple_bin_path: Path | None = None,
    default_reasoning_effort: str = "high",
    max_reasoning_effort: str | None = None,
    default_max_tokens: int = 16384,
    default_temperature: float = 0.6,
    default_thinking_temperature: float | None = None,
    default_max_thinking_tokens: int | None = None,
    default_top_p: float = 0.95,
    default_top_k: int = 20,
    draft_lm_head_mode: str = "nvfp4",
    max_checkpoints: int = 48,
    max_checkpoint_gb: float = 6.0,
    min_prefix_cache_tokens: int = 64,
    prefill_decode_steps: int = 1,
    prefix_ssd_dir: Path | None = None,
    prefix_ssd_gb: float = 0.0,
    allow_local_images: bool = True,
    strip_pi_model_section: bool = False,
    on_worker_fatal: typing.Callable[[str], None] | None = None,
  ):
    self.model = model
    self.tok = tok
    self.model_alias = model_alias
    self.max_batch = max(1, int(max_batch))
    self.allow_local_images = bool(allow_local_images)
    self.strip_pi_model_section = bool(strip_pi_model_section)
    self.use_dflash2 = bool(use_dflash2 and model.dflash2 is not None)
    self.dflash2_tree = bool(dflash2_tree and self.use_dflash2 and model.dflash2 is not None and model.dflash2.block_size == 8)
    self.dflash2_adaptive_tv = bool(dflash2_adaptive_tv and self.use_dflash2)
    env_sched = os.environ.get("QWEN4_DFLASH2_SCHED", "").strip().lower()
    if dflash2_sched not in ("adaptive", "conf"):
      raise ValueError(f"Unsupported dflash2_sched={dflash2_sched!r}; expected 'adaptive' or 'conf'")
    want_conf = (dflash2_sched == "conf") or (dflash2_sched == "adaptive" and env_sched in ("conf", "deepinfer"))
    if want_conf:
      if not self.use_dflash2:
        raise ValueError("dflash2_sched='conf' (or QWEN4_DFLASH2_SCHED=conf) requires use_dflash2=True with a loaded DFlash2 drafter")
      if bool(dflash2_tree) or self.dflash2_tree:
        raise ValueError("dflash2_sched='conf' (or QWEN4_DFLASH2_SCHED=conf) cannot be combined with dflash2_tree=True")
      if not self.dflash2_adaptive_tv:
        raise ValueError("dflash2_sched='conf' (or QWEN4_DFLASH2_SCHED=conf) cannot be combined with dflash2_adaptive_tv=False")
      from dflash2_qwen4 import DFlash2ConfidenceController

      self.dflash2_conf_controller: DFlash2ConfidenceController | None = DFlash2ConfidenceController(mode="conf")
      self.dflash2_sched = "conf"
    else:
      self.dflash2_conf_controller = None
      self.dflash2_sched = "adaptive"
    self.use_mtp = False if self.use_dflash2 else bool(use_mtp and model.mtp is not None)
    self.ple_bin_path = ple_bin_path
    self.default_reasoning_effort = default_reasoning_effort
    self.max_reasoning_effort = _validate_max_reasoning_effort(max_reasoning_effort)
    self.default_max_tokens = int(default_max_tokens)
    self.default_temperature = float(default_temperature)
    self.default_thinking_temperature = (
      _validate_temperature(default_thinking_temperature, "default_thinking_temperature")
      if default_thinking_temperature is not None else None
    )
    self.default_max_thinking_tokens = (
      _validate_thinking_budget(default_max_thinking_tokens, "default_max_thinking_tokens")
      if default_max_thinking_tokens is not None else None
    )
    self.default_top_p = float(default_top_p)
    self.default_top_k = int(default_top_k)
    self.draft_lm_head_mode = draft_lm_head_mode
    self.min_prefix_cache_tokens = max(1, int(min_prefix_cache_tokens))
    pf_dec_steps = int(prefill_decode_steps)
    if pf_dec_steps < 1:
      raise ValueError(f"prefill_decode_steps must be >= 1, got {prefill_decode_steps!r}")
    self.prefill_decode_steps = pf_dec_steps
    ssd_gb_eff = (
      16.0 if (prefix_ssd_dir is not None and float(prefix_ssd_gb) <= 0.0)
      else max(0.0, float(prefix_ssd_gb))
    )
    self.prefix_cache = PrefixCheckpointCache(
      max_checkpoints=int(max_checkpoints),
      max_bytes=int(max(0.0, float(max_checkpoint_gb)) * (1024**3)),
      ssd_dir=prefix_ssd_dir,
      ssd_max_bytes=int(ssd_gb_eff * (1024**3)),
    )
    self._think_open_id = _control_token_id(tok, THINK_O)
    self._think_close_id = _control_token_id(tok, THINK_C)

    if self.model.batch_size != self.max_batch:
      self.model.reset(batch_size=self.max_batch)

    self._cond = threading.Condition()
    self._pending: deque[_GenRequest] = deque()
    self._active: dict[int, _GenRequest] = {}
    self._prefilling_req: _GenRequest | None = None
    self._stop = False
    self._stop_ev = threading.Event()
    self._worker_error: str | None = None
    self._on_worker_fatal: typing.Callable[[str], None] | None = on_worker_fatal
    self._ple_prefetch_timeout_s: float = 10.0
    self._ple_clear_timeout_s: float = 5.0
    self._cached_mincore_pages: int | None = None
    self._cached_mincore_ts: float = 0.0
    self._mincore_lock = threading.Lock()
    self._total_requests = 0
    self._completed_requests = 0
    self._total_prompt_tokens = 0
    self._total_cached_tokens = 0
    self._total_completion_tokens = 0
    self._total_reasoning_tokens = 0
    self._total_decode_tokens = 0
    self._total_decode_s = 0.0
    self._total_mtp_steps = 0
    self._total_mtp_accepted = 0
    self._total_dflash2_steps = 0
    self._total_dflash2_accepted = 0
    self._total_dflash2_tv4_steps = 0
    self._total_dflash2_tv6_steps = 0
    self._total_dflash2_tv8_steps = 0
    self._df2_batch_tv: dict[int, int] = {2: 4, self.max_batch: 4}
    self._df2_batch_ema_acc: dict[int, float] = {2: 1.5, self.max_batch: 1.5}
    self._length_truncations = 0
    self._thinking_budget_forced_count = 0
    self._reasoning_effort_capped_count = 0
    self._pi_model_section_stripped_count = 0
    self._active_count_view = 0
    self._worker = threading.Thread(target=self._worker_loop, name="qwen4-gpu-worker", daemon=True)
    self._worker_started = False

  def start(self) -> None:
    if not self._worker_started:
      self._worker_started = True
      self._worker.start()

  @property
  def worker_alive(self) -> bool:
    return self._worker.is_alive()

  @property
  def worker_error(self) -> str | None:
    with self._cond:
      return self._worker_error

  def set_on_worker_fatal(self, cb: typing.Callable[[str], None] | None) -> None:
    err: str | None = None
    with self._cond:
      self._on_worker_fatal = cb
      if cb is not None and self._worker_error is not None and not self._stop_ev.is_set():
        err = self._worker_error
    if err is not None and cb is not None:
      cb(err)

  def close(self) -> None:
    with self._cond:
      self._stop = True
      self._stop_ev.set()
      active_reqs: list[_GenRequest] = []
      for _ in range(4):
        try:
          active_reqs = list(self._active.values())
          break
        except RuntimeError:
          active_reqs = []
      for req in active_reqs:
        req.cancel_ev.set()
        req.out_q.put(("error", "server shutting down"))
      pf = self._prefilling_req
      if pf is not None:
        pf.cancel_ev.set()
        pf.out_q.put(("error", "server shutting down"))
      while self._pending:
        req = self._pending.popleft()
        req.cancel_ev.set()
        req.out_q.put(("error", "server shutting down"))
      self._cond.notify_all()
    if self._worker_started:
      self._worker.join(timeout=30.0)
    self.prefix_cache.close()

  def warmup(self) -> None:
    """Capture prefill, MTP/DFlash2, B=1 decode, and B=2/max_batch compact decode CUDA Graphs."""
    assert not self._worker_started, "Call warmup() before start()"
    t0 = time.perf_counter()
    dummy = [1, 2, 3, 4]
    # 1. Warm prefill (+ MTP or DFlash2 sync when enabled)
    for _ in range(3):
      self.model.prefill_slot(0, dummy, reset_slot=True, sync_mtp=self.use_mtp, sync_dflash2=self.use_dflash2)
    # 2. Warm Multi-Way Batched MTP graphs (B_eff in {1, 2, max_batch})
    if self.use_mtp:
      mtp_bs = sorted({1, min(2, self.max_batch), self.max_batch})
      for b_eff in mtp_bs:
        sids = list(range(b_eff))
        for s in sids:
          self.model.prefill_slot(s, dummy, reset_slot=True, sync_mtp=True)
          self.model.seed_mtp_slot(s, 5)
        for _ in range(3):
          self.model.mtp_decode_batch_step(sids)
        for s in sids:
          self.model.sync_state_slot_to_base(s)
    # 2b. Warm DFlash2 graphs: B=1 (T_v=block_size, 6, 4 or tree=True) + Batched DFlash2 B_eff in {2, max_batch}
    if self.use_dflash2 and self.model.dflash2 is not None:
      if self.dflash2_tree:
        b1_tr_list = ((True, 8), (True, 4), (False, 4)) if self.dflash2_adaptive_tv else ((True, 8), (False, 4))
        for use_tr, tv_w in b1_tr_list:
          self.model.prefill_slot(0, dummy, reset_slot=True, sync_dflash2=True)
          tok_df = 5
          for _ in range(3):
            emitted, _, _ = self.model.dflash2_decode_step(0, tok_df, cur_tv=tv_w, sync_commit=True, tree_mode=use_tr)
            tok_df = emitted[-1]
          self.model.sync_state_slot_to_base(0)
        if self.max_batch >= 2:
          df2_bs = sorted({b for b in (2, 3, self.max_batch) if 2 <= b <= self.max_batch})
          b_tr_list = ((True, 4), (True, 8), (False, 4)) if self.dflash2_adaptive_tv else ((True, 8), (False, 4))
          for b_eff in df2_bs:
            sids = list(range(b_eff))
            for use_tr, tv_w in b_tr_list:
              for s in sids:
                self.model.prefill_slot(s, dummy, reset_slot=True, sync_dflash2=True)
              toks_df = [5] * b_eff
              for _ in range(3):
                em_map, _, _ = self.model.dflash2_decode_batch_step(
                  sids, toks_df, cur_tv=tv_w, sync_commit=True, tree_mode=use_tr,
                )
                toks_df = [em_map[s][-1] for s in sids]
              for s in sids:
                self.model.sync_state_slot_to_base(s)
      else:
        tv_list = [self.model.dflash2.block_size]
        if self.model.dflash2.block_size == 8 and (self.dflash2_adaptive_tv or self.max_batch >= 1):
          if self.dflash2_adaptive_tv:
            tv_list.append(6)
          tv_list.append(4)
        for tv in tv_list:
          self.model.prefill_slot(0, dummy, reset_slot=True, sync_dflash2=True)
          tok_df = 5
          for _ in range(3):
            emitted, _, _ = self.model.dflash2_decode_step(0, tok_df, cur_tv=tv, sync_commit=True)
            tok_df = emitted[-1]
          self.model.sync_state_slot_to_base(0)
        if self.max_batch >= 2:
          df2_bs = sorted({b for b in (2, 3, self.max_batch) if 2 <= b <= self.max_batch})
          batch_tvs = [4, 6, 8] if (self.dflash2_adaptive_tv and self.model.dflash2.block_size == 8) else [4]
          for b_eff in df2_bs:
            sids = list(range(b_eff))
            for tv_b in batch_tvs:
              for s in sids:
                self.model.prefill_slot(s, dummy, reset_slot=True, sync_dflash2=True)
              toks_df = [5] * b_eff
              for _ in range(3):
                em_map, _, _ = self.model.dflash2_decode_batch_step(sids, toks_df, cur_tv=tv_b, sync_commit=True)
                toks_df = [em_map[s][-1] for s in sids]
              for s in sids:
                self.model.sync_state_slot_to_base(s)
    # 3. Warm B=1 single-slot decode graph
    self.model.prefill_slot(0, dummy, reset_slot=True, sync_mtp=False, sync_dflash2=False)
    tok_cur = 5
    for _ in range(3):
      tok_cur, _ = self.model.decode_slot_step(0, tok_cur, return_logits=False)
    # 4. Warm compact batch_meta decode graphs (B_eff in {2, max_batch})
    if self.max_batch >= 2:
      dec_bs = sorted({2, self.max_batch})
      for b_eff in dec_bs:
        sids = list(range(b_eff))
        for s in sids:
          self.model.prefill_slot(s, dummy, reset_slot=True, sync_mtp=False)
        toks = [5] * b_eff
        for _ in range(3):
          toks, _, _ = self.model.decode_slots_batch_step(sids, toks, return_logits=False)
    # 5. Warm Vision tower if loaded
    if self.model.vision is not None:
      p_sz = self.model.vision.proc_cfg.patch_size * self.model.vision.proc_cfg.merge_size
      dummy_img = np.zeros((p_sz, p_sz, 3), dtype=np.uint8)
      pv_w, grid_w = preprocess_images([dummy_img], self.model.vision.proc_cfg)
      _ = self.model.encode_images_np(pv_w, grid_w)
    # Clear logical slot bookkeeping without destroying captured CUDA graphs
    self.model.reset(self.max_batch)
    dt = time.perf_counter() - t0
    print(f"[server] warmup done in {dt:.2f}s (graphs={self.graphs_captured()})", flush=True)

  def graphs_captured(self) -> dict[str, typing.Any]:
    def _safe_items(d: dict) -> list[tuple[typing.Any, typing.Any]]:
      for _ in range(4):
        try:
          return sorted(list(d.items()))
        except RuntimeError:
          continue
      return []

    compact_map = {
      str(b): bool(entry[0].is_captured)
      for b, entry in _safe_items(self.model._compact_decode_runners)
    }
    bmtp_map = {
      str(b): bool(entry[0].is_captured)
      for b, entry in _safe_items(self.model._batch_mtp_runners)
    }
    df = self.model.dflash2
    df2_draft_map = (
      {str(s): bool(st[0].is_captured) for s, st in _safe_items(df._draft_states)}
      if df is not None else {}
    )
    df2_draft_short_map = (
      {f"{s}x{d + 1}": bool(st[0].is_captured) for (s, d), st in _safe_items(df._draft_states_short)}
      if df is not None else {}
    )
    df2_ingest_batch_map = (
      {f"{s}x{t}": bool(st[0].is_captured) for (s, t), st in _safe_items(df._ingest_batch_states)}
      if df is not None else {}
    )
    df2_commit_map = {
      str(b): bool(entry[0].is_captured)
      for b, entry in _safe_items(self.model._gdn_commit_graphs)
    }
    df2_verify_map = {
      f"{b}x{tv}": bool(entry[0].is_captured)
      for (b, tv), entry in _safe_items(self.model._dflash2_verify_runners)
    }
    df2_draft_tree_map = (
      {
        (f"{s[0]}x{s[1] + 1}" if isinstance(s, tuple) else str(s)): bool(st[0].is_captured)
        for s, st in _safe_items(df._draft_tree_states)
      }
      if df is not None else {}
    )
    df2_verify_tree_map = {
      f"{b}x{tv}": bool(entry[0].is_captured)
      for (b, tv), entry in _safe_items(getattr(self.model, "_dflash2_tree_verify_runners", {}))
    }
    df2_tree_commit_map = {
      f"{k[0]}x{k[1]}": bool(entry[0].is_captured)
      for k, entry in _safe_items(getattr(self.model, "_tree_commit_graphs", {}))
    }
    for k_dev, g_dev in _safe_items(getattr(self.model, "_tree_commit_dev_graphs", {})):
      df2_tree_commit_map[f"{k_dev[0]}x{k_dev[1]}_dev"] = bool(g_dev.is_captured)
    df2_map = {
      "draft": df2_draft_map,
      "draft_tree": df2_draft_tree_map,
      "draft_short": df2_draft_short_map,
      "ingest": bool(df is not None and df._ingest_blk_graph.is_captured),
      "ingest_batch": df2_ingest_batch_map,
      "commit": df2_commit_map,
      "tree_commit": df2_tree_commit_map,
      "verify": df2_verify_map,
      "verify_tree": df2_verify_tree_map,
    }
    prefill_r = self.model._prefill_runner
    decode_r = self.model._decode_runner
    return {
      "prefill": bool(prefill_r is not None and prefill_r.is_captured),
      "decode_b1": bool(decode_r is not None and decode_r.is_captured),
      "decode_batch": any(compact_map.values()),
      "decode_compact": compact_map,
      "mtp": any(bmtp_map.values()),
      "batch_mtp": bmtp_map,
      "dflash2": df2_map,
    }

  def health_info(self, force_mincore: bool = False) -> dict[str, typing.Any]:
    with self._cond:
      queued = len(self._pending)
      active = self._active_count_view
      total = self._total_requests
      completed = self._completed_requests
      tot_pt = self._total_prompt_tokens
      tot_cached = self._total_cached_tokens
      tot_ct = self._total_completion_tokens
      tot_rt = self._total_reasoning_tokens
      tot_dec_toks = self._total_decode_tokens
      tot_dec_s = self._total_decode_s
      tot_mtp_steps = self._total_mtp_steps
      tot_mtp_acc = self._total_mtp_accepted
      tot_df2_steps = self._total_dflash2_steps
      tot_df2_acc = self._total_dflash2_accepted
      tot_df2_tv4 = self._total_dflash2_tv4_steps
      tot_df2_tv6 = self._total_dflash2_tv6_steps
      tot_df2_tv8 = self._total_dflash2_tv8_steps
      length_truncs = self._length_truncations
      thinking_budget_forced = self._thinking_budget_forced_count
      reasoning_effort_capped = self._reasoning_effort_capped_count
      pi_model_section_stripped = self._pi_model_section_stripped_count
      worker_err = self._worker_error
    ple_pages: int | None = None
    if self.ple_bin_path is not None and self.ple_bin_path.is_file():
      with self._mincore_lock:
        now_mono = time.monotonic()
        if (
          force_mincore
          or self._cached_mincore_pages is None
          or (now_mono - self._cached_mincore_ts) >= 15.0
        ):
          try:
            self._cached_mincore_pages = count_resident_pages(self.ple_bin_path)
          except Exception:
            self._cached_mincore_pages = None
          self._cached_mincore_ts = now_mono
        ple_pages = self._cached_mincore_pages
    alive = self.worker_alive
    info: dict[str, typing.Any] = {
      "status": "ok" if alive else "error",
      "worker_alive": alive,
      "model": self.model_alias,
      "max_context": self.model.cfg.max_context,
      "max_batch": self.max_batch,
      "prefill_chunk": self.model.prefill_chunk_size,
      "prefill_decode_steps": self.prefill_decode_steps,
      "kv_format": self.model.kv_format,
      "expert_fmt": getattr(self.model, "expert_fmt", "nvfp4"),
      "device_accept": self.model.use_device_accept,
      "vision": bool(self.model.vision is not None),
      "default_reasoning_effort": self.default_reasoning_effort,
      "max_reasoning_effort": self.max_reasoning_effort,
      "strip_pi_model_section": self.strip_pi_model_section,
      "default_thinking_temperature": self.default_thinking_temperature,
      "default_max_thinking_tokens": self.default_max_thinking_tokens,
      "mtp": self.use_mtp,
      "mtp_k": self.model.mtp_k if self.use_mtp else 0,
      "dflash2": self.use_dflash2,
      "dflash2_block_size": (
        self.model.dflash2.block_size if (self.use_dflash2 and self.model.dflash2 is not None) else 0
      ),
      "dflash2_adaptive_tv": self.dflash2_adaptive_tv if self.use_dflash2 else False,
      "dflash2_sched": self.dflash2_sched if self.use_dflash2 else "disabled",
      "dflash2_tree": self.dflash2_tree,
      **({"dflash2_conf": self.dflash2_conf_controller.stats()} if self.dflash2_conf_controller is not None else {}),
      "context_copy": bool(getattr(self.model, "use_context_copy", False)),
      "draft_lm_head": self.draft_lm_head_mode if (self.use_mtp or self.use_dflash2) else "disabled",
      "active_requests": active,
      "queued_requests": queued,
      "total_requests": total,
      "mem_avail_gib": _mem_avail_gib(),
      "ple_resident": bool(getattr(self.model, "ple_resident_gpu", False)),
      "ple_mincore_pages": ple_pages,
      "graphs_captured": self.graphs_captured(),
      "prefix_cache": self.prefix_cache.stats(),
      "metrics": {
        "completed_requests": completed,
        "total_prompt_tokens": tot_pt,
        "total_cached_tokens": tot_cached,
        "total_completion_tokens": tot_ct,
        "total_reasoning_tokens": tot_rt,
        "avg_decode_tok_s": round(tot_dec_toks / tot_dec_s, 2) if tot_dec_s > 1e-6 else 0.0,
        "mtp_steps": tot_mtp_steps,
        "mtp_avg_accepted": round(tot_mtp_acc / tot_mtp_steps, 3) if tot_mtp_steps > 0 else 0.0,
        "dflash2_steps": tot_df2_steps,
        "dflash2_avg_accepted": round(tot_df2_acc / tot_df2_steps, 3) if tot_df2_steps > 0 else 0.0,
        "dflash2_tv4_steps": tot_df2_tv4,
        "dflash2_tv6_steps": tot_df2_tv6,
        "dflash2_tv8_steps": tot_df2_tv8,
        "context_copy_bypass_steps": int(getattr(self.model, "context_copy_bypass_steps", 0)),
        "context_copy_accepted": int(getattr(self.model, "context_copy_accepted", 0)),
        "length_truncations": length_truncs,
        "thinking_budget_forced": thinking_budget_forced,
        "reasoning_effort_capped": reasoning_effort_capped,
        "pi_model_section_stripped": pi_model_section_stripped,
      },
    }
    if worker_err is not None:
      info["worker_error"] = worker_err
    return info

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
    expect_think: bool = False,
    ignore_eos: bool = False,
    thinking_temperature: typing.Any = _UNSET,
    max_thinking_tokens: typing.Any = _UNSET,
    reasoning_effort: str | None = None,
    reasoning_effort_capped_from: str | None = None,
    pi_model_section_stripped: bool = False,
    pixel_values: np.ndarray | None = None,
    image_grid_thw: np.ndarray | None = None,
    mrope_cos: np.ndarray | None = None,
    mrope_sin: np.ndarray | None = None,
    next_rope_pos: int | None = None,
  ) -> _GenRequest:
    if not prompt_ids:
      raise ValueError("Prompt must contain at least 1 token")
    if len(prompt_ids) > self.model.cfg.max_context:
      raise ValueError(
        f"Prompt length {len(prompt_ids)} exceeds max_context={self.model.cfg.max_context}"
      )
    if max_tokens < 1:
      raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    temp_val = _validate_temperature(temperature, "temperature")
    if not (0.0 < top_p <= 1.0):
      raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    eff_temp = 0.0 if int(top_k) == 1 else temp_val
    if thinking_temperature is _UNSET:
      eff_think_temp = self.default_thinking_temperature if eff_temp > 0.0 else None
    elif thinking_temperature is None:
      eff_think_temp = None
    else:
      t_val = _validate_temperature(thinking_temperature, "thinking_temperature")
      eff_think_temp = 0.0 if int(top_k) == 1 else t_val
    if max_thinking_tokens is _UNSET:
      eff_think_budget = self.default_max_thinking_tokens
    else:
      eff_think_budget = _validate_thinking_budget(max_thinking_tokens, "thinking_token_budget")
    rng = np.random.default_rng(int(seed) if seed is not None else None)
    is_mm = bool(
      (pixel_values is not None and len(pixel_values) > 0)
      or (image_grid_thw is not None and len(image_grid_thw) > 0)
    )
    req = _GenRequest(
      req_id=req_id,
      prompt_ids=list(prompt_ids),
      max_tokens=int(max_tokens),
      temperature=eff_temp,
      top_p=float(top_p),
      top_k=int(top_k),
      min_p=float(min_p),
      repetition_penalty=float(repetition_penalty),
      presence_penalty=float(presence_penalty),
      rng=rng,
      stop_ids=set() if ignore_eos else {self.tok.eos_id, self.tok.eot_id},
      cancel_ev=cancel_ev,
      expect_think=bool(expect_think),
      thinking_temperature=eff_think_temp,
      max_thinking_tokens=eff_think_budget,
      reasoning_effort=reasoning_effort,
      reasoning_effort_capped_from=reasoning_effort_capped_from,
      pi_model_section_stripped=bool(pi_model_section_stripped),
      in_thinking=bool(expect_think),
      pixel_values=pixel_values,
      image_grid_thw=image_grid_thw,
      mrope_cos=mrope_cos,
      mrope_sin=mrope_sin,
      next_rope_pos=next_rope_pos,
      is_multimodal=is_mm,
    )
    with self._cond:
      if self._stop or self._stop_ev.is_set():
        raise RuntimeError("Server is shutting down")
      if self._worker_started and not self._worker.is_alive():
        err = self._worker_error or "worker thread is not running"
        raise RuntimeError(f"Worker unavailable: {err}")
      self._total_requests += 1
      self._pending.append(req)
      self._cond.notify_all()
    return req

  def _record_tok(self, req: _GenRequest, tid: int) -> None:
    req.generated += 1
    if req.in_thinking:
      if self._think_close_id is not None and tid == self._think_close_id:
        req.in_thinking = False
      else:
        req.reasoning_tokens += 1
    elif self._think_open_id is not None and tid == self._think_open_id:
      req.in_thinking = True
    req.last_tok = tid
    req.seen_tokens.add(tid)
    req.out_q.put(("token", tid))

  def _maybe_force_think_close(self, req: _GenRequest, tid: int) -> int:
    """Replace an uncommitted token with </think> once a request reaches its reasoning budget."""
    if (
      req.in_thinking
      and req.max_thinking_tokens is not None
      and req.reasoning_tokens >= req.max_thinking_tokens
      and self._think_close_id is not None
      and tid != self._think_close_id
      and tid not in req.stop_ids
    ):
      req.thinking_budget_forced = True
      return int(self._think_close_id)
    return tid

  @staticmethod
  def _thinking_near_budget(req: _GenRequest, margin: int = 4) -> bool:
    return (
      req.in_thinking
      and req.max_thinking_tokens is not None
      and (req.max_thinking_tokens - req.reasoning_tokens) <= margin
    )

  def _apply_emitted_tokens(self, req: _GenRequest, slot: int, emitted: list[int]) -> bool:
    """Record speculative emitted tokens for one slot, forcing </think> on the uncommitted tail token if budgeted."""
    last_idx = len(emitted) - 1
    for i, tid in enumerate(emitted):
      if i == last_idx:
        orig_tid = tid
        tid = self._maybe_force_think_close(req, tid)
        if tid != orig_tid and self.model._mtp_prev_emitted_slots[slot]:
          self.model._mtp_prev_emitted_slots[slot][-1] = tid
      if tid in req.stop_ids:
        self._finish_req(req, "stop")
        return True
      self._record_tok(req, tid)
      if req.cancel_ev.is_set():
        self._finish_req(req, "cancelled")
        return True
      if req.generated >= req.max_tokens:
        self._finish_req(req, "length")
        return True
    return False

  @staticmethod
  def _active_temperature(req: _GenRequest) -> float:
    if req.thinking_temperature is not None and req.in_thinking:
      return req.thinking_temperature
    return req.temperature

  def _spec_params_for(self, req: _GenRequest) -> dict[str, typing.Any]:
    cur_temp = self._active_temperature(req)
    params: dict[str, typing.Any] = {
      "temperature": cur_temp,
      "top_p": req.top_p,
      "top_k": req.top_k,
      "min_p": req.min_p,
      "repetition_penalty": req.repetition_penalty,
      "presence_penalty": req.presence_penalty,
      "seen_tokens": req.seen_tokens if (req.repetition_penalty != 1.0 or req.presence_penalty != 0.0) else None,
      "rng": req.rng,
    }
    if (
      req.thinking_temperature is not None
      and req.thinking_temperature != req.temperature
      and (self._think_close_id is not None or self._think_open_id is not None)
    ):
      params["alt_temperature"] = req.temperature if req.in_thinking else req.thinking_temperature
      params["in_thinking"] = bool(req.in_thinking)
      params["think_close_id"] = self._think_close_id
      params["think_open_id"] = self._think_open_id
    return params

  def _clear_chunk_ple_prefetch(self, req: _GenRequest, wait_timeout: float | None = None) -> None:
    job = req.ple_prefetch_job
    req.ple_prefetch_job = None
    if job is not None:
      job.cancel_ev.set()
      if job.thread is not None:
        timeout = self._ple_clear_timeout_s if wait_timeout is None else wait_timeout
        try:
          job.thread.join(timeout=timeout)
        except Exception:
          pass

  def _start_chunk_ple_prefetch(self, req: _GenRequest) -> None:
    self._clear_chunk_ple_prefetch(req)
    ple_st = self.model.ple_storage
    ple_m = self.model.ple_meta
    if ple_st is None or ple_m is None or getattr(ple_st, "resident_gpu_active", False) or req.prefill_suffix is None or req.slot < 0:
      return
    off = req.prefill_offset
    T = len(req.prefill_suffix)
    if off < 0 or off >= T:
      return
    chunk = self.model.prefill_chunk_size
    max_end = req.prefill_split_offs[0] if req.prefill_split_offs else T
    sub = req.prefill_suffix[off:min(T, off + chunk, max_end)]
    n_prev = len(ple_m["multipliers"]) - 1
    hist = list(self.model.token_histories[req.slot][-n_prev:]) if n_prev > 0 else []
    rids = batch_row_ids(
      [sub], [hist],
      eos=ple_m["eos"], multipliers=ple_m["multipliers"],
      sizes=ple_m["sizes"], offsets=ple_m["offsets"],
    )
    job = _PlePrefetchJob(offset=off, n_tokens=len(sub))

    def _run_pf(cur_job: _PlePrefetchJob = job) -> None:
      try:
        if not cur_job.cancel_ev.is_set() and not req.cancel_ev.is_set() and not self._stop_ev.is_set():
          data = ple_st.lookup_rows_raw_bg(rids)
          if not cur_job.cancel_ev.is_set() and not req.cancel_ev.is_set() and not self._stop_ev.is_set():
            cur_job.result = data
      except Exception:
        cur_job.result = None
      finally:
        cur_job.done_ev.set()

    th = threading.Thread(target=_run_pf, name=f"q4-pf-ple-{req.slot}", daemon=True)
    job.thread = th
    req.ple_prefetch_job = job
    th.start()

  def _take_chunk_ple_prefetch(self, req: _GenRequest, expected_len: int | None = None) -> np.ndarray | None:
    job = req.ple_prefetch_job
    req.ple_prefetch_job = None
    if job is None:
      return None
    if job.offset != req.prefill_offset or (expected_len is not None and job.n_tokens != expected_len):
      job.cancel_ev.set()
      if job.thread is not None:
        try:
          job.thread.join(timeout=self._ple_clear_timeout_s)
        except Exception:
          pass
      return None
    finished = job.done_ev.wait(timeout=self._ple_prefetch_timeout_s)
    if not finished or job.cancel_ev.is_set():
      job.cancel_ev.set()
      return None
    return job.result

  def _clear_slot_copy_index(self, slot: int) -> None:
    clr = getattr(self.model, "clear_context_copy_index", None)
    if callable(clr):
      clr(slot)
    else:
      idx_map = getattr(self.model, "_copy_indices", None)
      if isinstance(idx_map, dict):
        idx_map.pop(slot, None)

  def _finish_req(self, req: _GenRequest, finish_reason: str) -> None:
    self._clear_chunk_ple_prefetch(req)
    if req.slot >= 0:
      slot = req.slot
      if self._active.get(slot) is req:
        del self._active[slot]
      if self._prefilling_req is req:
        self._prefilling_req = None
      self._clear_slot_copy_index(slot)
      self.model._mtp_active_slots[slot] = False
      self.model._dflash2_active_slots[slot] = False
      self.model._mtp_slots[slot] = 0
      self.model._mtp_prev_emitted_slots[slot] = []
      if self.model.dflash2 is not None and slot < self.model.dflash2.max_batch:
        self.model.dflash2.reset_slot(slot)
      if slot < len(self.model._slot_rope_dirty) and self.model._slot_rope_dirty[slot]:
        self.model._sync_cuda_safe()
        self.model._reset_slot_rope(slot)
      req.slot = -1
    t_now = time.perf_counter()
    pf_s = max(0.0, req.t_prefill_end - req.t_prefill_start) if req.t_prefill_end > 0.0 else 0.0
    dec_s = max(0.0, t_now - req.t_first_tok) if req.t_first_tok > 0.0 else 0.0
    dec_toks = max(0, req.generated - 1)
    pt = len(req.prompt_ids)
    pf_run = req.prefill_tokens_run if req.prefill_tokens_run > 0 else max(0, pt - req.cached_tokens)
    pf_tps = (pf_run / pf_s) if (pf_s > 1e-6 and pf_run > 0) else 0.0
    dec_tps = (dec_toks / dec_s) if (dec_s > 1e-6 and dec_toks > 0) else 0.0
    avg_acc = (req.mtp_accepted / req.mtp_steps) if req.mtp_steps > 0 else 0.0
    df2_acc = (req.dflash2_accepted / req.dflash2_steps) if req.dflash2_steps > 0 else 0.0

    with self._cond:
      self._completed_requests += 1
      self._total_prompt_tokens += pt
      self._total_cached_tokens += req.cached_tokens
      self._total_completion_tokens += req.generated
      self._total_reasoning_tokens += req.reasoning_tokens
      self._total_decode_tokens += dec_toks
      self._total_decode_s += dec_s
      self._total_mtp_steps += req.mtp_steps
      self._total_mtp_accepted += req.mtp_accepted
      self._total_dflash2_steps += req.dflash2_steps
      self._total_dflash2_accepted += req.dflash2_accepted
      self._total_dflash2_tv4_steps += req.dflash2_tv4_steps
      self._total_dflash2_tv6_steps += req.dflash2_tv6_steps
      self._total_dflash2_tv8_steps += req.dflash2_tv8_steps
      if finish_reason == "length":
        self._length_truncations += 1
      if req.thinking_budget_forced:
        self._thinking_budget_forced_count += 1
      if req.reasoning_effort_capped_from is not None:
        self._reasoning_effort_capped_count += 1
      if req.pi_model_section_stripped:
        self._pi_model_section_stripped_count += 1

    spec_log = (
      f"df2={req.dflash2_steps}(acc={df2_acc:.2f},tv4={req.dflash2_tv4_steps}/tv6={req.dflash2_tv6_steps}/tv8={req.dflash2_tv8_steps})"
      if req.dflash2_steps > 0 else f"mtp={req.mtp_steps}(acc={avg_acc:.2f})"
    )
    tt_log = f" think_temp={req.thinking_temperature}" if req.thinking_temperature is not None else ""
    tb_log = (
      f" think_cap={req.max_thinking_tokens}{'(forced)' if req.thinking_budget_forced else ''}"
      if req.max_thinking_tokens is not None else ""
    )
    if req.reasoning_effort_capped_from is not None:
      eff_log = f" effort={req.reasoning_effort}(capped_from={req.reasoning_effort_capped_from})"
    elif req.reasoning_effort is not None:
      eff_log = f" effort={req.reasoning_effort}"
    else:
      eff_log = ""
    pi_mod_log = " pi_model_stripped=1" if req.pi_model_section_stripped else ""
    print(
      f"[req] id={req.req_id} mode={req.mode} prompt={pt} cached={req.cached_tokens} "
      f"comp={req.generated} think={req.reasoning_tokens} "
      f"pf={pf_s:.3f}s({pf_tps:.1f}/s) dec={dec_s:.3f}s({dec_tps:.1f}/s) "
      f"{spec_log}{tt_log}{tb_log}{eff_log}{pi_mod_log} finish={finish_reason}",
      flush=True,
    )

    timings_obj: dict[str, typing.Any] = {
      "queue_s": round(max(0.0, (req.t_prefill_start or t_now) - req.t_enqueue), 4),
      "prefill_s": round(pf_s, 4),
      "prefill_tok_s": round(pf_tps, 2),
      "cached_tokens": req.cached_tokens,
      "decode_s": round(dec_s, 4),
      "decode_tok_s": round(dec_tps, 2),
      "mtp_steps": req.mtp_steps,
      "avg_accepted": round(df2_acc if req.dflash2_steps > 0 else avg_acc, 3),
    }
    if req.thinking_temperature is not None:
      timings_obj["thinking_temperature"] = req.thinking_temperature
    if req.max_thinking_tokens is not None:
      timings_obj["max_thinking_tokens"] = req.max_thinking_tokens
      timings_obj["thinking_budget_forced"] = bool(req.thinking_budget_forced)
    if req.reasoning_effort is not None:
      timings_obj["reasoning_effort"] = req.reasoning_effort
    if req.reasoning_effort_capped_from is not None:
      timings_obj["reasoning_effort_capped_from"] = req.reasoning_effort_capped_from
    if req.pi_model_section_stripped:
      timings_obj["pi_model_section_stripped"] = True
    if self.use_dflash2 or req.dflash2_steps > 0:
      timings_obj["dflash2_steps"] = req.dflash2_steps
      timings_obj["dflash2_avg_accepted"] = round(df2_acc, 3)
      timings_obj["dflash2_tv4_steps"] = req.dflash2_tv4_steps
      timings_obj["dflash2_tv6_steps"] = req.dflash2_tv6_steps
      timings_obj["dflash2_tv8_steps"] = req.dflash2_tv8_steps

    req.out_q.put((
      "done",
      {
        "finish_reason": finish_reason,
        "prompt_tokens": pt,
        "cached_tokens": req.cached_tokens,
        "completion_tokens": req.generated,
        "reasoning_tokens": req.reasoning_tokens,
        "timings": timings_obj,
      },
    ))

  def _sample_for(self, req: _GenRequest, logits_1d: np.ndarray) -> int:
    return sample_logits(
      logits_1d,
      temperature=self._active_temperature(req),
      top_p=req.top_p,
      top_k=req.top_k,
      min_p=req.min_p,
      repetition_penalty=req.repetition_penalty,
      presence_penalty=req.presence_penalty,
      seen_tokens=req.seen_tokens if (req.repetition_penalty != 1.0 or req.presence_penalty != 0.0) else None,
      rng=req.rng,
    )

  def _needs_full_logits(self, req: _GenRequest) -> bool:
    if req.repetition_penalty < 1.0 or req.presence_penalty < 0.0:
      return True
    if self._active_temperature(req) > 0.0 and (req.top_k <= 0 or req.top_k > 64):
      return True
    return False

  def _needs_topk_sample(self, req: _GenRequest) -> bool:
    return (
      self._active_temperature(req) > 0.0
      and 1 <= req.top_k <= 64
      and req.repetition_penalty == 1.0
      and req.presence_penalty == 0.0
    )

  def _capture_split_checkpoint(self, slot: int) -> None:
    if not self.prefix_cache.enabled:
      return
    try:
      ckpt = self.model.capture_slot_checkpoint(slot, max_bytes=self.prefix_cache.capture_limit_bytes)
      if ckpt is not None:
        self.prefix_cache.put(ckpt, is_split=True)
    except Exception as e:
      print(f"[server] split prefix checkpoint capture skipped on slot {slot}: {e}", flush=True)

  def _finalize_prefill_req(self, req: _GenRequest, logits_np: np.ndarray, *, capture_ckpt: bool) -> None:
    if self._prefilling_req is req:
      self._prefilling_req = None
    slot = req.slot
    req.prefill_suffix = None
    req.prefill_split_offs.clear()
    req.prefill_dflash2_ends.clear()
    req.pixel_values = None
    req.image_grid_thw = None
    req.image_embeds = None
    req.mrope_cos = None
    req.mrope_sin = None

    if (
      capture_ckpt
      and (not req.is_multimodal)
      and self.prefix_cache.enabled
      and len(req.prompt_ids) >= self.min_prefix_cache_tokens
      and req.cached_tokens < len(req.prompt_ids)
    ):
      try:
        ckpt = self.model.capture_slot_checkpoint(slot, max_bytes=self.prefix_cache.capture_limit_bytes)
        if ckpt is not None:
          self.prefix_cache.put(ckpt)
      except Exception as e:
        print(f"[server] prefix checkpoint capture skipped on slot {slot}: {e}", flush=True)

    req.t_prefill_end = time.perf_counter()
    req.t_first_tok = req.t_prefill_end

    if req.repetition_penalty != 1.0 or req.presence_penalty != 0.0:
      req.seen_tokens.update(req.prompt_ids)
    first_tok = self._sample_for(req, logits_np)
    first_tok = self._maybe_force_think_close(req, first_tok)
    req.last_tok = first_tok
    req.mtp_eligible = bool(self.use_mtp)
    req.dflash2_eligible = bool(
      self.use_dflash2
      and self.model.dflash2 is not None
      and slot < self.model.dflash2.max_batch
      and self.model.dflash2.ring_end[slot] == self.model.seq_positions[slot]
    )
    req.dflash2_tv = (
      self.model.dflash2.block_size if (self.use_dflash2 and self.model.dflash2 is not None) else 8
    )

    if first_tok in req.stop_ids:
      self._finish_req(req, "stop")
      return

    self._record_tok(req, first_tok)
    if req.cancel_ev.is_set():
      self._finish_req(req, "cancelled")
    elif req.generated >= req.max_tokens:
      self._finish_req(req, "length")
    elif self.model.seq_positions[slot] >= self.model.cfg.max_context:
      self._finish_req(req, "length")
    else:
      self._active[slot] = req

  def _admit_and_prefill_tick(self) -> None:
    # Step A: Advance an in-progress chunked prefill by 1 chunk so active decoding slots interleave smoothly
    if self._prefilling_req is not None:
      req = self._prefilling_req
      if req.cancel_ev.is_set():
        self.model._sync_cuda_safe()
        self._finish_req(req, "cancelled")
        return
      assert req.prefill_suffix is not None
      split_off = req.prefill_split_offs[0] if req.prefill_split_offs else None
      chunk_end = min(len(req.prefill_suffix), req.prefill_offset + self.model.prefill_chunk_size)
      if split_off is not None:
        chunk_end = min(chunk_end, split_off)
      preloaded_ple = self._take_chunk_ple_prefetch(req, expected_len=chunk_end - req.prefill_offset)
      try:
        new_off, logits_t = self.model.prefill_slot_one_chunk(
          req.slot,
          req.prefill_suffix,
          req.prefill_offset,
          reset_slot=req.prefill_reset_slot,
          sync_mtp=req.prefill_sync_mtp,
          sync_dflash2=req.prefill_sync_dflash2,
          preloaded_ple_raw=preloaded_ple,
          image_embeds=req.image_embeds,
          max_end=split_off,
          dflash2_target_ends=req.prefill_dflash2_ends or None,
        )
        req.prefill_tokens_run += (new_off - req.prefill_offset)
        req.prefill_offset = new_off
      except Exception as e:
        self.model._sync_cuda_safe()
        self._clear_chunk_ple_prefetch(req)
        self._prefilling_req = None
        self._clear_slot_copy_index(req.slot)
        req.slot = -1
        req.out_q.put(("error", f"Prefill failed: {e}"))
        return
      if logits_t is not None:
        self._clear_chunk_ple_prefetch(req)
        self._prefilling_req = None
        self._finalize_prefill_req(req, logits_t.numpy().reshape(-1), capture_ckpt=True)
      else:
        if split_off is not None and new_off >= split_off:
          req.prefill_split_offs.pop(0)
          self.model.sync_prefill_slot_for_checkpoint(
            req.slot, sync_mtp=req.prefill_sync_mtp, sync_dflash2=req.prefill_sync_dflash2,
          )
          self._capture_split_checkpoint(req.slot)
        self._start_chunk_ple_prefetch(req)
      return

    # Step B: Admit a new pending request if a slot is available
    used_slots = set(self._active.keys())
    if len(used_slots) >= self.max_batch:
      return
    with self._cond:
      if not self._pending:
        return
      req = self._pending.popleft()
      self._prefilling_req = req

    if req.cancel_ev.is_set():
      self._prefilling_req = None
      self._finish_req(req, "cancelled")
      return

    slot = next(s for s in range(self.max_batch) if s not in used_slots)
    req.slot = slot
    req.t_prefill_start = time.perf_counter()

    ckpt = (
      self.prefix_cache.match(
        req.prompt_ids,
        min_prefix=self.min_prefix_cache_tokens,
        require_mtp=self.use_mtp,
        require_dflash2=self.use_dflash2,
        allow_exact=True,
      )
      if (self.prefix_cache.enabled and not req.is_multimodal) else None
    )
    split_abs: int | None = None
    if self.prefix_cache.enabled and not req.is_multimodal:
      cached_len_cand = len(ckpt.tokens) if ckpt is not None else 0
      split_min = max(BLOCK_TOKENS, self.min_prefix_cache_tokens)
      split_abs = self.prefix_cache.find_split_target(
        req.prompt_ids,
        min_prefix=split_min,
        matched_len=cached_len_cand,
        min_gain=BLOCK_TOKENS,
        require_mtp=self.use_mtp,
        require_dflash2=self.use_dflash2,
      )
      if len(req.prompt_ids) >= split_min:
        self.prefix_cache.record_prompt(req.prompt_ids)

    try:
      if req.is_multimodal and req.pixel_values is not None and req.image_embeds is None:
        assert req.image_grid_thw is not None
        req.image_embeds = self.model.encode_images_np(req.pixel_values, req.image_grid_thw)
        req.pixel_values = None
      if ckpt is not None:
        cached_len = len(ckpt.tokens)
        req.cached_tokens = cached_len
        suffix = req.prompt_ids[cached_len:]
        split_cps = [split_abs] if (split_abs is not None and cached_len < split_abs < len(req.prompt_ids)) else None
        if not suffix:
          logits_t = self.model.restore_slot_checkpoint(
            slot, ckpt, next_token=None, sync_mtp=self.use_mtp, sync_dflash2=self.use_dflash2,
          )
          assert logits_t is not None
          self._finalize_prefill_req(req, logits_t.numpy().reshape(-1), capture_ckpt=False)
          return
        self.model.restore_slot_checkpoint(
          slot, ckpt, next_token=suffix[0], sync_mtp=self.use_mtp, sync_dflash2=self.use_dflash2,
        )
        if not self._active:
          logits_t = self.model.prefill_slot(
            slot, suffix, reset_slot=False, sync_mtp=self.use_mtp, sync_dflash2=self.use_dflash2,
            cancel_check=req.cancel_ev.is_set,
            checkpoint_positions=split_cps,
            on_checkpoint=(lambda _cp, s=slot: self._capture_split_checkpoint(s)) if split_cps else None,
          )
          req.prefill_tokens_run = len(suffix)
          self._finalize_prefill_req(req, logits_t.numpy().reshape(-1), capture_ckpt=True)
          return
        req.prefill_suffix = suffix
        req.prefill_offset = 0
        req.prefill_reset_slot = False
        req.prefill_sync_mtp = self.use_mtp
        req.prefill_sync_dflash2 = self.use_dflash2
        req.prefill_split_offs = [split_abs - cached_len] if split_cps else []
        req.prefill_dflash2_ends = [split_abs, len(req.prompt_ids)] if split_cps else []
      else:
        split_cps = [split_abs] if (split_abs is not None and 0 < split_abs < len(req.prompt_ids)) else None
        if not self._active:
          logits_t = self.model.prefill_slot(
            slot, req.prompt_ids, reset_slot=True, sync_mtp=self.use_mtp, sync_dflash2=self.use_dflash2,
            cancel_check=req.cancel_ev.is_set,
            image_embeds=req.image_embeds,
            mrope_cos=req.mrope_cos,
            mrope_sin=req.mrope_sin,
            next_rope_pos=req.next_rope_pos,
            checkpoint_positions=split_cps,
            on_checkpoint=(lambda _cp, s=slot: self._capture_split_checkpoint(s)) if split_cps else None,
          )
          req.prefill_tokens_run = len(req.prompt_ids)
          self._finalize_prefill_req(req, logits_t.numpy().reshape(-1), capture_ckpt=True)
          return
        req.prefill_suffix = req.prompt_ids
        req.prefill_offset = 0
        req.prefill_reset_slot = True
        req.prefill_sync_mtp = self.use_mtp
        req.prefill_sync_dflash2 = self.use_dflash2
        req.prefill_split_offs = [split_abs] if split_cps else []
        req.prefill_dflash2_ends = [split_abs, len(req.prompt_ids)] if split_cps else []

      # Active decoding exists -> run first chunk now, yield remaining chunks between decode steps
      assert req.prefill_suffix is not None
      first_split_off = req.prefill_split_offs[0] if req.prefill_split_offs else None
      new_off, logits_t = self.model.prefill_slot_one_chunk(
        slot,
        req.prefill_suffix,
        0,
        reset_slot=req.prefill_reset_slot,
        sync_mtp=req.prefill_sync_mtp,
        sync_dflash2=req.prefill_sync_dflash2,
        image_embeds=req.image_embeds,
        mrope_cos=req.mrope_cos,
        mrope_sin=req.mrope_sin,
        next_rope_pos=req.next_rope_pos,
        max_end=first_split_off,
        dflash2_target_ends=req.prefill_dflash2_ends or None,
      )
      req.prefill_tokens_run = new_off
      req.prefill_offset = new_off
      if logits_t is not None:
        self._finalize_prefill_req(req, logits_t.numpy().reshape(-1), capture_ckpt=True)
      else:
        if first_split_off is not None and new_off >= first_split_off:
          req.prefill_split_offs.pop(0)
          self.model.sync_prefill_slot_for_checkpoint(
            slot, sync_mtp=req.prefill_sync_mtp, sync_dflash2=req.prefill_sync_dflash2,
          )
          self._capture_split_checkpoint(slot)
        self._prefilling_req = req
        self._start_chunk_ple_prefetch(req)
    except PrefillCancelledError:
      self.model._sync_cuda_safe()
      self._prefilling_req = None
      self._clear_slot_copy_index(slot)
      req.slot = -1
      self._finish_req(req, "cancelled")
    except Exception as e:
      self.model._sync_cuda_safe()
      self._prefilling_req = None
      self._clear_slot_copy_index(slot)
      req.slot = -1
      req.out_q.put(("error", f"Prefill failed: {e}"))

  def _step_active(self) -> None:
    # Prune any cancelled or context-exhausted requests before launching GPU step
    for slot in list(self._active.keys()):
      req = self._active[slot]
      if req.cancel_ev.is_set():
        if self.model._dflash2_active_slots[slot]:
          Device[self.model.device].synchronize()
        self._finish_req(req, "cancelled")
      elif self.model.seq_positions[slot] >= self.model.cfg.max_context:
        self._finish_req(req, "length")

    if not self._active:
      return

    # Path A0: Multi-Way Batched DFlash2 block-diffusion speculative decode (B=1 adaptive T_v in {4, 8}; B>=2 T_v=4)
    if self.use_dflash2 and self.model.dflash2 is not None:
      df2_slots: list[int] = []
      non_df2_slots: list[int] = []
      for slot in sorted(self._active.keys()):
        req = self._active[slot]
        if req.dflash2_eligible and (int(self.model.seq_positions[slot]) + 4 <= self.model.cfg.max_context):
          df2_slots.append(slot)
        else:
          non_df2_slots.append(slot)

      if df2_slots:
        any_finished = False
        if len(df2_slots) == 1:
          s = df2_slots[0]
          req = self._active[s]
          seq_pos = int(self.model.seq_positions[s])
          copy_promoted = False
          use_conf_step = self.dflash2_conf_controller is not None
          use_tree_step = bool(self.dflash2_tree and (seq_pos + 4 <= self.model.cfg.max_context))
          if use_conf_step:
            rem_ctx = self.model.cfg.max_context - seq_pos
            b_sz = int(self.model.dflash2.block_size)
            cur_tv = b_sz if rem_ctx >= b_sz else (6 if rem_ctx >= 6 else 4)
          elif use_tree_step:
            if req.dflash2_tv > 4 and (seq_pos + 8 > self.model.cfg.max_context):
              req.dflash2_tv = 4
            cur_tv = 8 if req.dflash2_tv >= 8 else 4
            if cur_tv == 4 and (seq_pos + 8 <= self.model.cfg.max_context) and hasattr(self.model, "peek_context_copy_tv"):
              if int(self.model.peek_context_copy_tv(s, req.last_tok)) >= 8:
                cur_tv = 8
                copy_promoted = True
          else:
            if seq_pos + req.dflash2_tv > self.model.cfg.max_context:
              req.dflash2_tv = 4
            cur_tv = req.dflash2_tv
          if cur_tv > 4 and self._thinking_near_budget(req, 4):
            cur_tv = 4
            copy_promoted = False
          param_dict = self._spec_params_for(req)
          try:
            step_kw: dict[str, typing.Any] = {"cur_tv": cur_tv, "params": param_dict, "sync_commit": False, "tree_mode": use_tree_step}
            if use_conf_step:
              step_kw["conf_controller"] = self.dflash2_conf_controller
            emitted, n_acc, _timing = self.model.dflash2_decode_step(s, req.last_tok, **step_kw)
          except Exception as e:
            self._active.pop(s, None)
            self._clear_slot_copy_index(s)
            req.slot = -1
            self.model._mtp_active_slots[s] = False
            self.model._dflash2_active_slots[s] = False
            req.out_q.put(("error", f"DFlash2 decode failed: {e}"))
            if not non_df2_slots:
              return
          else:
            if req.mode == "dec_b1":
              req.mode = "dflash2_b1"
            req.dflash2_steps += 1
            req.dflash2_accepted += n_acc
            used_tv = int(_timing.get("cur_tv", cur_tv)) if use_conf_step else cur_tv
            if used_tv == 4:
              req.dflash2_tv4_steps += 1
            elif used_tv == 6:
              req.dflash2_tv6_steps += 1
            else:
              req.dflash2_tv8_steps += 1
            if (not use_conf_step) and (not copy_promoted) and self.dflash2_adaptive_tv and self.model.dflash2.block_size == 8:
              req.dflash2_ema_acc = 0.65 * req.dflash2_ema_acc + 0.35 * float(n_acc)
              if use_tree_step:
                if cur_tv == 8 and req.dflash2_steps >= 2 and req.dflash2_ema_acc < 1.50:
                  req.dflash2_tv = 4
                elif cur_tv == 4 and (req.dflash2_ema_acc >= 1.80 or n_acc == 3):
                  req.dflash2_tv = 8
                  if n_acc == 3:
                    req.dflash2_ema_acc = max(req.dflash2_ema_acc, 2.20)
              else:
                if req.dflash2_tv == 8 and req.dflash2_steps >= 2 and req.dflash2_ema_acc < 2.4:
                  req.dflash2_tv = 6
                elif req.dflash2_tv == 6 and req.dflash2_ema_acc < 1.4:
                  req.dflash2_tv = 4
                elif req.dflash2_tv == 6 and (req.dflash2_ema_acc >= 2.8 or n_acc == 5):
                  req.dflash2_tv = 8
                  if n_acc == 5:
                    req.dflash2_ema_acc = max(req.dflash2_ema_acc, 4.0)
                elif req.dflash2_tv == 4 and (req.dflash2_ema_acc >= 1.8 or n_acc == 3):
                  req.dflash2_tv = 6
                  if n_acc == 3:
                    req.dflash2_ema_acc = max(req.dflash2_ema_acc, 2.4)
            done_slot = self._apply_emitted_tokens(req, s, emitted)
            if (not done_slot) and self.model.seq_positions[s] >= self.model.cfg.max_context:
              self._finish_req(req, "length")
              done_slot = True
            any_finished = done_slot
        else:
          pending_toks = [self._active[s].last_tok for s in df2_slots]
          params_by_slot: dict[int, dict[str, typing.Any]] = {}
          for s in df2_slots:
            req = self._active[s]
            params_by_slot[s] = self._spec_params_for(req)
          b_key = len(df2_slots) if (len(df2_slots) in (2, 3) and self.max_batch >= len(df2_slots)) else self.max_batch
          use_conf_b = self.dflash2_conf_controller is not None
          use_tree_b = bool(
            self.dflash2_tree
            and all(int(self.model.seq_positions[s]) + 4 <= self.model.cfg.max_context for s in df2_slots)
          )
          copy_promoted_b = False
          if use_conf_b:
            min_rem_b = min(self.model.cfg.max_context - int(self.model.seq_positions[s]) for s in df2_slots)
            b_sz = int(self.model.dflash2.block_size)
            cur_tv_b = b_sz if min_rem_b >= b_sz else (6 if min_rem_b >= 6 else 4)
          elif use_tree_b:
            cur_tv_b = self._df2_batch_tv.get(b_key, 4) if self.dflash2_adaptive_tv else 8
            if cur_tv_b < 8 and hasattr(self.model, "peek_context_copy_tv"):
              def _peek_strict(sid: int, tok_id: int) -> int:
                try:
                  return int(self.model.peek_context_copy_tv(sid, tok_id, strict=True))
                except TypeError:
                  return int(self.model.peek_context_copy_tv(sid, tok_id))
              if all(_peek_strict(s, self._active[s].last_tok) >= 8 for s in df2_slots):
                cur_tv_b = 8
                copy_promoted_b = True
            cur_tv_b = (
              8 if (cur_tv_b >= 8 and all(int(self.model.seq_positions[s]) + 8 <= self.model.cfg.max_context for s in df2_slots)) else 4
            )
            if cur_tv_b < 8:
              copy_promoted_b = False
          else:
            cur_tv_b = self._df2_batch_tv.get(b_key, 4) if self.dflash2_adaptive_tv else 4
            if cur_tv_b > 4:
              for s in df2_slots:
                if int(self.model.seq_positions[s]) + cur_tv_b > self.model.cfg.max_context:
                  cur_tv_b = 4
                  break
          if cur_tv_b > 4 and any(self._thinking_near_budget(self._active[s], 4) for s in df2_slots):
            cur_tv_b = 4
            copy_promoted_b = False
          try:
            bstep_kw: dict[str, typing.Any] = {
              "cur_tv": cur_tv_b, "params_by_slot": params_by_slot,
              "sync_commit": False, "tree_mode": use_tree_b,
            }
            if use_conf_b:
              bstep_kw["conf_controller"] = self.dflash2_conf_controller
            emitted_by_slot, acc_by_slot, _timing = self.model.dflash2_decode_batch_step(
              df2_slots, pending_toks, **bstep_kw,
            )
          except Exception as e:
            for s in df2_slots:
              req = self._active.pop(s, None)
              if req is not None:
                self._clear_slot_copy_index(s)
                req.slot = -1
                self.model._mtp_active_slots[s] = False
                self.model._dflash2_active_slots[s] = False
                req.out_q.put(("error", f"Batched DFlash2 decode failed: {e}"))
            if not non_df2_slots:
              return
          else:
            b_tag = f"batch_dflash2_b{len(df2_slots)}"
            used_tv_b = int(_timing.get("cur_tv", cur_tv_b)) if use_conf_b else cur_tv_b
            batch_mean_acc = sum(acc_by_slot[s] for s in df2_slots) / float(len(df2_slots))
            if (not use_conf_b) and (not copy_promoted_b) and self.dflash2_adaptive_tv and self.model.dflash2 is not None and self.model.dflash2.block_size == 8:
              ema = 0.75 * self._df2_batch_ema_acc.get(b_key, 1.5) + 0.25 * batch_mean_acc
              self._df2_batch_ema_acc[b_key] = ema
              if use_tree_b:
                tr_hi_promo = 2.50 if b_key <= 2 else 2.75
                tr_hi_demo = 2.20 if b_key <= 2 else 2.45
                if cur_tv_b == 4 and ema >= tr_hi_promo:
                  self._df2_batch_tv[b_key] = 8
                elif cur_tv_b >= 8 and ema < tr_hi_demo:
                  self._df2_batch_tv[b_key] = 4
              else:
                hi_promo = 3.10 if b_key <= 2 else 3.35
                hi_demo = 2.75 if b_key <= 2 else 2.95
                mid_promo = 1.85 if b_key <= 2 else 2.05
                mid_demo = 1.65 if b_key <= 2 else 1.85
                if cur_tv_b == 4 and ema >= mid_promo:
                  self._df2_batch_tv[b_key] = 6
                elif cur_tv_b == 6 and ema >= hi_promo:
                  self._df2_batch_tv[b_key] = 8
                elif cur_tv_b == 6 and ema < mid_demo:
                  self._df2_batch_tv[b_key] = 4
                elif cur_tv_b == 8 and ema < hi_demo:
                  self._df2_batch_tv[b_key] = 6
            for s in df2_slots:
              req = self._active.get(s)
              if req is None:
                continue
              req.mode = b_tag
              req.dflash2_steps += 1
              req.dflash2_accepted += acc_by_slot[s]
              if used_tv_b == 4:
                req.dflash2_tv4_steps += 1
              elif used_tv_b == 6:
                req.dflash2_tv6_steps += 1
              else:
                req.dflash2_tv8_steps += 1
              done_slot = self._apply_emitted_tokens(req, s, emitted_by_slot[s])
              if (not done_slot) and self.model.seq_positions[s] >= self.model.cfg.max_context:
                self._finish_req(req, "length")
                done_slot = True
              if done_slot:
                any_finished = True
        if any_finished:
          Device[self.model.device].synchronize()

      if not non_df2_slots:
        return
      mtp_slots: list[int] = []
      non_mtp_slots: list[int] = non_df2_slots
    else:
      mtp_slots = []
      non_mtp_slots = []
      for slot in sorted(self._active.keys()):
        req = self._active[slot]
        if (
          self.use_mtp
          and req.mtp_eligible
          and (self.model.seq_positions[slot] + self.model.t_v <= self.model.cfg.max_context)
        ):
          mtp_slots.append(slot)
        else:
          non_mtp_slots.append(slot)

    # Path A: Multi-Way Batched MTP across ALL eligible active slots (B_eff = 1, 2, or max_batch)
    if mtp_slots:
      params_by_slot: dict[int, dict[str, typing.Any]] = {}
      try:
        for s in mtp_slots:
          req = self._active[s]
          if not self.model._mtp_active_slots[s]:
            self.model.seed_mtp_slot(s, req.last_tok)
          params_by_slot[s] = self._spec_params_for(req)
        emitted_by_slot, acc_by_slot, _timing = self.model.mtp_decode_batch_step(
          mtp_slots, params_by_slot=params_by_slot,
        )
      except Exception as e:
        for s in mtp_slots:
          req = self._active.pop(s, None)
          if req is not None:
            self._clear_slot_copy_index(s)
            req.slot = -1
            self.model._mtp_active_slots[s] = False
            req.out_q.put(("error", f"Batched MTP decode failed: {e}"))
        if not non_mtp_slots:
          return
      else:
        b_tag = "mtp_b1" if len(mtp_slots) == 1 else f"batch_mtp_b{len(mtp_slots)}"
        for s in mtp_slots:
          req = self._active.get(s)
          if req is None:
            continue
          if len(mtp_slots) > 1 or req.mode == "dec_b1":
            req.mode = b_tag
          req.mtp_steps += 1
          req.mtp_accepted += acc_by_slot[s]
          done_slot = self._apply_emitted_tokens(req, s, emitted_by_slot[s])
          if (not done_slot) and self.model.seq_positions[s] >= self.model.cfg.max_context:
            self._finish_req(req, "length")

    # Path B: Non-MTP fallback (MTP disabled, DFlash2 B>=2 concurrent fallback, or within last t_v-1 tokens of max_context)
    if non_mtp_slots:
      for s in non_mtp_slots:
        if self.model._mtp_active_slots[s]:
          self.model.sync_state_slot_to_base(s)
        req_s = self._active[s]
        if req_s.dflash2_eligible:
          req_s.dflash2_eligible = False
      tok_ids = [self._active[s].last_tok for s in non_mtp_slots]
      need_full_logits = any(self._needs_full_logits(self._active[s]) for s in non_mtp_slots)
      try:
        greedy_toks, (topv, topi), logits_batch = self.model.decode_slots_batch_step(
          non_mtp_slots, tok_ids, return_logits=need_full_logits,
        )
      except Exception as e:
        for s in non_mtp_slots:
          req = self._active.pop(s, None)
          if req is not None:
            self._clear_slot_copy_index(s)
            req.slot = -1
            req.out_q.put(("error", f"Decode failed: {e}"))
        return

      d_tag = "dec_b1" if len(non_mtp_slots) == 1 else f"dec_b{len(non_mtp_slots)}"
      for idx, s in enumerate(non_mtp_slots):
        req = self._active.get(s)
        if req is None:
          continue
        if req.mode == "dec_b1" and len(non_mtp_slots) > 1:
          req.mode = d_tag
        if self._needs_full_logits(req):
          if logits_batch is None:
            logits_batch = self.model.read_last_decode_logits(len(non_mtp_slots))
          next_tok = self._sample_for(req, logits_batch[idx])
        elif req.repetition_penalty != 1.0 or req.presence_penalty != 0.0:
          act_temp = self._active_temperature(req)
          k_cert = 1 if act_temp <= 0.0 else req.top_k
          cert = _certify_penalized_topk(
            topv[idx], topi[idx],
            top_k=k_cert,
            repetition_penalty=req.repetition_penalty,
            presence_penalty=req.presence_penalty,
            seen_tokens=req.seen_tokens,
          )
          if cert is not None:
            cv, ci = cert
            if act_temp <= 0.0:
              next_tok = int(ci[0])
            else:
              next_tok = sample_from_topk(
                cv, ci,
                temperature=act_temp, top_p=req.top_p, top_k=req.top_k, min_p=req.min_p, rng=req.rng,
              )
          else:
            if logits_batch is None:
              logits_batch = self.model.read_last_decode_logits(len(non_mtp_slots))
            next_tok = self._sample_for(req, logits_batch[idx])
        elif self._needs_topk_sample(req):
          next_tok = sample_from_topk(
            topv[idx], topi[idx],
            temperature=self._active_temperature(req), top_p=req.top_p, top_k=req.top_k, min_p=req.min_p, rng=req.rng,
          )
        else:
          next_tok = int(greedy_toks[idx])
        next_tok = self._maybe_force_think_close(req, next_tok)
        if next_tok in req.stop_ids:
          self._finish_req(req, "stop")
          continue
        self._record_tok(req, next_tok)
        if req.cancel_ev.is_set():
          self._finish_req(req, "cancelled")
        elif req.generated >= req.max_tokens or self.model.seq_positions[s] >= self.model.cfg.max_context:
          self._finish_req(req, "length")

  def _worker_loop(self) -> None:
    try:
      while not self._stop_ev.is_set() and not self._stop:
        with self._cond:
          self._active_count_view = len(self._active) + (1 if self._prefilling_req is not None else 0)
          if not self._active and self._prefilling_req is None and not self._pending:
            self._cond.wait(timeout=0.2)
            continue
        self._admit_and_prefill_tick()
        with self._cond:
          self._active_count_view = len(self._active) + (1 if self._prefilling_req is not None else 0)
        if self._active:
          n_dec = self.prefill_decode_steps if self._prefilling_req is not None else 1
          for _ in range(n_dec):
            if not self._active or self._stop_ev.is_set() or self._stop:
              break
            self._step_active()
            with self._cond:
              self._active_count_view = len(self._active) + (1 if self._prefilling_req is not None else 0)
    except BaseException as e:
      if self._stop_ev.is_set() and isinstance(e, SystemExit):
        return
      err_str = f"{type(e).__name__}: {e}"
      traceback.print_exc()
      msg = f"Worker fatal error: {err_str}"
      pf: _GenRequest | None = None
      cb: typing.Callable[[str], None] | None = None
      with self._cond:
        self._worker_error = err_str
        for req in list(self._active.values()):
          req.cancel_ev.set()
          req.out_q.put(("error", msg))
        self._active.clear()
        pf = self._prefilling_req
        if pf is not None:
          self._prefilling_req = None
          pf.cancel_ev.set()
          pf.out_q.put(("error", msg))
        while self._pending:
          req = self._pending.popleft()
          req.cancel_ev.set()
          req.out_q.put(("error", msg))
        self._active_count_view = 0
        cb = self._on_worker_fatal
        self._cond.notify_all()
      if pf is not None:
        self._clear_chunk_ple_prefetch(pf, wait_timeout=1.0)
      if cb is not None and not self._stop_ev.is_set():
        try:
          cb(err_str)
        except Exception:
          traceback.print_exc()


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
    timeout = 300.0

    def log_message(self, fmt: str, *args) -> None:
      print(f"[http] {self.address_string()} - {fmt % args}", flush=True)

    def _is_disconnected(self) -> bool:
      try:
        fd = self.connection.fileno()
        if fd < 0:
          return True
        p = select.poll()
        mask = select.POLLIN | select.POLLHUP | select.POLLERR
        if hasattr(select, "POLLRDHUP"):
          mask |= select.POLLRDHUP
        p.register(fd, mask)
        events = p.poll(0)
        if not events:
          return False
        _, revents = events[0]
        hup_mask = select.POLLHUP | select.POLLERR | select.POLLNVAL
        if hasattr(select, "POLLRDHUP"):
          hup_mask |= select.POLLRDHUP
        if revents & hup_mask:
          return True
        if revents & select.POLLIN:
          data = self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
          return len(data) == 0
        return False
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
      try:
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
      except (BrokenPipeError, ConnectionResetError, OSError):
        self.close_connection = True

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
      parts = urlsplit(self.path)
      path = parts.path
      if path == "/health":
        qs = parse_qs(parts.query)
        force_mincore = any(v.lower() in ("1", "true", "yes") for v in qs.get("mincore", []))
        health = engine.health_info(force_mincore=force_mincore)
        if not health["worker_alive"]:
          health["status"] = "error"
          self._send_json(503, health)
        else:
          self._send_json(200, health)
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
      path = urlsplit(self.path).path
      if path not in ("/v1/chat/completions", "/v1/completions"):
        self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})
        return

      max_body_bytes = 64 * 1024 * 1024
      try:
        length = int(self.headers.get("Content-Length", "0"))
      except ValueError as e:
        self._send_json(400, {"error": {"message": f"Invalid Content-Length: {e}", "type": "invalid_request_error"}})
        return
      if length < 0:
        self._send_json(400, {"error": {"message": f"Negative Content-Length: {length}", "type": "invalid_request_error"}})
        return
      if length > max_body_bytes:
        self._send_json(413, {"error": {"message": f"Request body too large: {length} > {max_body_bytes}", "type": "invalid_request_error"}})
        return
      try:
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
      try:
        raw_t = body.get("temperature")
        temperature = engine.default_temperature if raw_t is None else _validate_temperature(raw_t, "temperature")
        raw_tt = body.get("thinking_temperature", _UNSET)
        thinking_temperature: typing.Any = (
          _UNSET if raw_tt is _UNSET else (None if raw_tt is None else _validate_temperature(raw_tt, "thinking_temperature"))
        )
        top_think_budget = _resolve_thinking_budget_pair(body)
      except ValueError as e:
        self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        return
      top_p = float(engine.default_top_p if body.get("top_p") is None else body["top_p"])
      top_k = int(engine.default_top_k if body.get("top_k") is None else body["top_k"])
      if temperature >= 0.0 and top_k == 1:
        temperature = 0.0
      ignore_eos = bool(body.get("ignore_eos", False))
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
      req_pixel_values: np.ndarray | None = None
      req_image_grid_thw: np.ndarray | None = None
      req_mrope_cos: np.ndarray | None = None
      req_mrope_sin: np.ndarray | None = None
      req_next_rope_pos: int | None = None
      req_effort: str | None = None
      req_effort_capped_from: str | None = None
      req_pi_model_stripped = False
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
          requested_effort = normalize_reasoning_effort(
            raw_effort, en_think, default_effort=engine.default_reasoning_effort,
          )
          effort = clamp_reasoning_effort(requested_effort, engine.max_reasoning_effort)
          req_effort = effort
          if effort != requested_effort:
            req_effort_capped_from = requested_effort
          max_thinking_tokens = top_think_budget
          if max_thinking_tokens is _UNSET:
            max_thinking_tokens = _resolve_thinking_budget_pair(ctk)
          preserve_thinking = bool(body.get("preserve_thinking", ctk.get("preserve_thinking", True)))
          if engine.strip_pi_model_section:
            messages, stripped_n = strip_pi_model_section_from_messages(messages)
            req_pi_model_stripped = stripped_n > 0
          image_refs, video_refs = engine.tok.chat_encoder.collect_visuals(
            messages, preserve_thinking=preserve_thinking,
          )
          if video_refs:
            raise ValueError("Video inputs are not supported")
          prompt_ids = engine.tok.render_messages(
            messages,
            tools=tools,
            add_generation_prompt=True,
            reasoning_effort=effort,
            preserve_thinking=preserve_thinking,
          )
          if image_refs:
            if engine.model.vision is None:
              raise ValueError("Vision is disabled on this server (visual.safetensors not loaded)")
            rgb_images = [
              load_image_rgb(ref, allow_local_paths=engine.allow_local_images, is_raw_base64=is_raw_b64)
              for ref, is_raw_b64 in image_refs
            ]
            req_pixel_values, req_image_grid_thw = preprocess_images(rgb_images, engine.model.vision.proc_cfg)
            prompt_ids, mm_token_type_ids = expand_image_pad_ids(
              prompt_ids,
              req_image_grid_thw,
              image_token_id=engine.model.cfg.image_token_id,
              merge_size=engine.model.vision.cfg.spatial_merge_size,
            )
            if len(prompt_ids) > engine.model.cfg.max_context:
              raise ValueError(
                f"Expanded multimodal prompt length {len(prompt_ids)} exceeds max_context={engine.model.cfg.max_context}"
              )
            pos_ids, req_next_rope_pos, _ = compute_rope_index(
              prompt_ids,
              mm_token_type_ids,
              req_image_grid_thw,
              spatial_merge_size=engine.model.vision.cfg.spatial_merge_size,
              start_position=0,
            )
            req_mrope_cos, req_mrope_sin = compute_interleaved_mrope_cos_sin(
              pos_ids,
              rope_theta=engine.model.cfg.rope_theta,
              rope_dim=engine.model.cfg.rope_dim,
              mrope_section=engine.model.cfg.mrope_section,
            )
          expect_think = (effort != "off")
        else:
          max_thinking_tokens = None if top_think_budget is _UNSET else top_think_budget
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
          expect_think=expect_think,
          ignore_eos=ignore_eos,
          thinking_temperature=thinking_temperature,
          max_thinking_tokens=max_thinking_tokens,
          reasoning_effort=req_effort,
          reasoning_effort_capped_from=req_effort_capped_from,
          pi_model_section_stripped=req_pi_model_stripped,
          pixel_values=req_pixel_values,
          image_grid_thw=req_image_grid_thw,
          mrope_cos=req_mrope_cos,
          mrope_sin=req_mrope_sin,
          next_rope_pos=req_next_rope_pos,
        )
      except ValueError as e:
        self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        return
      except Exception as e:
        self._send_json(503, {"error": {"message": str(e), "type": "server_error"}})
        return

      try:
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
      finally:
        req.cancel_ev.set()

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
      try:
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
          cached_t = int(done_info.get("cached_tokens", 0))
          self._send_sse({
            "id": req_id,
            "object": "chat.completion.chunk" if is_chat else "text_completion",
            "created": created,
            "model": engine.model_alias,
            "choices": [],
            "usage": {
              "prompt_tokens": pt,
              "completion_tokens": ct,
              "total_tokens": pt + ct,
              "prompt_tokens_details": {"cached_tokens": cached_t},
            },
            "timings": done_info.get("timings"),
          })
        self._send_sse("[DONE]")
      finally:
        req.cancel_ev.set()

    def _handle_non_stream(
      self,
      req: _GenRequest,
      parser: Qwen4TokenStreamParser,
      *,
      is_chat: bool,
      req_id: str,
      created: int,
    ) -> None:
      try:
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        done_info: dict[str, typing.Any] = {}
        last_disc_check = time.monotonic()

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
            last_disc_check = time.monotonic()
            if self._is_disconnected():
              req.cancel_ev.set()
              return
            continue

          if ev_type == "token":
            now_mono = time.monotonic()
            if now_mono - last_disc_check >= 0.5:
              last_disc_check = now_mono
              if self._is_disconnected():
                req.cancel_ev.set()
                return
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
        cached_t = int(done_info.get("cached_tokens", 0))
        usage_obj = {
          "prompt_tokens": pt,
          "completion_tokens": ct,
          "total_tokens": pt + ct,
          "prompt_tokens_details": {"cached_tokens": cached_t},
        }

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
      finally:
        req.cancel_ev.set()

  return Handler


def create_http_server(host: str, port: int, engine: Qwen4ServerEngine) -> ThreadingHTTPServer:
  class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, *args, **kwargs):
      self.serving_started = threading.Event()
      super().__init__(*args, **kwargs)

    def serve_forever(self, poll_interval: float = 0.5) -> None:
      self.serving_started.set()
      super().serve_forever(poll_interval=poll_interval)

  return ReusableThreadingHTTPServer((host, port), _make_handler(engine))


def serve_http_until_exit(
  srv: ThreadingHTTPServer,
  engine: Qwen4ServerEngine,
  *,
  install_signals: bool = True,
  close_model: typing.Callable[[], None] | None = None,
  hard_exit_on_close_hang: bool = False,
  close_model_timeout_s: float = 5.0,
) -> int:
  """Serve HTTP requests until signal shutdown or fatal GPU worker failure (returns 1 on worker fatal)."""
  sig_r, sig_w = os.pipe()
  os.set_blocking(sig_w, False)
  serving_started = getattr(srv, "serving_started", None)
  if serving_started is None:
    serving_started = threading.Event()
    serving_started.set()
  shutdown_stop = threading.Event()
  fatal_triggered = threading.Event()

  def _shutdown_watcher() -> None:
    try:
      data = os.read(sig_r, 1)
      if data and not shutdown_stop.is_set():
        serving_started.wait(timeout=5.0)
        if not shutdown_stop.is_set():
          srv.shutdown()
    except OSError:
      pass
    finally:
      try:
        os.close(sig_r)
      except OSError:
        pass

  shutdown_thread = threading.Thread(target=_shutdown_watcher, name="qwen4-shutdown-watcher", daemon=True)
  shutdown_thread.start()

  def _wake_shutdown(reason_byte: bytes) -> None:
    try:
      os.write(sig_w, reason_byte)
    except OSError:
      pass

  def _on_worker_fatal(err: str) -> None:
    if not fatal_triggered.is_set():
      fatal_triggered.set()
      print(f"[server] FATAL: GPU worker died ({err}); exiting for supervisor recovery", file=sys.stderr, flush=True)
    _wake_shutdown(b"F")

  def _handle_signal(_signum, _frame) -> None:
    _wake_shutdown(b"S")

  prev_sigterm = prev_sigint = None
  if install_signals:
    prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)
    prev_sigint = signal.signal(signal.SIGINT, _handle_signal)

  engine.set_on_worker_fatal(_on_worker_fatal)

  try:
    if not fatal_triggered.is_set():
      srv.serve_forever()
  except KeyboardInterrupt:
    pass
  finally:
    shutdown_stop.set()
    serving_started.set()
    engine.set_on_worker_fatal(None)
    if install_signals:
      if prev_sigterm is not None:
        signal.signal(signal.SIGTERM, prev_sigterm)
      if prev_sigint is not None:
        signal.signal(signal.SIGINT, prev_sigint)
    try:
      os.close(sig_w)
    except OSError:
      pass
    shutdown_thread.join(timeout=1.0)
    srv.server_close()
    engine.close()
    if not engine.worker_alive:
      if close_model is not None:
        if fatal_triggered.is_set():
          close_done = threading.Event()

          def _run_close() -> None:
            try:
              close_model()
            except Exception as exc:
              print(f"[server] WARNING: model.close() after worker fatal failed: {exc}", file=sys.stderr, flush=True)
            finally:
              close_done.set()

          t_close = threading.Thread(target=_run_close, name="qwen4-fatal-model-close", daemon=True)
          t_close.start()
          if not close_done.wait(timeout=max(0.0, float(close_model_timeout_s))):
            print(
              f"[server] WARNING: model.close() did not finish within {close_model_timeout_s:.1f}s after worker fatal",
              file=sys.stderr,
              flush=True,
            )
            if hard_exit_on_close_hang:
              sys.stderr.flush()
              os._exit(1)
        else:
          close_model()
    else:
      print(
        "[server] WARNING: GPU worker thread did not exit within 30s; skipping model.close() to avoid cross-thread CUDA UAF",
        file=sys.stderr,
        flush=True,
      )
    _terminate_tinygrad_worker_pool(force_no_lock=True)
  return 1 if (fatal_triggered.is_set() or engine.worker_error is not None) else 0


def _terminate_tinygrad_worker_pool(*, disable_future: bool = False, force_no_lock: bool = False) -> None:
  """Terminate TinyGrad's multiprocessing compile worker pool cleanly.

  When `disable_future=True` (after warmup), also sets `PARALLEL.value = 0` so
  lazy runtime compiles run in-process instead of re-spawning idle worker processes.
  When `force_no_lock=True` (on shutdown) or any worker is already dead (e.g. after
  a process-group SIGTERM), tears down workers directly without entering
  `Pool._help_stuff_finish()` (which can deadlock on `inqueue._rlock`) and disarms
  TinyGrad's `atexit` pool finalizers.
  """
  try:
    import tinygrad.engine.worker as tg_worker
    pool = getattr(tg_worker, "worker_pool", None)
    if pool is not None:
      procs = list(getattr(pool, "_pool", ()) or ())
      if force_no_lock or any(not p.is_alive() for p in procs):
        try:
          from multiprocessing.pool import TERMINATE as _POOL_TERMINATE
        except Exception:
          _POOL_TERMINATE = "TERMINATE"
        # Disarm Pool.close() atexit hook, worker respawn thread, and Finalize(_terminate_pool) first.
        try:
          pool._state = _POOL_TERMINATE
        except Exception:
          pass
        for h_attr in ("_worker_handler", "_task_handler", "_result_handler"):
          h = getattr(pool, h_attr, None)
          if h is not None:
            try:
              h._state = _POOL_TERMINATE
            except Exception:
              pass
        fin = getattr(pool, "_terminate", None)
        if fin is not None:
          try:
            fin.cancel()
          except Exception:
            pass
        for p in procs:
          try:
            if p.is_alive():
              p.kill()
          except Exception:
            pass
        for p in procs:
          try:
            p.join(timeout=1.0)
          except Exception:
            pass
        for q_attr in ("_inqueue", "_outqueue"):
          q = getattr(pool, q_attr, None)
          if q is not None:
            for fn in ("close", "cancel_join_thread"):
              m = getattr(q, fn, None)
              if callable(m):
                try:
                  m()
                except Exception:
                  pass
        tg_worker.worker_pool = None
      else:
        tg_worker.terminate_worker_pool()
    if disable_future:
      from tinygrad.helpers import PARALLEL
      PARALLEL.value = 0
  except Exception:
    pass


def _validate_dflash2_sched_args(args: typing.Any, environ: typing.Mapping[str, str] | None = None) -> str | None:
  """Reject CLI/env launch combinations where conf DFlash-2 scheduling cannot run."""
  env = os.environ if environ is None else environ
  sched_arg = str(getattr(args, "dflash2_sched", "adaptive"))
  env_sched = env.get("QWEN4_DFLASH2_SCHED", "").strip().lower()
  want_conf = (sched_arg == "conf") or (sched_arg == "adaptive" and env_sched in ("conf", "deepinfer"))
  if not want_conf:
    return None
  if getattr(args, "dflash2", None) is None:
    return "--dflash2-sched conf / QWEN4_DFLASH2_SCHED=conf requires --dflash2"
  if bool(getattr(args, "dflash2_tree", False)):
    return "--dflash2-sched conf / QWEN4_DFLASH2_SCHED=conf cannot be combined with --dflash2-tree"
  if bool(getattr(args, "no_adaptive_tv", False)):
    return "--dflash2-sched conf / QWEN4_DFLASH2_SCHED=conf cannot be combined with --no-adaptive-tv"
  return None


def main() -> None:
  ap = argparse.ArgumentParser(
    description=(
      "OpenAI-compatible HTTP server for Qwen4-35B-A3B on DGX Spark (pure tinygrad): "
      "Multi-Way Batched MTP (K=2), Multi-Way Batched DFlash2 (B=1 adaptive T_v in {4, 8}; B=2..4 T_v=4), "
      "PrefixCheckpointCache, chunked prefill interleaving, GPU Top-64 sampling, 256K FP16 KV, "
      "and O_DIRECT + io_uring NVMe PLE (mincore=0)."
    )
  )
  ap.add_argument(
    "--model",
    type=Path,
    default=Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-35b-a3b/packed")),
  )
  ap.add_argument("--model-alias", type=str, default="qwen4-35b-a3b")
  ap.add_argument("--host", type=str, default="127.0.0.1")
  ap.add_argument("--port", type=int, default=8892)
  ap.add_argument("--max-context", "--max-ctx", dest="max_context", type=int, default=262144)
  ap.add_argument("--max-batch", type=int, default=4)
  ap.add_argument("--prefill-chunk", type=int, default=1024)
  ap.add_argument(
    "--prefill-decode-steps",
    type=int,
    default=1,
    help="Decode steps interleaved per chunked prefill chunk while active decode slots exist",
  )
  ap.add_argument("--mtp", dest="mtp", action="store_true", default=True)
  ap.add_argument("--no-mtp", dest="mtp", action="store_false")
  ap.add_argument("--mtp-k", type=int, default=2)
  ap.add_argument("--dflash2", type=Path, default=None, help="Path to standalone DFlash2 drafter directory (supersedes --mtp)")
  ap.add_argument("--dflash2-fmt", choices=["mxfp8", "bf16"], default="mxfp8")
  ap.add_argument("--no-adaptive-tv", action="store_true", default=False, help="Disable adaptive T_v in {4, 8} for DFlash2")
  ap.add_argument("--dflash2-sched", choices=("adaptive", "conf"), default="adaptive", help="DFlash2 T_v scheduler: EMA adaptive (default) or opt-in per-step confidence")
  ap.add_argument("--dflash2-tree", action="store_true", default=False, help="Enable lossless adaptive T_v in {4, 8} Hybrid Tree+Block verification for DFlash2")
  ap.add_argument("--draft-lm-head", choices=["nvfp4", "bf16x"], default="nvfp4")
  ap.add_argument("--kv-format", choices=["fp16", "nvfp4"], default="fp16")
  ap.add_argument("--no-device-accept", action="store_true", default=False)
  ap.add_argument("--no-context-copy", action="store_true", default=False, help="Disable lossless Context Copy speculation in DFlash2 tree mode")
  ap.add_argument("--ple-cache-mb", type=int, default=2048)
  ap.add_argument("--ple-dir", type=Path, default=None, help="Optional directory containing ple_packed.json and ple_packed*.bin (e.g. local NVMe)")
  ap.add_argument("--ple-resident", action="store_true", default=False)
  ap.add_argument("--default-reasoning-effort", choices=["off", "low", "high", "xhigh"], default="high")
  ap.add_argument(
    "--max-reasoning-effort",
    choices=["off", "low", "high", "xhigh"],
    default=None,
    help="Upper bound on reasoning_effort (clamps higher request levels while preserving lower levels such as off)",
  )
  ap.add_argument("--default-max-tokens", type=int, default=16384)
  ap.add_argument("--default-temperature", type=float, default=0.6)
  ap.add_argument("--default-thinking-temperature", type=float, default=None)
  ap.add_argument(
    "--default-max-thinking-tokens",
    "--default-thinking-token-budget",
    dest="default_max_thinking_tokens",
    type=int,
    default=None,
    help="Default reasoning token cap before forcing </think> on chat completions (None or -1 for unlimited)",
  )
  ap.add_argument("--default-top-p", type=float, default=0.95)
  ap.add_argument("--default-top-k", type=int, default=20)
  ap.add_argument("--max-checkpoints", type=int, default=48)
  ap.add_argument("--max-checkpoint-gb", type=float, default=6.0)
  ap.add_argument("--min-prefix-cache-tokens", type=int, default=64)
  ap.add_argument("--prefix-ssd-dir", type=Path, default=None)
  ap.add_argument("--prefix-ssd-gb", type=float, default=0.0)
  ap.add_argument("--warmup", dest="warmup", action="store_true", default=True)
  ap.add_argument("--no-warmup", dest="warmup", action="store_false")
  ap.add_argument("--vision", dest="vision", action="store_true", default=True)
  ap.add_argument("--no-vision", dest="vision", action="store_false")
  ap.add_argument("--allow-local-images", dest="allow_local_images", action="store_true", default=None)
  ap.add_argument("--no-local-images", dest="allow_local_images", action="store_false")
  ap.add_argument(
    "--strip-pi-model-section",
    action="store_true",
    default=False,
    help=(
      "Opt-in (default OFF): strip pi >= 1.9.1's `<model>You are powered by the model ...</model>` "
      "section from system/developer prompts to avoid ~2.5x thinking inflation on Qwen4 effort=low. "
      "Alters client system prompts when enabled; audited via /health, [req] logs, and timings."
    ),
  )
  args = ap.parse_args()

  t0 = time.perf_counter()
  if args.prefill_chunk < 1:
    raise ValueError(f"--prefill-chunk must be >= 1, got {args.prefill_chunk}")
  sched_err = _validate_dflash2_sched_args(args)
  if sched_err is not None:
    ap.error(sched_err)
  if args.default_thinking_temperature is not None:
    _validate_temperature(args.default_thinking_temperature, "--default-thinking-temperature")
  default_max_thinking_tokens = _validate_thinking_budget(
    args.default_max_thinking_tokens, "--default-max-thinking-tokens",
  )
  use_dflash2 = args.dflash2 is not None
  enable_mtp = bool(args.mtp and not use_dflash2)
  allow_local_images = (
    bool(args.allow_local_images)
    if args.allow_local_images is not None
    else (args.host in ("127.0.0.1", "localhost", "::1"))
  )
  tok, model = load_qwen4_with_tokenizer(
    args.model,
    max_context=args.max_context,
    ple_cache_mb=args.ple_cache_mb,
    ple_dir=args.ple_dir,
    device="CUDA",
    use_cuda_graph=True,
    prefill_chunk_size=args.prefill_chunk,
    enable_mtp=enable_mtp,
    mtp_k=args.mtp_k,
    draft_lm_head_mode=args.draft_lm_head,
    batch_size=args.max_batch,
    dflash2_dir=args.dflash2,
    dflash2_weight_fmt=args.dflash2_fmt,
    kv_format=args.kv_format,
    use_device_accept=(not args.no_device_accept),
    use_context_copy=(not args.no_context_copy),
    enable_vision=args.vision,
    ple_resident=args.ple_resident,
  )
  ple_bin_path: Path | None = None
  ple_root = args.ple_dir if args.ple_dir is not None else args.model
  if model.ple_meta is not None and "bin_file" in model.ple_meta:
    ple_bin_path = ple_root / str(model.ple_meta["bin_file"])

  engine = Qwen4ServerEngine(
    model,
    tok,
    model_alias=args.model_alias,
    max_batch=args.max_batch,
    use_mtp=enable_mtp,
    use_dflash2=use_dflash2,
    dflash2_adaptive_tv=(not args.no_adaptive_tv),
    dflash2_tree=args.dflash2_tree,
    dflash2_sched=args.dflash2_sched,
    ple_bin_path=ple_bin_path,
    default_reasoning_effort=args.default_reasoning_effort,
    max_reasoning_effort=args.max_reasoning_effort,
    default_max_tokens=args.default_max_tokens,
    default_temperature=args.default_temperature,
    default_thinking_temperature=args.default_thinking_temperature,
    default_max_thinking_tokens=default_max_thinking_tokens,
    default_top_p=args.default_top_p,
    default_top_k=args.default_top_k,
    draft_lm_head_mode=args.draft_lm_head,
    max_checkpoints=args.max_checkpoints,
    max_checkpoint_gb=args.max_checkpoint_gb,
    min_prefix_cache_tokens=args.min_prefix_cache_tokens,
    prefill_decode_steps=args.prefill_decode_steps,
    prefix_ssd_dir=args.prefix_ssd_dir,
    prefix_ssd_gb=args.prefix_ssd_gb,
    allow_local_images=allow_local_images,
    strip_pi_model_section=args.strip_pi_model_section,
  )
  print(f"[server] loaded {args.model} in {time.perf_counter() - t0:.2f}s", flush=True)
  if args.warmup:
    engine.warmup()
  _terminate_tinygrad_worker_pool(disable_future=bool(args.warmup))
  engine.start()

  srv = create_http_server(args.host, args.port, engine)
  print(
    f"[server] listening on http://{args.host}:{args.port} "
    f"(model={args.model_alias}, max_context={args.max_context}, max_batch={args.max_batch}, "
    f"prefill_chunk={model.prefill_chunk_size}, prefill_decode_steps={engine.prefill_decode_steps}, "
    f"mtp={engine.use_mtp}, mtp_k={args.mtp_k if engine.use_mtp else 0}, "
    f"dflash2={engine.use_dflash2}, adaptive_tv={engine.dflash2_adaptive_tv}, tree={engine.dflash2_tree}, "
    f"draft_lm_head={args.draft_lm_head}, "
    f"default_reasoning_effort={args.default_reasoning_effort}, max_reasoning_effort={engine.max_reasoning_effort}, "
    f"default_max_tokens={args.default_max_tokens}, "
    f"default_temp={args.default_temperature}, default_think_temp={args.default_thinking_temperature}, "
    f"default_max_think={engine.default_max_thinking_tokens}, "
    f"strip_pi_model_section={args.strip_pi_model_section})",
    flush=True,
  )
  if args.strip_pi_model_section:
    print(
      "[server] NOTE: --strip-pi-model-section is ENABLED "
      "(alters incoming system/developer prompts by stripping pi >= 1.9.1 <model> section; "
      "see /health metrics.pi_model_section_stripped)",
      flush=True,
    )
  rc = serve_http_until_exit(
    srv, engine, install_signals=True, close_model=model.close, hard_exit_on_close_hang=True,
  )
  if rc != 0:
    sys.exit(rc)


if __name__ == "__main__":
  main()
