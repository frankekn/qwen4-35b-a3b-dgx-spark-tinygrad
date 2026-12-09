"""Zero-dependency pure-Python Qwen4 tiktoken.model BPE tokenizer + Qwen4ChatEncoder wrapper.

Loads Qwen/Qwen4-35B-A3B's `tiktoken.model` (248,044 base BPE ranks) + `tokenizer_config.json`
(276 special/reserved slots -> 248,320 vocab) without requiring `tiktoken`, `regex`, or `transformers`.
Implements `encoding_qwen4.TokenizerProtocol` for exact control-token isolation (`allow_special`).
"""

from __future__ import annotations

import base64
import codecs
import itertools
import json
from pathlib import Path
import re
import sys
import typing
import unicodedata

from encoding_qwen4 import Qwen4ChatEncoder, parse_assistant_response_ids

NUM_RESERVED_SPECIAL_TOKENS = 276
EXPECTED_VOCAB_SIZE = 248320


def _ucat_range(pre: str | tuple[str, ...]) -> str:
  limits = {"Z": 0x3001, "N": 0x1FBFA, "L": 0x323B0, "M": 0xE01F0}
  cats = (pre,) if isinstance(pre, str) else pre
  limit = max(limits[c[0]] for c in cats)
  cps = enumerate(cp for cp in range(limit) if unicodedata.category(chr(cp)).startswith(cats))
  runs = [list(g) for _, g in itertools.groupby(cps, lambda e: e[1] - e[0])]
  return "".join(re.escape(chr(g[0][1])) + (f"-{re.escape(chr(g[-1][1]))}" if len(g) > 1 else "") for g in runs)


def _build_qwen4_pretok_regex() -> re.Pattern[str]:
  # Exact stdlib equivalent of Qwen4Tokenizer.pat_str:
  # (?i:'s|'t|'re|'ve|'m|'ll|'d)
  # |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
  # |\p{N}
  # | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
  # |\s*[\r\n]+
  # |\s+(?!\S)
  # |\s+
  r_ws = r"\t\n\x0b\x0c\r\x85" + _ucat_range("Z")
  r_l = _ucat_range("L")
  r_lm = _ucat_range(("L", "M"))
  r_n = _ucat_range("N")
  pat = (
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    f"|[^\\r\\n{r_l}{r_n}]?[{r_lm}]+"
    f"|[{r_n}]"
    f"| ?[^{r_ws}{r_lm}{r_n}]+[\\r\\n]*"
    f"|[{r_ws}]*[\\r\\n]+"
    f"|[{r_ws}]+(?![^{r_ws}])"
    f"|[{r_ws}]+"
  )
  return re.compile(pat)


_QWEN4_PRETOK_RE: re.Pattern[str] | None = None


def _get_pretok_re() -> re.Pattern[str]:
  global _QWEN4_PRETOK_RE
  if _QWEN4_PRETOK_RE is None:
    _QWEN4_PRETOK_RE = _build_qwen4_pretok_regex()
  return _QWEN4_PRETOK_RE


def load_tiktoken_bpe_pure(vocab_file: str | Path) -> dict[bytes, int]:
  ranks: dict[bytes, int] = {}
  with Path(vocab_file).open("rb") as f:
    for line in f:
      line = line.strip()
      if not line:
        continue
      tok_b64, rank_b = line.split()
      ranks[base64.b64decode(tok_b64)] = int(rank_b)
  return ranks


class Qwen4Tokenizer:
  """Pure-Python Qwen4 BPE tokenizer implementing `encoding_qwen4.TokenizerProtocol`."""

  def __init__(
    self,
    mergeable_ranks: dict[bytes, int],
    special_tokens: dict[str, int],
    eos_id: int = 248044,
    eot_id: int = 248046,
    pad_id: int = 248044,
  ):
    self._ranks = mergeable_ranks
    self._special_tokens = special_tokens
    self._tok2bytes: dict[int, bytes] = {tid: b for b, tid in mergeable_ranks.items()}
    for tok_s, tid in special_tokens.items():
      self._tok2bytes[tid] = tok_s.encode("utf-8")
    self.vocab_size = len(self._tok2bytes)
    self.eos_id = int(eos_id)
    self.eot_id = int(eot_id)
    self.pad_id = int(pad_id)
    self._stop_ids = {self.eos_id, self.eot_id}
    self._pretok = _get_pretok_re()
    if special_tokens:
      ordered = sorted(special_tokens.keys(), key=len, reverse=True)
      self._special_re = re.compile("|".join(re.escape(t) for t in ordered))
    else:
      self._special_re = re.compile(r"(?!)")
    self._piece_cache: dict[bytes, list[int]] = {}
    self.chat_encoder = Qwen4ChatEncoder(self)

  def _encode_word(self, word: bytes) -> list[int]:
    cached = self._piece_cache.get(word)
    if cached is not None:
      return cached
    ranks = self._ranks
    direct = ranks.get(word)
    if direct is not None:
      res = [direct]
      if len(self._piece_cache) < 65536:
        self._piece_cache[word] = res
      return res
    parts = [bytes([b]) for b in word]
    while len(parts) > 1:
      best_rank = sys.maxsize
      best_i = -1
      for j in range(len(parts) - 1):
        r = ranks.get(parts[j] + parts[j + 1])
        if r is not None and r < best_rank:
          best_rank = r
          best_i = j
      if best_i == -1:
        break
      parts[best_i:best_i + 2] = [parts[best_i] + parts[best_i + 1]]
    res = [ranks[p] for p in parts]
    if len(self._piece_cache) < 65536:
      self._piece_cache[word] = res
    return res

  def _encode_plain(self, text: str) -> list[int]:
    if not text:
      return []
    out: list[int] = []
    for piece in self._pretok.findall(text):
      out.extend(self._encode_word(piece.encode("utf-8")))
    return out

  def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
    if not text:
      return []
    if not allow_special:
      return self._encode_plain(text)
    tokens: list[int] = []
    pos = 0
    for m in self._special_re.finditer(text):
      if m.start() > pos:
        tokens.extend(self._encode_plain(text[pos:m.start()]))
      tokens.append(self._special_tokens[m.group(0)])
      pos = m.end()
    if pos < len(text):
      tokens.extend(self._encode_plain(text[pos:]))
    return tokens

  def encode(self, text: str, *, allow_special: bool = True) -> list[int]:
    return self.tokenize_segment(text, allow_special=allow_special)

  def decode(self, token_ids: int | list[int], skip_special_tokens: bool = False, **kwargs) -> str:
    ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
    if skip_special_tokens:
      sp_ids = set(self._special_tokens.values())
      ids = [tid for tid in ids if tid not in sp_ids]
    return b"".join(self._tok2bytes[int(tid)] for tid in ids).decode("utf-8", errors="replace")

  def stream_decoder(self) -> typing.Callable[[int | None], str]:
    dec = codecs.getincrementaldecoder("utf-8")("replace")

    def _decode(tid: int | None = None) -> str:
      return dec.decode(self._tok2bytes[int(tid)]) if tid is not None else dec.decode(b"", final=True)

    return _decode

  def is_end(self, token_id: int) -> bool:
    return int(token_id) in self._stop_ids

  def render_messages(
    self,
    messages: list[dict[str, typing.Any]],
    tools: list[dict[str, typing.Any]] | None = None,
    *,
    add_generation_prompt: bool = True,
    reasoning_effort: str | None = "high",
    preserve_thinking: bool = True,
    enable_thinking: bool | None = None,
  ) -> list[int]:
    if enable_thinking is False:
      reasoning_effort = "off"
    return self.chat_encoder.render_tokens(
      messages,
      tools or [],
      add_generation_prompt=add_generation_prompt,
      reasoning_effort=reasoning_effort,
      preserve_thinking=preserve_thinking,
    )

  def parse_assistant_ids(self, token_ids: list[int]) -> dict[str, typing.Any]:
    return parse_assistant_response_ids(token_ids, self)


def load_qwen4_tokenizer(checkpoint_dir: str | Path) -> Qwen4Tokenizer:
  """Load Qwen4Tokenizer from a directory containing `tiktoken.model` and `tokenizer_config.json`."""
  root = Path(checkpoint_dir)
  ranks = load_tiktoken_bpe_pure(root / "tiktoken.model")
  first_special = len(ranks)
  final_vocab = first_special + NUM_RESERVED_SPECIAL_TOKENS
  if final_vocab != EXPECTED_VOCAB_SIZE:
    raise ValueError(f"Unexpected Qwen4 vocab size: {final_vocab} != {EXPECTED_VOCAB_SIZE}")
  if not all(bytes([i]) in ranks for i in range(256)):
    raise ValueError("Qwen4 tokenizer is missing single-byte tokens required for BPE fallback")
  if set(ranks.values()) != set(range(first_special)):
    raise ValueError("Qwen4 tokenizer mergeable ranks must cover contiguous IDs starting at zero")

  tok_cfg = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
  known_specials: dict[int, str] = {}
  for tid_s, spec in tok_cfg.get("added_tokens_decoder", {}).items():
    content = spec["content"] if isinstance(spec, dict) else str(spec)
    known_specials[int(tid_s)] = content

  special_tokens: dict[str, int] = {
    known_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
    for tid in range(first_special, final_vocab)
  }

  eos_id = 248044
  if (root / "config.json").is_file():
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    raw_eos = tc.get("eos_token_id", 248044)
    eos_id = int(raw_eos[0] if isinstance(raw_eos, list) else raw_eos)
  eot_id = special_tokens.get("<|im_end|>", 248046)
  pad_id = special_tokens.get("<|endoftext|>", eos_id)
  return Qwen4Tokenizer(ranks, special_tokens, eos_id=eos_id, eot_id=eot_id, pad_id=pad_id)
