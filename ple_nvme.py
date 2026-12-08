"""GB10 unified-memory safe NVMe PLE lookup for Qwen4-35B-A3B.

Supports O_DIRECT + io_uring sorted page-coalesced reads + S3-FIFO bounded hot cache
with zero Linux OS page-cache growth (verified via mincore), parameterized for
Qwen4's row_dim=128 in NVFP4 (72 B/row), MXFP8 (132 B/row), or lossless BF16 (256 B/row).
"""

from __future__ import annotations

from collections import OrderedDict, deque
import ctypes
import ctypes.util
import errno
import hashlib
import json
import mmap
import os
from pathlib import Path
import platform
import queue
import shutil
import subprocess
import sys
import threading
from typing import Callable, Sequence

import numpy as np

from checkpoint import QWEN4_35B_A3B, Checkpoint, Shard, fetch_json
from quant_sm121 import dequant_mxfp8, dequant_nvfp4


PLE_ROW_DIM = 128
PLE_ROW_BYTES_BY_FMT = {
  "nvfp4": PLE_ROW_DIM // 2 + PLE_ROW_DIM // 16,  # 72 B
  "mxfp8": PLE_ROW_DIM + PLE_ROW_DIM // 32,       # 132 B
  "bf16": PLE_ROW_DIM * 2,                         # 256 B
}
ALIGN_BYTES = 4096
IO_URING_SLOT_BYTES = 16384

_LIBC_NAME = ctypes.util.find_library("c") or "libc.so.6"
_LIBC = ctypes.CDLL(_LIBC_NAME, use_errno=True)
_LIBC.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
_LIBC.pread.restype = ctypes.c_ssize_t
_LIBC.syscall.restype = ctypes.c_long
if hasattr(_LIBC, "mincore"):
  _LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
  _LIBC.mincore.restype = ctypes.c_int

_RING_BARRIER_LOCK = threading.Lock()
_RING_ATOMICS_LOCK = threading.Lock()
_RING_ATOMICS_LIB: ctypes.CDLL | None = None
_RING_ATOMICS: tuple[Callable[[int], int], Callable[[int, int], None]] | None = None

_RING_ATOMIC_C_SRC = """\
#include <stdint.h>
uint32_t q4_u32_load_acquire(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
void q4_u32_store_release(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
"""

_PLE_FAST_LOCK = threading.Lock()
_PLE_FAST_LIB: ctypes.CDLL | None = None
_PLE_FAST_TRIED = False

_PLE_FAST_C_SRC = r"""
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#ifndef __NR_io_uring_enter
#define __NR_io_uring_enter 426
#endif
#ifndef __NR_io_uring_register
#define __NR_io_uring_register 427
#endif

#define Q4_IORING_REGISTER_BUFFERS 0
#define Q4_IORING_REGISTER_FILES 2
#define Q4_IORING_OP_READ_FIXED 4
#define Q4_IORING_OP_READ 22
#define Q4_IORING_ENTER_GETEVENTS 1
#define Q4_IOSQE_FIXED_FILE (1U << 0)

struct q4_sqe {
  uint8_t opcode;
  uint8_t flags;
  uint16_t ioprio;
  int32_t fd;
  uint64_t off;
  uint64_t addr;
  uint32_t len;
  int32_t rw_flags;
  uint64_t user_data;
  uint16_t buf_index;
  uint16_t personality;
  int32_t splice_fd_in;
  uint64_t addr3;
  uint64_t _pad2;
};

struct q4_cqe {
  uint64_t user_data;
  int32_t res;
  uint32_t flags;
};

static inline uint64_t q4_hash_i64(int64_t x) {
  uint64_t k = (uint64_t)x;
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  k *= 0xc4ceb9fe1a85ec53ULL;
  k ^= k >> 33;
  return k;
}

typedef struct {
  int32_t max_entries;
  int32_t row_bytes;
  int32_t small_cap;
  int32_t main_cap;
  int32_t ghost_cap;

  uint32_t ht_mask;
  int64_t *ht_keys;    /* -1 = empty */
  int32_t *ht_slots;

  uint32_t ghost_mask;
  int64_t *ghost_keys; /* -1 = empty */
  int64_t *ghost_q;
  int32_t ghost_head;
  int32_t ghost_tail;
  int32_t ghost_len;

  int32_t *small_q;
  int32_t small_head;
  int32_t small_tail;
  int32_t small_len;
  int32_t small_cap_q;

  int32_t *main_q;
  int32_t main_head;
  int32_t main_tail;
  int32_t main_len;
  int32_t main_cap_q;

  int32_t used_slots;
  int64_t *slot_rid;
  uint8_t *slot_freq;
  uint8_t *data_slab;
  size_t slab_bytes;
  size_t aux_bytes;
  uint8_t *aux_mem;
} q4_ple_cache_t;

static uint32_t next_pow2_u32(uint32_t v) {
  uint32_t p = 16;
  while (p < v) p <<= 1;
  return p;
}

void *q4_ple_cache_create(int32_t max_entries, int32_t row_bytes) {
  if (max_entries < 1) max_entries = 1;
  q4_ple_cache_t *c = (q4_ple_cache_t *)calloc(1, sizeof(q4_ple_cache_t));
  if (!c) return NULL;
  c->max_entries = max_entries;
  c->row_bytes = row_bytes;
  c->small_cap = max_entries / 10;
  if (c->small_cap < 1) c->small_cap = 1;
  c->main_cap = max_entries - c->small_cap;
  if (c->main_cap < 1) c->main_cap = 1;
  c->ghost_cap = c->main_cap;

  uint32_t ht_cap = next_pow2_u32((uint32_t)max_entries * 2U + 4U);
  uint32_t gh_cap = next_pow2_u32((uint32_t)c->ghost_cap * 2U + 4U);
  c->ht_mask = ht_cap - 1U;
  c->ghost_mask = gh_cap - 1U;
  c->small_cap_q = max_entries + 2;
  c->main_cap_q = max_entries + 2;

  size_t off = 0;
  size_t sz_ht_k = (size_t)ht_cap * sizeof(int64_t);
  size_t sz_ht_s = (size_t)ht_cap * sizeof(int32_t);
  size_t sz_gh_k = (size_t)gh_cap * sizeof(int64_t);
  size_t sz_gh_q = (size_t)(c->ghost_cap + 2) * sizeof(int64_t);
  size_t sz_sq = (size_t)c->small_cap_q * sizeof(int32_t);
  size_t sz_mq = (size_t)c->main_cap_q * sizeof(int32_t);
  size_t sz_sr = (size_t)max_entries * sizeof(int64_t);
  size_t sz_sf = (size_t)max_entries * sizeof(uint8_t);
  size_t total_aux = sz_ht_k + sz_ht_s + sz_gh_k + sz_gh_q + sz_sq + sz_mq + sz_sr + sz_sf;

  uint8_t *aux = (uint8_t *)mmap(NULL, total_aux, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (aux == MAP_FAILED) { free(c); return NULL; }
  c->aux_mem = aux;
  c->aux_bytes = total_aux;

  c->ht_keys = (int64_t *)(aux + off); off += sz_ht_k;
  c->ht_slots = (int32_t *)(aux + off); off += sz_ht_s;
  c->ghost_keys = (int64_t *)(aux + off); off += sz_gh_k;
  c->ghost_q = (int64_t *)(aux + off); off += sz_gh_q;
  c->small_q = (int32_t *)(aux + off); off += sz_sq;
  c->main_q = (int32_t *)(aux + off); off += sz_mq;
  c->slot_rid = (int64_t *)(aux + off); off += sz_sr;
  c->slot_freq = (uint8_t *)(aux + off); off += sz_sf;

  memset(c->ht_keys, 0xFF, sz_ht_k);
  memset(c->ghost_keys, 0xFF, sz_gh_k);
  memset(c->slot_rid, 0xFF, sz_sr);

  c->slab_bytes = (size_t)max_entries * (size_t)row_bytes;
  c->data_slab = (uint8_t *)mmap(NULL, c->slab_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (c->data_slab == MAP_FAILED) {
    munmap(c->aux_mem, c->aux_bytes);
    free(c);
    return NULL;
  }
  return (void *)c;
}

void q4_ple_cache_destroy(void *ptr) {
  q4_ple_cache_t *c = (q4_ple_cache_t *)ptr;
  if (!c) return;
  if (c->data_slab) munmap(c->data_slab, c->slab_bytes);
  if (c->aux_mem) munmap(c->aux_mem, c->aux_bytes);
  free(c);
}

static inline int32_t ht_find(const q4_ple_cache_t *c, int64_t rid) {
  uint32_t mask = c->ht_mask;
  uint32_t pos = (uint32_t)q4_hash_i64(rid) & mask;
  while (1) {
    int64_t k = c->ht_keys[pos];
    if (k == rid) return c->ht_slots[pos];
    if (k == -1) return -1;
    pos = (pos + 1U) & mask;
  }
}

static inline void ht_insert(q4_ple_cache_t *c, int64_t rid, int32_t slot) {
  uint32_t mask = c->ht_mask;
  uint32_t pos = (uint32_t)q4_hash_i64(rid) & mask;
  while (1) {
    int64_t k = c->ht_keys[pos];
    if (k == -1 || k == rid) {
      c->ht_keys[pos] = rid;
      c->ht_slots[pos] = slot;
      return;
    }
    pos = (pos + 1U) & mask;
  }
}

static inline void ht_erase(q4_ple_cache_t *c, int64_t rid) {
  uint32_t mask = c->ht_mask;
  uint32_t pos = (uint32_t)q4_hash_i64(rid) & mask;
  while (1) {
    int64_t k = c->ht_keys[pos];
    if (k == -1) return;
    if (k == rid) break;
    pos = (pos + 1U) & mask;
  }
  uint32_t hole = pos;
  while (1) {
    pos = (pos + 1U) & mask;
    int64_t k = c->ht_keys[pos];
    if (k == -1) {
      c->ht_keys[hole] = -1;
      return;
    }
    uint32_t home = (uint32_t)q4_hash_i64(k) & mask;
    if (((pos - home) & mask) >= ((pos - hole) & mask)) {
      c->ht_keys[hole] = k;
      c->ht_slots[hole] = c->ht_slots[pos];
      hole = pos;
    }
  }
}

static inline int ghost_contains(const q4_ple_cache_t *c, int64_t rid) {
  uint32_t mask = c->ghost_mask;
  uint32_t pos = (uint32_t)q4_hash_i64(rid) & mask;
  while (1) {
    int64_t k = c->ghost_keys[pos];
    if (k == rid) return 1;
    if (k == -1) return 0;
    pos = (pos + 1U) & mask;
  }
}

static inline void ghost_insert(q4_ple_cache_t *c, int64_t rid) {
  uint32_t mask = c->ghost_mask;
  uint32_t pos = (uint32_t)q4_hash_i64(rid) & mask;
  while (1) {
    int64_t k = c->ghost_keys[pos];
    if (k == -1 || k == rid) {
      c->ghost_keys[pos] = rid;
      return;
    }
    pos = (pos + 1U) & mask;
  }
}

static inline void ghost_erase(q4_ple_cache_t *c, int64_t rid) {
  uint32_t mask = c->ghost_mask;
  uint32_t pos = (uint32_t)q4_hash_i64(rid) & mask;
  while (1) {
    int64_t k = c->ghost_keys[pos];
    if (k == -1) return;
    if (k == rid) break;
    pos = (pos + 1U) & mask;
  }
  uint32_t hole = pos;
  while (1) {
    pos = (pos + 1U) & mask;
    int64_t k = c->ghost_keys[pos];
    if (k == -1) {
      c->ghost_keys[hole] = -1;
      return;
    }
    uint32_t home = (uint32_t)q4_hash_i64(k) & mask;
    if (((pos - home) & mask) >= ((pos - hole) & mask)) {
      c->ghost_keys[hole] = k;
      hole = pos;
    }
  }
}

static void ghost_push(q4_ple_cache_t *c, int64_t rid) {
  if (ghost_contains(c, rid)) return;
  ghost_insert(c, rid);
  c->ghost_q[c->ghost_tail] = rid;
  c->ghost_tail++;
  if (c->ghost_tail >= c->ghost_cap + 2) c->ghost_tail = 0;
  c->ghost_len++;
  while (c->ghost_len > c->ghost_cap) {
    int64_t old = c->ghost_q[c->ghost_head];
    c->ghost_head++;
    if (c->ghost_head >= c->ghost_cap + 2) c->ghost_head = 0;
    c->ghost_len--;
    ghost_erase(c, old);
  }
}

static int32_t evict_main_one(q4_ple_cache_t *c) {
  while (c->main_len > 0) {
    int32_t slot = c->main_q[c->main_head];
    c->main_head++;
    if (c->main_head >= c->main_cap_q) c->main_head = 0;
    c->main_len--;
    uint8_t f = c->slot_freq[slot];
    if (f > 0) {
      c->slot_freq[slot] = (uint8_t)(f - 1);
      c->main_q[c->main_tail] = slot;
      c->main_tail++;
      if (c->main_tail >= c->main_cap_q) c->main_tail = 0;
      c->main_len++;
    } else {
      ht_erase(c, c->slot_rid[slot]);
      c->slot_rid[slot] = -1;
      return slot;
    }
  }
  return -1;
}

static int32_t evict_small_for_slot(q4_ple_cache_t *c) {
  while (c->small_len > 0) {
    int32_t slot = c->small_q[c->small_head];
    c->small_head++;
    if (c->small_head >= c->small_cap_q) c->small_head = 0;
    c->small_len--;
    if (c->slot_freq[slot] > 0) {
      if (c->main_len >= c->main_cap) {
        int32_t freed = evict_main_one(c);
        c->slot_freq[slot] = 0;
        c->main_q[c->main_tail] = slot;
        c->main_tail++;
        if (c->main_tail >= c->main_cap_q) c->main_tail = 0;
        c->main_len++;
        if (freed >= 0) return freed;
      } else {
        c->slot_freq[slot] = 0;
        c->main_q[c->main_tail] = slot;
        c->main_tail++;
        if (c->main_tail >= c->main_cap_q) c->main_tail = 0;
        c->main_len++;
      }
    } else {
      int64_t old_rid = c->slot_rid[slot];
      ht_erase(c, old_rid);
      c->slot_rid[slot] = -1;
      ghost_push(c, old_rid);
      return slot;
    }
  }
  return -1;
}

static int32_t cache_put_ptr(q4_ple_cache_t *c, int64_t rid, const uint8_t *raw) {
  int32_t existing = ht_find(c, rid);
  if (existing >= 0) {
    uint8_t f = c->slot_freq[existing];
    if (f < 3) c->slot_freq[existing] = (uint8_t)(f + 1);
    return existing;
  }
  int in_ghost = ghost_contains(c, rid);
  if (in_ghost) ghost_erase(c, rid);

  int32_t slot = -1;
  if (in_ghost) {
    if (c->main_len >= c->main_cap) slot = evict_main_one(c);
    if (slot < 0 && c->used_slots < c->max_entries) slot = c->used_slots++;
    if (slot < 0 && c->small_len > 0) slot = evict_small_for_slot(c);
    if (slot < 0 && c->main_len > 0) slot = evict_main_one(c);
    c->slot_rid[slot] = rid;
    c->slot_freq[slot] = 0;
    memcpy(c->data_slab + (size_t)slot * (size_t)c->row_bytes, raw, (size_t)c->row_bytes);
    ht_insert(c, rid, slot);
    c->main_q[c->main_tail] = slot;
    c->main_tail++;
    if (c->main_tail >= c->main_cap_q) c->main_tail = 0;
    c->main_len++;
  } else {
    if (c->small_len >= c->small_cap) slot = evict_small_for_slot(c);
    if (slot < 0 && c->used_slots < c->max_entries) slot = c->used_slots++;
    if (slot < 0 && c->small_len > 0) slot = evict_small_for_slot(c);
    if (slot < 0 && c->main_len > 0) slot = evict_main_one(c);
    c->slot_rid[slot] = rid;
    c->slot_freq[slot] = 0;
    memcpy(c->data_slab + (size_t)slot * (size_t)c->row_bytes, raw, (size_t)c->row_bytes);
    ht_insert(c, rid, slot);
    c->small_q[c->small_tail] = slot;
    c->small_tail++;
    if (c->small_tail >= c->small_cap_q) c->small_tail = 0;
    c->small_len++;
  }
  return slot;
}

void q4_ple_cache_put(void *ptr, int64_t rid, const uint8_t *raw) {
  cache_put_ptr((q4_ple_cache_t *)ptr, rid, raw);
}

void q4_ple_batch_row_ids(
  int32_t B, int32_t T, int32_t n_prev, int32_t H, int64_t eos,
  const int64_t *tokens, const int64_t *init_prev,
  const int64_t *multipliers, const int64_t *sizes, const int64_t *offsets,
  int64_t *out_rids
) {
  int32_t hpo = H / n_prev;
  int64_t prev_buf[16];
  for (int32_t b = 0; b < B; b++) {
    for (int32_t k = 0; k < n_prev; k++) prev_buf[k] = init_prev[b * n_prev + k];
    const int64_t *btoks = tokens + (size_t)b * (size_t)T;
    int64_t *bout = out_rids + (size_t)b * (size_t)T * (size_t)H;
    for (int32_t t = 0; t < T; t++) {
      int64_t tok = btoks[t];
      uint64_t umixed = (uint64_t)tok * (uint64_t)multipliers[0];
      int64_t *tout = bout + (size_t)t * (size_t)H;
      for (int32_t order = 0; order < n_prev; order++) {
        umixed ^= (uint64_t)prev_buf[order] * (uint64_t)multipliers[order + 1];
        int64_t s = (int64_t)umixed;
        int32_t base_h = order * hpo;
        for (int32_t h = base_h; h < base_h + hpo; h++) {
          int64_t sz = sizes[h];
          int64_t rem = s % sz;
          if (rem < 0) rem += sz;
          tout[h] = offsets[h] + rem;
        }
      }
      if (tok == eos) {
        for (int32_t k = 0; k < n_prev; k++) prev_buf[k] = eos;
      } else {
        for (int32_t k = n_prev - 1; k > 0; k--) prev_buf[k] = prev_buf[k - 1];
        prev_buf[0] = tok;
      }
    }
  }
}

int32_t q4_ple_register_ring(int32_t ring_fd, uint64_t bounce_addr, size_t bounce_bytes, int32_t file_fd) {
  struct iovec iov;
  iov.iov_base = (void *)(uintptr_t)bounce_addr;
  iov.iov_len = bounce_bytes;
  int r1 = (int)syscall(__NR_io_uring_register, ring_fd, Q4_IORING_REGISTER_BUFFERS, &iov, 1U);
  int32_t fds[1] = { file_fd };
  int r2 = (int)syscall(__NR_io_uring_register, ring_fd, Q4_IORING_REGISTER_FILES, fds, 1U);
  return (r1 == 0 ? 1 : 0) | (r2 == 0 ? 2 : 0);
}

typedef struct {
  int64_t rid;
  int32_t pos;
} q4_miss_pair_t;

static int cmp_miss_pair(const void *a, const void *b) {
  int64_t va = ((const q4_miss_pair_t *)a)->rid;
  int64_t vb = ((const q4_miss_pair_t *)b)->rid;
  return (va > vb) - (va < vb);
}

typedef struct {
  int32_t ring_fd;
  int32_t file_fd;
  int32_t qd;
  int32_t slot_bytes;
  int32_t align;
  int32_t reg_mask;
  uint32_t sq_mask;
  uint32_t cq_mask;
  uint32_t *sq_tail;
  uint32_t *sq_arr;
  struct q4_sqe *sqes;
  uint32_t *cq_head;
  uint32_t *cq_tail;
  struct q4_cqe *cqes;
  uint8_t *bounce;
  uint64_t bounce_addr;
  uint64_t flat_offset;
  int64_t total_rows;
} q4_uring_ctx_t;

int32_t q4_ple_lookup_and_read(
  void *cache_ptr,
  const q4_uring_ctx_t *uc,
  const int64_t *rids,
  int32_t n_rids,
  uint8_t *out_buf,
  int64_t *miss_rids_out,
  int32_t *miss_pos_out,
  int32_t *n_miss_pos_out,
  int32_t *n_uniq_miss_out,
  uint64_t *stats_out /* [hits, misses, bytes_read] */
) {
  q4_ple_cache_t *c = (q4_ple_cache_t *)cache_ptr;
  int32_t rb = c->row_bytes;
  int64_t hits = 0, misses = 0;

  /* Fast path stack buffer for typical decode steps (n_rids <= 1024), heap fallback for prefill */
  q4_miss_pair_t stk_pairs[1024];
  int64_t stk_uniq[1024];
  int32_t stk_mp_s[1024];
  int32_t stk_mp_e[1024];
  q4_miss_pair_t *mpairs = stk_pairs;
  int64_t *uniq = stk_uniq;
  int32_t *u_mp_s = stk_mp_s;
  int32_t *u_mp_e = stk_mp_e;
  int heap_alloc = 0;
  if (n_rids > 1024) {
    mpairs = (q4_miss_pair_t *)malloc((size_t)n_rids * sizeof(q4_miss_pair_t));
    uniq = (int64_t *)malloc((size_t)n_rids * sizeof(int64_t));
    u_mp_s = (int32_t *)malloc((size_t)n_rids * sizeof(int32_t));
    u_mp_e = (int32_t *)malloc((size_t)n_rids * sizeof(int32_t));
    if (!mpairs || !uniq || !u_mp_s || !u_mp_e) {
      free(mpairs); free(uniq); free(u_mp_s); free(u_mp_e);
      return -ENOMEM;
    }
    heap_alloc = 1;
  }

  int32_t n_mp = 0;
  for (int32_t i = 0; i < n_rids; i++) {
    int64_t rid = rids[i];
    if (rid < 0 || rid >= uc->total_rows) {
      if (heap_alloc) { free(mpairs); free(uniq); free(u_mp_s); free(u_mp_e); }
      return -EINVAL;
    }
    int32_t slot = ht_find(c, rid);
    if (slot >= 0) {
      hits++;
      uint8_t f = c->slot_freq[slot];
      if (f < 3) c->slot_freq[slot] = (uint8_t)(f + 1);
      memcpy(out_buf + (size_t)i * (size_t)rb, c->data_slab + (size_t)slot * (size_t)rb, (size_t)rb);
    } else {
      misses++;
      mpairs[n_mp].rid = rid;
      mpairs[n_mp].pos = i;
      n_mp++;
    }
  }

  if (n_mp == 0) {
    stats_out[0] += hits;
    stats_out[1] += misses;
    *n_miss_pos_out = 0;
    *n_uniq_miss_out = 0;
    if (heap_alloc) { free(mpairs); free(uniq); free(u_mp_s); free(u_mp_e); }
    return 0;
  }

  /* Sort (rid, pos) pairs & group unique rids with their output positions */
  if (n_mp <= 32) {
    for (int32_t i = 1; i < n_mp; i++) {
      q4_miss_pair_t key = mpairs[i];
      int32_t j = i - 1;
      while (j >= 0 && mpairs[j].rid > key.rid) { mpairs[j + 1] = mpairs[j]; j--; }
      mpairs[j + 1] = key;
    }
  } else {
    qsort(mpairs, (size_t)n_mp, sizeof(q4_miss_pair_t), cmp_miss_pair);
  }
  int32_t n_uniq = 0;
  for (int32_t i = 0; i < n_mp; i++) {
    if (i == 0 || mpairs[i].rid != mpairs[i - 1].rid) {
      uniq[n_uniq] = mpairs[i].rid;
      u_mp_s[n_uniq] = i;
      if (n_uniq > 0) u_mp_e[n_uniq - 1] = i;
      n_uniq++;
    }
  }
  u_mp_e[n_uniq - 1] = n_mp;

  /* If no io_uring ring is active, hand misses back to Python fallback */
  if (uc->ring_fd < 0) {
    for (int32_t i = 0; i < n_mp; i++) miss_pos_out[i] = mpairs[i].pos;
    for (int32_t i = 0; i < n_uniq; i++) miss_rids_out[i] = uniq[i];
    *n_miss_pos_out = n_mp;
    *n_uniq_miss_out = n_uniq;
    stats_out[0] += hits;
    stats_out[1] += misses;
    if (heap_alloc) { free(mpairs); free(uniq); free(u_mp_s); free(u_mp_e); }
    return 1;
  }

  /* Coalesce sorted unique rids into aligned read groups */
  int32_t stk_gs[1024];
  int32_t stk_ge[1024];
  int32_t *g_start = stk_gs;
  int32_t *g_end = stk_ge;
  int g_heap = 0;
  if (n_uniq > 1024) {
    g_start = (int32_t *)malloc((size_t)n_uniq * sizeof(int32_t));
    g_end = (int32_t *)malloc((size_t)n_uniq * sizeof(int32_t));
    if (!g_start || !g_end) {
      free(g_start); free(g_end);
      if (heap_alloc) { free(mpairs); free(uniq); free(u_mp_s); free(u_mp_e); }
      return -ENOMEM;
    }
    g_heap = 1;
  }

  uint64_t align = (uint64_t)uc->align;
  uint64_t slot_sz = (uint64_t)uc->slot_bytes;
  uint64_t fo = uc->flat_offset;
  int32_t n_groups = 0;
  for (int32_t i = 0; i < n_uniq; i++) {
    int64_t rid = uniq[i];
    if (n_groups > 0) {
      int64_t g0 = uniq[g_start[n_groups - 1]];
      uint64_t span = (uint64_t)(rid - g0 + 1) * (uint64_t)rb;
      uint64_t a_start = ((fo + (uint64_t)g0 * (uint64_t)rb) / align) * align;
      uint64_t a_end = ((fo + (uint64_t)(rid + 1) * (uint64_t)rb + align - 1ULL) / align) * align;
      uint64_t a_span = a_end - a_start;
      if (a_span <= slot_sz && a_span <= align * 2ULL && span <= align * 2ULL) {
        g_end[n_groups - 1] = i + 1;
        continue;
      }
    }
    g_start[n_groups] = i;
    g_end[n_groups] = i + 1;
    n_groups++;
  }

  uint8_t use_fixed_buf = (uc->reg_mask & 1) ? 1 : 0;
  uint8_t use_fixed_file = (uc->reg_mask & 2) ? 1 : 0;
  int32_t qd = uc->qd;

  for (int32_t base = 0; base < n_groups; base += qd) {
    int32_t n_sub = n_groups - base;
    if (n_sub > qd) n_sub = qd;

    uint32_t sq_tail = *(uc->sq_tail);
    for (int32_t s = 0; s < n_sub; s++) {
      int32_t gs = g_start[base + s];
      int32_t ge = g_end[base + s];
      int64_t r0 = uniq[gs];
      int64_t r1 = uniq[ge - 1];
      uint64_t off = fo + (uint64_t)r0 * (uint64_t)rb;
      uint64_t length = (uint64_t)(r1 - r0 + 1) * (uint64_t)rb;
      uint64_t a_off = (off / align) * align;
      uint64_t a_end = ((off + length + align - 1ULL) / align) * align;
      uint32_t a_len = (uint32_t)(a_end - a_off);
      if (a_len > (uint32_t)slot_sz) {
        if (g_heap) { free(g_start); free(g_end); }
        if (heap_alloc) { free(mpairs); free(uniq); free(u_mp_s); free(u_mp_e); }
        return -EINVAL;
      }
      uint32_t idx = (sq_tail + (uint32_t)s) & uc->sq_mask;
      struct q4_sqe *sqe = &uc->sqes[idx];
      sqe->opcode = use_fixed_buf ? Q4_IORING_OP_READ_FIXED : Q4_IORING_OP_READ;
      sqe->flags = use_fixed_file ? Q4_IOSQE_FIXED_FILE : 0;
      sqe->ioprio = 0;
      sqe->fd = use_fixed_file ? 0 : uc->file_fd;
      sqe->off = a_off;
      sqe->addr = uc->bounce_addr + (uint64_t)s * slot_sz;
      sqe->len = a_len;
      sqe->rw_flags = 0;
      sqe->user_data = (uint64_t)s;
      sqe->buf_index = 0;
      sqe->personality = 0;
      sqe->splice_fd_in = 0;
      sqe->addr3 = 0;
      sqe->_pad2 = 0;
      uc->sq_arr[idx] = idx;
    }
    __atomic_store_n(uc->sq_tail, (sq_tail + (uint32_t)n_sub) & 0xFFFFFFFFU, __ATOMIC_RELEASE);

    int32_t submitted = 0;
    while (submitted < n_sub) {
      long ret = syscall(__NR_io_uring_enter, uc->ring_fd, (uint32_t)(n_sub - submitted), (uint32_t)n_sub, Q4_IORING_ENTER_GETEVENTS, NULL, (size_t)0);
      if (ret < 0) {
        if (errno == EINTR) continue;
        int err = -errno;
        if (g_heap) { free(g_start); free(g_end); }
        if (heap_alloc) { free(mpairs); free(uniq); free(u_mp_s); free(u_mp_e); }
        return err ? err : -EIO;
      }
      if (ret == 0) {
        if (g_heap) { free(g_start); free(g_end); }
        if (heap_alloc) { free(mpairs); free(uniq); free(u_mp_s); free(u_mp_e); }
        return -EIO;
      }
      submitted += (int32_t)ret;
    }

    uint32_t cq_head = *(uc->cq_head);
    while (1) {
      uint32_t ready = (__atomic_load_n(uc->cq_tail, __ATOMIC_ACQUIRE) - cq_head) & 0xFFFFFFFFU;
      if (ready >= (uint32_t)n_sub) break;
      uint32_t need = (uint32_t)n_sub - ready;
      long ret = syscall(__NR_io_uring_enter, uc->ring_fd, 0U, need, Q4_IORING_ENTER_GETEVENTS, NULL, (size_t)0);
      if (ret < 0) {
        if (errno == EINTR) continue;
        int err = -errno;
        if (g_heap) { free(g_start); free(g_end); }
        if (heap_alloc) { free(mpairs); free(uniq); free(u_mp_s); free(u_mp_e); }
        return err ? err : -EIO;
      }
    }

    int32_t err_rc = 0;
    for (int32_t k = 0; k < n_sub; k++) {
      struct q4_cqe cqe = uc->cqes[(cq_head + (uint32_t)k) & uc->cq_mask];
      int32_t s = (int32_t)cqe.user_data;
      int32_t res = cqe.res;
      if (s < 0 || s >= n_sub) { if (!err_rc) err_rc = -EIO; continue; }
      int32_t gs = g_start[base + s];
      int32_t ge = g_end[base + s];
      int64_t r0 = uniq[gs];
      int64_t r1 = uniq[ge - 1];
      uint64_t off = fo + (uint64_t)r0 * (uint64_t)rb;
      uint64_t length = (uint64_t)(r1 - r0 + 1) * (uint64_t)rb;
      uint64_t rel0 = off - (off / align) * align;
      if (res < 0) { if (!err_rc) err_rc = res; continue; }
      if ((uint64_t)res < rel0 + length) { if (!err_rc) err_rc = -EIO; continue; }
      const uint8_t *blob = uc->bounce + (uint64_t)s * slot_sz + rel0;
      for (int32_t gi = gs; gi < ge; gi++) {
        int64_t rid = uniq[gi];
        uint64_t d_rel = (uint64_t)(rid - r0) * (uint64_t)rb;
        const uint8_t *row_ptr = blob + d_rel;
        cache_put_ptr(c, rid, row_ptr);
        for (int32_t mp = u_mp_s[gi]; mp < u_mp_e[gi]; mp++) {
          memcpy(out_buf + (size_t)mpairs[mp].pos * (size_t)rb, row_ptr, (size_t)rb);
        }
      }
    }
    __atomic_store_n(uc->cq_head, (cq_head + (uint32_t)n_sub) & 0xFFFFFFFFU, __ATOMIC_RELEASE);
    if (err_rc != 0) {
      if (g_heap) { free(g_start); free(g_end); }
      if (heap_alloc) { free(mpairs); free(uniq); free(u_mp_s); free(u_mp_e); }
      return err_rc;
    }
  }

  if (g_heap) { free(g_start); free(g_end); }

  stats_out[0] += hits;
  stats_out[1] += misses;
  stats_out[2] += (uint64_t)n_uniq * (uint64_t)rb;
  *n_miss_pos_out = 0;
  *n_uniq_miss_out = 0;
  if (heap_alloc) { free(mpairs); free(uniq); free(u_mp_s); free(u_mp_e); }
  return 0;
}

void q4_ple_batch_row_ids_i32_cols(
  int32_t B, int32_t T, int32_t col_start, int32_t n_prev, int32_t H, int64_t eos,
  const int32_t *tokens, const int64_t *init_prev,
  const int64_t *multipliers, const int64_t *sizes, const int64_t *offsets,
  int64_t *out_rids
) {
  int32_t hpo = H / n_prev;
  int32_t T_out = T - col_start;
  int64_t prev_buf[16];
  for (int32_t b = 0; b < B; b++) {
    for (int32_t k = 0; k < n_prev; k++) prev_buf[k] = init_prev[b * n_prev + k];
    const int32_t *btoks = tokens + (size_t)b * (size_t)T;
    int64_t *bout = out_rids + (size_t)b * (size_t)T_out * (size_t)H;
    for (int32_t t = 0; t < T; t++) {
      int64_t tok = (int64_t)btoks[t];
      if (t >= col_start) {
        uint64_t umixed = (uint64_t)tok * (uint64_t)multipliers[0];
        int64_t *tout = bout + (size_t)(t - col_start) * (size_t)H;
        for (int32_t order = 0; order < n_prev; order++) {
          umixed ^= (uint64_t)prev_buf[order] * (uint64_t)multipliers[order + 1];
          int64_t s = (int64_t)umixed;
          int32_t base_h = order * hpo;
          for (int32_t h = base_h; h < base_h + hpo; h++) {
            int64_t sz = sizes[h];
            int64_t rem = s % sz;
            if (rem < 0) rem += sz;
            tout[h] = offsets[h] + rem;
          }
        }
      }
      if (tok == eos) {
        for (int32_t k = 0; k < n_prev; k++) prev_buf[k] = eos;
      } else {
        for (int32_t k = n_prev - 1; k > 0; k--) prev_buf[k] = prev_buf[k - 1];
        prev_buf[0] = tok;
      }
    }
  }
}

void q4_ple_batch_tree_row_ids(
  int32_t B, int32_t T, int32_t col_start, int32_t n_prev, int32_t H, int64_t eos,
  const int32_t *tokens, const int32_t *parents, const int64_t *init_prev,
  const int64_t *multipliers, const int64_t *sizes, const int64_t *offsets,
  int64_t *out_rids
) {
  int32_t hpo = H / n_prev;
  int32_t T_out = T - col_start;
  int64_t prev_toks[16];
  int64_t anc[16];
  for (int32_t b = 0; b < B; b++) {
    const int32_t *btoks = tokens + (size_t)b * (size_t)T;
    const int32_t *bpars = parents + (size_t)b * (size_t)T;
    const int64_t *hist_prev = init_prev + (size_t)b * (size_t)n_prev;
    int64_t *bout = out_rids + (size_t)b * (size_t)T_out * (size_t)H;
    for (int32_t t = col_start; t < T; t++) {
      int64_t tok = (int64_t)btoks[t];
      int32_t na = 0;
      int32_t p = bpars[t];
      while (p >= 0 && p < T && na < n_prev) {
        anc[na++] = (int64_t)btoks[p];
        p = bpars[p];
      }
      int32_t hp_i = 0;
      for (int32_t k = 0; k < n_prev; k++) prev_toks[k] = eos;
      for (int32_t order = 0; order < n_prev; order++) {
        int64_t v = (order < na) ? anc[order] : hist_prev[hp_i++];
        if (v == eos) break;
        prev_toks[order] = v;
      }
      uint64_t umixed = (uint64_t)tok * (uint64_t)multipliers[0];
      int64_t *tout = bout + (size_t)(t - col_start) * (size_t)H;
      for (int32_t order = 0; order < n_prev; order++) {
        umixed ^= (uint64_t)prev_toks[order] * (uint64_t)multipliers[order + 1];
        int64_t s = (int64_t)umixed;
        int32_t base_h = order * hpo;
        for (int32_t h = base_h; h < base_h + hpo; h++) {
          int64_t sz = sizes[h];
          int64_t rem = s % sz;
          if (rem < 0) rem += sz;
          tout[h] = offsets[h] + rem;
        }
      }
    }
  }
}

void q4_ple_scatter_delta(
  int32_t B, int32_t T, int32_t H, int32_t rb,
  const uint8_t *col0_buf, const uint8_t *delta_buf, uint8_t *out_buf
) {
  size_t tok_bytes = (size_t)H * (size_t)rb;
  size_t delta_row_bytes = (size_t)(T - 1) * tok_bytes;
  size_t out_row_bytes = (size_t)T * tok_bytes;
  for (int32_t b = 0; b < B; b++) {
    uint8_t *dst = out_buf + (size_t)b * out_row_bytes;
    memcpy(dst, col0_buf + (size_t)b * tok_bytes, tok_bytes);
    memcpy(dst + tok_bytes, delta_buf + (size_t)b * delta_row_bytes, delta_row_bytes);
  }
}

int32_t q4_filtered_topk_probs(
  const float *vals, const int32_t *idx_in, int32_t k_use,
  double inv_t, double min_p, double top_p,
  int64_t *idx_out, double *probs_out
) {
  if (k_use <= 0) return 0;
  double max_v = (double)vals[0] * inv_t;
  double s = 0.0;
  for (int32_t i = 0; i < k_use; i++) {
    double p = exp((double)vals[i] * inv_t - max_v);
    probs_out[i] = p;
    idx_out[i] = (int64_t)idx_in[i];
    s += p;
  }
  if (!isfinite(s) || s <= 0.0) return 0;
  double inv_s = 1.0 / s;
  for (int32_t i = 0; i < k_use; i++) probs_out[i] *= inv_s;

  int32_t n = k_use;
  if (min_p > 0.0 && min_p <= 1.0) {
    double thresh = min_p * probs_out[0];
    int32_t w = 0;
    double ms = 0.0;
    for (int32_t i = 0; i < n; i++) {
      if (probs_out[i] >= thresh) {
        probs_out[w] = probs_out[i];
        idx_out[w] = idx_out[i];
        ms += probs_out[w];
        w++;
      }
    }
    if (w > 0) {
      n = w;
      double inv_ms = 1.0 / ms;
      for (int32_t i = 0; i < n; i++) probs_out[i] *= inv_ms;
    }
  }
  if (top_p > 0.0 && top_p < 1.0 && n > 1) {
    double cs = 0.0;
    int32_t k_keep = n;
    for (int32_t i = 0; i < n; i++) {
      cs += probs_out[i];
      if (cs >= top_p) { k_keep = i + 1; break; }
    }
    if (k_keep < n) {
      n = k_keep;
      double ts = 0.0;
      for (int32_t i = 0; i < n; i++) ts += probs_out[i];
      double inv_ts = 1.0 / ts;
      for (int32_t i = 0; i < n; i++) probs_out[i] *= inv_ts;
    }
  }
  return n;
}

typedef struct {
  float score;
  int64_t tok;
  int64_t p1;
  int64_t p2;
  int32_t head_limit;
} q4_spec_cand_t;

static int cmp_spec_cand_desc(const void *a, const void *b) {
  float sa = ((const q4_spec_cand_t *)a)->score;
  float sb = ((const q4_spec_cand_t *)b)->score;
  return (sb > sa) - (sb < sa);
}

static int cmp_i64_asc(const void *a, const void *b) {
  int64_t va = *(const int64_t *)a;
  int64_t vb = *(const int64_t *)b;
  return (va > vb) - (va < vb);
}

static int32_t q4_spec_dedup_cands(
  q4_spec_cand_t *cands,
  int32_t nc,
  int32_t n_prev,
  int32_t H,
  const int64_t *multipliers,
  const int64_t *sizes,
  const int64_t *offsets,
  int32_t max_raw,
  int64_t *raw_rids_out
) {
  if (nc == 0) return 0;
  qsort(cands, (size_t)nc, sizeof(q4_spec_cand_t), cmp_spec_cand_desc);

  /* Dedup set on stack (pow2 >= 8192) */
  int64_t seen_k[8192];
  memset(seen_k, 0xFF, sizeof(seen_k));
  const uint32_t smask = 8191U;
  int32_t hpo = H / n_prev;
  int32_t n_out = 0;

  for (int32_t i = 0; i < nc && n_out < max_raw; i++) {
    int64_t tok = cands[i].tok;
    int64_t prevs[2] = { cands[i].p1, cands[i].p2 };
    uint64_t umixed = (uint64_t)tok * (uint64_t)multipliers[0];
    int32_t lim_orders = (cands[i].head_limit <= hpo) ? 1 : n_prev;
    if (lim_orders > 2) lim_orders = 2;
    for (int32_t order = 0; order < lim_orders; order++) {
      umixed ^= (uint64_t)prevs[order] * (uint64_t)multipliers[order + 1];
      int64_t s = (int64_t)umixed;
      int32_t base_h = order * hpo;
      for (int32_t h = base_h; h < base_h + hpo; h++) {
        int64_t sz = sizes[h];
        int64_t rem = s % sz;
        if (rem < 0) rem += sz;
        int64_t rid = offsets[h] + rem;
        uint32_t sp = (uint32_t)q4_hash_i64(rid) & smask;
        int dup = 0;
        while (1) {
          int64_t sk = seen_k[sp];
          if (sk == rid) { dup = 1; break; }
          if (sk == -1) { seen_k[sp] = rid; break; }
          sp = (sp + 1U) & smask;
        }
        if (dup) continue;
        raw_rids_out[n_out++] = rid;
        if (n_out >= max_raw) break;
      }
      if (n_out >= max_raw) break;
    }
  }
  return n_out;
}

int32_t q4_ple_spec_build_rids(
  int32_t B, int32_t tv, int32_t d_eff, int32_t n_prev, int32_t H, int64_t eos,
  const int32_t *walks, const int32_t *cids, const float *cprobs,
  const int64_t *init_prev,
  const int64_t *multipliers, const int64_t *sizes, const int64_t *offsets,
  int32_t max_raw,
  int64_t *raw_rids_out
) {
  if (max_raw <= 0 || B <= 0 || tv <= 0 || d_eff <= 0 || n_prev < 1 || n_prev > 16) return 0;
  if (max_raw > 4096) max_raw = 4096;
  int32_t k_lim = (d_eff < tv) ? d_eff : tv;

  q4_spec_cand_t cands[4096];
  int32_t nc = 0;

  for (int32_t s = 0; s < B; s++) {
    int64_t bh[16];
    for (int32_t k = 0; k < n_prev; k++) bh[k] = init_prev[s * n_prev + k];
    const int32_t *w_s = walks + (size_t)s * (size_t)tv;
    const int32_t *ci_s = cids + (size_t)s * (size_t)d_eff * 16;
    const float *cp_s = cprobs + (size_t)s * (size_t)d_eff * 16;

    for (int32_t k = 0; k < k_lim; k++) {
      int64_t wt = (int64_t)w_s[k];
      if (wt == eos) {
        for (int32_t m = 0; m < n_prev; m++) bh[m] = eos;
      } else {
        for (int32_t m = n_prev - 1; m > 0; m--) bh[m] = bh[m - 1];
        bh[0] = wt;
      }
      int64_t bh0 = bh[0];
      int64_t bh1 = (n_prev >= 2) ? bh[1] : eos;

      for (int32_t j = 0; j < 16; j++) {
        int64_t t1 = (int64_t)ci_s[k * 16 + j];
        float p1 = cp_s[k * 16 + j];
        if (nc < 4096) {
          cands[nc++] = (q4_spec_cand_t){ p1 * 1.5f, t1, bh0, bh1, H };
        }
        if (k + 1 < k_lim && j < 8) {
          for (int32_t j2 = 0; j2 < 8; j2++) {
            int64_t t2 = (int64_t)ci_s[(k + 1) * 16 + j2];
            float p2 = p1 * cp_s[(k + 1) * 16 + j2];
            if (nc < 4096) {
              cands[nc++] = (q4_spec_cand_t){ p2, t2, t1, bh0, H };
            }
            if (k + 2 < k_lim && j < 4 && j2 < 4) {
              for (int32_t j3 = 0; j3 < 4; j3++) {
                int64_t t3 = (int64_t)ci_s[(k + 2) * 16 + j3];
                float p3 = p2 * cp_s[(k + 2) * 16 + j3];
                if (nc < 4096) {
                  cands[nc++] = (q4_spec_cand_t){ p3, t3, t2, t1, H };
                }
                if (k + 3 < k_lim && j < 2 && j2 < 2 && j3 < 2) {
                  for (int32_t j4 = 0; j4 < 2; j4++) {
                    int64_t t4 = (int64_t)ci_s[(k + 3) * 16 + j4];
                    float p4 = p3 * cp_s[(k + 3) * 16 + j4];
                    if (nc < 4096) {
                      cands[nc++] = (q4_spec_cand_t){ p4, t4, t3, t2, H };
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  return q4_spec_dedup_cands(cands, nc, n_prev, H, multipliers, sizes, offsets, max_raw, raw_rids_out);
}

int32_t q4_ple_spec_build_rids_tree(
  int32_t B, int32_t tv, int32_t d_eff, int32_t n_prev, int32_t H, int64_t eos,
  const int32_t *walks, const int32_t *parents, const int32_t *cids, const float *cprobs,
  const int64_t *init_prev,
  const int64_t *multipliers, const int64_t *sizes, const int64_t *offsets,
  int32_t max_raw,
  int64_t *raw_rids_out
) {
  if (max_raw <= 0 || B <= 0 || tv <= 0 || tv > 32 || d_eff <= 0 || n_prev < 1 || n_prev > 16) return 0;
  if (max_raw > 4096) max_raw = 4096;
  int32_t k_lim = (d_eff < tv) ? d_eff : tv;

  q4_spec_cand_t cands[4096];
  int32_t nc = 0;

  for (int32_t s = 0; s < B; s++) {
    const int32_t *w_s = walks + (size_t)s * (size_t)tv;
    const int32_t *p_s = parents + (size_t)s * (size_t)tv;
    const int32_t *ci_s = cids + (size_t)s * (size_t)d_eff * 16;
    const float *cp_s = cprobs + (size_t)s * (size_t)d_eff * 16;
    const int64_t *hist_prev = init_prev + (size_t)s * (size_t)n_prev;

    int32_t first_child[32];
    for (int32_t nd = 0; nd < 32; nd++) first_child[nd] = -1;
    for (int32_t nd = 1; nd < k_lim; nd++) {
      int32_t par = p_s[nd];
      if (par >= 0 && par < k_lim && first_child[par] < 0) first_child[par] = nd;
    }

    for (int32_t u = 0; u < k_lim; u++) {
      int64_t anc[16];
      int32_t na = 0;
      int32_t cur = u;
      while (cur >= 0 && cur < tv && na < n_prev) {
        anc[na++] = (int64_t)w_s[cur];
        cur = p_s[cur];
      }
      int64_t bh[16];
      for (int32_t k = 0; k < n_prev; k++) bh[k] = eos;
      int32_t hp_i = 0;
      for (int32_t order = 0; order < n_prev; order++) {
        int64_t v = (order < na) ? anc[order] : hist_prev[hp_i++];
        if (v == eos) break;
        bh[order] = v;
      }
      int64_t bh0 = bh[0];
      int64_t bh1 = (n_prev >= 2) ? bh[1] : eos;

      int32_t v1 = first_child[u];
      int32_t v2 = (v1 >= 0) ? first_child[v1] : -1;
      int32_t v3 = (v2 >= 0) ? first_child[v2] : -1;

      for (int32_t j = 0; j < 16; j++) {
        int64_t t1 = (int64_t)ci_s[u * 16 + j];
        float p1 = cp_s[u * 16 + j];
        if (p1 <= 0.0f) continue;
        if (nc < 4096) {
          cands[nc++] = (q4_spec_cand_t){ p1 * 1.5f, t1, bh0, bh1, H };
        }
        int64_t t1_p1 = (t1 == eos) ? eos : t1;
        int64_t t1_p2 = (t1 == eos) ? eos : bh0;
        if (v1 >= 0 && j < 8) {
          for (int32_t j2 = 0; j2 < 8; j2++) {
            float p2_raw = cp_s[v1 * 16 + j2];
            if (p2_raw <= 0.0f) continue;
            int64_t t2 = (int64_t)ci_s[v1 * 16 + j2];
            float p2 = p1 * p2_raw;
            if (nc < 4096) {
              cands[nc++] = (q4_spec_cand_t){ p2, t2, t1_p1, t1_p2, H };
            }
            int64_t t2_p1 = (t2 == eos) ? eos : t2;
            int64_t t2_p2 = (t2 == eos) ? eos : t1_p1;
            if (v2 >= 0 && j < 4 && j2 < 4) {
              for (int32_t j3 = 0; j3 < 4; j3++) {
                float p3_raw = cp_s[v2 * 16 + j3];
                if (p3_raw <= 0.0f) continue;
                int64_t t3 = (int64_t)ci_s[v2 * 16 + j3];
                float p3 = p2 * p3_raw;
                if (nc < 4096) {
                  cands[nc++] = (q4_spec_cand_t){ p3, t3, t2_p1, t2_p2, H };
                }
                int64_t t3_p1 = (t3 == eos) ? eos : t3;
                int64_t t3_p2 = (t3 == eos) ? eos : t2_p1;
                if (v3 >= 0 && j < 2 && j2 < 2 && j3 < 2) {
                  for (int32_t j4 = 0; j4 < 2; j4++) {
                    float p4_raw = cp_s[v3 * 16 + j4];
                    if (p4_raw <= 0.0f) continue;
                    int64_t t4 = (int64_t)ci_s[v3 * 16 + j4];
                    float p4 = p3 * p4_raw;
                    if (nc < 4096) {
                      cands[nc++] = (q4_spec_cand_t){ p4, t4, t3_p1, t3_p2, H };
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  return q4_spec_dedup_cands(cands, nc, n_prev, H, multipliers, sizes, offsets, max_raw, raw_rids_out);
}

int32_t q4_ple_spec_filter_uncached(
  void *cache_ptr,
  const int64_t *raw_rids,
  int32_t n_raw,
  int32_t budget,
  int64_t *out_rids
) {
  q4_ple_cache_t *c = (q4_ple_cache_t *)cache_ptr;
  if (!c || budget <= 0 || n_raw <= 0) return 0;
  if (budget > 4096) budget = 4096;
  int32_t n_out = 0;
  for (int32_t i = 0; i < n_raw && n_out < budget; i++) {
    int64_t rid = raw_rids[i];
    if (ht_find(c, rid) < 0) out_rids[n_out++] = rid;
  }
  if (n_out > 1) qsort(out_rids, (size_t)n_out, sizeof(int64_t), cmp_i64_asc);
  return n_out;
}

int32_t q4_ple_spec_candidates_and_filter(
  void *cache_ptr,
  int32_t B, int32_t tv, int32_t d_eff, int32_t n_prev, int32_t H, int64_t eos,
  const int32_t *walks, const int32_t *cids, const float *cprobs,
  const int64_t *init_prev,
  const int64_t *multipliers, const int64_t *sizes, const int64_t *offsets,
  int32_t budget,
  int64_t *out_rids
) {
  q4_ple_cache_t *c = (q4_ple_cache_t *)cache_ptr;
  if (!c || budget <= 0 || B <= 0 || tv <= 0 || d_eff <= 0 || n_prev < 1 || n_prev > 16) return 0;
  if (budget > 4096) budget = 4096;
  int64_t raw_rids[4096];
  int32_t max_raw = 4096;
  int32_t n_raw = q4_ple_spec_build_rids(
    B, tv, d_eff, n_prev, H, eos, walks, cids, cprobs, init_prev, multipliers, sizes, offsets, max_raw, raw_rids
  );
  return q4_ple_spec_filter_uncached(cache_ptr, raw_rids, n_raw, budget, out_rids);
}

void q4_ple_set_flag(int32_t *flag_ptr, int32_t val) {
  if (flag_ptr) __atomic_store_n(flag_ptr, val, __ATOMIC_RELEASE);
}

int32_t q4_ple_read_uring_raw_part(
  const q4_uring_ctx_t *uc,
  int32_t rb,
  const int64_t *sorted_rids,
  int32_t n_uniq,
  uint8_t *out_rows,
  const volatile int32_t *cancel_flag,
  int32_t max_qd,
  int32_t *n_done_out
) {
  if (n_done_out) *n_done_out = 0;
  if (!uc || uc->ring_fd < 0 || n_uniq <= 0) return 0;
  int32_t stk_gs[2048];
  int32_t stk_ge[2048];
  int32_t *g_start = stk_gs;
  int32_t *g_end = stk_ge;
  int g_heap = 0;
  if (n_uniq > 2048) {
    g_start = (int32_t *)malloc((size_t)n_uniq * sizeof(int32_t));
    g_end = (int32_t *)malloc((size_t)n_uniq * sizeof(int32_t));
    if (!g_start || !g_end) { free(g_start); free(g_end); return -ENOMEM; }
    g_heap = 1;
  }

  uint64_t align = (uint64_t)uc->align;
  uint64_t slot_sz = (uint64_t)uc->slot_bytes;
  uint64_t fo = uc->flat_offset;
  int32_t n_groups = 0;
  for (int32_t i = 0; i < n_uniq; i++) {
    int64_t rid = sorted_rids[i];
    if (rid < 0 || rid >= uc->total_rows) {
      if (g_heap) { free(g_start); free(g_end); }
      return -EINVAL;
    }
    if (n_groups > 0) {
      int64_t g0 = sorted_rids[g_start[n_groups - 1]];
      uint64_t span = (uint64_t)(rid - g0 + 1) * (uint64_t)rb;
      uint64_t a_start = ((fo + (uint64_t)g0 * (uint64_t)rb) / align) * align;
      uint64_t a_end = ((fo + (uint64_t)(rid + 1) * (uint64_t)rb + align - 1ULL) / align) * align;
      uint64_t a_span = a_end - a_start;
      if (a_span <= slot_sz && a_span <= align * 2ULL && span <= align * 2ULL) {
        g_end[n_groups - 1] = i + 1;
        continue;
      }
    }
    g_start[n_groups] = i;
    g_end[n_groups] = i + 1;
    n_groups++;
  }

  uint8_t use_fixed_buf = (uc->reg_mask & 1) ? 1 : 0;
  uint8_t use_fixed_file = (uc->reg_mask & 2) ? 1 : 0;
  int32_t qd = uc->qd;
  if (max_qd > 0 && max_qd < qd) qd = max_qd;
  int32_t n_done = 0;

  for (int32_t base = 0; base < n_groups; base += qd) {
    if (cancel_flag && __atomic_load_n(cancel_flag, __ATOMIC_ACQUIRE)) break;
    int32_t n_sub = n_groups - base;
    if (n_sub > qd) n_sub = qd;

    uint32_t sq_tail = *(uc->sq_tail);
    for (int32_t s = 0; s < n_sub; s++) {
      int32_t gs = g_start[base + s];
      int32_t ge = g_end[base + s];
      int64_t r0 = sorted_rids[gs];
      int64_t r1 = sorted_rids[ge - 1];
      uint64_t off = fo + (uint64_t)r0 * (uint64_t)rb;
      uint64_t length = (uint64_t)(r1 - r0 + 1) * (uint64_t)rb;
      uint64_t a_off = (off / align) * align;
      uint64_t a_end = ((off + length + align - 1ULL) / align) * align;
      uint32_t a_len = (uint32_t)(a_end - a_off);
      if (a_len > (uint32_t)slot_sz) {
        if (g_heap) { free(g_start); free(g_end); }
        return -EINVAL;
      }
      uint32_t idx = (sq_tail + (uint32_t)s) & uc->sq_mask;
      struct q4_sqe *sqe = &uc->sqes[idx];
      sqe->opcode = use_fixed_buf ? Q4_IORING_OP_READ_FIXED : Q4_IORING_OP_READ;
      sqe->flags = use_fixed_file ? Q4_IOSQE_FIXED_FILE : 0;
      sqe->ioprio = 0;
      sqe->fd = use_fixed_file ? 0 : uc->file_fd;
      sqe->off = a_off;
      sqe->addr = uc->bounce_addr + (uint64_t)s * slot_sz;
      sqe->len = a_len;
      sqe->rw_flags = 0;
      sqe->user_data = (uint64_t)s;
      sqe->buf_index = 0;
      sqe->personality = 0;
      sqe->splice_fd_in = 0;
      sqe->addr3 = 0;
      sqe->_pad2 = 0;
      uc->sq_arr[idx] = idx;
    }
    __atomic_store_n(uc->sq_tail, (sq_tail + (uint32_t)n_sub) & 0xFFFFFFFFU, __ATOMIC_RELEASE);

    int32_t submitted = 0;
    while (submitted < n_sub) {
      long ret = syscall(__NR_io_uring_enter, uc->ring_fd, (uint32_t)(n_sub - submitted), (uint32_t)n_sub, Q4_IORING_ENTER_GETEVENTS, NULL, (size_t)0);
      if (ret < 0) {
        if (errno == EINTR) continue;
        int err = -errno;
        if (g_heap) { free(g_start); free(g_end); }
        if (n_done_out) *n_done_out = n_done;
        return err ? err : -EIO;
      }
      if (ret == 0) {
        if (g_heap) { free(g_start); free(g_end); }
        if (n_done_out) *n_done_out = n_done;
        return -EIO;
      }
      submitted += (int32_t)ret;
    }

    uint32_t cq_head = *(uc->cq_head);
    while (1) {
      uint32_t ready = (__atomic_load_n(uc->cq_tail, __ATOMIC_ACQUIRE) - cq_head) & 0xFFFFFFFFU;
      if (ready >= (uint32_t)n_sub) break;
      uint32_t need = (uint32_t)n_sub - ready;
      long ret = syscall(__NR_io_uring_enter, uc->ring_fd, 0U, need, Q4_IORING_ENTER_GETEVENTS, NULL, (size_t)0);
      if (ret < 0) {
        if (errno == EINTR) continue;
        int err = -errno;
        if (g_heap) { free(g_start); free(g_end); }
        if (n_done_out) *n_done_out = n_done;
        return err ? err : -EIO;
      }
    }

    int32_t err_rc = 0;
    for (int32_t k = 0; k < n_sub; k++) {
      struct q4_cqe cqe = uc->cqes[(cq_head + (uint32_t)k) & uc->cq_mask];
      int32_t s = (int32_t)cqe.user_data;
      int32_t res = cqe.res;
      if (s < 0 || s >= n_sub) { if (!err_rc) err_rc = -EIO; continue; }
      int32_t gs = g_start[base + s];
      int32_t ge = g_end[base + s];
      int64_t r0 = sorted_rids[gs];
      int64_t r1 = sorted_rids[ge - 1];
      uint64_t off = fo + (uint64_t)r0 * (uint64_t)rb;
      uint64_t length = (uint64_t)(r1 - r0 + 1) * (uint64_t)rb;
      uint64_t rel0 = off - (off / align) * align;
      if (res < 0) { if (!err_rc) err_rc = res; continue; }
      if ((uint64_t)res < rel0 + length) { if (!err_rc) err_rc = -EIO; continue; }
      const uint8_t *blob = uc->bounce + (uint64_t)s * slot_sz + rel0;
      for (int32_t gi = gs; gi < ge; gi++) {
        int64_t rid = sorted_rids[gi];
        uint64_t d_rel = (uint64_t)(rid - r0) * (uint64_t)rb;
        memcpy(out_rows + (size_t)gi * (size_t)rb, blob + d_rel, (size_t)rb);
      }
    }
    __atomic_store_n(uc->cq_head, (cq_head + (uint32_t)n_sub) & 0xFFFFFFFFU, __ATOMIC_RELEASE);
    if (err_rc != 0) {
      if (g_heap) { free(g_start); free(g_end); }
      if (n_done_out) *n_done_out = n_done;
      return err_rc;
    }
    n_done = g_end[base + n_sub - 1];
  }
  if (g_heap) { free(g_start); free(g_end); }
  if (n_done_out) *n_done_out = n_done;
  return 0;
}

int32_t q4_ple_read_uring_raw(
  const q4_uring_ctx_t *uc,
  int32_t rb,
  const int64_t *sorted_rids,
  int32_t n_uniq,
  uint8_t *out_rows
) {
  return q4_ple_read_uring_raw_part(uc, rb, sorted_rids, n_uniq, out_rows, NULL, 0, NULL);
}

void q4_ple_cache_put_batch(void *cache_ptr, const int64_t *rids, const uint8_t *rows, int32_t n_rids) {
  q4_ple_cache_t *c = (q4_ple_cache_t *)cache_ptr;
  if (!c) return;
  int32_t rb = c->row_bytes;
  for (int32_t i = 0; i < n_rids; i++) {
    cache_put_ptr(c, rids[i], rows + (size_t)i * (size_t)rb);
  }
}

int32_t q4_ple_lookup_and_collect_misses(
  void *cache_ptr,
  int64_t total_rows,
  const int64_t *rids,
  int32_t n_rids,
  uint8_t *out_buf,
  int64_t *uniq_rids_out,
  int32_t *miss_pos_out,
  int32_t *miss_u_idx_out,
  int32_t *n_miss_pos_out,
  int32_t *n_uniq_out,
  uint64_t *stats_out
) {
  q4_ple_cache_t *c = (q4_ple_cache_t *)cache_ptr;
  int32_t rb = c->row_bytes;
  q4_miss_pair_t *mpairs = (q4_miss_pair_t *)malloc((size_t)n_rids * sizeof(q4_miss_pair_t));
  if (!mpairs) return -ENOMEM;
  int64_t hits = 0, misses = 0;
  int32_t n_mp = 0;
  for (int32_t i = 0; i < n_rids; i++) {
    int64_t rid = rids[i];
    if (rid < 0 || rid >= total_rows) { free(mpairs); return -EINVAL; }
    int32_t slot = ht_find(c, rid);
    if (slot >= 0) {
      hits++;
      uint8_t f = c->slot_freq[slot];
      if (f < 3) c->slot_freq[slot] = (uint8_t)(f + 1);
      memcpy(out_buf + (size_t)i * (size_t)rb, c->data_slab + (size_t)slot * (size_t)rb, (size_t)rb);
    } else {
      misses++;
      mpairs[n_mp].rid = rid;
      mpairs[n_mp].pos = i;
      n_mp++;
    }
  }
  if (n_mp == 0) {
    stats_out[0] += hits;
    stats_out[1] += misses;
    *n_miss_pos_out = 0;
    *n_uniq_out = 0;
    free(mpairs);
    return 0;
  }
  qsort(mpairs, (size_t)n_mp, sizeof(q4_miss_pair_t), cmp_miss_pair);
  int32_t n_uniq = 0;
  for (int32_t i = 0; i < n_mp; i++) {
    if (i == 0 || mpairs[i].rid != mpairs[i - 1].rid) {
      uniq_rids_out[n_uniq++] = mpairs[i].rid;
    }
    miss_pos_out[i] = mpairs[i].pos;
    miss_u_idx_out[i] = n_uniq - 1;
  }
  stats_out[0] += hits;
  stats_out[1] += misses;
  *n_miss_pos_out = n_mp;
  *n_uniq_out = n_uniq;
  free(mpairs);
  return 1;
}

void q4_ple_scatter_fetched(
  int32_t rb,
  const uint8_t *uniq_rows,
  const int32_t *miss_pos,
  const int32_t *miss_u_idx,
  int32_t n_mp,
  uint8_t *out_buf
) {
  for (int32_t i = 0; i < n_mp; i++) {
    memcpy(out_buf + (size_t)miss_pos[i] * (size_t)rb, uniq_rows + (size_t)miss_u_idx[i] * (size_t)rb, (size_t)rb);
  }
}
"""


class _CUringCtx(ctypes.Structure):
  _fields_ = [
    ("ring_fd", ctypes.c_int32),
    ("file_fd", ctypes.c_int32),
    ("qd", ctypes.c_int32),
    ("slot_bytes", ctypes.c_int32),
    ("align", ctypes.c_int32),
    ("reg_mask", ctypes.c_int32),
    ("sq_mask", ctypes.c_uint32),
    ("cq_mask", ctypes.c_uint32),
    ("sq_tail", ctypes.c_void_p),
    ("sq_arr", ctypes.c_void_p),
    ("sqes", ctypes.c_void_p),
    ("cq_head", ctypes.c_void_p),
    ("cq_tail", ctypes.c_void_p),
    ("cqes", ctypes.c_void_p),
    ("bounce", ctypes.c_void_p),
    ("bounce_addr", ctypes.c_uint64),
    ("flat_offset", ctypes.c_uint64),
    ("total_rows", ctypes.c_int64),
  ]


def _load_ple_fast_lib() -> ctypes.CDLL | None:
  global _PLE_FAST_LIB, _PLE_FAST_TRIED
  if _PLE_FAST_TRIED:
    return _PLE_FAST_LIB
  with _PLE_FAST_LOCK:
    if _PLE_FAST_TRIED:
      return _PLE_FAST_LIB
    _PLE_FAST_TRIED = True
    if sys.platform != "linux":
      return None
    raw_machine = platform.machine() or "unknown"
    machine = "".join(c if c.isalnum() or c in "._-" else "_" for c in raw_machine)
    src_hash = hashlib.sha256(_PLE_FAST_C_SRC.encode("utf-8")).hexdigest()[:12]
    cache_dir = Path.home() / ".cache" / "qwen4_tinygrad"
    so_path = cache_dir / f"libq4_ple_fast_{src_hash}_{machine}.so"

    def _bind(p: Path) -> ctypes.CDLL:
      lib = ctypes.CDLL(str(p))
      lib.q4_ple_cache_create.argtypes = [ctypes.c_int32, ctypes.c_int32]
      lib.q4_ple_cache_create.restype = ctypes.c_void_p
      lib.q4_ple_cache_destroy.argtypes = [ctypes.c_void_p]
      lib.q4_ple_cache_destroy.restype = None
      lib.q4_ple_cache_put.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
      lib.q4_ple_cache_put.restype = None
      lib.q4_ple_batch_row_ids.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
      ]
      lib.q4_ple_batch_row_ids.restype = None
      lib.q4_ple_batch_row_ids_i32_cols.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
      ]
      lib.q4_ple_batch_row_ids_i32_cols.restype = None
      lib.q4_ple_batch_tree_row_ids.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
      ]
      lib.q4_ple_batch_tree_row_ids.restype = None
      lib.q4_ple_scatter_delta.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
      ]
      lib.q4_ple_scatter_delta.restype = None
      lib.q4_ple_register_ring.argtypes = [ctypes.c_int32, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_int32]
      lib.q4_ple_register_ring.restype = ctypes.c_int32
      lib.q4_ple_lookup_and_read.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_CUringCtx), ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.c_void_p,
      ]
      lib.q4_ple_lookup_and_read.restype = ctypes.c_int32
      lib.q4_filtered_topk_probs.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_void_p, ctypes.c_void_p,
      ]
      lib.q4_filtered_topk_probs.restype = ctypes.c_int32
      lib.q4_ple_spec_build_rids.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
      ]
      lib.q4_ple_spec_build_rids.restype = ctypes.c_int32
      lib.q4_ple_spec_build_rids_tree.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
      ]
      lib.q4_ple_spec_build_rids_tree.restype = ctypes.c_int32
      lib.q4_ple_spec_filter_uncached.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
      ]
      lib.q4_ple_spec_filter_uncached.restype = ctypes.c_int32
      lib.q4_ple_spec_candidates_and_filter.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
      ]
      lib.q4_ple_spec_candidates_and_filter.restype = ctypes.c_int32
      lib.q4_ple_set_flag.argtypes = [ctypes.c_void_p, ctypes.c_int32]
      lib.q4_ple_set_flag.restype = None
      lib.q4_ple_read_uring_raw_part.argtypes = [
        ctypes.POINTER(_CUringCtx), ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
      ]
      lib.q4_ple_read_uring_raw_part.restype = ctypes.c_int32
      lib.q4_ple_read_uring_raw.argtypes = [
        ctypes.POINTER(_CUringCtx), ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
      ]
      lib.q4_ple_read_uring_raw.restype = ctypes.c_int32
      lib.q4_ple_cache_put_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
      ]
      lib.q4_ple_cache_put_batch.restype = None
      lib.q4_ple_lookup_and_collect_misses.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.c_void_p,
      ]
      lib.q4_ple_lookup_and_collect_misses.restype = ctypes.c_int32
      lib.q4_ple_scatter_fetched.argtypes = [
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
      ]
      lib.q4_ple_scatter_fetched.restype = None
      return lib

    if so_path.exists():
      try:
        _PLE_FAST_LIB = _bind(so_path)
        return _PLE_FAST_LIB
      except OSError:
        pass
    compiler = shutil.which("clang") or shutil.which("cc")
    if compiler is not None:
      pid = os.getpid()
      tid = threading.get_ident()
      tmp_c = cache_dir / f".q4_ple_fast_{machine}_{pid}_{tid}.c"
      tmp_so = cache_dir / f".q4_ple_fast_{machine}_{pid}_{tid}.so"
      try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_c.write_text(_PLE_FAST_C_SRC, encoding="utf-8")
        env = dict(os.environ)
        env["TMPDIR"] = str(cache_dir)
        subprocess.run(
          [compiler, "-O3", "-shared", "-fPIC", str(tmp_c), "-o", str(tmp_so), "-lm"],
          check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, env=env,
        )
        os.replace(tmp_so, so_path)
        _PLE_FAST_LIB = _bind(so_path)
        return _PLE_FAST_LIB
      except (OSError, subprocess.SubprocessError):
        pass
      finally:
        for p in (tmp_c, tmp_so):
          try:
            p.unlink(missing_ok=True)
          except OSError:
            pass
    return None



def _addr_to_int(addr: int | ctypes.c_void_p) -> int:
  return int(addr.value or 0) if isinstance(addr, ctypes.c_void_p) else int(addr)


def _fallback_load_acquire_u32(addr: int | ctypes.c_void_p) -> int:
  with _RING_BARRIER_LOCK:
    return int(ctypes.c_uint32.from_address(_addr_to_int(addr)).value)


def _fallback_store_release_u32(addr: int | ctypes.c_void_p, value: int) -> None:
  with _RING_BARRIER_LOCK:
    ctypes.c_uint32.from_address(_addr_to_int(addr)).value = int(value) & 0xFFFFFFFF


def _bind_ring_atomics_lib(so_path: Path) -> tuple[ctypes.CDLL, Callable[[int], int], Callable[[int, int], None]]:
  lib = ctypes.CDLL(str(so_path))
  load_fn = lib.q4_u32_load_acquire
  load_fn.argtypes = [ctypes.c_void_p]
  load_fn.restype = ctypes.c_uint32
  store_fn = lib.q4_u32_store_release
  store_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
  store_fn.restype = None
  return lib, load_fn, store_fn


def _load_ring_atomics() -> tuple[Callable[[int], int], Callable[[int, int], None]]:
  """Return thread-safe (load_acquire_u32, store_release_u32) on raw uint32 addresses."""
  global _RING_ATOMICS, _RING_ATOMICS_LIB
  if _RING_ATOMICS is not None:
    return _RING_ATOMICS
  with _RING_ATOMICS_LOCK:
    if _RING_ATOMICS is not None:
      return _RING_ATOMICS
    raw_machine = platform.machine() or "unknown"
    machine = "".join(c if c.isalnum() or c in "._-" else "_" for c in raw_machine)
    cache_dir = Path.home() / ".cache" / "qwen4_tinygrad"
    so_path = cache_dir / f"libq4_ring_atomic_{machine}.so"
    if so_path.exists():
      try:
        lib, load_fn, store_fn = _bind_ring_atomics_lib(so_path)
        _RING_ATOMICS_LIB = lib
        _RING_ATOMICS = (load_fn, store_fn)
        return _RING_ATOMICS
      except OSError:
        pass
    compiler = shutil.which("clang") or shutil.which("cc")
    if compiler is not None:
      pid = os.getpid()
      tid = threading.get_ident()
      tmp_c = cache_dir / f".q4_ring_atomic_{machine}_{pid}_{tid}.c"
      tmp_so = cache_dir / f".q4_ring_atomic_{machine}_{pid}_{tid}.so"
      try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_c.write_text(_RING_ATOMIC_C_SRC, encoding="utf-8")
        env = dict(os.environ)
        env["TMPDIR"] = str(cache_dir)
        subprocess.run(
          [compiler, "-O2", "-shared", "-fPIC", str(tmp_c), "-o", str(tmp_so)],
          check=True,
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL,
          timeout=30,
          env=env,
        )
        os.replace(tmp_so, so_path)
        lib, load_fn, store_fn = _bind_ring_atomics_lib(so_path)
        _RING_ATOMICS_LIB = lib
        _RING_ATOMICS = (load_fn, store_fn)
        return _RING_ATOMICS
      except (OSError, subprocess.SubprocessError):
        pass
      finally:
        for p in (tmp_c, tmp_so):
          try:
            p.unlink(missing_ok=True)
          except OSError:
            pass
    _RING_ATOMICS = (_fallback_load_acquire_u32, _fallback_store_release_u32)
    return _RING_ATOMICS

_NR_IO_URING_SETUP = 425
_NR_IO_URING_ENTER = 426
_IORING_OP_READ = 22
_IORING_ENTER_GETEVENTS = 1
_IORING_OFF_SQ_RING = 0
_IORING_OFF_CQ_RING = 0x8000000
_IORING_OFF_SQES = 0x10000000


class _IoSqringOffsets(ctypes.Structure):
  _fields_ = [
    ("head", ctypes.c_uint32), ("tail", ctypes.c_uint32), ("ring_mask", ctypes.c_uint32),
    ("ring_entries", ctypes.c_uint32), ("flags", ctypes.c_uint32), ("dropped", ctypes.c_uint32),
    ("array", ctypes.c_uint32), ("resv1", ctypes.c_uint32), ("user_addr", ctypes.c_uint64),
  ]


class _IoCqringOffsets(ctypes.Structure):
  _fields_ = [
    ("head", ctypes.c_uint32), ("tail", ctypes.c_uint32), ("ring_mask", ctypes.c_uint32),
    ("ring_entries", ctypes.c_uint32), ("overflow", ctypes.c_uint32), ("cqes", ctypes.c_uint32),
    ("flags", ctypes.c_uint32), ("resv1", ctypes.c_uint32), ("user_addr", ctypes.c_uint64),
  ]


class _IoUringParams(ctypes.Structure):
  _fields_ = [
    ("sq_entries", ctypes.c_uint32), ("cq_entries", ctypes.c_uint32), ("flags", ctypes.c_uint32),
    ("sq_thread_cpu", ctypes.c_uint32), ("sq_thread_idle", ctypes.c_uint32), ("features", ctypes.c_uint32),
    ("wq_fd", ctypes.c_uint32), ("resv", ctypes.c_uint32 * 3),
    ("sq_off", _IoSqringOffsets), ("cq_off", _IoCqringOffsets),
  ]


class _IoUringSqe(ctypes.Structure):
  _fields_ = [
    ("opcode", ctypes.c_uint8), ("flags", ctypes.c_uint8), ("ioprio", ctypes.c_uint16),
    ("fd", ctypes.c_int32), ("off", ctypes.c_uint64), ("addr", ctypes.c_uint64),
    ("len", ctypes.c_uint32), ("rw_flags", ctypes.c_int32), ("user_data", ctypes.c_uint64),
    ("buf_index", ctypes.c_uint16), ("personality", ctypes.c_uint16), ("splice_fd_in", ctypes.c_int32),
    ("addr3", ctypes.c_uint64), ("_pad2", ctypes.c_uint64),
  ]


class _IoUringCqe(ctypes.Structure):
  _fields_ = [("user_data", ctypes.c_uint64), ("res", ctypes.c_int32), ("flags", ctypes.c_uint32)]


assert ctypes.sizeof(_IoUringSqe) == 64 and ctypes.sizeof(_IoUringCqe) == 16


class _IoUringBatchReader:
  """Zero-dependency ctypes Linux io_uring batch O_DIRECT reader."""

  def __init__(self, qd: int = 512, slot_bytes: int = IO_URING_SLOT_BYTES, align: int = ALIGN_BYTES):
    self.qd = int(qd)
    self.align = int(align)
    self.slot_bytes = max(int(slot_bytes), IO_URING_SLOT_BYTES, 2 * self.align)
    self._ring_fd = -1
    self._sq_mm: mmap.mmap | None = None
    self._cq_mm: mmap.mmap | None = None
    self._sqes_mm: mmap.mmap | None = None
    self._bounce_mm: mmap.mmap | None = None
    self._sq_tail = None
    self._sq_tail_addr = 0
    self._sq_mask = 0
    self._sq_arr = None
    self._cq_head = None
    self._cq_head_addr = 0
    self._cq_tail = None
    self._cq_tail_addr = 0
    self._cq_mask = 0
    self._cqes = None
    self._sqes = None
    self._bounce_arr = None
    self._bounce_addr = 0
    self._bounce_mv: memoryview | None = None
    self._load_acquire, self._store_release = _load_ring_atomics()
    self._broken = False
    self.active = False

    if sys.platform != "linux":
      return
    p = _IoUringParams()
    fd = int(_LIBC.syscall(ctypes.c_long(_NR_IO_URING_SETUP), ctypes.c_long(self.qd), ctypes.byref(p)))
    if fd < 0:
      return
    try:
      self._ring_fd = fd
      self.qd = min(self.qd, int(p.sq_entries), int(p.cq_entries))
      sring_sz = int(p.sq_off.array) + int(p.sq_entries) * 4
      cring_sz = int(p.cq_off.cqes) + int(p.cq_entries) * 16
      self._sq_mm = mmap.mmap(fd, sring_sz, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=_IORING_OFF_SQ_RING)
      self._cq_mm = mmap.mmap(fd, cring_sz, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=_IORING_OFF_CQ_RING)
      self._sqes_mm = mmap.mmap(fd, int(p.sq_entries) * 64, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=_IORING_OFF_SQES)
      self._bounce_mm = mmap.mmap(-1, self.qd * self.slot_bytes)

      self._sq_tail = ctypes.c_uint32.from_buffer(self._sq_mm, int(p.sq_off.tail))
      self._sq_tail_addr = ctypes.addressof(self._sq_tail)
      self._sq_mask = int(ctypes.c_uint32.from_buffer(self._sq_mm, int(p.sq_off.ring_mask)).value)
      self._sq_arr = (ctypes.c_uint32 * int(p.sq_entries)).from_buffer(self._sq_mm, int(p.sq_off.array))
      self._cq_head = ctypes.c_uint32.from_buffer(self._cq_mm, int(p.cq_off.head))
      self._cq_head_addr = ctypes.addressof(self._cq_head)
      self._cq_tail = ctypes.c_uint32.from_buffer(self._cq_mm, int(p.cq_off.tail))
      self._cq_tail_addr = ctypes.addressof(self._cq_tail)
      self._cq_mask = int(ctypes.c_uint32.from_buffer(self._cq_mm, int(p.cq_off.ring_mask)).value)
      self._cqes = (_IoUringCqe * int(p.cq_entries)).from_buffer(self._cq_mm, int(p.cq_off.cqes))
      self._sqes = (_IoUringSqe * int(p.sq_entries)).from_buffer(self._sqes_mm)
      self._bounce_arr = (ctypes.c_char * (self.qd * self.slot_bytes)).from_buffer(self._bounce_mm)
      self._bounce_addr = ctypes.addressof(self._bounce_arr)
      self._bounce_mv = memoryview(self._bounce_mm)
      self.active = True
    except OSError:
      self.close()
    except BaseException:
      self.close()
      raise

  def __enter__(self) -> _IoUringBatchReader:
    return self

  def __exit__(self, *exc) -> None:
    self.close()

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass

  def read_batch(self, jobs: list[tuple[int, int, int]]) -> list[bytes]:
    if self._broken:
      raise OSError(errno.EIO, "io_uring ring disabled after fatal error")
    if not jobs:
      return []
    assert self.active and self._sq_tail is not None and self._sq_arr is not None
    assert self._cq_head is not None and self._cq_tail is not None
    assert self._cqes is not None and self._sqes is not None
    assert self._bounce_mv is not None

    results: list[bytes] = [b""] * len(jobs)
    align = self.align
    slot_sz = self.slot_bytes
    for base in range(0, len(jobs), self.qd):
      chunk = jobs[base:base + self.qd]
      n_sub = len(chunk)
      meta: list[tuple[int, int, int, int]] = []
      sq_tail = int(self._sq_tail.value)
      for s, (fd, off, length) in enumerate(chunk):
        a_off = (off // align) * align
        a_end = ((off + length + align - 1) // align) * align
        a_len = a_end - a_off
        if a_len > slot_sz:
          raise ValueError(f"io_uring read exceeds slot size: {a_len} > {slot_sz}")
        idx = (sq_tail + s) & self._sq_mask
        sqe = self._sqes[idx]
        sqe.opcode = _IORING_OP_READ
        sqe.flags = 0
        sqe.ioprio = 0
        sqe.fd = fd
        sqe.off = a_off
        sqe.addr = self._bounce_addr + s * slot_sz
        sqe.len = a_len
        sqe.rw_flags = 0
        sqe.user_data = s
        sqe.buf_index = 0
        sqe.personality = 0
        sqe.splice_fd_in = 0
        sqe.addr3 = 0
        sqe._pad2 = 0
        self._sq_arr[idx] = idx
        meta.append((s, off - a_off, length, a_len))
      self._store_release(self._sq_tail_addr, (sq_tail + n_sub) & 0xFFFFFFFF)

      submitted = 0
      while submitted < n_sub:
        ret = int(_LIBC.syscall(
          ctypes.c_long(_NR_IO_URING_ENTER), ctypes.c_int(self._ring_fd),
          ctypes.c_uint(n_sub - submitted), ctypes.c_uint(n_sub), ctypes.c_uint(_IORING_ENTER_GETEVENTS),
          ctypes.c_void_p(0), ctypes.c_size_t(0),
        ))
        if ret < 0:
          err = ctypes.get_errno()
          if err == errno.EINTR:
            continue
          self._broken = True
          raise OSError(err, f"io_uring_enter submit failed: {os.strerror(err)}")
        if ret == 0:
          self._broken = True
          raise OSError(errno.EIO, "io_uring_enter submitted 0 SQEs")
        submitted += ret

      cq_head = int(self._cq_head.value)
      while True:
        ready = (int(self._load_acquire(self._cq_tail_addr)) - cq_head) & 0xFFFFFFFF
        if ready >= n_sub:
          break
        need = n_sub - ready
        ret = int(_LIBC.syscall(
          ctypes.c_long(_NR_IO_URING_ENTER), ctypes.c_int(self._ring_fd),
          ctypes.c_uint(0), ctypes.c_uint(need), ctypes.c_uint(_IORING_ENTER_GETEVENTS),
          ctypes.c_void_p(0), ctypes.c_size_t(0),
        ))
        if ret < 0:
          err = ctypes.get_errno()
          if err == errno.EINTR:
            continue
          self._broken = True
          raise OSError(err, f"io_uring_enter wait failed: {os.strerror(err)}")

      consumed = 0
      first_err: OSError | None = None
      try:
        for _ in range(n_sub):
          cqe = self._cqes[(cq_head + consumed) & self._cq_mask]
          s = int(cqe.user_data)
          res = int(cqe.res)
          consumed += 1
          if s < 0 or s >= n_sub:
            if first_err is None:
              first_err = OSError(errno.EIO, f"io_uring invalid user_data={s} for batch size {n_sub}")
            continue
          _, rel, length, _ = meta[s]
          if res < 0:
            err_code = -res
            if first_err is None:
              first_err = OSError(err_code, f"io_uring read failed: {os.strerror(err_code)}")
            continue
          if res < rel + length:
            if first_err is None:
              first_err = OSError(errno.EIO, f"io_uring read short: res={res}, need={rel + length}")
            continue
          b_start = s * slot_sz + rel
          results[base + s] = bytes(self._bounce_mv[b_start:b_start + length])
      finally:
        self._store_release(self._cq_head_addr, (cq_head + consumed) & 0xFFFFFFFF)
      if first_err is not None:
        raise first_err
    return results

  def close(self) -> None:
    self.active = False
    mv = getattr(self, "_bounce_mv", None)
    if mv is not None:
      mv.release()
      self._bounce_mv = None
    self._bounce_arr = None
    self._sq_tail = None
    self._sq_tail_addr = 0
    self._sq_arr = None
    self._cq_head = None
    self._cq_head_addr = 0
    self._cq_tail = None
    self._cq_tail_addr = 0
    self._cqes = None
    self._sqes = None
    for attr in ("_bounce_mm", "_sqes_mm", "_cq_mm", "_sq_mm"):
      mm = getattr(self, attr, None)
      if mm is not None:
        mm.close()
        setattr(self, attr, None)
    fd = getattr(self, "_ring_fd", -1)
    if fd >= 0:
      try:
        os.close(fd)
      except OSError:
        pass
      self._ring_fd = -1


def row_ids(tokens: Sequence[int], history: Sequence[int], eos: int,
            multipliers: Sequence[int], sizes: Sequence[int], offsets: Sequence[int]) -> list[list[int]]:
  """Exact Qwen4 64-bit signed n-gram hash (matches modeling_qwen4_moe.py lines 830-902).

  history: prior token IDs for this sequence (oldest to newest); EOS resets rolling window.
  Returns shape [len(tokens), len(sizes)] (16 heads for Qwen4-35B-A3B).
  """
  n_prev = len(multipliers) - 1
  heads_per_order = len(sizes) // n_prev
  previous = [eos] * n_prev
  for tok in history[-n_prev:]:
    previous = [eos] * n_prev if tok == eos else [tok, *previous[:-1]]

  out: list[list[int]] = []
  for tok in tokens:
    mixed = int(tok) * int(multipliers[0])
    ids: list[int] = []
    for order, old in enumerate(previous):
      mixed ^= int(old) * int(multipliers[order + 1])
      signed = ((mixed + (1 << 63)) % (1 << 64)) - (1 << 63)
      base_h = order * heads_per_order
      for h in range(base_h, base_h + heads_per_order):
        ids.append(int(offsets[h]) + (signed % int(sizes[h])))
    out.append(ids)
    previous = [eos] * n_prev if tok == eos else [tok, *previous[:-1]]
  return out


def batch_row_ids(batch_tokens: Sequence[Sequence[int]], batch_histories: Sequence[Sequence[int]],
                  eos: int, multipliers: Sequence[int], sizes: Sequence[int],
                  offsets: Sequence[int]) -> np.ndarray:
  if len(batch_tokens) != len(batch_histories):
    raise ValueError("batch_tokens and batch_histories batch sizes differ")
  B = len(batch_tokens)
  if B == 0:
    return np.empty((0, 0, len(sizes)), dtype=np.int64)
  T = len(batch_tokens[0])
  n_prev = len(multipliers) - 1
  lib = _load_ple_fast_lib()
  if lib is not None and T > 0 and 1 <= n_prev <= 16 and all(len(r) == T for r in batch_tokens):
    H = len(sizes)
    toks_np = np.asarray(batch_tokens, dtype=np.int64)
    if not toks_np.flags.c_contiguous:
      toks_np = np.ascontiguousarray(toks_np, dtype=np.int64)
    prev_np = np.full((B, n_prev), int(eos), dtype=np.int64)
    for b in range(B):
      hist = batch_histories[b]
      tail = hist[-n_prev:] if n_prev > 0 else ()
      for tok in tail:
        t_i = int(tok)
        if t_i == eos:
          prev_np[b, :] = eos
        else:
          if n_prev > 1:
            prev_np[b, 1:] = prev_np[b, :-1]
          prev_np[b, 0] = t_i
    mult_np = np.asarray(multipliers, dtype=np.int64)
    sizes_np = np.asarray(sizes, dtype=np.int64)
    off_np = np.asarray(offsets, dtype=np.int64)
    out_np = np.empty((B, T, H), dtype=np.int64)
    lib.q4_ple_batch_row_ids(
      B, T, n_prev, H, int(eos),
      toks_np.ctypes.data, prev_np.ctypes.data,
      mult_np.ctypes.data, sizes_np.ctypes.data, off_np.ctypes.data,
      out_np.ctypes.data,
    )
    return out_np
  rows = [row_ids(toks, hist, eos, multipliers, sizes, offsets) for toks, hist in zip(batch_tokens, batch_histories)]
  return np.asarray(rows, dtype=np.int64)


def batch_tree_row_ids(
  batch_tokens: Sequence[Sequence[int]],
  batch_parents: Sequence[Sequence[int]],
  batch_histories: Sequence[Sequence[int]],
  eos: int,
  multipliers: Sequence[int],
  sizes: Sequence[int],
  offsets: Sequence[int],
) -> np.ndarray:
  """Exact 64-bit signed rolling n-gram hash per tree node following parent ancestry."""
  if len(batch_tokens) != len(batch_histories) or len(batch_tokens) != len(batch_parents):
    raise ValueError("batch_tokens, batch_parents, and batch_histories batch sizes differ")
  B = len(batch_tokens)
  H = len(sizes)
  if B == 0:
    return np.empty((0, 0, H), dtype=np.int64)
  T = len(batch_tokens[0])
  n_prev = len(multipliers) - 1
  heads_per_order = H // n_prev
  out_np = np.empty((B, T, H), dtype=np.int64)
  m0 = int(multipliers[0])
  mults = [int(multipliers[o + 1]) for o in range(n_prev)]
  sizes_i = [int(s) for s in sizes]
  offs_i = [int(o) for o in offsets]
  eos_i = int(eos)

  for b in range(B):
    toks = batch_tokens[b]
    pars = batch_parents[b]
    hist_prev = [eos_i] * n_prev
    for htok in batch_histories[b][-n_prev:]:
      ht_i = int(htok)
      hist_prev = [eos_i] * n_prev if ht_i == eos_i else [ht_i, *hist_prev[:-1]]

    for t in range(len(toks)):
      tok = int(toks[t])
      anc: list[int] = []
      p = int(pars[t])
      while p >= 0 and len(anc) < n_prev:
        anc.append(int(toks[p]))
        p = int(pars[p])
      win = anc + hist_prev
      prev_toks = [eos_i] * n_prev
      for order in range(n_prev):
        v = int(win[order])
        if v == eos_i:
          break
        prev_toks[order] = v

      mixed = tok * m0
      for order in range(n_prev):
        mixed ^= prev_toks[order] * mults[order]
        signed = ((mixed + (1 << 63)) % (1 << 64)) - (1 << 63)
        base_h = order * heads_per_order
        for h in range(base_h, base_h + heads_per_order):
          out_np[b, t, h] = offs_i[h] + (signed % sizes_i[h])
  return out_np


def batch_tree_row_ids_fast(
  tokens_arr: np.ndarray,
  parents_arr: np.ndarray,
  prev_arr: np.ndarray,
  eos: int,
  multipliers: Sequence[int],
  sizes: Sequence[int],
  offsets: Sequence[int],
  col_start: int = 0,
) -> np.ndarray:
  """C-accelerated batch tree rolling n-gram hash supporting optional col_start > 0."""
  toks_c = np.ascontiguousarray(tokens_arr, dtype=np.int32)
  pars_c = np.ascontiguousarray(parents_arr, dtype=np.int32)
  prev_c = np.ascontiguousarray(prev_arr, dtype=np.int64)
  B, T = int(toks_c.shape[0]), int(toks_c.shape[1])
  cs = int(col_start)
  H = len(sizes)
  n_prev = len(multipliers) - 1
  assert 0 <= cs <= T
  if B == 0 or T == cs:
    return np.empty((B, 0, H), dtype=np.int64)
  lib = _load_ple_fast_lib()
  if lib is not None and 1 <= n_prev <= 16:
    mult_np = np.asarray(multipliers, dtype=np.int64)
    sizes_np = np.asarray(sizes, dtype=np.int64)
    off_np = np.asarray(offsets, dtype=np.int64)
    out_np = np.empty((B, T - cs, H), dtype=np.int64)
    lib.q4_ple_batch_tree_row_ids(
      B, T, cs, n_prev, H, int(eos),
      toks_c.ctypes.data, pars_c.ctypes.data, prev_c.ctypes.data,
      mult_np.ctypes.data, sizes_np.ctypes.data, off_np.ctypes.data,
      out_np.ctypes.data,
    )
    return out_np
  eos_i = int(eos)
  histories: list[list[int]] = []
  for b in range(B):
    hist_b: list[int] = []
    for k in range(n_prev - 1, -1, -1):
      v = int(prev_c[b, k])
      if v != eos_i:
        hist_b.append(v)
    histories.append(hist_b)
  rids = batch_tree_row_ids(toks_c.tolist(), pars_c.tolist(), histories, eos_i, multipliers, sizes, offsets)
  return rids[:, cs:, :] if cs > 0 else rids


class _DirectFileReader:
  """O_DIRECT + aligned pread bypassing Linux OS page cache."""

  def __init__(self, path: Path, use_o_direct: bool = True, align: int = ALIGN_BYTES):
    self.path = Path(path)
    self.align = int(align)
    self.o_direct = False
    self.fd = -1
    self._buf: mmap.mmap | None = None
    self._buf_cap = 0
    self._page_size = int(os.sysconf("SC_PAGE_SIZE")) if hasattr(os, "sysconf") else ALIGN_BYTES
    flags = os.O_RDONLY
    if use_o_direct and hasattr(os, "O_DIRECT"):
      try:
        self.fd = os.open(str(self.path), flags | os.O_DIRECT)
        self.o_direct = True
      except OSError:
        self.fd = os.open(str(self.path), flags)
    else:
      self.fd = os.open(str(self.path), flags)
    try:
      self.file_size = os.fstat(self.fd).st_size
      self._buf_cap = max(self.align * 4, 16384)
      self._buf = mmap.mmap(-1, self._buf_cap)
    except BaseException:
      self.close()
      raise

  def __enter__(self) -> _DirectFileReader:
    return self

  def __exit__(self, *exc) -> None:
    self.close()

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass

  def _ensure_buf(self, need: int) -> None:
    if self._buf is not None and need <= self._buf_cap:
      return
    new_cap = ((need + self.align - 1) // self.align) * self.align
    new_buf = mmap.mmap(-1, new_cap)
    old_buf = self._buf
    self._buf = new_buf
    self._buf_cap = new_cap
    if old_buf is not None:
      old_buf.close()

  def pread(self, offset: int, length: int) -> bytes:
    if self.fd < 0:
      raise RuntimeError("_DirectFileReader is closed")
    if offset < 0 or length < 0 or offset + length > self.file_size:
      raise ValueError(f"Out-of-bounds read: {self.path} offset={offset} length={length} size={self.file_size}")
    if length == 0:
      return b""
    a_start = (offset // self.align) * self.align
    a_end = ((offset + length + self.align - 1) // self.align) * self.align
    a_len = a_end - a_start

    if self.o_direct:
      self._ensure_buf(a_len)
      assert self._buf is not None
      c_arr = (ctypes.c_char * a_len).from_buffer(self._buf)
      base_addr = ctypes.addressof(c_arr)
      need_bytes = offset + length - a_start
      total = 0
      while total < need_bytes:
        remaining = a_len - total
        n = int(_LIBC.pread(self.fd, base_addr + total, remaining, a_start + total))
        if n < 0:
          err = ctypes.get_errno()
          if err == errno.EINTR:
            continue
          raise OSError(err, f"O_DIRECT pread failed ({self.path}): {os.strerror(err)}")
        if n == 0:
          raise OSError(errno.EIO, f"Short O_DIRECT pread ({self.path}): read={total}, need={need_bytes}")
        total += n
      rel = offset - a_start
      return bytes(self._buf[rel:rel + length])

    chunks: list[bytes] = []
    got = 0
    while got < length:
      chunk = os.pread(self.fd, length - got, offset + got)
      if not chunk:
        raise OSError(errno.EIO, f"Short pread ({self.path}): expected {length}, got {got}")
      chunks.append(chunk)
      got += len(chunk)
    data = chunks[0] if len(chunks) == 1 else b"".join(chunks)
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
      try:
        p_start = (offset // self._page_size) * self._page_size
        p_end = ((offset + length + self._page_size - 1) // self._page_size) * self._page_size
        os.posix_fadvise(self.fd, p_start, p_end - p_start, os.POSIX_FADV_DONTNEED)
      except OSError:
        pass
    return data

  def close(self) -> None:
    buf = getattr(self, "_buf", None)
    if buf is not None:
      buf.close()
      self._buf = None
      self._buf_cap = 0
    fd = getattr(self, "fd", -1)
    if fd >= 0:
      try:
        os.close(fd)
      except OSError:
        pass
      self.fd = -1


# Per-entry Python dict/deque/bytes/int overhead measured via tracemalloc (~132 B on top of raw payload).
PLE_CACHE_ENTRY_OVERHEAD_BYTES = 136


class PLEStorage:
  """O_DIRECT + io_uring + S3-FIFO bounded hot-cache PLE storage for Qwen4-35B-A3B.

  Supports flat packed binary files (`ple_packed.bin`) in `nvfp4` (72 B), `mxfp8` (132 B),
  or `bf16` (256 B) format, with zero OS page-cache growth.
  """

  def __init__(self, *, fmt: str, row_dim: int, row_bytes: int, total_rows: int,
               scale2: float = 1.0, max_cache_bytes: int = 2 * 1024 * 1024 * 1024,
               flat_reader: _DirectFileReader, flat_offset: int = 0,
               resident_gpu: bool = False, device: str = "CUDA"):
    self.fmt = fmt
    self.row_dim = int(row_dim)
    self.row_bytes = int(row_bytes)
    self.total_rows = int(total_rows)
    self.scale2 = float(scale2)
    self._resident_gpu_req = bool(resident_gpu)
    self._gpu_device = str(device)
    self._gpu_table_ptr: int = 0
    self._gpu_table_bytes: int = 0
    self._gpu_table_ptr_t = None
    self.entry_overhead_bytes = PLE_CACHE_ENTRY_OVERHEAD_BYTES
    self.effective_entry_bytes = self.row_bytes + self.entry_overhead_bytes
    eff_cache_bytes = min(int(max_cache_bytes), 1024 * 1024) if self._resident_gpu_req else int(max_cache_bytes)
    self.max_cache_bytes = max(self.effective_entry_bytes, eff_cache_bytes)
    self.max_entries = max(1, self.max_cache_bytes // self.effective_entry_bytes)
    self._flat_reader = flat_reader
    self._flat_offset = int(flat_offset)

    # S3-FIFO hot cache (10% probation small queue + 90% main queue + ghost set)
    self._small_cap = max(1, self.max_entries // 10)
    self._main_cap = max(1, self.max_entries - self._small_cap)
    self._ghost_cap = self._main_cap
    self._small_q: deque[int] = deque()
    self._main_q: deque[int] = deque()
    self._ghost_q: deque[int] = deque()
    self._ghost_set: set[int] = set()
    self._freq: dict[int, int] = {}
    self._data: dict[int, bytes] = {}

    self._ring = _IoUringBatchReader(align=self._flat_reader.align) if self._flat_reader.o_direct else None
    self._lock = threading.Lock()
    self._closed = False
    self.hits = 0
    self.misses = 0
    self.bytes_read_disk = 0

    self._c_lib = _load_ple_fast_lib()
    self._c_cache = None
    self._c_uring_ctx = None
    self._c_stats = np.zeros(3, dtype=np.uint64)
    self._c_n_mp = ctypes.c_int32(0)
    self._c_n_uniq = ctypes.c_int32(0)
    self._miss_rids_buf = np.empty(0, dtype=np.int64)
    self._miss_pos_buf = np.empty(0, dtype=np.int32)
    self._rids_scratch = np.empty(0, dtype=np.int64)
    self._meta_cache_key: tuple[int, int] | None = None
    self._meta_mult_np: np.ndarray | None = None
    self._meta_sizes_np: np.ndarray | None = None
    self._meta_off_np: np.ndarray | None = None
    self._prev_scratch = np.empty(0, dtype=np.int64)
    self._delta_out_scratch = np.empty(0, dtype=np.uint8)
    self._bg_lock = threading.Lock()
    self._bg_cond = threading.Condition(self._bg_lock)
    self._bg_io_lock = threading.Lock()
    self._bg_stop = False
    self._bg_job: tuple | None = None
    self._bg_thread: threading.Thread | None = None
    self._bg_ring: _IoUringBatchReader | None = None
    self._bg_uring_ctx: _CUringCtx | None = None
    self._bg_raw_rids_buf = np.empty(0, dtype=np.int64)
    self._bg_rids_buf = np.empty(0, dtype=np.int64)
    self._bg_rows_buf = np.empty(0, dtype=np.uint8)
    self._bg_cancel = np.zeros(1, dtype=np.int32)
    self._bg_n_done_c = ctypes.c_int32(0)
    self._bg_inited = False
    self.spec_prefetched = 0

    if self._c_lib is not None:
      c_ptr = self._c_lib.q4_ple_cache_create(int(self.max_entries), int(self.row_bytes))
      if c_ptr:
        self._c_cache = c_ptr
        self._refresh_c_uring_ctx()

    if self._resident_gpu_req:
      try:
        self._init_gpu_resident_table()
      except BaseException:
        self.close()
        raise

  def _init_gpu_resident_table(self) -> None:
    total_bytes = int(self.total_rows) * int(self.row_bytes)
    if total_bytes <= 0:
      return
    from tinygrad import Device, Tensor, dtypes
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check

    dev_obj = Device[self._gpu_device]
    check(cuda.cuCtxSetCurrent(dev_obj.context))
    dptr = cuda.CUdeviceptr()
    check(cuda.cuMemAlloc_v2(ctypes.byref(dptr), total_bytes))
    self._gpu_table_ptr = int(dptr.value)
    self._gpu_table_bytes = total_bytes

    align = int(getattr(self._flat_reader, "align", ALIGN_BYTES))
    fd = int(self._flat_reader.fd)
    o_dir = bool(self._flat_reader.o_direct)
    page_sz = int(getattr(self._flat_reader, "_page_size", ALIGN_BYTES))
    chunk_bytes = min(total_bytes, 16 * 1024 * 1024)
    mm_cap = ((chunk_bytes + align * 2 + page_sz - 1) // page_sz) * page_sz
    mm = mmap.mmap(-1, mm_cap)
    c_arr = None
    try:
      c_arr = (ctypes.c_char * mm_cap).from_buffer(mm)
      base_addr = ctypes.addressof(c_arr)
      copied = 0
      while copied < total_bytes:
        take = min(chunk_bytes, total_bytes - copied)
        f_off = self._flat_offset + copied
        if o_dir:
          a_start = (f_off // align) * align
          rel = f_off - a_start
          a_len = ((rel + take + align - 1) // align) * align
          need = rel + take
          got = 0
          while got < need:
            n = int(_LIBC.pread(fd, base_addr + got, a_len - got, a_start + got))
            if n < 0:
              err = ctypes.get_errno()
              if err == errno.EINTR:
                continue
              raise OSError(err, f"Resident PLE O_DIRECT pread failed: {os.strerror(err)}")
            if n == 0:
              raise OSError(errno.EIO, f"Short Resident PLE O_DIRECT pread: got={got}, need={need}")
            got += n
          check(cuda.cuMemcpyHtoD_v2(self._gpu_table_ptr + copied, base_addr + rel, take))
        else:
          got = 0
          while got < take:
            n = int(_LIBC.pread(fd, base_addr + got, take - got, f_off + got))
            if n < 0:
              err = ctypes.get_errno()
              if err == errno.EINTR:
                continue
              raise OSError(err, f"Resident PLE pread failed: {os.strerror(err)}")
            if n == 0:
              raise OSError(errno.EIO, f"Short Resident PLE pread: got={got}, need={take}")
            got += n
          if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
              p_start = (f_off // page_sz) * page_sz
              p_end = ((f_off + take + page_sz - 1) // page_sz) * page_sz
              os.posix_fadvise(fd, p_start, p_end - p_start, os.POSIX_FADV_DONTNEED)
            except OSError:
              pass
          check(cuda.cuMemcpyHtoD_v2(self._gpu_table_ptr + copied, base_addr, take))
        copied += take
    finally:
      c_arr = None
      mm.close()

    ptr_i64 = int(np.uint64(self._gpu_table_ptr).view(np.int64))
    self._gpu_table_ptr_t = Tensor(
      np.array([ptr_i64], dtype=np.int64), dtype=dtypes.int64, device=self._gpu_device,
    ).realize()

  def _refresh_c_uring_ctx(self) -> None:
    if self._c_lib is None:
      return
    ring = self._ring
    if ring is not None and ring.active and not ring._broken and getattr(self._flat_reader, "fd", -1) >= 0:
      reg_mask = int(self._c_lib.q4_ple_register_ring(
        int(ring._ring_fd), int(ring._bounce_addr), int(ring.qd * ring.slot_bytes), int(self._flat_reader.fd),
      ))
      self._c_uring_ctx = _CUringCtx(
        ring_fd=int(ring._ring_fd),
        file_fd=int(self._flat_reader.fd),
        qd=int(ring.qd),
        slot_bytes=int(ring.slot_bytes),
        align=int(ring.align),
        reg_mask=reg_mask,
        sq_mask=int(ring._sq_mask),
        cq_mask=int(ring._cq_mask),
        sq_tail=int(ring._sq_tail_addr),
        sq_arr=ctypes.addressof(ring._sq_arr),
        sqes=ctypes.addressof(ring._sqes),
        cq_head=int(ring._cq_head_addr),
        cq_tail=int(ring._cq_tail_addr),
        cqes=ctypes.addressof(ring._cqes),
        bounce=int(ring._bounce_addr),
        bounce_addr=int(ring._bounce_addr),
        flat_offset=int(self._flat_offset),
        total_rows=int(self.total_rows),
      )
    else:
      self._c_uring_ctx = _CUringCtx(
        ring_fd=-1,
        file_fd=int(getattr(self._flat_reader, "fd", -1)),
        qd=0,
        slot_bytes=0,
        align=int(getattr(self._flat_reader, "align", ALIGN_BYTES)),
        reg_mask=0,
        sq_mask=0,
        cq_mask=0,
        sq_tail=0,
        sq_arr=0,
        sqes=0,
        cq_head=0,
        cq_tail=0,
        cqes=0,
        bounce=0,
        bounce_addr=0,
        flat_offset=int(self._flat_offset),
        total_rows=int(self.total_rows),
      )

  def __enter__(self) -> PLEStorage:
    return self

  def __exit__(self, *exc) -> None:
    self.close()

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass

  @classmethod
  def from_flat_file(cls, path: str | Path, *, total_rows: int, fmt: str = "nvfp4",
                     row_dim: int = PLE_ROW_DIM, scale2: float = 1.0,
                     max_cache_bytes: int = 2 * 1024 * 1024 * 1024,
                     use_o_direct: bool = True, flat_offset: int = 0,
                     resident_gpu: bool = False, device: str = "CUDA") -> PLEStorage:
    row_bytes = PLE_ROW_BYTES_BY_FMT[fmt]
    reader = _DirectFileReader(Path(path), use_o_direct=use_o_direct)
    expected = flat_offset + total_rows * row_bytes
    if reader.file_size < expected:
      reader.close()
      raise ValueError(f"Flat PLE file too small: {reader.file_size} < {expected}")
    try:
      return cls(
        fmt=fmt, row_dim=row_dim, row_bytes=row_bytes, total_rows=total_rows,
        scale2=scale2, max_cache_bytes=max_cache_bytes, flat_reader=reader, flat_offset=flat_offset,
        resident_gpu=resident_gpu, device=device,
      )
    except BaseException:
      reader.close()
      raise

  @classmethod
  def from_packed_dir(cls, packed_dir: str | Path, max_cache_bytes: int = 2 * 1024 * 1024 * 1024,
                      use_o_direct: bool = True, *, resident_gpu: bool = False, device: str = "CUDA") -> PLEStorage:
    root = Path(packed_dir)
    meta = json.loads((root / "ple_packed.json").read_text(encoding="utf-8"))
    return cls.from_flat_file(
      root / meta["bin_file"],
      total_rows=int(meta["total_rows"]),
      fmt=str(meta["fmt"]),
      row_dim=int(meta["row_dim"]),
      scale2=float(meta.get("scale2", 1.0)),
      max_cache_bytes=max_cache_bytes,
      use_o_direct=use_o_direct,
      flat_offset=int(meta.get("flat_offset", 0)),
      resident_gpu=resident_gpu,
      device=device,
    )

  @property
  def o_direct_active(self) -> bool:
    return self._flat_reader.o_direct

  @property
  def io_uring_active(self) -> bool:
    return self._ring is not None and self._ring.active and not self._ring._broken

  @property
  def resident_gpu_active(self) -> bool:
    return bool(getattr(self, "_gpu_table_ptr", 0)) and (getattr(self, "_gpu_table_ptr_t", None) is not None)

  @property
  def gpu_table_ptr_t(self):
    return getattr(self, "_gpu_table_ptr_t", None)

  def _cache_put(self, rid: int, raw: bytes) -> None:
    if self._c_cache is not None and self._c_lib is not None:
      buf_np = np.frombuffer(raw, dtype=np.uint8)
      self._c_lib.q4_ple_cache_put(self._c_cache, int(rid), int(buf_np.ctypes.data))
      return
    if rid in self._data:
      self._freq[rid] = min(3, self._freq.get(rid, 0) + 1)
      return
    if rid in self._ghost_set:
      self._ghost_set.discard(rid)
      self._evict_main_if_full()
      self._main_q.append(rid)
      self._freq[rid] = 0
      self._data[rid] = raw
    else:
      self._evict_small_if_full()
      self._small_q.append(rid)
      self._freq[rid] = 0
      self._data[rid] = raw

  def _evict_small_if_full(self) -> None:
    while len(self._small_q) >= self._small_cap:
      cand = self._small_q.popleft()
      if cand not in self._data:
        continue
      if self._freq.get(cand, 0) > 0:
        self._evict_main_if_full()
        self._main_q.append(cand)
        self._freq[cand] = 0
      else:
        del self._data[cand]
        self._freq.pop(cand, None)
        if cand not in self._ghost_set:
          self._ghost_q.append(cand)
          self._ghost_set.add(cand)
          while len(self._ghost_q) > self._ghost_cap:
            old = self._ghost_q.popleft()
            self._ghost_set.discard(old)

  def _evict_main_if_full(self) -> None:
    while len(self._main_q) >= self._main_cap:
      cand = self._main_q.popleft()
      if cand not in self._data:
        continue
      f = self._freq.get(cand, 0)
      if f > 0:
        self._freq[cand] = f - 1
        self._main_q.append(cand)
      else:
        del self._data[cand]
        self._freq.pop(cand, None)

  def lookup_rows_into(self, row_indices: np.ndarray, out_arr: np.ndarray) -> np.ndarray:
    """Lookup PLE rows directly into caller-provided contiguous uint8 buffer (zero-copy on C fast path)."""
    flat = np.asarray(row_indices, dtype=np.int64).reshape(-1)
    if not flat.flags.c_contiguous:
      flat = np.ascontiguousarray(flat, dtype=np.int64)
    n = int(flat.size)
    rb = self.row_bytes
    if n == 0:
      return out_arr

    if self._c_cache is not None and self._c_lib is not None and self._c_uring_ctx is not None:
      assert out_arr.dtype == np.uint8 and out_arr.flags.c_contiguous and out_arr.size >= n * rb
      with self._lock:
        if self._closed:
          raise RuntimeError("PLEStorage is closed")
        if self._c_uring_ctx.ring_fd < 0 and self._miss_rids_buf.size < n:
          self._miss_rids_buf = np.empty(n, dtype=np.int64)
          self._miss_pos_buf = np.empty(n, dtype=np.int32)
        self._c_stats.fill(0)
        self._c_n_mp.value = 0
        self._c_n_uniq.value = 0
        rc = int(self._c_lib.q4_ple_lookup_and_read(
          self._c_cache,
          ctypes.byref(self._c_uring_ctx),
          flat.ctypes.data,
          n,
          out_arr.ctypes.data,
          int(self._miss_rids_buf.ctypes.data) if self._miss_rids_buf.size > 0 else 0,
          int(self._miss_pos_buf.ctypes.data) if self._miss_pos_buf.size > 0 else 0,
          ctypes.byref(self._c_n_mp),
          ctypes.byref(self._c_n_uniq),
          self._c_stats.ctypes.data,
        ))
        self.hits += int(self._c_stats[0])
        self.misses += int(self._c_stats[1])
        self.bytes_read_disk += int(self._c_stats[2])
        if rc == 0:
          return out_arr
        if rc == 1:
          # No io_uring ring (e.g. use_o_direct=False): read missing unique rows via _flat_reader.pread
          n_mp = int(self._c_n_mp.value)
          n_uniq = int(self._c_n_uniq.value)
          fo = self._flat_offset
          fetched: dict[int, bytes] = {}
          for j in range(n_uniq):
            rid = int(self._miss_rids_buf[j])
            raw = self._flat_reader.pread(fo + rid * rb, rb)
            fetched[rid] = raw
            raw_np = np.frombuffer(raw, dtype=np.uint8)
            self._c_lib.q4_ple_cache_put(self._c_cache, rid, int(raw_np.ctypes.data))
          self.bytes_read_disk += n_uniq * rb
          flat_out = out_arr.reshape(-1)
          for j in range(n_mp):
            pos_i = int(self._miss_pos_buf[j])
            rid = int(flat[pos_i])
            flat_out[pos_i * rb:(pos_i + 1) * rb] = np.frombuffer(fetched[rid], dtype=np.uint8)
          return out_arr
        if rc == -errno.EINVAL:
          raise ValueError(f"Row index out of bounds (total_rows={self.total_rows})")
        err = -rc if rc < 0 else errno.EIO
        if self._ring is not None:
          self._ring.close()
          self._ring = None
          self._refresh_c_uring_ctx()
        raise OSError(err, f"PLE C io_uring read failed: {os.strerror(err)}")

    raw_np = self.lookup_rows_raw(row_indices)
    out_arr.reshape(-1)[:n * rb] = raw_np.reshape(-1)
    return out_arr

  def _ensure_meta_arrays(
    self,
    eos: int,
    multipliers: Sequence[int],
    sizes: Sequence[int],
    offsets: Sequence[int],
  ) -> None:
    m_key = (int(eos), len(sizes))
    if self._meta_cache_key != m_key:
      self._meta_cache_key = m_key
      self._meta_mult_np = np.asarray(multipliers, dtype=np.int64)
      self._meta_sizes_np = np.asarray(sizes, dtype=np.int64)
      self._meta_off_np = np.asarray(offsets, dtype=np.int64)

  def _ensure_bg_ring(self) -> bool:
    if self._bg_inited:
      return self._bg_uring_ctx is not None
    with self._bg_lock:
      if self._bg_inited:
        return self._bg_uring_ctx is not None
      self._bg_inited = True
      if self._closed or self._c_lib is None or self._c_cache is None or not self._flat_reader.o_direct:
        return False
      fd = getattr(self._flat_reader, "fd", -1)
      if fd < 0:
        return False
      ring = _IoUringBatchReader(align=self._flat_reader.align)
      if not ring.active:
        ring.close()
        return False
      reg_mask = int(self._c_lib.q4_ple_register_ring(
        int(ring._ring_fd), int(ring._bounce_addr), int(ring.qd * ring.slot_bytes), int(fd),
      ))
      self._bg_ring = ring
      self._bg_uring_ctx = _CUringCtx(
        ring_fd=int(ring._ring_fd),
        file_fd=int(fd),
        qd=int(ring.qd),
        slot_bytes=int(ring.slot_bytes),
        align=int(ring.align),
        reg_mask=reg_mask,
        sq_mask=int(ring._sq_mask),
        cq_mask=int(ring._cq_mask),
        sq_tail=int(ring._sq_tail_addr),
        sq_arr=ctypes.addressof(ring._sq_arr),
        sqes=ctypes.addressof(ring._sqes),
        cq_head=int(ring._cq_head_addr),
        cq_tail=int(ring._cq_tail_addr),
        cqes=ctypes.addressof(ring._cqes),
        bounce=int(ring._bounce_addr),
        bounce_addr=int(ring._bounce_addr),
        flat_offset=int(self._flat_offset),
        total_rows=int(self.total_rows),
      )
      return True

  def _bg_worker(self) -> None:
    while True:
      with self._bg_cond:
        while self._bg_job is None and not self._bg_stop:
          self._bg_cond.wait(timeout=0.5)
        if self._bg_stop:
          return
        job = self._bg_job
        self._bg_job = None
      if job is None:
        continue
      try:
        walks_arr, parents_arr, cids_arr, cprobs_arr, prev_arr, eos, mult, sizes, offsets, budget = job
        self._run_spec_prefetch(
          walks_arr, cids_arr, cprobs_arr, prev_arr, eos, mult, sizes, offsets, budget, parents_arr=parents_arr,
        )
      except Exception:
        pass

  def cancel_spec_prefetch(self) -> None:
    if self._c_lib is not None:
      self._c_lib.q4_ple_set_flag(self._bg_cancel.ctypes.data, 1)
    else:
      self._bg_cancel[0] = 1

  def _run_spec_prefetch(
    self,
    walks_arr: np.ndarray,
    cids_arr: np.ndarray,
    cprobs_arr: np.ndarray,
    prev_arr: np.ndarray,
    eos: int,
    mult: Sequence[int],
    sizes: Sequence[int],
    offsets: Sequence[int],
    budget: int,
    parents_arr: np.ndarray | None = None,
  ) -> None:
    if self._closed or self._c_lib is None or self._c_cache is None or self._bg_uring_ctx is None:
      return
    budget = min(int(budget), 4096)
    if budget <= 0:
      return
    B, tv = int(walks_arr.shape[0]), int(walks_arr.shape[1])
    d_eff = int(cids_arr.shape[1])
    H = len(sizes)
    n_prev = len(mult) - 1
    max_raw = 4096
    if self._bg_raw_rids_buf.size < max_raw:
      self._bg_raw_rids_buf = np.empty(max_raw, dtype=np.int64)
    if self._bg_rids_buf.size < budget:
      self._bg_rids_buf = np.empty(budget, dtype=np.int64)
    if self._bg_rows_buf.size < budget * self.row_bytes:
      self._bg_rows_buf = np.empty(budget * self.row_bytes, dtype=np.uint8)
    m_key = (int(eos), H)
    if self._meta_cache_key != m_key:
      with self._lock:
        self._ensure_meta_arrays(eos, mult, sizes, offsets)
    mult_np = self._meta_mult_np
    sizes_np = self._meta_sizes_np
    off_np = self._meta_off_np
    assert mult_np is not None and sizes_np is not None and off_np is not None
    if parents_arr is not None:
      n_raw = int(self._c_lib.q4_ple_spec_build_rids_tree(
        B, tv, d_eff, n_prev, H, int(eos),
        walks_arr.ctypes.data, parents_arr.ctypes.data, cids_arr.ctypes.data, cprobs_arr.ctypes.data,
        prev_arr.ctypes.data,
        mult_np.ctypes.data, sizes_np.ctypes.data, off_np.ctypes.data,
        max_raw, self._bg_raw_rids_buf.ctypes.data,
      ))
    else:
      n_raw = int(self._c_lib.q4_ple_spec_build_rids(
        B, tv, d_eff, n_prev, H, int(eos),
        walks_arr.ctypes.data, cids_arr.ctypes.data, cprobs_arr.ctypes.data,
        prev_arr.ctypes.data,
        mult_np.ctypes.data, sizes_np.ctypes.data, off_np.ctypes.data,
        max_raw, self._bg_raw_rids_buf.ctypes.data,
      ))
    if n_raw <= 0 or self._closed or int(self._bg_cancel[0]) != 0:
      return
    with self._lock:
      if self._closed or self._c_cache is None:
        return
      n_out = int(self._c_lib.q4_ple_spec_filter_uncached(
        self._c_cache, self._bg_raw_rids_buf.ctypes.data, n_raw, budget, self._bg_rids_buf.ctypes.data,
      ))
    if n_out <= 0 or self._closed or int(self._bg_cancel[0]) != 0:
      return
    with self._bg_io_lock:
      if self._closed or self._bg_uring_ctx is None:
        return
      self._bg_n_done_c.value = 0
      rc = int(self._c_lib.q4_ple_read_uring_raw_part(
        ctypes.byref(self._bg_uring_ctx), self.row_bytes,
        self._bg_rids_buf.ctypes.data, n_out, self._bg_rows_buf.ctypes.data,
        self._bg_cancel.ctypes.data, 64, ctypes.byref(self._bg_n_done_c),
      ))
      n_done = int(self._bg_n_done_c.value)
      if rc != 0:
        self._bg_uring_ctx = None
        if self._bg_ring is not None:
          self._bg_ring.close()
          self._bg_ring = None
    if n_done <= 0 or self._closed:
      return
    with self._lock:
      if self._closed or self._c_cache is None:
        return
      self._c_lib.q4_ple_cache_put_batch(
        self._c_cache, self._bg_rids_buf.ctypes.data, self._bg_rows_buf.ctypes.data, n_done,
      )
      self.bytes_read_disk += n_done * self.row_bytes
      self.spec_prefetched += n_done

  def submit_spec_prefetch(
    self,
    walks_arr: np.ndarray,
    cids_arr: np.ndarray,
    cprobs_arr: np.ndarray,
    prev_arr: np.ndarray,
    eos: int,
    mult: Sequence[int],
    sizes: Sequence[int],
    offsets: Sequence[int],
    budget: int = 768,
    parents_arr: np.ndarray | None = None,
  ) -> None:
    if self._closed or budget <= 0 or not self._ensure_bg_ring():
      return
    if self._c_lib is not None:
      self._c_lib.q4_ple_set_flag(self._bg_cancel.ctypes.data, 0)
    else:
      self._bg_cancel[0] = 0
    with self._bg_cond:
      if self._bg_stop:
        return
      if self._bg_thread is None:
        self._bg_thread = threading.Thread(target=self._bg_worker, name="q4-ple-spec", daemon=True)
        self._bg_thread.start()
      self._bg_job = (
        np.array(walks_arr, dtype=np.int32, order="C", copy=True),
        np.array(parents_arr, dtype=np.int32, order="C", copy=True) if parents_arr is not None else None,
        np.array(cids_arr, dtype=np.int32, order="C", copy=True),
        np.array(cprobs_arr, dtype=np.float32, order="C", copy=True),
        np.array(prev_arr, dtype=np.int64, order="C", copy=True),
        int(eos), mult, sizes, offsets, int(budget),
      )
      self._bg_cond.notify()

  def lookup_rows_raw_bg(self, row_indices: np.ndarray) -> np.ndarray:
    """Lookup PLE rows using the background ring without holding self._lock across disk I/O."""
    arr_idx = np.asarray(row_indices, dtype=np.int64)
    flat = arr_idx.reshape(-1)
    if not flat.flags.c_contiguous:
      flat = np.ascontiguousarray(flat, dtype=np.int64)
    n = int(flat.size)
    rb = self.row_bytes
    if n == 0:
      return np.empty((*arr_idx.shape, rb), dtype=np.uint8)
    if self._ensure_bg_ring() and self._c_lib is not None and self._c_cache is not None and self._bg_uring_ctx is not None:
      out_np = np.empty((*arr_idx.shape, rb), dtype=np.uint8)
      uniq_rids = np.empty(n, dtype=np.int64)
      miss_pos = np.empty(n, dtype=np.int32)
      miss_u_idx = np.empty(n, dtype=np.int32)
      n_mp_c = ctypes.c_int32(0)
      n_uniq_c = ctypes.c_int32(0)
      stats = np.zeros(3, dtype=np.uint64)
      with self._lock:
        if self._closed or self._c_cache is None:
          raise RuntimeError("PLEStorage is closed")
        rc = int(self._c_lib.q4_ple_lookup_and_collect_misses(
          self._c_cache, int(self.total_rows), flat.ctypes.data, n, out_np.ctypes.data,
          uniq_rids.ctypes.data, miss_pos.ctypes.data, miss_u_idx.ctypes.data,
          ctypes.byref(n_mp_c), ctypes.byref(n_uniq_c), stats.ctypes.data,
        ))
        self.hits += int(stats[0])
        self.misses += int(stats[1])
      if rc == -errno.EINVAL:
        raise ValueError(f"Row index out of bounds (total_rows={self.total_rows})")
      if rc < 0:
        raise OSError(-rc, f"PLE bg lookup failed: {os.strerror(-rc)}")
      if rc == 0:
        return out_np
      n_mp = int(n_mp_c.value)
      n_uniq = int(n_uniq_c.value)
      uniq_rows = np.empty(n_uniq * rb, dtype=np.uint8)
      with self._bg_io_lock:
        if self._closed or self._bg_uring_ctx is None:
          raise RuntimeError("PLEStorage is closed")
        rc2 = int(self._c_lib.q4_ple_read_uring_raw(
          ctypes.byref(self._bg_uring_ctx), rb, uniq_rids.ctypes.data, n_uniq, uniq_rows.ctypes.data,
        ))
      if rc2 != 0:
        raise OSError(-rc2 if rc2 < 0 else errno.EIO, "PLE bg io_uring read failed")
      with self._lock:
        if not self._closed and self._c_cache is not None:
          self._c_lib.q4_ple_cache_put_batch(self._c_cache, uniq_rids.ctypes.data, uniq_rows.ctypes.data, n_uniq)
          self.bytes_read_disk += n_uniq * rb
      self._c_lib.q4_ple_scatter_fetched(
        rb, uniq_rows.ctypes.data, miss_pos.ctypes.data, miss_u_idx.ctypes.data, n_mp, out_np.ctypes.data,
      )
      return out_np
    return self.lookup_rows_raw(row_indices)

  def lookup_tokens_into(
    self,
    tokens_arr: np.ndarray,
    histories: Sequence[Sequence[int]],
    eos: int,
    multipliers: Sequence[int],
    sizes: Sequence[int],
    offsets: Sequence[int],
    out_arr: np.ndarray,
    col0_buf: np.ndarray | None = None,
    prev_arr: np.ndarray | None = None,
    parents_arr: np.ndarray | None = None,
  ) -> np.ndarray:
    """Compute batch_row_ids (linear or tree) + lookup PLE rows directly into caller buffer in C."""
    B, T = int(tokens_arr.shape[0]), int(tokens_arr.shape[1])
    H = len(sizes)
    n_prev = len(multipliers) - 1
    if (
      self._c_lib is not None
      and self._c_cache is not None
      and self._c_uring_ctx is not None
      and T > 0
      and 1 <= n_prev <= 16
    ):
      if self._meta_cache_key != (int(eos), H):
        with self._lock:
          self._ensure_meta_arrays(eos, multipliers, sizes, offsets)
      if prev_arr is not None and prev_arr.dtype == np.int64 and prev_arr.flags.c_contiguous and prev_arr.shape == (B, n_prev):
        prev_np = prev_arr
      else:
        if self._prev_scratch.size < B * n_prev:
          self._prev_scratch = np.empty((B, n_prev), dtype=np.int64)
        prev_np = self._prev_scratch[:B, :n_prev]
        eos_i = int(eos)
        if n_prev == 2:
          for b in range(B):
            hist = histories[b]
            hlen = len(hist)
            if hlen >= 2:
              t0 = int(hist[-1])
              if t0 == eos_i:
                prev_np[b, 0] = eos_i
                prev_np[b, 1] = eos_i
              else:
                t1 = int(hist[-2])
                prev_np[b, 0] = t0
                prev_np[b, 1] = eos_i if t1 == eos_i else t1
            elif hlen == 1:
              t0 = int(hist[0])
              prev_np[b, 0] = eos_i if t0 == eos_i else t0
              prev_np[b, 1] = eos_i
            else:
              prev_np[b, 0] = eos_i
              prev_np[b, 1] = eos_i
        else:
          prev_np.fill(eos_i)
          for b in range(B):
            hist = histories[b]
            for tok in hist[-n_prev:]:
              t_i = int(tok)
              if t_i == eos_i:
                prev_np[b, :] = eos_i
              else:
                if n_prev > 1:
                  prev_np[b, 1:] = prev_np[b, :-1]
                prev_np[b, 0] = t_i
      assert self._meta_mult_np is not None and self._meta_sizes_np is not None and self._meta_off_np is not None

      if (
        tokens_arr.dtype == np.int32 and tokens_arr.flags.c_contiguous
        and (parents_arr is None or (parents_arr.dtype == np.int32 and parents_arr.flags.c_contiguous and parents_arr.shape == tokens_arr.shape))
      ):
        use_delta = (col0_buf is not None and T > 1 and col0_buf.size >= B * H * self.row_bytes and col0_buf.flags.c_contiguous)
        col_start = 1 if use_delta else 0
        T_out = T - col_start
        n_rids = B * T_out * H
        if self._rids_scratch.size < n_rids:
          self._rids_scratch = np.empty(n_rids, dtype=np.int64)
        rids_view = self._rids_scratch[:n_rids].reshape(B, T_out, H)
        if parents_arr is not None:
          self._c_lib.q4_ple_batch_tree_row_ids(
            B, T, col_start, n_prev, H, int(eos),
            tokens_arr.ctypes.data, parents_arr.ctypes.data, prev_np.ctypes.data,
            self._meta_mult_np.ctypes.data, self._meta_sizes_np.ctypes.data, self._meta_off_np.ctypes.data,
            rids_view.ctypes.data,
          )
        else:
          self._c_lib.q4_ple_batch_row_ids_i32_cols(
            B, T, col_start, n_prev, H, int(eos),
            tokens_arr.ctypes.data, prev_np.ctypes.data,
            self._meta_mult_np.ctypes.data, self._meta_sizes_np.ctypes.data, self._meta_off_np.ctypes.data,
            rids_view.ctypes.data,
          )
        if use_delta:
          assert col0_buf is not None
          need_d = n_rids * self.row_bytes
          if self._delta_out_scratch.size < need_d:
            self._delta_out_scratch = np.empty(need_d, dtype=np.uint8)
          delta_view = self._delta_out_scratch[:need_d]
          self.lookup_rows_into(rids_view, delta_view)
          self._c_lib.q4_ple_scatter_delta(
            B, T, H, self.row_bytes,
            col0_buf.ctypes.data, delta_view.ctypes.data, out_arr.ctypes.data,
          )
          return out_arr
        return self.lookup_rows_into(rids_view, out_arr)

      if parents_arr is not None:
        rids = batch_tree_row_ids(tokens_arr.tolist(), parents_arr.tolist(), histories, eos, multipliers, sizes, offsets)
        return self.lookup_rows_into(rids, out_arr)
      toks_c = np.ascontiguousarray(tokens_arr, dtype=np.int64)
      n_rids = B * T * H
      if self._rids_scratch.size < n_rids:
        self._rids_scratch = np.empty(n_rids, dtype=np.int64)
      rids_view = self._rids_scratch[:n_rids].reshape(B, T, H)
      self._c_lib.q4_ple_batch_row_ids(
        B, T, n_prev, H, int(eos),
        toks_c.ctypes.data, prev_np.ctypes.data,
        self._meta_mult_np.ctypes.data, self._meta_sizes_np.ctypes.data, self._meta_off_np.ctypes.data,
        rids_view.ctypes.data,
      )
      return self.lookup_rows_into(rids_view, out_arr)

    rids = (
      batch_tree_row_ids(tokens_arr.tolist(), parents_arr.tolist(), histories, eos, multipliers, sizes, offsets)
      if parents_arr is not None
      else batch_row_ids(tokens_arr.tolist(), histories, eos, multipliers, sizes, offsets)
    )
    return self.lookup_rows_into(rids, out_arr)

  def lookup_rows_raw(self, row_indices: np.ndarray) -> np.ndarray:
    arr_idx = np.asarray(row_indices, dtype=np.int64)
    rb = self.row_bytes
    if self._c_cache is not None and self._c_lib is not None and self._c_uring_ctx is not None:
      out_np = np.empty((*arr_idx.shape, rb), dtype=np.uint8)
      self.lookup_rows_into(arr_idx, out_np)
      return out_np

    flat = arr_idx.reshape(-1)
    n = int(flat.size)
    out = bytearray(n * rb)
    mv = memoryview(out)
    missing_pos: list[tuple[int, int]] = []
    unique_missing: OrderedDict[int, None] = OrderedDict()

    with self._lock:
      if self._closed:
        raise RuntimeError("PLEStorage is closed")
      for i, rid_np in enumerate(flat):
        rid = int(rid_np)
        if rid < 0 or rid >= self.total_rows:
          raise ValueError(f"Row index out of bounds: {rid} (total_rows={self.total_rows})")
        hit = self._data.get(rid)
        if hit is not None:
          self.hits += 1
          self._freq[rid] = min(3, self._freq.get(rid, 0) + 1)
          mv[i * rb:(i + 1) * rb] = hit
        else:
          self.misses += 1
          missing_pos.append((i, rid))
          unique_missing[rid] = None

      if unique_missing:
        # Sort by disk offset & coalesce reads within the same aligned window
        sorted_rids = sorted(unique_missing.keys())
        fetched: dict[int, bytes] = {}
        fo = self._flat_offset
        fd = self._flat_reader.fd
        used_ring = False
        if self._ring is not None and self._ring.active and not self._ring._broken and len(sorted_rids) > 1:
          ring_align = self._ring.align
          ring_slot = self._ring.slot_bytes
          groups: list[list[int]] = []
          for rid in sorted_rids:
            if groups:
              g0 = groups[-1][0]
              span = (rid - g0 + 1) * rb
              a_start = ((fo + g0 * rb) // ring_align) * ring_align
              a_end = ((fo + (rid + 1) * rb + ring_align - 1) // ring_align) * ring_align
              if a_end - a_start <= ring_slot and (a_end - a_start) <= ring_align * 2 and span <= ring_align * 2:
                groups[-1].append(rid)
                continue
            groups.append([rid])
          jobs = [(fd, fo + g[0] * rb, (g[-1] - g[0] + 1) * rb) for g in groups]
          try:
            blobs = self._ring.read_batch(jobs)
            for g, blob in zip(groups, blobs):
              g0 = g[0]
              for rid in g:
                rel = (rid - g0) * rb
                fetched[rid] = blob[rel:rel + rb]
            used_ring = True
          except OSError:
            if self._ring is not None and self._ring._broken:
              self._ring.close()
              self._ring = None
              fetched.clear()
            else:
              raise
        if not used_ring:
          for rid in sorted_rids:
            fetched[rid] = self._flat_reader.pread(fo + rid * rb, rb)
        self.bytes_read_disk += len(sorted_rids) * rb
        for rid, raw in fetched.items():
          self._cache_put(rid, raw)
        for i, rid in missing_pos:
          mv[i * rb:(i + 1) * rb] = fetched[rid]

    mv.release()
    return np.frombuffer(out, dtype=np.uint8).reshape(*row_indices.shape, rb).copy()

  def close(self) -> None:
    try:
      self.cancel_spec_prefetch()
    except Exception:
      pass
    bg_cond = getattr(self, "_bg_cond", None)
    if bg_cond is not None:
      with bg_cond:
        self._bg_stop = True
        self._bg_job = None
        bg_cond.notify_all()
    bg_thread = getattr(self, "_bg_thread", None)
    if bg_thread is not None:
      bg_thread.join(timeout=5.0)
      self._bg_thread = None
    lock = getattr(self, "_lock", None)
    if lock is None:
      return
    bg_io_lock = getattr(self, "_bg_io_lock", None)
    if bg_io_lock is not None:
      with bg_io_lock:
        self._bg_uring_ctx = None
        bg_ring = getattr(self, "_bg_ring", None)
        if bg_ring is not None:
          bg_ring.close()
          self._bg_ring = None
    with lock:
      self._closed = True
      c_cache = getattr(self, "_c_cache", None)
      c_lib = getattr(self, "_c_lib", None)
      if c_cache is not None and c_lib is not None:
        try:
          c_lib.q4_ple_cache_destroy(c_cache)
        except Exception:
          pass
        self._c_cache = None
      self._c_uring_ctx = None
      ring = getattr(self, "_ring", None)
      if ring is not None:
        ring.close()
        self._ring = None
      reader = getattr(self, "_flat_reader", None)
      if reader is not None:
        reader.close()
      self._gpu_table_ptr_t = None
      g_ptr = getattr(self, "_gpu_table_ptr", 0)
      if g_ptr:
        self._gpu_table_ptr = 0
        self._gpu_table_bytes = 0
        try:
          from tinygrad import Device
          from tinygrad.runtime.autogen import cuda
          dev_obj = Device[getattr(self, "_gpu_device", "CUDA")]
          cuda.cuCtxSetCurrent(dev_obj.context)
          cuda.cuStreamSynchronize(dev_obj.streams[0])
          cuda.cuMemFree_v2(g_ptr)
        except Exception:
          pass


class PLEPrefetcher:
  """Background producer prefetching PLE chunks for multi-chunk prefill overlap."""

  def __init__(self, storage: PLEStorage, chunk_rids: list[np.ndarray], max_ahead: int = 2):
    self._storage = storage
    self._chunks = chunk_rids
    self._q: queue.Queue[np.ndarray | BaseException | None] = queue.Queue(maxsize=max(1, max_ahead))
    self._stop = threading.Event()
    self._thread: threading.Thread | None = None

  def _put_cancellable(self, item: np.ndarray | BaseException | None) -> bool:
    while not self._stop.is_set():
      try:
        self._q.put(item, timeout=0.05)
        return True
      except queue.Full:
        continue
    return False

  def _worker(self) -> None:
    try:
      for rids in self._chunks:
        if self._stop.is_set():
          return
        arr = self._storage.lookup_rows_raw_bg(rids)
        if not self._put_cancellable(arr):
          return
    except BaseException as exc:
      self._put_cancellable(exc)
    finally:
      if not self._stop.is_set():
        self._put_cancellable(None)

  def __enter__(self) -> PLEPrefetcher:
    self._thread = threading.Thread(target=self._worker, daemon=True)
    self._thread.start()
    return self

  def next(self) -> np.ndarray:
    item = self._q.get()
    if isinstance(item, BaseException):
      raise item
    assert item is not None
    return item

  def __exit__(self, *exc) -> None:
    self._stop.set()
    while True:
      try:
        self._q.get_nowait()
      except queue.Empty:
        break
    if self._thread is not None:
      self._thread.join(timeout=5.0)
      self._thread = None


def decode_ple_rows_f64(raw_rows: np.ndarray, *, fmt: str, row_dim: int = PLE_ROW_DIM,
                        scale2: float = 1.0) -> np.ndarray:
  """Exact FP64 reference decode of raw PLE rows [..., row_bytes] -> [..., row_dim]."""
  if fmt == "bf16":
    u16 = np.ascontiguousarray(raw_rows).view(np.uint16).reshape(*raw_rows.shape[:-1], row_dim)
    return (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
  if fmt == "mxfp8":
    w = raw_rows[..., :row_dim]
    s = raw_rows[..., row_dim:]
    return dequant_mxfp8(w, s)
  if fmt == "nvfp4":
    code_b = row_dim // 2
    w = raw_rows[..., :code_b]
    s = raw_rows[..., code_b:]
    return dequant_nvfp4(w, s, scale2)
  raise ValueError(f"Unknown PLE format: {fmt}")


def fetch_ple_meta_and_rows_hf(
  tokens: Sequence[int],
  history: Sequence[int] = (),
  local_dir: str | Path | None = None,
  checkpoint: Checkpoint = QWEN4_35B_A3B,
) -> tuple[dict, np.ndarray, np.ndarray]:
  """Zero-large-download helper: fetch Qwen4 Layer 1 PLE metadata & exact BF16 rows via HTTP Range."""
  cfg = fetch_json("config.json", local_dir=local_dir, checkpoint=checkpoint)
  tc = cfg["text_config"]
  eos = tc["eos_token_id"]
  eos = eos[0] if isinstance(eos, list) else int(eos)
  idx = fetch_json("model.safetensors.index.json", local_dir=local_dir, checkpoint=checkpoint)["weight_map"]

  prefix = "model.language_model.layers.1.ple.ple_embedding."
  shards_cache: dict[str, Shard] = {}

  def _shard(name: str) -> Shard:
    sh_name = idx[name]
    if sh_name not in shards_cache:
      shards_cache[sh_name] = Shard(sh_name, local_dir=local_dir, checkpoint=checkpoint)
    return shards_cache[sh_name]

  def _i64(suffix: str) -> list[int]:
    k = prefix + suffix
    return np.frombuffer(_shard(k).tensor_bytes(k), dtype="<i8").tolist()

  multipliers = _i64("layer_multipliers")
  offsets = _i64("ngram_heads_offsets")
  sizes = _i64("ngram_heads_vocab_sizes")

  s0_key = prefix + "ngram_embedding.shard_0.weight"
  rows_per_shard = int(_shard(s0_key).tensor_meta(s0_key)["shape"][0])
  row_dim = int(_shard(s0_key).tensor_meta(s0_key)["shape"][1])
  split_parts = int(tc.get("split_ngram_parts", 128))
  total_rows = rows_per_shard * split_parts

  rids = np.asarray(row_ids(tokens, history, eos, multipliers, sizes, offsets), dtype=np.int64)
  last_rids = rids[-1]
  raw_bf16 = np.empty((len(last_rids), row_dim * 2), dtype=np.uint8)
  for h, rid in enumerate(last_rids.tolist()):
    sp = rid // rows_per_shard
    lr = rid % rows_per_shard
    sk = f"{prefix}ngram_embedding.shard_{sp}.weight"
    raw_bf16[h] = np.frombuffer(_shard(sk).tensor_slice(sk, lr * row_dim * 2, row_dim * 2), dtype=np.uint8)

  meta = {
    "eos": eos,
    "multipliers": multipliers,
    "offsets": offsets,
    "sizes": sizes,
    "rows_per_shard": rows_per_shard,
    "row_dim": row_dim,
    "total_rows": total_rows,
  }
  return meta, rids, raw_bf16


def count_resident_pages(path: Path) -> int:
  """Count Linux OS page-cache resident pages of a file via mincore (0 == zero page cache)."""
  page_sz = os.sysconf("SC_PAGE_SIZE")
  fd = os.open(str(path), os.O_RDONLY)
  try:
    size = os.fstat(fd).st_size
    if size == 0:
      return 0
    n_pages = (size + page_sz - 1) // page_sz
    mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ)
    try:
      addr = int(np.frombuffer(mm, dtype=np.uint8).ctypes.data)
      vec = (ctypes.c_ubyte * n_pages)()
      if _LIBC.mincore(addr, size, vec) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"mincore failed: {os.strerror(err)}")
      return int(np.count_nonzero(np.frombuffer(vec, dtype=np.uint8) & 1))
    finally:
      mm.close()
  finally:
    os.close(fd)
