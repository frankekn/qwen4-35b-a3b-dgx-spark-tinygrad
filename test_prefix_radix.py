"""CPU regressions for rebuilding shared KV blocks after SSD eviction."""

import os
import tempfile
import unittest

import numpy as np

from model_qwen4 import PrefixCheckpoint, PrefixCheckpointCache
from prefix_radix import ALIGN_BYTES, BLOCK_TOKENS


def _checkpoint(tail: int) -> PrefixCheckpoint:
  tokens = (*range(BLOCK_TOKENS), tail)
  k = np.asarray(tokens, dtype=np.float16)[None, :, None]
  v = -k
  idx = k[0, :BLOCK_TOKENS:4].copy()
  ring = k[0, BLOCK_TOKENS:].copy()
  return PrefixCheckpoint(
    tokens=tokens, gdn_conv={}, gdn_rec={}, ple_conv={}, idx_k_ring_tail={0: ring},
    kv_k={0: k}, kv_v={0: v}, idx_k_blk={0: idx}, last_hyper_x=k[0, -1].copy(),
    nbytes=k.nbytes + v.nbytes + idx.nbytes + ring.nbytes + k[0, -1].nbytes,
  )


@unittest.skipUnless(hasattr(os, "O_DIRECT"), "SSD cache requires O_DIRECT")
class TestRadixEviction(unittest.TestCase):
  def setUp(self):
    directory = self.enterContext(tempfile.TemporaryDirectory())
    self.cache = PrefixCheckpointCache(ssd_dir=directory, ssd_max_bytes=2 * ALIGN_BYTES)
    self.addCleanup(self.cache.close)
    self.a = _checkpoint(501)
    self.b = _checkpoint(502)
    self.cache.put(self.a)
    (self.key,) = self.cache._chunks

  def check_match(self, expected):
    hit = self.cache.match(list(expected.tokens))
    if hit is None:
      self.fail("Missing checkpoint after capture")
    self.assertEqual(hit.tokens, expected.tokens)
    for name in ("kv_k", "kv_v", "idx_k_blk", "idx_k_ring_tail"):
      np.testing.assert_array_equal(getattr(hit, name)[0], getattr(expected, name)[0])

  def spill(self):
    store = self.cache.ssd_store
    if store is None:
      self.fail("SSD store was not enabled")
    self.assertTrue(self.cache._spill_chunk(self.cache._chunks[self.key]))
    store.flush()
    self.assertTrue(store.contains("blk", self.key))
    self.check_match(self.a)
    return store

  def evict(self):
    store = self.spill()
    # One page of data plus the header fills both pages, evicting the shared block.
    self.assertTrue(store.write_sync("blk", "filler", {}, {"pad": np.zeros(ALIGN_BYTES, dtype=np.uint8)}))
    self.assertFalse(store.contains("blk", self.key))

  def test_recapture_after_lookup_miss(self):
    self.evict()
    self.assertIsNone(self.cache.match(list(self.a.tokens)))
    self.cache.put(self.a)
    self.check_match(self.a)

  def test_new_branch_repairs_evicted_block_without_prior_lookup(self):
    self.evict()
    self.cache.put(self.b)
    self.check_match(self.b)
    self.check_match(self.a)
    self.assertEqual(self.cache._chunks[self.key].ref_count, 2)

  def test_recapture_preserves_other_branch_after_snapshot_removal(self):
    self.cache.put(self.b)
    self.evict()
    self.cache.put(self.a)
    key = next(k for k, snap in self.cache._snaps.items() if snap.tokens == self.a.tokens)
    self.cache._drop_snap_key(key)
    self.check_match(self.b)
    block = self.cache._chunks[self.key]
    self.assertEqual(block.ref_count, 1)
    self.assertEqual(self.cache.chunks_ram_bytes, block.payload_nbytes)

  def test_present_ssd_block_stays_deduplicated(self):
    self.spill()
    self.cache.put(self.b)
    self.assertEqual(self.cache.chunks_ram_bytes, 0)
    self.check_match(self.b)
    self.check_match(self.a)

  def test_recapture_counts_only_survivors_under_memory_pressure(self):
    self.cache.max_checkpoints = 2
    self.cache.put(self.b)
    self.evict()  # Reads A, making B the least recently used snapshot.
    self.cache.max_bytes = self.a.nbytes
    other = _checkpoint(503)
    self.cache.put(other)
    self.assertLessEqual(self.cache.total_bytes, self.cache.max_bytes)
    self.assertEqual(self.cache._chunks[self.key].ref_count, 2)
    self.assertIsNone(self.cache.match(list(self.b.tokens)))
    self.check_match(self.a)
    self.check_match(other)
