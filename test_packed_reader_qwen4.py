"""CPU regression for packed model readers racing a GGUF directory exchange."""

import fcntl
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import model_qwen4
from pack_qwen4 import _gguf_output_snapshot, _publish_gguf


class TestPackedReader(unittest.TestCase):
  def test_publication_waits_for_load_through_symlink(self):
    scratch_root = Path(__file__).resolve().parent / ".test_scratch"
    scratch_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch_root) as scratch:
      base = Path(scratch)
      parent = base / "models"
      parent.mkdir()
      live, stage = parent / "live", parent / "stage"
      alias = base / "current"
      alias.symlink_to(live)
      for directory, version in ((live, "old"), (stage, "new")):
        directory.mkdir()
        for name in ("tiktoken.model", "generation_config.json"):
          (directory / name).write_text(version)
      original = _gguf_output_snapshot(live)
      flock = fcntl.flock

      def try_exchange():
        # Make writer contention observable without sleeps or a hung test.
        with mock.patch.object(fcntl, "flock", lambda fd, flags: flock(fd, flags | fcntl.LOCK_NB)):
          with self.assertRaises(BlockingIOError):
            _publish_gguf(stage, live, original)

      def read_tokenizer(root):
        version = (root / "tiktoken.model").read_text()
        try_exchange()
        return version

      def read_model(root, **options):
        version = (root / "tiktoken.model").read_text()
        try_exchange()
        return version, (root / "generation_config.json").read_text()

      with (
        mock.patch.object(model_qwen4, "_load_qwen4_packed", read_model),
        mock.patch.object(model_qwen4, "load_qwen4_tokenizer", read_tokenizer),
      ):
        self.assertEqual(model_qwen4.load_qwen4_packed(packed_dir=alias), ("old", "old"))
        with mock.patch.object(fcntl, "flock", wraps=flock) as reader_lock:
          self.assertEqual(model_qwen4.load_qwen4_with_tokenizer(alias), ("old", ("old", "old")))
          reader_lock.assert_called_once_with(mock.ANY, fcntl.LOCK_SH)
        _publish_gguf(stage, live, original)
        self.assertEqual((alias / "tiktoken.model").read_text(), "new")
