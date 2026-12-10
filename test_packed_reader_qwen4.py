"""CPU regression for packed model readers racing a GGUF directory exchange."""

import fcntl
import http.client
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from urllib.error import HTTPError

import checkpoint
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

  def test_checkpoint_http_range_retries_transient_and_fails_fast_on_404(self):
    class _FakeResp:
      def __init__(self, status: int, content_range: str, payload: bytes):
        self.status = status
        self.headers = {"Content-Range": content_range}
        self._bio = BytesIO(payload)

      def read(self, n: int = -1) -> bytes:
        return self._bio.read(n)

      def __enter__(self):
        return self

      def __exit__(self, *_a):
        return False

    calls = 0
    sleeps: list[float] = []

    def fake_urlopen_disconnect(_req, timeout=60):
      nonlocal calls
      calls += 1
      if calls <= 2:
        raise http.client.RemoteDisconnected("transient close")
      return _FakeResp(206, "bytes 10-13/100", b"abcd")

    with (
      mock.patch.object(checkpoint, "urlopen", side_effect=fake_urlopen_disconnect),
      mock.patch.object(checkpoint.time, "sleep", side_effect=lambda s: sleeps.append(float(s))),
    ):
      out = checkpoint.read_range("model-00001-of-00033.safetensors", 10, 4)
    self.assertEqual(out, b"abcd")
    self.assertEqual(calls, 3)
    self.assertEqual(sleeps, [0.5, 1.0])

    short_calls = 0
    short_sleeps: list[float] = []

    def fake_urlopen_short(_req, timeout=60):
      nonlocal short_calls
      short_calls += 1
      if short_calls == 1:
        return _FakeResp(206, "bytes 10-13/100", b"ab")
      return _FakeResp(206, "bytes 10-13/100", b"wxyz")

    with (
      mock.patch.object(checkpoint, "urlopen", side_effect=fake_urlopen_short),
      mock.patch.object(checkpoint.time, "sleep", side_effect=lambda s: short_sleeps.append(float(s))),
    ):
      out2 = checkpoint.read_range("model-00001-of-00033.safetensors", 10, 4)
    self.assertEqual(out2, b"wxyz")
    self.assertEqual(short_calls, 2)
    self.assertEqual(short_sleeps, [0.5])

    nf_calls = 0
    nf_sleeps: list[float] = []

    def fake_urlopen_404(req, timeout=60):
      nonlocal nf_calls
      nf_calls += 1
      raise HTTPError(req.full_url, 404, "Not Found", {}, None)

    with (
      mock.patch.object(checkpoint, "urlopen", side_effect=fake_urlopen_404),
      mock.patch.object(checkpoint.time, "sleep", side_effect=lambda s: nf_sleeps.append(float(s))),
    ):
      with self.assertRaises(HTTPError) as ctx:
        checkpoint.read_range("missing.safetensors", 10, 4)
    self.assertEqual(ctx.exception.code, 404)
    self.assertEqual(nf_calls, 1)
    self.assertEqual(nf_sleeps, [])
