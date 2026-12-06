"""Pure TinyGrad + zero-external-dependency Qwen4 Vision (ViT + preprocessor + mRoPE).

Provides:
  - Zero-dep image loading & decoding (`data:image/...;base64,...`, `http(s)://`,
    optional `file://`/local paths) using `PIL` if available, else `libjpeg.so.8`
    (via safe C setjmp/longjmp shim), `libpng16.so.16` (`png_image` API + pure-Python
    fallback), `libwebp.so.7`, and pure-Python BMP/PPM/PGM.
  - Exact `Qwen2VLImageProcessorFast` preprocessing (`smart_resize`, Catmull-Rom
    antialiased bicubic resize, normalize, `[gh/2, gw/2, 2, 2, C, T=2, p, p]` patchify).
  - Pure TinyGrad `Qwen4VisionModel` (`depth=27`, `hidden_size=1152`, `heads=16`,
    `head_dim=72`, `gelu_pytorch_tanh` MLP, `align_corners=True` 48x48 `pos_embed`,
    axial 2D RoPE, BF16 Tensor Core online-softmax FlashAttention, `PatchMerger` with
    exact erf GELU).
  - Exact 3D `get_rope_index` & interleaved `mRoPE` (`mrope_section=(11, 11, 10)`).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import ctypes
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import struct
import subprocess
from typing import Any
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen
import zlib

import numpy as np
from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.renderer import Estimates
from tinygrad.uop.ops import KernelInfo, Ops

from cuda_runtime import _as_contig, _compile_cuda
from safetensors_io import SafetensorsReader, bf16_bytes_to_f32, drop_file_cache

try:
  from PIL import Image as _PILImage, ImageOps as _PILImageOps  # type: ignore
except ImportError:
  _PILImage = None
  _PILImageOps = None

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 100_000_000
IMAGE_FETCH_TIMEOUT_S = 15.0

_IMAGE_KEYS = ("image", "url", "path", "base64")
_VIDEO_KEYS = ("video", "url", "path")

_JPEG_SHIM_SRC = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  void (*error_exit)(void *cinfo);
  void (*emit_message)(void *cinfo, int msg_level);
  void (*output_message)(void *cinfo);
  void (*format_message)(void *cinfo, char *buffer);
  void (*reset_error_mgr)(void *cinfo);
  int msg_code;
  char msg_parm[80];
  int trace_level;
  long num_warnings;
  const char * const *jpeg_message_table;
  int last_jpeg_message;
  const char * const *addon_message_table;
  int first_addon_message;
  int last_addon_message;
} q4_jpeg_err_mgr;

typedef struct {
  q4_jpeg_err_mgr err;
  jmp_buf setjmp_buffer;
  char error_msg[256];
} q4_jpeg_err_wrap;

static void (*p_CreateDecompress)(void *, int, size_t) = NULL;
static void (*p_destroy_decompress)(void *) = NULL;
static void (*p_mem_src)(void *, const unsigned char *, unsigned long) = NULL;
static int  (*p_read_header)(void *, int) = NULL;
static int  (*p_start_decompress)(void *) = NULL;
static unsigned int (*p_read_scanlines)(void *, unsigned char **, unsigned int) = NULL;
static int  (*p_finish_decompress)(void *) = NULL;
static void *(*p_std_error)(void *) = NULL;

static int q4_init_jpeg_syms(void) {
  if (p_CreateDecompress) return 0;
  void *h = dlopen("libjpeg.so.8", RTLD_LAZY | RTLD_LOCAL);
  if (!h) return -1;
  p_std_error = dlsym(h, "jpeg_std_error");
  p_CreateDecompress = dlsym(h, "jpeg_CreateDecompress");
  p_destroy_decompress = dlsym(h, "jpeg_destroy_decompress");
  p_mem_src = dlsym(h, "jpeg_mem_src");
  p_read_header = dlsym(h, "jpeg_read_header");
  p_start_decompress = dlsym(h, "jpeg_start_decompress");
  p_read_scanlines = dlsym(h, "jpeg_read_scanlines");
  p_finish_decompress = dlsym(h, "jpeg_finish_decompress");
  return (p_std_error && p_CreateDecompress && p_destroy_decompress &&
          p_mem_src && p_read_header && p_start_decompress &&
          p_read_scanlines && p_finish_decompress) ? 0 : -1;
}

static void q4_jpeg_error_exit(void *cinfo) {
  q4_jpeg_err_wrap *ew = *(q4_jpeg_err_wrap **)cinfo;
  if (ew->err.format_message) {
    ew->err.format_message(cinfo, ew->error_msg);
  } else {
    snprintf(ew->error_msg, sizeof(ew->error_msg), "libjpeg error %d", ew->err.msg_code);
  }
  longjmp(ew->setjmp_buffer, 1);
}

static void q4_jpeg_emit_message(void *cinfo, int msg_level) {
  (void)cinfo;
  (void)msg_level;
}

int qwen4_decode_jpeg(const unsigned char *data, unsigned long data_len,
                      unsigned long max_pixels,
                      unsigned char **out_buf, int *out_w, int *out_h, int *out_c,
                      char *err_out, int err_cap) {
  if (q4_init_jpeg_syms() != 0) {
    snprintf(err_out, err_cap, "failed to load libjpeg.so.8 symbols");
    return -1;
  }
  uint8_t cinfo[1024];
  memset(cinfo, 0, sizeof(cinfo));
  q4_jpeg_err_wrap ew;
  memset(&ew, 0, sizeof(ew));
  p_std_error(&ew.err);
  ew.err.error_exit = q4_jpeg_error_exit;
  ew.err.emit_message = q4_jpeg_emit_message;
  *(q4_jpeg_err_wrap **)cinfo = &ew;

  unsigned char * volatile buf = NULL;
  volatile int created = 0;
  if (setjmp(ew.setjmp_buffer)) {
    if (created) p_destroy_decompress(cinfo);
    if (buf) free(buf);
    snprintf(err_out, err_cap, "%s", ew.error_msg);
    return -1;
  }

  p_CreateDecompress(cinfo, 80, 656);
  created = 1;
  p_mem_src(cinfo, data, data_len);
  p_read_header(cinfo, 1);

  int jpeg_cs = *(int *)(cinfo + 60);
  if (jpeg_cs == 4 || jpeg_cs == 5) {
    *(int *)(cinfo + 64) = 4;
  } else {
    *(int *)(cinfo + 64) = 2;
  }

  p_start_decompress(cinfo);
  uint32_t w = *(uint32_t *)(cinfo + 136);
  uint32_t h = *(uint32_t *)(cinfo + 140);
  int comp = *(int *)(cinfo + 148);
  if (w == 0 || h == 0 || (uint64_t)w * (uint64_t)h > max_pixels || (comp != 3 && comp != 4)) {
    p_destroy_decompress(cinfo);
    snprintf(err_out, err_cap, "unsupported jpeg geometry %ux%u comp=%d", w, h, comp);
    return -1;
  }
  size_t row_stride = (size_t)w * (size_t)comp;
  buf = (unsigned char *)malloc(row_stride * (size_t)h);
  if (!buf) {
    p_destroy_decompress(cinfo);
    snprintf(err_out, err_cap, "oom allocating %zu bytes", row_stride * (size_t)h);
    return -1;
  }
  for (uint32_t y = 0; y < h; ) {
    unsigned char *row_ptrs[16];
    uint32_t n = h - y;
    if (n > 16) n = 16;
    for (uint32_t i = 0; i < n; i++) {
      row_ptrs[i] = buf + (size_t)(y + i) * row_stride;
    }
    unsigned int got = p_read_scanlines(cinfo, row_ptrs, n);
    if (got == 0) break;
    y += got;
  }
  p_finish_decompress(cinfo);
  p_destroy_decompress(cinfo);
  *out_buf = buf;
  *out_w = (int)w;
  *out_h = (int)h;
  *out_c = comp;
  return 0;
}

void qwen4_free_buf(void *p) {
  free(p);
}
"""

_JPEG_SHIM_CACHE: Any = None
_LIBPNG_CACHE: Any = None
_LIBWEBP_CACHE: Any = None


def _get_jpeg_shim():
  global _JPEG_SHIM_CACHE
  if _JPEG_SHIM_CACHE is not None:
    return _JPEG_SHIM_CACHE
  xdg = os.environ.get("XDG_CACHE_HOME")
  cache_root = Path(xdg) if xdg else (Path.home() / ".cache")
  shim_dir = cache_root / "qwen4_vision"
  shim_dir.mkdir(parents=True, exist_ok=True)
  tag = hashlib.sha256(_JPEG_SHIM_SRC.encode("utf-8")).hexdigest()[:12]
  so_path = shim_dir / f"qwen4_jpeg_shim_{tag}.so"
  c_path = shim_dir / f"qwen4_jpeg_shim_{tag}.c"
  if not so_path.is_file():
    tmp_c = shim_dir / f"qwen4_jpeg_shim_{tag}.{os.getpid()}.c"
    tmp_so = shim_dir / f"qwen4_jpeg_shim_{tag}.{os.getpid()}.so"
    tmp_c.write_text(_JPEG_SHIM_SRC, encoding="utf-8")
    try:
      subprocess.run(
        ["cc", "-O2", "-shared", "-fPIC", str(tmp_c), "-ldl", "-o", str(tmp_so)],
        check=True,
        capture_output=True,
        text=True,
      )
      tmp_so.replace(so_path)
      if not c_path.is_file():
        tmp_c.replace(c_path)
    finally:
      tmp_c.unlink(missing_ok=True)
      tmp_so.unlink(missing_ok=True)
  lib = ctypes.CDLL(str(so_path))
  lib.qwen4_decode_jpeg.argtypes = [
    ctypes.c_char_p,
    ctypes.c_ulong,
    ctypes.c_ulong,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_char_p,
    ctypes.c_int,
  ]
  lib.qwen4_decode_jpeg.restype = ctypes.c_int
  lib.qwen4_free_buf.argtypes = [ctypes.c_void_p]
  lib.qwen4_free_buf.restype = None
  _JPEG_SHIM_CACHE = lib
  return lib


class _PngImageStruct(ctypes.Structure):
  _fields_ = [
    ("opaque", ctypes.c_void_p),
    ("version", ctypes.c_uint32),
    ("width", ctypes.c_uint32),
    ("height", ctypes.c_uint32),
    ("format", ctypes.c_uint32),
    ("flags", ctypes.c_uint32),
    ("colormap_entries", ctypes.c_uint32),
    ("warning_or_error", ctypes.c_uint32),
    ("message", ctypes.c_char * 64),
  ]


def _get_libpng():
  global _LIBPNG_CACHE
  if _LIBPNG_CACHE is not None:
    return _LIBPNG_CACHE
  try:
    lib = ctypes.CDLL("libpng16.so.16")
    lib.png_image_begin_read_from_memory.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.png_image_begin_read_from_memory.restype = ctypes.c_int
    lib.png_image_finish_read.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    lib.png_image_finish_read.restype = ctypes.c_int
    lib.png_image_free.argtypes = [ctypes.c_void_p]
    lib.png_image_free.restype = None
    _LIBPNG_CACHE = lib
  except OSError:
    _LIBPNG_CACHE = False
  return _LIBPNG_CACHE


def _get_libwebp():
  global _LIBWEBP_CACHE
  if _LIBWEBP_CACHE is not None:
    return _LIBWEBP_CACHE
  try:
    lib = ctypes.CDLL("libwebp.so.7")
    lib.WebPGetInfo.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.WebPGetInfo.restype = ctypes.c_int
    lib.WebPDecodeRGBA.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.WebPDecodeRGBA.restype = ctypes.c_void_p
    lib.WebPFree.argtypes = [ctypes.c_void_p]
    lib.WebPFree.restype = None
    _LIBWEBP_CACHE = lib
  except OSError:
    _LIBWEBP_CACHE = False
  return _LIBWEBP_CACHE


def _composite_rgba_on_white(rgba: np.ndarray) -> np.ndarray:
  alpha = rgba[..., 3:4].astype(np.int32)
  if np.all(alpha == 255):
    return np.ascontiguousarray(rgba[..., :3], dtype=np.uint8)
  rgb = rgba[..., :3].astype(np.int32)
  out = (rgb * alpha + 255 * (255 - alpha) + 127) // 255
  return np.ascontiguousarray(out, dtype=np.uint8)


def _decode_png_pure_python(raw: bytes) -> np.ndarray:
  """Pure-Python + NumPy PNG decoder fallback (non-interlaced 8-bit RGB/RGBA/L/LA/P)."""
  if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
    raise ValueError("Invalid PNG signature")
  pos = 8
  ihdr: bytes | None = None
  plte: bytes | None = None
  trns: bytes | None = None
  idat_parts: list[bytes] = []
  seen_iend = False
  while pos + 8 <= len(raw):
    length, ctype = struct.unpack(">I4s", raw[pos:pos + 8])
    pos += 8
    if pos + length + 4 > len(raw):
      raise ValueError("Truncated PNG chunk")
    cdata = raw[pos:pos + length]
    pos += length + 4
    if ctype == b"IHDR":
      ihdr = cdata
    elif ctype == b"PLTE":
      plte = cdata
    elif ctype == b"tRNS":
      trns = cdata
    elif ctype == b"IDAT":
      idat_parts.append(cdata)
    elif ctype == b"IEND":
      seen_iend = True
      break
  if ihdr is None or len(ihdr) != 13 or not seen_iend or not idat_parts:
    raise ValueError("Malformed PNG structure")
  w, h, bit_depth, color_type, comp_m, filt_m, interlace = struct.unpack(">IIBBBBB", ihdr)
  if w == 0 or h == 0 or w * h > MAX_IMAGE_PIXELS:
    raise ValueError(f"Unsupported PNG dimensions: {w}x{h}")
  if bit_depth != 8 or comp_m != 0 or filt_m != 0 or interlace != 0:
    raise ValueError(f"Unsupported PNG format in pure fallback: depth={bit_depth} ct={color_type} interlace={interlace}")
  spp = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type)
  if spp is None:
    raise ValueError(f"Unsupported PNG color_type={color_type}")
  stride = w * spp
  decomp = zlib.decompress(b"".join(idat_parts))
  if len(decomp) != h * (stride + 1):
    raise ValueError("PNG IDAT decompressed length mismatch")

  rows = np.frombuffer(decomp, dtype=np.uint8).reshape(h, stride + 1)
  out = np.zeros((h, stride), dtype=np.uint8)
  prev = np.zeros(stride, dtype=np.int32)
  for y in range(h):
    ft = int(rows[y, 0])
    cur = rows[y, 1:].astype(np.int32)
    if ft == 0:
      recon = cur
    elif ft == 1:
      recon = np.empty(stride, dtype=np.int32)
      for x in range(stride):
        a = int(recon[x - spp]) if x >= spp else 0
        recon[x] = (int(cur[x]) + a) & 0xFF
    elif ft == 2:
      recon = (cur + prev) & 0xFF
    elif ft == 3:
      recon = np.empty(stride, dtype=np.int32)
      for x in range(stride):
        a = int(recon[x - spp]) if x >= spp else 0
        b = int(prev[x])
        recon[x] = (int(cur[x]) + ((a + b) >> 1)) & 0xFF
    elif ft == 4:
      recon = np.empty(stride, dtype=np.int32)
      for x in range(stride):
        a = int(recon[x - spp]) if x >= spp else 0
        b = int(prev[x])
        c = int(prev[x - spp]) if x >= spp else 0
        p = a + b - c
        pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
        pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
        recon[x] = (int(cur[x]) + pr) & 0xFF
    else:
      raise ValueError(f"Invalid PNG filter type {ft}")
    out[y] = recon.astype(np.uint8)
    prev = recon

  if color_type == 2:
    return out.reshape(h, w, 3)
  if color_type == 6:
    return _composite_rgba_on_white(out.reshape(h, w, 4))
  if color_type == 0:
    gray = out.reshape(h, w, 1)
    if trns is not None and len(trns) >= 2:
      key = struct.unpack(">H", trns[:2])[0] & 0xFF
      alpha = np.where(gray == key, np.uint8(0), np.uint8(255))
      rgba = np.concatenate([gray, gray, gray, alpha], axis=-1)
      return _composite_rgba_on_white(rgba)
    return np.repeat(gray, 3, axis=-1)
  if color_type == 4:
    la = out.reshape(h, w, 2)
    rgba = np.stack([la[..., 0], la[..., 0], la[..., 0], la[..., 1]], axis=-1)
    return _composite_rgba_on_white(rgba)
  if plte is None or len(plte) % 3 != 0:
    raise ValueError("PNG indexed image missing PLTE")
  pal = np.frombuffer(plte, dtype=np.uint8).reshape(-1, 3)
  idx = out.reshape(h, w)
  if np.any(idx >= pal.shape[0]):
    raise ValueError("PNG palette index out of range")
  rgb = pal[idx]
  if trns is not None:
    alpha_tbl = np.full(pal.shape[0], 255, dtype=np.uint8)
    t_arr = np.frombuffer(trns[:pal.shape[0]], dtype=np.uint8)
    alpha_tbl[:len(t_arr)] = t_arr
    rgba = np.concatenate([rgb, alpha_tbl[idx][..., None]], axis=-1)
    return _composite_rgba_on_white(rgba)
  return np.ascontiguousarray(rgb, dtype=np.uint8)


def _decode_png_bytes(raw: bytes) -> np.ndarray:
  lib = _get_libpng()
  if lib:
    img = _PngImageStruct()
    img.version = 1
    if not lib.png_image_begin_read_from_memory(ctypes.byref(img), raw, len(raw)):
      msg = img.message.decode("utf-8", "replace")
      lib.png_image_free(ctypes.byref(img))
      raise ValueError(f"Malformed PNG: {msg}")
    w, h = int(img.width), int(img.height)
    if w == 0 or h == 0 or w * h > MAX_IMAGE_PIXELS:
      lib.png_image_free(ctypes.byref(img))
      raise ValueError(f"Unsupported PNG dimensions: {w}x{h}")
    has_alpha = bool(img.format & 1)
    img.format = 3 if has_alpha else 2  # PNG_FORMAT_RGBA : PNG_FORMAT_RGB
    ch = 4 if has_alpha else 3
    buf = np.empty((h, w, ch), dtype=np.uint8)
    if not lib.png_image_finish_read(ctypes.byref(img), None, buf.ctypes.data, 0, None):
      msg = img.message.decode("utf-8", "replace")
      lib.png_image_free(ctypes.byref(img))
      raise ValueError(f"Malformed PNG pixel data: {msg}")
    lib.png_image_free(ctypes.byref(img))
    return _composite_rgba_on_white(buf) if has_alpha else buf
  return _decode_png_pure_python(raw)


def _parse_jpeg_exif_orientation(raw: bytes) -> int:
  """Read TIFF EXIF orientation tag (0x0112) from JPEG APP1 segment if present."""
  if len(raw) < 4 or raw[:2] != b"\xff\xd8":
    return 1
  pos = 2
  n = len(raw)
  while pos + 4 <= n:
    if raw[pos] != 0xFF:
      break
    while pos < n and raw[pos] == 0xFF:
      pos += 1
    if pos >= n:
      break
    marker = raw[pos]
    pos += 1
    if marker in (0xD8, 0xD9, 0xDA):  # SOI, EOI, SOS
      break
    if 0xD0 <= marker <= 0xD7 or marker == 0x01:
      continue
    if pos + 2 > n:
      break
    seg_len = struct.unpack(">H", raw[pos:pos + 2])[0]
    if seg_len < 2 or pos + seg_len > n:
      break
    if marker == 0xE1 and seg_len >= 16 and raw[pos + 2:pos + 8] == b"Exif\x00\x00":
      tiff = raw[pos + 8:pos + seg_len]
      if len(tiff) >= 8:
        bo = "<" if tiff[:2] == b"II" else (">" if tiff[:2] == b"MM" else "")
        if bo:
          magic, ifd_off = struct.unpack(bo + "HI", tiff[2:8])
          if magic == 42 and ifd_off + 2 <= len(tiff):
            n_entries = struct.unpack(bo + "H", tiff[ifd_off:ifd_off + 2])[0]
            epos = ifd_off + 2
            for _ in range(n_entries):
              if epos + 12 > len(tiff):
                break
              tag, typ, cnt, val_b = struct.unpack(bo + "HHI4s", tiff[epos:epos + 12])
              if tag == 0x0112 and typ == 3 and cnt == 1:
                return int(struct.unpack(bo + "H", val_b[:2])[0])
              epos += 12
      break
    pos += seg_len
  return 1


def _apply_exif_orientation(arr: np.ndarray, orientation: int) -> np.ndarray:
  if orientation == 2:
    return np.ascontiguousarray(arr[:, ::-1])
  if orientation == 3:
    return np.ascontiguousarray(arr[::-1, ::-1])
  if orientation == 4:
    return np.ascontiguousarray(arr[::-1, :])
  if orientation == 5:
    return np.ascontiguousarray(arr.transpose(1, 0, 2))
  if orientation == 6:
    return np.ascontiguousarray(np.rot90(arr, k=3))
  if orientation == 7:
    return np.ascontiguousarray(np.rot90(arr, k=1)[:, ::-1])
  if orientation == 8:
    return np.ascontiguousarray(np.rot90(arr, k=1))
  return arr


def _decode_jpeg_bytes(raw: bytes) -> np.ndarray:
  shim = _get_jpeg_shim()
  out_ptr = ctypes.c_void_p()
  w = ctypes.c_int()
  h = ctypes.c_int()
  c = ctypes.c_int()
  err = ctypes.create_string_buffer(256)
  rc = shim.qwen4_decode_jpeg(
    raw, len(raw), MAX_IMAGE_PIXELS,
    ctypes.byref(out_ptr), ctypes.byref(w), ctypes.byref(h), ctypes.byref(c),
    err, 256,
  )
  if rc != 0 or not out_ptr.value:
    raise ValueError(f"Malformed JPEG: {err.value.decode('utf-8', 'replace')}")
  try:
    nbytes = int(w.value) * int(h.value) * int(c.value)
    buf = (ctypes.c_ubyte * nbytes).from_address(out_ptr.value)
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(int(h.value), int(w.value), int(c.value)).copy()
  finally:
    shim.qwen4_free_buf(out_ptr)
  if arr.shape[2] == 4:
    cmyk = arr.astype(np.int32)
    k = cmyk[..., 3:4]
    arr = np.ascontiguousarray((cmyk[..., :3] * k + 127) // 255, dtype=np.uint8)
  orient = _parse_jpeg_exif_orientation(raw)
  return _apply_exif_orientation(arr, orient)


def _decode_webp_bytes(raw: bytes) -> np.ndarray:
  lib = _get_libwebp()
  if not lib:
    raise ValueError("WebP decoding unavailable (libwebp.so.7 not found)")
  w = ctypes.c_int()
  h = ctypes.c_int()
  if not lib.WebPGetInfo(raw, len(raw), ctypes.byref(w), ctypes.byref(h)):
    raise ValueError("Malformed WebP header")
  if w.value <= 0 or h.value <= 0 or w.value * h.value > MAX_IMAGE_PIXELS:
    raise ValueError(f"Unsupported WebP dimensions: {w.value}x{h.value}")
  ptr = lib.WebPDecodeRGBA(raw, len(raw), ctypes.byref(w), ctypes.byref(h))
  if not ptr:
    raise ValueError("Malformed WebP image data")
  try:
    nbytes = int(w.value) * int(h.value) * 4
    buf = (ctypes.c_ubyte * nbytes).from_address(ptr)
    rgba = np.frombuffer(buf, dtype=np.uint8).reshape(int(h.value), int(w.value), 4).copy()
  finally:
    lib.WebPFree(ptr)
  return _composite_rgba_on_white(rgba)


def _decode_bmp_bytes(raw: bytes) -> np.ndarray:
  if len(raw) < 54 or raw[:2] != b"BM":
    raise ValueError("Invalid BMP header")
  data_off = struct.unpack_from("<I", raw, 10)[0]
  dib_sz = struct.unpack_from("<I", raw, 14)[0]
  if dib_sz < 40 or 14 + dib_sz > len(raw):
    raise ValueError("Unsupported BMP DIB header")
  w, h = struct.unpack_from("<ii", raw, 18)
  planes, bpp, comp = struct.unpack_from("<HHI", raw, 26)
  if planes != 1 or comp != 0 or bpp not in (24, 32) or w <= 0 or h == 0:
    raise ValueError(f"Unsupported BMP format: {w}x{h} bpp={bpp} comp={comp}")
  top_down = h < 0
  ah = abs(h)
  if w * ah > MAX_IMAGE_PIXELS:
    raise ValueError(f"BMP dimensions too large: {w}x{ah}")
  ch = bpp // 8
  row_stride = ((w * ch + 3) // 4) * 4
  need = data_off + row_stride * ah
  if need > len(raw):
    raise ValueError("Truncated BMP pixel data")
  rows = np.frombuffer(raw, dtype=np.uint8, count=row_stride * ah, offset=data_off).reshape(ah, row_stride)
  px = rows[:, :w * ch].reshape(ah, w, ch)
  if not top_down:
    px = px[::-1]
  rgb = px[..., :3][..., ::-1]  # BGR(A) -> RGB
  if ch == 4:
    rgba = np.concatenate([rgb, px[..., 3:4]], axis=-1)
    return _composite_rgba_on_white(rgba)
  return np.ascontiguousarray(rgb, dtype=np.uint8)


def _decode_ppm_bytes(raw: bytes) -> np.ndarray:
  pos = 0
  n = len(raw)

  def _next_tok() -> bytes:
    nonlocal pos
    while pos < n:
      b = raw[pos:pos + 1]
      if b in b" \t\r\n":
        pos += 1
      elif b == b"#":
        while pos < n and raw[pos:pos + 1] != b"\n":
          pos += 1
      else:
        break
    start = pos
    while pos < n and raw[pos:pos + 1] not in b" \t\r\n":
      pos += 1
    return raw[start:pos]

  magic = _next_tok()
  if magic not in (b"P5", b"P6"):
    raise ValueError(f"Unsupported Netpbm magic: {magic!r}")
  w = int(_next_tok())
  h = int(_next_tok())
  maxv = int(_next_tok())
  if w <= 0 or h <= 0 or maxv != 255 or w * h > MAX_IMAGE_PIXELS or pos >= n:
    raise ValueError("Unsupported PPM/PGM geometry or depth")
  pos += 1  # single whitespace separator
  ch = 1 if magic == b"P5" else 3
  need = w * h * ch
  if pos + need > n:
    raise ValueError("Truncated PPM/PGM data")
  arr = np.frombuffer(raw, dtype=np.uint8, count=need, offset=pos).reshape(h, w, ch)
  if ch == 1:
    return np.repeat(arr, 3, axis=-1)
  return np.ascontiguousarray(arr, dtype=np.uint8)


def decode_image_bytes(raw: bytes) -> np.ndarray:
  """Decode raw encoded image bytes (PNG/JPEG/WebP/BMP/PPM) into contiguous `(H, W, 3)` uint8 RGB."""
  if not isinstance(raw, (bytes, bytearray, memoryview)):
    raise ValueError(f"Expected image bytes, got {type(raw).__name__}")
  raw_b = bytes(raw)
  if len(raw_b) < 8:
    raise ValueError("Empty or truncated image bytes")
  if len(raw_b) > MAX_IMAGE_BYTES:
    raise ValueError(f"Image exceeds max size ({len(raw_b)} > {MAX_IMAGE_BYTES} bytes)")

  if _PILImage is not None:
    import io
    try:
      with _PILImage.open(io.BytesIO(raw_b)) as im:
        if im.width <= 0 or im.height <= 0 or im.width * im.height > MAX_IMAGE_PIXELS:
          raise ValueError(f"Image dimensions exceed limit: {im.width}x{im.height}")
        if _PILImageOps is not None:
          im = _PILImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
          rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
          return _composite_rgba_on_white(rgba)
        return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
    except ValueError:
      raise
    except Exception as e:
      raise ValueError(f"Malformed image: {e}") from e

  if raw_b.startswith(b"\x89PNG\r\n\x1a\n"):
    return _decode_png_bytes(raw_b)
  if raw_b[:2] == b"\xff\xd8":
    return _decode_jpeg_bytes(raw_b)
  if len(raw_b) >= 12 and raw_b[:4] == b"RIFF" and raw_b[8:12] == b"WEBP":
    return _decode_webp_bytes(raw_b)
  if raw_b[:2] == b"BM":
    return _decode_bmp_bytes(raw_b)
  if raw_b[:2] in (b"P5", b"P6"):
    return _decode_ppm_bytes(raw_b)
  raise ValueError("Unsupported or unrecognized image format (expected PNG, JPEG, WebP, BMP, or PPM)")


def _decode_base64_payload(b64_text: str) -> bytes:
  cleaned = "".join(b64_text.split())
  if not cleaned:
    raise ValueError("Empty base64 image payload")
  if (len(cleaned) * 3) // 4 > MAX_IMAGE_BYTES + 4:
    raise ValueError(f"Base64 image payload exceeds {MAX_IMAGE_BYTES} byte limit")
  try:
    raw = base64.b64decode(cleaned, validate=True)
  except Exception as e:
    raise ValueError(f"Malformed base64 image payload: {e}") from e
  if len(raw) > MAX_IMAGE_BYTES:
    raise ValueError(f"Decoded image exceeds {MAX_IMAGE_BYTES} byte limit")
  return raw


def load_image_rgb(
  source: Any,
  *,
  allow_local_paths: bool = True,
  is_raw_base64: bool = False,
  timeout_s: float = IMAGE_FETCH_TIMEOUT_S,
) -> np.ndarray:
  """Load an image reference (PIL/ndarray/bytes/data-URI/http(s)/file/path) to `(H, W, 3)` uint8 RGB."""
  if _PILImage is not None and isinstance(source, _PILImage.Image):
    im = _PILImageOps.exif_transpose(source) if _PILImageOps is not None else source
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
      return _composite_rgba_on_white(np.asarray(im.convert("RGBA"), dtype=np.uint8))
    return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))

  if isinstance(source, np.ndarray):
    arr = source
    if arr.ndim != 3 or arr.shape[2] not in (3, 4) or arr.dtype != np.uint8:
      raise ValueError(f"Expected (H, W, 3|4) uint8 ndarray, got shape={arr.shape} dtype={arr.dtype}")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[0] * arr.shape[1] > MAX_IMAGE_PIXELS:
      raise ValueError(f"Invalid image shape: {arr.shape}")
    return _composite_rgba_on_white(arr) if arr.shape[2] == 4 else np.ascontiguousarray(arr, dtype=np.uint8)

  if isinstance(source, (bytes, bytearray, memoryview)):
    return decode_image_bytes(bytes(source))

  if isinstance(source, Path):
    if not allow_local_paths:
      raise ValueError("Local filesystem image paths are disabled")
    if not source.is_file():
      raise ValueError(f"Image file not found: {source}")
    if source.stat().st_size > MAX_IMAGE_BYTES:
      raise ValueError(f"Image file exceeds {MAX_IMAGE_BYTES} byte limit")
    return decode_image_bytes(source.read_bytes())

  if not isinstance(source, str) or not source.strip():
    raise ValueError("Image reference must be a non-empty URL, data URI, or path")

  s = source.strip()
  if s.startswith("data:"):
    comma = s.find(",")
    if comma < 0:
      raise ValueError("Malformed data URI: missing comma")
    meta = s[5:comma].lower()
    if not meta.startswith("image/") or ";base64" not in meta:
      raise ValueError(f"Unsupported image data URI header: {s[:comma]!r}")
    return decode_image_bytes(_decode_base64_payload(s[comma + 1:]))

  if is_raw_base64 and "://" not in s and not s.startswith(("/", "./", "../")):
    return decode_image_bytes(_decode_base64_payload(s))

  parsed = urlparse(s)
  scheme = parsed.scheme.lower()
  if scheme in ("http", "https"):
    req = Request(s, headers={"User-Agent": "qwen4-35b-a3b-dgx-spark-tinygrad/0.1"})
    try:
      with urlopen(req, timeout=float(timeout_s)) as resp:
        data = resp.read(MAX_IMAGE_BYTES + 1)
    except Exception as e:
      raise ValueError(f"Failed to fetch image URL: {e}") from e
    if len(data) > MAX_IMAGE_BYTES:
      raise ValueError(f"Fetched image exceeds {MAX_IMAGE_BYTES} byte limit")
    return decode_image_bytes(data)

  if scheme == "file":
    if not allow_local_paths:
      raise ValueError("file:// image URLs are disabled")
    if parsed.netloc not in ("", "localhost"):
      raise ValueError(f"Unsupported file:// host: {parsed.netloc!r}")
    p = Path(unquote(parsed.path))
    if not p.is_file():
      raise ValueError(f"Image file not found: {p}")
    if p.stat().st_size > MAX_IMAGE_BYTES:
      raise ValueError(f"Image file exceeds {MAX_IMAGE_BYTES} byte limit")
    return decode_image_bytes(p.read_bytes())

  if scheme != "":
    raise ValueError(f"Unsupported image URL scheme: {scheme!r}")

  if not allow_local_paths:
    raise ValueError("Local filesystem image paths are disabled")
  p = Path(s)
  if not p.is_file():
    raise ValueError(f"Image file not found: {p}")
  if p.stat().st_size > MAX_IMAGE_BYTES:
    raise ValueError(f"Image file exceeds {MAX_IMAGE_BYTES} byte limit")
  return decode_image_bytes(p.read_bytes())


def extract_visuals_from_messages(
  messages: list[dict[str, Any]],
  *,
  normalize_fn: Any = None,
  preserve_thinking: bool = True,
) -> tuple[list[tuple[Any, bool]], list[Any]]:
  """Extract `(ref, is_raw_base64)` image entries and video entries in exact encoder order.

  Matches `Qwen4VLProcessor._collect_visuals` priority order and validates malformed parts.
  """
  norm_msgs = normalize_fn(messages, preserve_thinking=preserve_thinking) if normalize_fn is not None else messages
  images: list[tuple[Any, bool]] = []
  videos: list[Any] = []
  for msg in norm_msgs:
    if not isinstance(msg, dict):
      raise ValueError("Each message must be an object")
    content = msg.get("content")
    if not isinstance(content, list):
      continue
    for part in content:
      if isinstance(part, str):
        continue
      if not isinstance(part, dict):
        raise ValueError(f"Content part must be a string or object, got {type(part).__name__}")
      ptype = part.get("type")
      if ptype == "image":
        chosen_key = next((k for k in _IMAGE_KEYS if k in part and part[k] is not None), None)
        if chosen_key is None:
          raise ValueError("Malformed 'image' content part: expected one of image/url/path/base64")
        images.append((part[chosen_key], chosen_key == "base64"))
      elif ptype == "image_url":
        info = part.get("image_url")
        ref = info.get("url") if isinstance(info, dict) else info
        if ref is None or (isinstance(ref, str) and not ref.strip()):
          raise ValueError("Malformed 'image_url' content part: missing 'url'")
        images.append((ref, False))
      elif ptype == "video":
        chosen_key = next((k for k in _VIDEO_KEYS if k in part and part[k] is not None), None)
        if chosen_key is None:
          raise ValueError("Malformed 'video' content part: missing video/url/path")
        videos.append(part[chosen_key])
      elif ptype == "video_url":
        info = part.get("video_url")
        ref = info.get("url") if isinstance(info, dict) else info
        if ref is None:
          raise ValueError("Malformed 'video_url' content part: missing 'url'")
        videos.append(ref)
      elif ptype in ("audio", "audio_url"):
        raise ValueError(f"Unsupported multimodal content type: {ptype!r}")
  return images, videos


@dataclass(frozen=True)
class Qwen4ImageProcessorConfig:
  min_pixels: int = 65536
  max_pixels: int = 16777216
  patch_size: int = 16
  temporal_patch_size: int = 2
  merge_size: int = 2
  image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
  image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)

  @classmethod
  def from_dir(cls, packed_dir: str | Path, vision_cfg: dict[str, Any] | None = None) -> Qwen4ImageProcessorConfig:
    p = Path(packed_dir) / "preprocessor_config.json"
    raw = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    size = raw.get("size", {}) if isinstance(raw.get("size"), dict) else {}
    vc = vision_cfg or {}
    mean = tuple(float(x) for x in raw.get("image_mean", (0.5, 0.5, 0.5)))
    std = tuple(float(x) for x in raw.get("image_std", (0.5, 0.5, 0.5)))
    assert len(mean) == 3 and len(std) == 3
    return cls(
      min_pixels=int(size.get("shortest_edge", raw.get("min_pixels", 65536))),
      max_pixels=int(size.get("longest_edge", raw.get("max_pixels", 16777216))),
      patch_size=int(raw.get("patch_size", vc.get("patch_size", 16))),
      temporal_patch_size=int(raw.get("temporal_patch_size", vc.get("temporal_patch_size", 2))),
      merge_size=int(raw.get("merge_size", vc.get("spatial_merge_size", 2))),
      image_mean=(mean[0], mean[1], mean[2]),
      image_std=(std[0], std[1], std[2]),
    )


def smart_resize(
  height: int,
  width: int,
  factor: int = 32,
  min_pixels: int = 65536,
  max_pixels: int = 16777216,
) -> tuple[int, int]:
  """Exact `Qwen2VLImageProcessor.smart_resize`."""
  if height <= 0 or width <= 0:
    raise ValueError(f"Invalid image dimensions: {height}x{width}")
  if max(height, width) / min(height, width) > 200:
    raise ValueError(
      f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
    )
  h_bar = round(height / factor) * factor
  w_bar = round(width / factor) * factor
  if h_bar * w_bar > max_pixels:
    beta = math.sqrt((height * width) / max_pixels)
    h_bar = max(factor, math.floor(height / beta / factor) * factor)
    w_bar = max(factor, math.floor(width / beta / factor) * factor)
  elif h_bar * w_bar < min_pixels:
    beta = math.sqrt(min_pixels / (height * width))
    h_bar = math.ceil(height * beta / factor) * factor
    w_bar = math.ceil(width * beta / factor) * factor
  return int(h_bar), int(w_bar)


def _bicubic_1d(arr: np.ndarray, axis: int, out_size: int) -> np.ndarray:
  """Separable Catmull-Rom (a=-0.5) antialiased bicubic filter matching PIL/torchvision."""
  in_size = arr.shape[axis]
  if in_size == out_size:
    return arr.astype(np.float32, copy=False)
  scale = in_size / float(out_size)
  fscale = max(1.0, scale)
  support = 2.0 * fscale

  centers = (np.arange(out_size, dtype=np.float64) + 0.5) * scale
  xmin = np.maximum(0, np.floor(centers - support + 0.5).astype(np.int64))
  xmax = np.minimum(in_size, np.floor(centers + support + 0.5).astype(np.int64))
  xmax = np.maximum(xmax, xmin + 1)
  max_k = int(np.max(xmax - xmin))

  offs = np.arange(max_k, dtype=np.int64)[None, :]
  idx = xmin[:, None] + offs
  valid = idx < xmax[:, None]
  x = (idx.astype(np.float64) - centers[:, None] + 0.5) / fscale
  ax = np.abs(x)
  w1 = (1.5 * ax - 2.5) * ax * ax + 1.0
  w2 = ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
  wt = np.where(ax < 1.0, w1, np.where(ax < 2.0, w2, 0.0))
  wt = np.where(valid, wt, 0.0)
  wt /= np.sum(wt, axis=1, keepdims=True)
  wt32 = wt.astype(np.float32)
  idx_c = np.minimum(idx, in_size - 1)

  if axis == 1:
    out = np.zeros((arr.shape[0], out_size, arr.shape[2]), dtype=np.float32)
    for k in range(max_k):
      out += arr[:, idx_c[:, k], :] * wt32[None, :, k:k + 1]
    return out
  out = np.zeros((out_size, arr.shape[1], arr.shape[2]), dtype=np.float32)
  for k in range(max_k):
    out += arr[idx_c[:, k], :, :] * wt32[:, k:k + 1, None]
  return out


def resize_bicubic_rgb(rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
  """Resize `(H, W, 3)` uint8 RGB using antialiased bicubic interpolation."""
  h, w, _ = rgb.shape
  if h == out_h and w == out_w:
    return np.ascontiguousarray(rgb, dtype=np.uint8)
  if _PILImage is not None:
    im = _PILImage.fromarray(rgb, mode="RGB")
    res = im.resize((out_w, out_h), _PILImage.Resampling.BICUBIC)
    return np.ascontiguousarray(np.asarray(res, dtype=np.uint8))
  f = rgb.astype(np.float32)
  if w != out_w:
    f = np.clip(np.round(_bicubic_1d(f, axis=1, out_size=out_w)), 0.0, 255.0)
  if h != out_h:
    f = _bicubic_1d(f, axis=0, out_size=out_h)
  return np.ascontiguousarray(np.clip(np.round(f), 0.0, 255.0), dtype=np.uint8)


def preprocess_images(
  images: list[np.ndarray],
  cfg: Qwen4ImageProcessorConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """Exact `Qwen2VLImageProcessorFast` preprocessing for a list of `(H, W, 3)` uint8 RGB images.

  Returns `(pixel_values, image_grid_thw)` where:
    - `pixel_values`: `(total_patches, C * temporal_patch_size * patch_size * patch_size)` float32
    - `image_grid_thw`: `(len(images), 3)` int64 `[1, grid_h, grid_w]` per image
  """
  if cfg is None:
    cfg = Qwen4ImageProcessorConfig()
  if not images:
    patch_dim = 3 * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size
    return np.zeros((0, patch_dim), dtype=np.float32), np.zeros((0, 3), dtype=np.int64)

  p = cfg.patch_size
  m = cfg.merge_size
  tp = cfg.temporal_patch_size
  factor = p * m
  mean = np.asarray(cfg.image_mean, dtype=np.float32).reshape(1, 3, 1, 1)
  std = np.asarray(cfg.image_std, dtype=np.float32).reshape(1, 3, 1, 1)

  all_patches: list[np.ndarray] = []
  grids: list[list[int]] = []
  for img in images:
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
      raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got shape={img.shape} dtype={img.dtype}")
    h, w, _ = img.shape
    rh, rw = smart_resize(h, w, factor=factor, min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels)
    resized = resize_bicubic_rgb(img, rh, rw)
    # Match ref_image_proc_qwen2vl.py lines 185-210:
    # [1, C, gh/m, m, p, gw/m, m, p] -> permute(0, 2, 5, 3, 6, 1, 4, 7) -> repeat T -> flatten
    x = resized.transpose(2, 0, 1)[None].astype(np.float32) * (1.0 / 255.0)
    x = (x - mean) / std
    gh, gw = rh // p, rw // p
    patches = x.reshape(1, 3, gh // m, m, p, gw // m, m, p)
    patches = patches.transpose(0, 2, 5, 3, 6, 1, 4, 7)
    patches = np.broadcast_to(patches[:, :, :, :, :, :, None, :, :], (1, gh // m, gw // m, m, m, 3, tp, p, p))
    flat = np.ascontiguousarray(patches.reshape(gh * gw, 3 * tp * p * p), dtype=np.float32)
    all_patches.append(flat)
    grids.append([1, gh, gw])

  pixel_values = all_patches[0] if len(all_patches) == 1 else np.concatenate(all_patches, axis=0)
  return np.ascontiguousarray(pixel_values, dtype=np.float32), np.asarray(grids, dtype=np.int64)


def expand_image_pad_ids(
  unexpanded_ids: list[int],
  image_grid_thw: np.ndarray,
  *,
  image_token_id: int = 248056,
  merge_size: int = 2,
) -> tuple[list[int], list[int]]:
  """Expand each placeholder `image_token_id` to `t * h * w // merge_size**2` pads and build `mm_token_type_ids`."""
  n_pads = sum(1 for t in unexpanded_ids if int(t) == image_token_id)
  if n_pads != len(image_grid_thw):
    raise ValueError(
      f"Image count mismatch: got {len(image_grid_thw)} image(s) but {n_pads} <|image_pad|> placeholder(s)"
    )
  merge_unit = merge_size * merge_size
  img_counts = [int(t * h * w // merge_unit) for t, h, w in image_grid_thw.tolist()]
  it = iter(img_counts)
  expanded: list[int] = []
  mm_types: list[int] = []
  for tid in unexpanded_ids:
    ti = int(tid)
    if ti == image_token_id:
      cnt = next(it)
      expanded.extend([image_token_id] * cnt)
      mm_types.extend([1] * cnt)
    else:
      expanded.append(ti)
      mm_types.append(0)
  return expanded, mm_types


def compute_rope_index(
  input_ids: list[int] | np.ndarray,
  mm_token_type_ids: list[int] | np.ndarray,
  image_grid_thw: np.ndarray | None,
  *,
  spatial_merge_size: int = 2,
  start_position: int = 0,
) -> tuple[np.ndarray, int, int]:
  """Exact 3D `Qwen4MoeModel.get_rope_index` (`ref_modeling_qwen4_moe.py:2054-2197`).

  Returns `(position_ids_3xL, next_rope_pos, mrope_delta)`.
  """
  L = len(input_ids)
  mm_list = [int(x) for x in mm_token_type_ids]
  assert len(mm_list) == L
  grid_iter = iter(image_grid_thw.tolist()) if image_grid_thw is not None and len(image_grid_thw) > 0 else iter(())

  cur_pos = int(start_position)
  pos_parts: list[np.ndarray] = []
  for modality, grp in itertools.groupby(enumerate(mm_list), lambda x: x[1]):
    items = list(grp)
    run_len = items[-1][0] - items[0][0] + 1
    if modality == 0:
      t_arr = np.arange(cur_pos, cur_pos + run_len, dtype=np.int64)
      pos_parts.append(np.broadcast_to(t_arr[None, :], (3, run_len)).copy())
      cur_pos += run_len
    elif modality == 1:
      t_g, h_g, w_g = next(grid_iter)
      llm_t = int(t_g)
      llm_h = int(h_g) // spatial_merge_size
      llm_w = int(w_g) // spatial_merge_size
      if llm_t * llm_h * llm_w != run_len:
        raise ValueError(f"Expanded image pad run len {run_len} != grid tokens {llm_t * llm_h * llm_w}")
      pt = np.arange(llm_t, dtype=np.int64) + cur_pos
      ph = np.arange(llm_h, dtype=np.int64) + cur_pos
      pw = np.arange(llm_w, dtype=np.int64) + cur_pos
      tg, hg, wg = np.meshgrid(pt, ph, pw, indexing="ij")
      pos_parts.append(np.stack([tg, hg, wg], axis=0).reshape(3, -1))
      cur_pos += max(int(h_g), int(w_g)) // spatial_merge_size
    else:
      raise ValueError(f"Unsupported modality type in mm_token_type_ids: {modality}")

  position_ids = np.concatenate(pos_parts, axis=1) if pos_parts else np.zeros((3, 0), dtype=np.int64)
  assert position_ids.shape == (3, L)
  next_rope_pos = (int(position_ids.max()) + 1) if L > 0 else int(start_position)
  delta = next_rope_pos - (int(start_position) + L)
  return position_ids, next_rope_pos, delta


def compute_interleaved_mrope_cos_sin(
  position_ids_3xl: np.ndarray,
  *,
  rope_theta: float = 10_000_000.0,
  rope_dim: int = 64,
  mrope_section: tuple[int, int, int] = (11, 11, 10),
) -> tuple[np.ndarray, np.ndarray]:
  """Exact `Qwen4MoeTextRotaryEmbedding` interleaved mRoPE cos/sin (`(L, rope_dim)` float32)."""
  assert position_ids_3xl.ndim == 2 and position_ids_3xl.shape[0] == 3
  assert sum(mrope_section) == rope_dim // 2
  # Use float64 inv_freq to match model_qwen4.py's 1D RoPE table bit-for-bit when T == H == W.
  inv_freq = 1.0 / (float(rope_theta) ** (np.arange(0, rope_dim, 2, dtype=np.float64) / float(rope_dim)))
  freqs = position_ids_3xl[:, :, None].astype(np.float64) * inv_freq[None, None, :]
  cos_3 = np.cos(freqs)
  sin_3 = np.sin(freqs)

  cos_thw = cos_3[0].copy()
  sin_thw = sin_3[0].copy()
  for dim_idx, offset in ((1, 1), (2, 2)):
    length = int(mrope_section[dim_idx]) * 3
    cos_thw[..., offset:length:3] = cos_3[dim_idx, ..., offset:length:3]
    sin_thw[..., offset:length:3] = sin_3[dim_idx, ..., offset:length:3]
  cos_out = np.concatenate([cos_thw, cos_thw], axis=-1).astype(np.float32)
  sin_out = np.concatenate([sin_thw, sin_thw], axis=-1).astype(np.float32)
  return np.ascontiguousarray(cos_out), np.ascontiguousarray(sin_out)


# ==============================================================================
# CUDA ViT Kernels (head_dim=72, BF16 Tensor Core Online-Softmax FlashAttention)
# ==============================================================================

_VIT_QKV_ROPE_TMPL = """
#include <cuda_bf16.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    __nv_bfloat16* __restrict__ out_qkv,
    const __nv_bfloat16* __restrict__ in_qkv,
    const float* __restrict__ cos_t,
    const float* __restrict__ sin_t,
    const int* __restrict__ cu_seqlens) {{
  constexpr int H = {H};
  constexpr int D = {D};
  constexpr int HALF = D / 2;
  constexpr int NUM_IMGS = {NUM_IMGS};
  int n_tok = cu_seqlens[NUM_IMGS];
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int tok = tid / (H * HALF);
  if (tok >= n_tok) return;
  int rem = tid - tok * (H * HALF);
  int h = rem / HALF;
  int d = rem - h * HALF;

  float c0 = cos_t[(unsigned long long)tok * D + d];
  float s0 = sin_t[(unsigned long long)tok * D + d];
  float c1 = cos_t[(unsigned long long)tok * D + d + HALF];
  float s1 = sin_t[(unsigned long long)tok * D + d + HALF];

  unsigned long long base = (unsigned long long)tok * (3 * H * D);
  #pragma unroll
  for (int qk = 0; qk < 2; qk++) {{
    unsigned long long off = base + (unsigned long long)qk * (H * D) + h * D + d;
    float x0 = __bfloat162float(in_qkv[off]);
    float x1 = __bfloat162float(in_qkv[off + HALF]);
    out_qkv[off]        = __float2bfloat16_rn(x0 * c0 - x1 * s0);
    out_qkv[off + HALF] = __float2bfloat16_rn(x1 * c1 + x0 * s1);
  }}
  unsigned long long voff = base + 2ULL * (H * D) + h * D + d;
  out_qkv[voff]        = in_qkv[voff];
  out_qkv[voff + HALF] = in_qkv[voff + HALF];
}}
"""

_VIT_FLASH_ATTN_TMPL = """
#include <cuda_bf16.h>
__device__ __forceinline__ unsigned int q4_vit_pack2(unsigned short lo, unsigned short hi) {{
  return (unsigned int)lo | ((unsigned int)hi << 16);
}}
__device__ __forceinline__ unsigned int q4_vit_f2_to_bf16x2(float a, float b) {{
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const unsigned int*>(&v);
}}
__device__ __forceinline__ void q4_vit_mma_bf16(
    float (&d)[4], unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {{
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%0,%1,%2,%3}};\\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}}

extern "C" __global__ void __launch_bounds__(128) {name}(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ qkv,
    const int* __restrict__ cu_seqlens) {{
  constexpr int H = {H};
  constexpr int D = {D};
  constexpr int D_PAD = {D_PAD};
  constexpr int K_BLOCKS = D_PAD / 16;
  constexpr int D_TILES = D / 8;
  constexpr int BR = 64;
  constexpr int BC = 32;
  constexpr int QKV_TOK_STRIDE = 3 * H * D;
  constexpr int K_OFF = H * D;
  constexpr int V_OFF = 2 * H * D;
  constexpr float SCALE = {SCALE}f;

  int img_idx = blockIdx.z;
  int h = blockIdx.y;
  int seg_start = cu_seqlens[img_idx];
  int seg_end = cu_seqlens[img_idx + 1];
  int seg_len = seg_end - seg_start;
  int q_tile_base = blockIdx.x * BR;
  if (seg_len <= 0 || q_tile_base >= seg_len) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int g = lane >> 2;
  int t = lane & 3;

  unsigned int q_reg[K_BLOCKS][4];
  int q_r0 = q_tile_base + warp * 16 + g;
  int q_r1 = q_r0 + 8;
  const unsigned short* q_base0 = (q_r0 < seg_len)
      ? reinterpret_cast<const unsigned short*>(qkv + (unsigned long long)(seg_start + q_r0) * QKV_TOK_STRIDE + h * D)
      : nullptr;
  const unsigned short* q_base1 = (q_r1 < seg_len)
      ? reinterpret_cast<const unsigned short*>(qkv + (unsigned long long)(seg_start + q_r1) * QKV_TOK_STRIDE + h * D)
      : nullptr;

  #pragma unroll
  for (int kb = 0; kb < K_BLOCKS; kb++) {{
    int c0 = kb * 16 + 2 * t;
    int c2 = kb * 16 + 2 * t + 8;
    q_reg[kb][0] = (q_base0 && c0 < D) ? *reinterpret_cast<const unsigned int*>(q_base0 + c0) : 0u;
    q_reg[kb][1] = (q_base1 && c0 < D) ? *reinterpret_cast<const unsigned int*>(q_base1 + c0) : 0u;
    q_reg[kb][2] = (q_base0 && c2 < D) ? *reinterpret_cast<const unsigned int*>(q_base0 + c2) : 0u;
    q_reg[kb][3] = (q_base1 && c2 < D) ? *reinterpret_cast<const unsigned int*>(q_base1 + c2) : 0u;
  }}

  float o_acc[D_TILES][4];
  #pragma unroll
  for (int d_t = 0; d_t < D_TILES; d_t++) {{
    o_acc[d_t][0] = 0.0f; o_acc[d_t][1] = 0.0f; o_acc[d_t][2] = 0.0f; o_acc[d_t][3] = 0.0f;
  }}
  float m0 = -1e30f, l0 = 0.0f;
  float m1 = -1e30f, l1 = 0.0f;

  __shared__ unsigned short smem_k[BC][D_PAD];
  __shared__ unsigned short smem_v[BC][D_PAD];

  for (int kv_base = 0; kv_base < seg_len; kv_base += BC) {{
    for (int idx = tid; idx < BC * (D / 2); idx += 128) {{
      int kr = idx / (D / 2);
      int kc2 = (idx % (D / 2)) * 2;
      int g_tok = seg_start + kv_base + kr;
      unsigned int kv_pair = 0u, vv_pair = 0u;
      if (kv_base + kr < seg_len) {{
        const unsigned short* k_ptr = reinterpret_cast<const unsigned short*>(
            qkv + (unsigned long long)g_tok * QKV_TOK_STRIDE + K_OFF + h * D + kc2);
        const unsigned short* v_ptr = reinterpret_cast<const unsigned short*>(
            qkv + (unsigned long long)g_tok * QKV_TOK_STRIDE + V_OFF + h * D + kc2);
        kv_pair = *reinterpret_cast<const unsigned int*>(k_ptr);
        vv_pair = *reinterpret_cast<const unsigned int*>(v_ptr);
      }}
      *reinterpret_cast<unsigned int*>(&smem_k[kr][kc2]) = kv_pair;
      *reinterpret_cast<unsigned int*>(&smem_v[kr][kc2]) = vv_pair;
    }}
    __syncthreads();

    float s_tile[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {{
      s_tile[nt][0] = 0.0f; s_tile[nt][1] = 0.0f; s_tile[nt][2] = 0.0f; s_tile[nt][3] = 0.0f;
      int kn = nt * 8 + g;
      #pragma unroll
      for (int kb = 0; kb < K_BLOCKS; kb++) {{
        int c0 = kb * 16 + 2 * t;
        int c2 = kb * 16 + 2 * t + 8;
        unsigned int b0 = (c0 < D) ? *reinterpret_cast<const unsigned int*>(&smem_k[kn][c0]) : 0u;
        unsigned int b1 = (c2 < D) ? *reinterpret_cast<const unsigned int*>(&smem_k[kn][c2]) : 0u;
        q4_vit_mma_bf16(s_tile[nt], q_reg[kb][0], q_reg[kb][1], q_reg[kb][2], q_reg[kb][3], b0, b1);
      }}
      int col0 = kv_base + nt * 8 + 2 * t;
      int col1 = col0 + 1;
      s_tile[nt][0] = (col0 < seg_len) ? (s_tile[nt][0] * SCALE) : -1e30f;
      s_tile[nt][1] = (col1 < seg_len) ? (s_tile[nt][1] * SCALE) : -1e30f;
      s_tile[nt][2] = (col0 < seg_len) ? (s_tile[nt][2] * SCALE) : -1e30f;
      s_tile[nt][3] = (col1 < seg_len) ? (s_tile[nt][3] * SCALE) : -1e30f;
    }}

    float rm0 = fmaxf(fmaxf(s_tile[0][0], s_tile[0][1]), fmaxf(s_tile[1][0], s_tile[1][1]));
    rm0 = fmaxf(rm0, fmaxf(fmaxf(s_tile[2][0], s_tile[2][1]), fmaxf(s_tile[3][0], s_tile[3][1])));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));

    float rm1 = fmaxf(fmaxf(s_tile[0][2], s_tile[0][3]), fmaxf(s_tile[1][2], s_tile[1][3]));
    rm1 = fmaxf(rm1, fmaxf(fmaxf(s_tile[2][2], s_tile[2][3]), fmaxf(s_tile[3][2], s_tile[3][3])));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    float mn0 = fmaxf(m0, rm0);
    float mn1 = fmaxf(m1, rm1);
    float alpha0 = expf(m0 - mn0);
    float alpha1 = expf(m1 - mn1);
    m0 = mn0;
    m1 = mn1;

    float rsum0 = 0.0f, rsum1 = 0.0f;
    unsigned int p_reg[2][4];
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {{
      float p00 = expf(s_tile[nt][0] - mn0);
      float p01 = expf(s_tile[nt][1] - mn0);
      float p10 = expf(s_tile[nt][2] - mn1);
      float p11 = expf(s_tile[nt][3] - mn1);
      rsum0 += p00 + p01;
      rsum1 += p10 + p11;
      int kchunk = nt >> 1;
      int sub = (nt & 1) * 2;
      p_reg[kchunk][sub + 0] = q4_vit_f2_to_bf16x2(p00, p01);
      p_reg[kchunk][sub + 1] = q4_vit_f2_to_bf16x2(p10, p11);
    }}
    rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
    rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
    rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
    rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
    l0 = l0 * alpha0 + rsum0;
    l1 = l1 * alpha1 + rsum1;

    #pragma unroll
    for (int d_t = 0; d_t < D_TILES; d_t++) {{
      o_acc[d_t][0] *= alpha0; o_acc[d_t][1] *= alpha0;
      o_acc[d_t][2] *= alpha1; o_acc[d_t][3] *= alpha1;
      int vd = d_t * 8 + g;
      #pragma unroll
      for (int kchunk = 0; kchunk < 2; kchunk++) {{
        int r_k = kchunk * 16 + 2 * t;
        unsigned int vb0 = q4_vit_pack2(smem_v[r_k][vd], smem_v[r_k + 1][vd]);
        unsigned int vb1 = q4_vit_pack2(smem_v[r_k + 8][vd], smem_v[r_k + 9][vd]);
        q4_vit_mma_bf16(o_acc[d_t], p_reg[kchunk][0], p_reg[kchunk][1], p_reg[kchunk][2], p_reg[kchunk][3], vb0, vb1);
      }}
    }}
    __syncthreads();
  }}

  float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  unsigned short* out_base0 = (q_r0 < seg_len)
      ? reinterpret_cast<unsigned short*>(out + (unsigned long long)(seg_start + q_r0) * (H * D) + h * D)
      : nullptr;
  unsigned short* out_base1 = (q_r1 < seg_len)
      ? reinterpret_cast<unsigned short*>(out + (unsigned long long)(seg_start + q_r1) * (H * D) + h * D)
      : nullptr;
  #pragma unroll
  for (int d_t = 0; d_t < D_TILES; d_t++) {{
    int dc = d_t * 8 + 2 * t;
    if (out_base0) *reinterpret_cast<unsigned int*>(out_base0 + dc) = q4_vit_f2_to_bf16x2(o_acc[d_t][0] * inv_l0, o_acc[d_t][1] * inv_l0);
    if (out_base1) *reinterpret_cast<unsigned int*>(out_base1 + dc) = q4_vit_f2_to_bf16x2(o_acc[d_t][2] * inv_l1, o_acc[d_t][3] * inv_l1);
  }}
}}
"""


def build_vit_qkv_rope_src(num_heads: int, head_dim: int, num_imgs: int) -> tuple[str, str]:
  name = f"q4_vit_qkv_rope_{num_heads}_{head_dim}_n{num_imgs}"
  src = _VIT_QKV_ROPE_TMPL.format(name=name, H=int(num_heads), D=int(head_dim), NUM_IMGS=int(num_imgs))
  return name, src


def build_vit_flash_attn_src(num_heads: int, head_dim: int) -> tuple[str, str]:
  assert head_dim % 8 == 0
  d_pad = ((head_dim + 15) // 16) * 16
  if d_pad == head_dim:
    d_pad += 8  # pad shared row stride for bank-conflict avoidance while K_BLOCKS = (head_dim+15)//16
  # Keep D_PAD multiple of 16 for K_BLOCKS
  d_pad_16 = ((head_dim + 15) // 16) * 16
  name = f"q4_vit_flash_attn_{num_heads}_{head_dim}"
  scale = 1.0 / math.sqrt(float(head_dim))
  src = _VIT_FLASH_ATTN_TMPL.format(
    name=name,
    H=int(num_heads),
    D=int(head_dim),
    D_PAD=int(d_pad_16),
    SCALE=repr(float(scale)),
  )
  return name, src


def get_vision_kernel_sources() -> dict[str, str]:
  return {
    "vit_qkv_rope_16x72": build_vit_qkv_rope_src(16, 72, 1)[1],
    "vit_flash_attn_16x72": build_vit_flash_attn_src(16, 72)[1],
  }


def cuda_vit_rope_and_flash_attn(
  qkv_bf16: Tensor,
  cos_f32: Tensor,
  sin_f32: Tensor,
  cu_seqlens_i32: Tensor,
  *,
  n_tok: int,
  num_imgs: int,
  max_seg_len: int,
  num_heads: int,
  head_dim: int,
) -> Tensor:
  dev = qkv_bf16.device
  assert isinstance(dev, str) and dev.startswith("CUDA")
  r_name, r_src = build_vit_qkv_rope_src(num_heads, head_dim, num_imgs)
  fa_name, fa_src = build_vit_flash_attn_src(num_heads, head_dim)
  r_lib = _compile_cuda(dev, r_name, r_src)
  fa_lib = _compile_cuda(dev, fa_name, fa_src)

  qkv_c = _as_contig(qkv_bf16, dtypes.bfloat16)
  cos_c = _as_contig(cos_f32, dtypes.float32)
  sin_c = _as_contig(sin_f32, dtypes.float32)
  cu_c = _as_contig(cu_seqlens_i32, dtypes.int32)

  half = head_dim // 2
  g_rope = (n_tok * num_heads * half + 255) // 256
  qkv_rot = Tensor.empty((n_tok, 3, num_heads, head_dim), dtype=dtypes.bfloat16, device=dev)
  est_r = Estimates(ops=n_tok * num_heads * head_dim * 4, mem=n_tok * 3 * num_heads * head_dim * 4)

  def r_fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(max(1, g_rope), "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=r_name, estimates=est_r))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=r_src), UOp(Ops.BINARY, arg=r_lib)))

  qkv_rot = qkv_rot.custom_kernel(qkv_c, cos_c, sin_c, cu_c, fxn=r_fxn)[0]

  g0_fa = (max(1, max_seg_len) + 63) // 64
  out = Tensor.empty((n_tok, num_heads, head_dim), dtype=dtypes.bfloat16, device=dev)
  est_fa = Estimates(ops=n_tok * num_heads * max_seg_len * head_dim * 4, mem=n_tok * num_heads * head_dim * 8)

  def fa_fxn(*uops: UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0_fa, "gidx0")
    gidx1 = UOp.special(num_heads, "gidx1")
    gidx2 = UOp.special(num_imgs, "gidx2")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=fa_name, estimates=est_fa))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=fa_src), UOp(Ops.BINARY, arg=fa_lib)))

  return out.custom_kernel(qkv_rot, cu_c, fxn=fa_fxn)[0]


# ==============================================================================
# Pure TinyGrad Qwen4MoeVisionModel
# ==============================================================================

@dataclass(frozen=True)
class Qwen4VisionConfig:
  depth: int = 27
  hidden_size: int = 1152
  intermediate_size: int = 4304
  num_heads: int = 16
  patch_size: int = 16
  spatial_merge_size: int = 2
  temporal_patch_size: int = 2
  in_channels: int = 3
  num_position_embeddings: int = 2304
  out_hidden_size: int = 2048
  hidden_act: str = "gelu_pytorch_tanh"
  layer_norm_eps: float = 1e-6
  rope_theta: float = 10000.0

  @property
  def head_dim(self) -> int:
    return self.hidden_size // self.num_heads

  @property
  def num_grid_per_side(self) -> int:
    side = int(round(math.sqrt(self.num_position_embeddings)))
    assert side * side == self.num_position_embeddings
    return side

  @classmethod
  def from_hf_config(cls, cfg: dict[str, Any]) -> Qwen4VisionConfig:
    vc = cfg.get("vision_config", cfg)
    rp = vc.get("rope_parameters", {})
    return cls(
      depth=int(vc.get("depth", 27)),
      hidden_size=int(vc.get("hidden_size", 1152)),
      intermediate_size=int(vc.get("intermediate_size", 4304)),
      num_heads=int(vc.get("num_heads", 16)),
      patch_size=int(vc.get("patch_size", 16)),
      spatial_merge_size=int(vc.get("spatial_merge_size", 2)),
      temporal_patch_size=int(vc.get("temporal_patch_size", 2)),
      in_channels=int(vc.get("in_channels", 3)),
      num_position_embeddings=int(vc.get("num_position_embeddings", 2304)),
      out_hidden_size=int(vc.get("out_hidden_size", 2048)),
      hidden_act=str(vc.get("hidden_act", "gelu_pytorch_tanh")),
      layer_norm_eps=float(vc.get("layer_norm_eps", 1e-6)),
      rope_theta=float(rp.get("rope_theta", vc.get("rope_theta", 10000.0))),
    )


@dataclass
class VisionBlockWeights:
  norm1_w: Tensor
  norm1_b: Tensor
  qkv_w_t: Tensor
  qkv_b: Tensor
  proj_w_t: Tensor
  proj_b: Tensor
  norm2_w: Tensor
  norm2_b: Tensor
  fc1_w_t: Tensor
  fc1_b: Tensor
  fc2_w_t: Tensor
  fc2_b: Tensor


def _layernorm_f32(x: Tensor, w_f32: Tensor, b_f32: Tensor, eps: float) -> Tensor:
  xf = x.cast(dtypes.float32) if x.dtype != dtypes.float32 else x
  mean = xf.mean(axis=-1, keepdim=True)
  diff = xf - mean
  var = (diff * diff).mean(axis=-1, keepdim=True)
  return diff * (var + eps).rsqrt() * w_f32 + b_f32


def _gelu_tanh_f32(x: Tensor) -> Tensor:
  xf = x.cast(dtypes.float32) if x.dtype != dtypes.float32 else x
  c = math.sqrt(2.0 / math.pi)
  inner = c * (xf + 0.044715 * (xf * xf * xf))
  return 0.5 * xf * (1.0 + inner.tanh())


def _gelu_erf_f32(x: Tensor) -> Tensor:
  xf = x.cast(dtypes.float32) if x.dtype != dtypes.float32 else x
  inv_sqrt2 = 1.0 / math.sqrt(2.0)
  return 0.5 * xf * (1.0 + (xf * inv_sqrt2).erf())


def _linear_bf16_to_f32(x: Tensor, w_t_bf16: Tensor, b_f32: Tensor) -> Tensor:
  xb = x.cast(dtypes.bfloat16) if x.dtype != dtypes.bfloat16 else x
  bf = b_f32.cast(dtypes.float32) if b_f32.dtype != dtypes.float32 else b_f32
  return xb.matmul(w_t_bf16, dtype=dtypes.float32) + bf


def _vision_pos_embed_indices_and_weights(
  grid_thw: np.ndarray,
  num_grid_per_side: int,
  spatial_merge_size: int,
) -> tuple[np.ndarray, np.ndarray]:
  """Exact `get_vision_interpolation_indices_and_weights` (`mode='bilinear'`, `align_corners=True`)."""
  side = int(num_grid_per_side)
  merge = int(spatial_merge_size)
  counts = (grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).astype(np.int64)
  total = int(counts.sum())
  heights = np.repeat(grid_thw[:, 1].astype(np.int64), counts)
  widths = np.repeat(grid_thw[:, 2].astype(np.int64), counts)
  starts_per_img = np.zeros(len(counts), dtype=np.int64)
  if len(counts) > 1:
    starts_per_img[1:] = np.cumsum(counts[:-1])
  starts = np.repeat(starts_per_img, counts)

  within = (np.arange(total, dtype=np.int64) - starts) % (heights * widths)
  blocks_w = widths // merge
  in_col = within % merge
  in_row = (within // merge) % merge
  block_col = (within // (merge * merge)) % blocks_w
  block_row = within // (merge * merge * blocks_w)
  row = (block_row * merge + in_row).astype(np.float32)
  col = (block_col * merge + in_col).astype(np.float32)

  def _axis_taps(idx_f: np.ndarray, sz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    src = idx_f * float(side - 1) / np.maximum(sz - 1, 1).astype(np.float32)
    fl = np.floor(src)
    offs = np.array([[0, 1]], dtype=np.int64)
    taps = np.clip(fl.astype(np.int64)[:, None] + offs, 0, side - 1)
    dist = np.abs(src[:, None] - fl[:, None] - offs.astype(np.float32))
    wts = np.clip(1.0 - dist, 0.0, None).astype(np.float32)
    return taps, wts

  ht, hw = _axis_taps(row, heights)
  wt, ww = _axis_taps(col, widths)
  indices = (ht[:, :, None] * side + wt[:, None, :]).reshape(total, 4)
  weights = (hw[:, :, None] * ww[:, None, :]).reshape(total, 4)
  return indices, weights


def _vision_rotary_cos_sin(
  grid_thw: np.ndarray,
  spatial_merge_size: int,
  head_dim: int,
  rope_theta: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
  """Exact `get_vision_position_ids` + `Qwen4MoeVisionRotaryEmbedding`."""
  merge = int(spatial_merge_size)
  pos_parts: list[np.ndarray] = []
  for t_g, h_g, w_g in grid_thw.tolist():
    t_i, h_i, w_i = int(t_g), int(h_g), int(w_g)
    hg, wg = np.meshgrid(np.arange(h_i, dtype=np.int64), np.arange(w_i, dtype=np.int64), indexing="ij")
    h_blk = hg.reshape(h_i // merge, merge, w_i // merge, merge).transpose(0, 2, 1, 3).reshape(-1)
    w_blk = wg.reshape(h_i // merge, merge, w_i // merge, merge).transpose(0, 2, 1, 3).reshape(-1)
    hw = np.stack([h_blk, w_blk], axis=-1)
    if t_i > 1:
      hw = np.tile(hw, (t_i, 1))
    pos_parts.append(hw)
  pos_ids = np.concatenate(pos_parts, axis=0) if pos_parts else np.zeros((0, 2), dtype=np.int64)

  spatial_dim = head_dim // 2
  inv_freq = 1.0 / (float(rope_theta) ** (np.arange(0, spatial_dim, 2, dtype=np.float32) / float(spatial_dim)))
  freqs = pos_ids[:, :, None].astype(np.float32) * inv_freq[None, None, :]
  cos_f = np.cos(freqs).reshape(pos_ids.shape[0], spatial_dim)
  sin_f = np.sin(freqs).reshape(pos_ids.shape[0], spatial_dim)
  cos_out = np.concatenate([cos_f, cos_f], axis=-1).astype(np.float32)
  sin_out = np.concatenate([sin_f, sin_f], axis=-1).astype(np.float32)
  return np.ascontiguousarray(cos_out), np.ascontiguousarray(sin_out)


class Qwen4VisionModel:
  """Pure TinyGrad implementation of `Qwen4MoeVisionModel`."""

  def __init__(
    self,
    cfg: Qwen4VisionConfig,
    proc_cfg: Qwen4ImageProcessorConfig,
    *,
    patch_proj_w_t: Tensor,
    patch_proj_b: Tensor,
    pos_embed_f32: np.ndarray,
    blocks: list[VisionBlockWeights],
    merger_norm_w: Tensor,
    merger_norm_b: Tensor,
    merger_fc1_w_t: Tensor,
    merger_fc1_b: Tensor,
    merger_fc2_w_t: Tensor,
    merger_fc2_b: Tensor,
    device: str = "CUDA",
  ):
    self.cfg = cfg
    self.proc_cfg = proc_cfg
    self.device = device
    self.patch_proj_w_t = patch_proj_w_t
    self.patch_proj_b = patch_proj_b
    self.pos_embed_f32 = pos_embed_f32
    self.blocks = blocks
    self.merger_norm_w = merger_norm_w
    self.merger_norm_b = merger_norm_b
    self.merger_fc1_w_t = merger_fc1_w_t
    self.merger_fc1_b = merger_fc1_b
    self.merger_fc2_w_t = merger_fc2_w_t
    self.merger_fc2_b = merger_fc2_b

  @classmethod
  def from_packed_dir(cls, packed_dir: str | Path, *, device: str = "CUDA") -> Qwen4VisionModel:
    root = Path(packed_dir)
    raw_cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    vcfg = Qwen4VisionConfig.from_hf_config(raw_cfg)
    pcfg = Qwen4ImageProcessorConfig.from_dir(root, raw_cfg.get("vision_config"))
    vis_path = root / "visual.safetensors"
    if not vis_path.is_file():
      raise FileNotFoundError(f"Vision weights not found: {vis_path}")

    r = SafetensorsReader(vis_path)
    try:
      def _bf16_arr(name: str) -> np.ndarray:
        m = r.meta(name)
        dt = m["dtype"]
        shape = tuple(int(x) for x in m["shape"])
        raw = r.read_bytes(name)
        if dt == "BF16":
          return np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
        f32 = np.frombuffer(raw, dtype=np.float32).reshape(shape).astype(np.float32)
        u32 = f32.view(np.uint32)
        return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)

      def _bf16(name: str) -> Tensor:
        u16 = _bf16_arr(name)
        return Tensor(u16, dtype=dtypes.uint16, device=device).bitcast(dtypes.bfloat16).realize()

      def _bf16_wt(name: str, reshape_2d: tuple[int, int] | None = None) -> Tensor:
        u16 = _bf16_arr(name)
        if reshape_2d is not None:
          u16 = u16.reshape(reshape_2d)
        u16_t = np.ascontiguousarray(u16.T)
        return Tensor(u16_t, dtype=dtypes.uint16, device=device).bitcast(dtypes.bfloat16).realize()

      def _f32(name: str) -> Tensor:
        return Tensor(r.read_f32(name), dtype=dtypes.float32, device=device).realize()

      patch_in = vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size
      patch_proj_w_t = _bf16_wt("model.visual.patch_embed.proj.weight", (vcfg.hidden_size, patch_in))
      patch_proj_b = _f32("model.visual.patch_embed.proj.bias")
      pos_embed_f32 = r.read_f32("model.visual.pos_embed.weight").astype(np.float32, copy=False)

      blocks: list[VisionBlockWeights] = []
      for i in range(vcfg.depth):
        p = f"model.visual.blocks.{i}"
        blocks.append(VisionBlockWeights(
          norm1_w=_f32(f"{p}.norm1.weight"),
          norm1_b=_f32(f"{p}.norm1.bias"),
          qkv_w_t=_bf16_wt(f"{p}.attn.qkv.weight"),
          qkv_b=_f32(f"{p}.attn.qkv.bias"),
          proj_w_t=_bf16_wt(f"{p}.attn.proj.weight"),
          proj_b=_f32(f"{p}.attn.proj.bias"),
          norm2_w=_f32(f"{p}.norm2.weight"),
          norm2_b=_f32(f"{p}.norm2.bias"),
          fc1_w_t=_bf16_wt(f"{p}.mlp.linear_fc1.weight"),
          fc1_b=_f32(f"{p}.mlp.linear_fc1.bias"),
          fc2_w_t=_bf16_wt(f"{p}.mlp.linear_fc2.weight"),
          fc2_b=_f32(f"{p}.mlp.linear_fc2.bias"),
        ))

      merger_norm_w = _f32("model.visual.merger.norm.weight")
      merger_norm_b = _f32("model.visual.merger.norm.bias")
      merger_fc1_w_t = _bf16_wt("model.visual.merger.linear_fc1.weight")
      merger_fc1_b = _f32("model.visual.merger.linear_fc1.bias")
      merger_fc2_w_t = _bf16_wt("model.visual.merger.linear_fc2.weight")
      merger_fc2_b = _f32("model.visual.merger.linear_fc2.bias")
    finally:
      drop_file_cache(vis_path)

    return cls(
      vcfg,
      pcfg,
      patch_proj_w_t=patch_proj_w_t,
      patch_proj_b=patch_proj_b,
      pos_embed_f32=pos_embed_f32,
      blocks=blocks,
      merger_norm_w=merger_norm_w,
      merger_norm_b=merger_norm_b,
      merger_fc1_w_t=merger_fc1_w_t,
      merger_fc1_b=merger_fc1_b,
      merger_fc2_w_t=merger_fc2_w_t,
      merger_fc2_b=merger_fc2_b,
      device=device,
    )

  def _attn_fallback(
    self,
    qkv_in: Tensor,
    cos_np: np.ndarray,
    sin_np: np.ndarray,
    cu_seqlens: list[int],
  ) -> Tensor:
    """Reference TinyGrad attention fallback for CPU or non-CUDA-kernel shapes."""
    cfg = self.cfg
    n_tok = int(qkv_in.shape[0])
    h_n = cfg.num_heads
    hd = cfg.head_dim
    half = hd // 2
    qkv_4d = qkv_in.reshape(n_tok, 3, h_n, hd).cast(dtypes.float32)
    q = qkv_4d[:, 0]
    k = qkv_4d[:, 1]
    v = qkv_4d[:, 2]

    cos_t = Tensor(cos_np[:, None, :], dtype=dtypes.float32, device=self.device)
    sin_t = Tensor(sin_np[:, None, :], dtype=dtypes.float32, device=self.device)
    q_rot = q * cos_t + Tensor.cat(-q[..., half:], q[..., :half], dim=-1) * sin_t
    k_rot = k * cos_t + Tensor.cat(-k[..., half:], k[..., :half], dim=-1) * sin_t

    parts: list[Tensor] = []
    for a, b in zip(cu_seqlens[:-1], cu_seqlens[1:]):
      qh = q_rot[a:b].transpose(0, 1).unsqueeze(0)
      kh = k_rot[a:b].transpose(0, 1).unsqueeze(0)
      vh = v[a:b].transpose(0, 1).unsqueeze(0)
      out_seg = qh.scaled_dot_product_attention(kh, vh, is_causal=False)
      parts.append(out_seg.squeeze(0).transpose(0, 1))
    out = parts[0] if len(parts) == 1 else Tensor.cat(*parts, dim=0)
    return out.reshape(n_tok, cfg.hidden_size)

  def forward(self, pixel_values: np.ndarray, image_grid_thw: np.ndarray) -> Tensor:
    """Run full 27-layer `Qwen4MoeVisionModel` + `PatchMerger`.

    Returns `(total_merged_tokens, out_hidden_size)` `float32` Tensor on `self.device`.
    """
    cfg = self.cfg
    if len(image_grid_thw) == 0 or len(pixel_values) == 0:
      return Tensor.zeros((0, cfg.out_hidden_size), dtype=dtypes.float32, device=self.device).realize()

    n_tok = int(pixel_values.shape[0])
    # 1. PatchEmbed (BF16 Tensor Core matmul -> FP32 residual stream)
    pv_t = Tensor(np.ascontiguousarray(pixel_values, dtype=np.float32), dtype=dtypes.float32, device=self.device)
    x = _linear_bf16_to_f32(pv_t, self.patch_proj_w_t, self.patch_proj_b)

    # 2. Interpolated PosEmbed (`align_corners=True`, block-major order)
    idx_pos, wt_pos = _vision_pos_embed_indices_and_weights(
      image_grid_thw, cfg.num_grid_per_side, cfg.spatial_merge_size
    )
    pos_acc = self.pos_embed_f32[idx_pos[:, 0]] * wt_pos[:, 0:1]
    for tap_i in (1, 2, 3):
      pos_acc += self.pos_embed_f32[idx_pos[:, tap_i]] * wt_pos[:, tap_i:tap_i + 1]
    x = (x + Tensor(pos_acc, dtype=dtypes.float32, device=self.device)).realize()

    # 3. Axial 2D RoPE cos/sin & cu_seqlens
    cos_np, sin_np = _vision_rotary_cos_sin(
      image_grid_thw, cfg.spatial_merge_size, cfg.head_dim, rope_theta=cfg.rope_theta
    )
    frame_lens: list[int] = []
    for t_g, h_g, w_g in image_grid_thw.tolist():
      for _ in range(int(t_g)):
        frame_lens.append(int(h_g) * int(w_g))
    cu_seqlens = [0]
    for fl in frame_lens:
      cu_seqlens.append(cu_seqlens[-1] + fl)
    assert cu_seqlens[-1] == n_tok

    use_cuda_fa = (
      isinstance(self.device, str)
      and self.device.startswith("CUDA")
      and (cfg.head_dim % 8 == 0)
    )
    if use_cuda_fa:
      cos_t = Tensor(cos_np, dtype=dtypes.float32, device=self.device).realize()
      sin_t = Tensor(sin_np, dtype=dtypes.float32, device=self.device).realize()
      cu_t = Tensor(np.asarray(cu_seqlens, dtype=np.int32), dtype=dtypes.int32, device=self.device).realize()
      max_seg_len = max(frame_lens)
      num_imgs = len(frame_lens)

    # 4. 27 ViT Transformer blocks (FP32 residual stream + BF16 TC projections)
    eps = cfg.layer_norm_eps
    for bi, blk in enumerate(self.blocks):
      h1 = _layernorm_f32(x, blk.norm1_w, blk.norm1_b, eps)
      qkv = _linear_bf16_to_f32(h1, blk.qkv_w_t, blk.qkv_b)
      if use_cuda_fa:
        attn_out = cuda_vit_rope_and_flash_attn(
          qkv.cast(dtypes.bfloat16).reshape(n_tok, 3, cfg.num_heads, cfg.head_dim),
          cos_t,
          sin_t,
          cu_t,
          n_tok=n_tok,
          num_imgs=num_imgs,
          max_seg_len=max_seg_len,
          num_heads=cfg.num_heads,
          head_dim=cfg.head_dim,
        ).reshape(n_tok, cfg.hidden_size).cast(dtypes.float32)
      else:
        attn_out = self._attn_fallback(qkv, cos_np, sin_np, cu_seqlens)
      x = x + _linear_bf16_to_f32(attn_out, blk.proj_w_t, blk.proj_b)

      h2 = _layernorm_f32(x, blk.norm2_w, blk.norm2_b, eps)
      fc1 = _linear_bf16_to_f32(h2, blk.fc1_w_t, blk.fc1_b)
      act = _gelu_tanh_f32(fc1)
      x = x + _linear_bf16_to_f32(act, blk.fc2_w_t, blk.fc2_b)
      if (bi + 1) % 9 == 0:
        x = x.realize()

    # 5. PatchMerger (`use_postshuffle_norm=False`, exact erf GELU)
    merge_dim = cfg.hidden_size * (cfg.spatial_merge_size ** 2)
    m = _layernorm_f32(x, self.merger_norm_w, self.merger_norm_b, eps)
    m = m.reshape(-1, merge_dim)
    m = _linear_bf16_to_f32(m, self.merger_fc1_w_t, self.merger_fc1_b)
    m = _gelu_erf_f32(m)
    out = _linear_bf16_to_f32(m, self.merger_fc2_w_t, self.merger_fc2_b).realize()
    return out

  def __call__(self, pixel_values: np.ndarray, image_grid_thw: np.ndarray) -> Tensor:
    return self.forward(pixel_values, image_grid_thw)
