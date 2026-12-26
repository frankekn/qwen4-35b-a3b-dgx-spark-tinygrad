"""spark_walk.py: the main calculations in the article, runnable on a laptop.

Standard library only, no GPU. Measured values are copied from, or averaged from,
docs/BENCHMARKS.md in github.com/frankekn/qwen4-35b-a3b-dgx-spark-tinygrad.
Everything else is computed here. These are teaching versions, not the engine's kernels.
"""
import random
import struct


# 1. A read takes bytes / bandwidth
def read_ms(n_bytes, gb_per_s):
    return n_bytes / (gb_per_s * 1e9) * 1e3


# 2. Lossless 12-bit bf16: 8 bits sign + mantissa, 4-bit exponent offset
def pack_tile(tile):
    exps = [(w >> 7) & 0xFF for w in tile]
    base = min(exps)
    if max(exps) - base > 15:
        return None, tile                       # outlier tile: keep it raw
    return base, [((w >> 8) & 0x80 | w & 0x7F, e - base) for w, e in zip(tile, exps)]


def unpack_tile(base, body):
    if base is None:
        return body
    return [(sm & 0x80) << 8 | (base + d) << 7 | sm & 0x7F for sm, d in body]


def to_bf16(x):
    return struct.unpack(">H", struct.pack(">f", x)[:2])[0]


# 3. The same numbers added in a different order
def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def sum_f32(xs, lanes):
    part = [0.0] * lanes
    for i, x in enumerate(xs):
        part[i % lanes] = f32(part[i % lanes] + x)
    total = 0.0
    for p in part:
        total = f32(total + p)
    return total


# 4. Speculative decoding
def tokens_per_second(accepted, step_ms):
    return (accepted + 1) / step_ms * 1e3


def pick(probs, rng):
    return rng.choices(range(len(probs)), probs)[0]


def verify(p, q, guess, rng):
    """Keep a guess drawn from q so that the output is distributed as p."""
    if rng.random() < min(1.0, p[guess] / q[guess]):
        return guess
    return pick([max(a - b, 0.0) for a, b in zip(p, q)], rng)


def verify_shortcut(p, q, guess, rng):
    """Looks harmless: on a miss, sample from p again instead of from what is left."""
    if rng.random() < min(1.0, p[guess] / q[guess]):
        return guess
    return pick(p, rng)


def distance(rule, p, q, n, rng):
    counts = [0] * len(p)
    for _ in range(n):
        counts[rule(p, q, pick(q, rng), rng)] += 1
    return sum(abs(c / n - a) for c, a in zip(counts, p)) / 2


if __name__ == "__main__":
    rng = random.Random(0)

    print("1. output layer, 248,320 x 2,048")
    bf16 = 248_320 * 2_048 * 2
    print(f"   16-bit {read_ms(bf16, 230.3):.2f} ms   12-bit {read_ms(bf16 * 12 / 16, 230.3):.2f} ms   measured 3.26 ms")

    print("2. lossless packing, 2,000 synthetic 8x8 tiles")
    raw = 0
    for n in range(2_000):
        tile = [to_bf16(rng.gauss(0, 0.02)) for _ in range(64)]
        if n % 100 == 0:
            tile[0] = to_bf16(1e-9)             # force some outliers
        base, body = pack_tile(tile)
        raw += base is None
        assert unpack_tile(base, body) == tile
    print(f"   every bit came back, {raw} of 2,000 tiles stayed raw")

    print("3. summation order, 1,000 random dot products of length 2,048")
    changed = 0
    for _ in range(1_000):
        xs = [f32(rng.gauss(0, 1)) for _ in range(2_048)]
        changed += sum_f32(xs, 24) != sum_f32(xs, 6)
    print(f"   {changed} of 1,000 sums differ between 24 lanes and 6 lanes")

    print("4. tokens per second from measured averages")
    for k, acc, ms, seen in ((2, 1.374, 27.5, 85.78), (5, 1.618, 40.2, 63.25)):
        print(f"   guess {k}: {tokens_per_second(acc, ms):.1f} estimated, {seen} measured")

    print("5. does the check keep the model's distribution? 400,000 draws")
    p, q = [0.50, 0.30, 0.15, 0.05], [0.25, 0.25, 0.25, 0.25]
    for name, rule in (("correct", verify), ("shortcut", verify_shortcut)):
        print(f"   {name:<9}{distance(rule, p, q, 400_000, rng):.4f}")
