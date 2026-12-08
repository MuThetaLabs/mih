#!/usr/bin/env python3
"""TQT-sub4 decode spec in pure Python (independent of the C++ core): window extraction from the circular bit
stream, the c2 and g4 codes, exact binary16 / binary32 arithmetic (one binary64 operation, then one rounding: exact for
+ - * of binary32 / binary16 operands), the lane-order un-rotation of TQT-c2.  CPU only, stdlib only."""
import struct

M32 = 0xFFFFFFFF
S1 = (0xE46A0359, 0x42F85949, 0xA4C63BBB, 0x49F250A9)
_F = struct.Struct("<f")
_E = struct.Struct("<e")


def f32(x):
    return _F.unpack(_F.pack(x))[0]


def f16_value(h):
    return _E.unpack(struct.pack("<H", h))[0]


def f16_bits(x):
    return struct.unpack("<H", _E.pack(x))[0]


C_F32 = f32(0.08838834764831845)


def mix(v, kv):
    L = 10 + kv
    w = v & ((1 << L) - 1)                     # the spec masks explicitly (the device relies on the multiply)
    x = ((w * 0x9E3779B1 + 0x7F4A7C15) << (32 - L)) & M32
    y = ((x << 16) | (x >> 16)) & M32
    z = (y * 0x2C1B3C6D + 0x9E3779B9) & M32
    z2 = (z * 0x297A2D39 + 0x7F4A7C15) & M32
    return z, z2


def window_values(v, kv, code):
    z, z2 = mix(v, kv)
    if code == "c2":
        h1, h2 = (z & 0x8FFF8FFF) ^ 0x3B603B60, (z2 & 0x8FFF8FFF) ^ 0x3B603B60
        lo = f16_bits(f16_value(h1 & 0xFFFF) + f16_value(h2 & 0xFFFF))
        hi = f16_bits(f16_value(h1 >> 16) + f16_value(h2 >> 16))
        return f16_value(lo), f16_value(hi)
    a = sum(z.to_bytes(4, "little")) - 510
    b = sum(z2.to_bytes(4, "little")) - 510
    return a / 128.0, b / 128.0                # exact


def decode_block(B, scale, kv, code, rot=True):
    """B: 8 kv bytes; -> 128 binary32 values (Python floats) in element order."""
    nbits = 64 * kv
    stream = int.from_bytes(bytes(B[:8 * kv]), "little")
    stream2 = stream | (stream << nbits)       # circular: windows may wrap past the end
    s = f16_value(scale)
    L = 10 + kv
    r = []
    for p in range(64):
        w = (stream2 >> (kv * p)) & ((1 << L) - 1)
        a, b = window_values(w, kv, code)
        r += [f32(a * s), f32(b * s)]
    if not rot:
        return r
    v = []
    for l in range(32):
        x0, x1, x2, x3 = r[4 * l:4 * l + 4]
        a0, a1, a2, a3 = f32(x0 + x1), f32(x0 - x1), f32(x2 + x3), f32(x2 - x3)
        v.append([f32(a0 + a2), f32(a1 + a3), f32(a0 - a2), f32(a1 - a3)])
    for m in range(5):
        v = [[f32(v[l ^ (1 << m)][j] - v[l][j]) if (l >> m) & 1 else f32(v[l][j] + v[l ^ (1 << m)][j])
              for j in range(4)] for l in range(32)]
    out = []
    for l in range(32):
        for j in range(4):
            i = 4 * l + j
            t = f32(v[l][j] * C_F32)
            out.append(-t if (S1[i >> 5] >> (i & 31)) & 1 else t)
    return out
