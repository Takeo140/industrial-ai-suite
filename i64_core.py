"""共通の離散 64-bit 符号付き整数 (int64) 演算コア。

すべての産業用 AI モジュールで浮動小数点 (float) を使わず、
ビット完全一致・オーバーフロー安全な整数演算を行うための基盤。
"""

from __future__ import annotations

I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
SHIFT = 10
SCALE = 1 << SHIFT  # 1024 (1.0 を 1024 として表現)


def i64(value: int) -> int:
    """値を 64-bit 符号付き整数範囲に飽和クランプする。"""
    if value > I64_MAX:
        return I64_MAX
    if value < I64_MIN:
        return I64_MIN
    return int(value)


def i64_mul_scale(a: int, b: int) -> int:
    """(a * b) >> SHIFT を int64 範囲で計算。"""
    return i64((a * b) >> SHIFT)


def isqrt_i64(n: int) -> int:
    """非負整数の整数平方根 (math.isqrt 互換)。"""
    if n <= 0:
        return 0
    x = n
    y = (x + 1) >> 1
    while y < x:
        x = y
        y = (x + n // x) >> 1
    return x
