"""01. 予知保全（異常検知）AI — 離散 64-bit 整数版

正常データのみでモーター・軸受センサー（振動・温度・電流）の
平均・標準偏差を学習し、オンラインのZスコア合成（正規化距離）で
故障予兆をリアルタイム検知する。
"""

from __future__ import annotations

import random
from typing import List, Tuple

from i64_core import i64, isqrt_i64


class PredictiveMaintenanceAI:
    def __init__(self, threshold_z_milli: int = 3200) -> None:
        # 3200 = 3.2σ 相当 (1σ = 1000)
        self.threshold_z_milli = i64(threshold_z_milli)
        self.means: List[int] = []
        self.stds: List[int] = []

    def fit(self, normal_samples: List[List[int]]) -> None:
        n = len(normal_samples)
        dims = len(normal_samples[0])
        self.means = [i64(sum(row[d] for row in normal_samples) // n) for d in range(dims)]
        self.stds = []
        for d in range(dims):
            m = self.means[d]
            var = i64(sum((row[d] - m) * (row[d] - m) for row in normal_samples) // n)
            std = max(1, isqrt_i64(var))
            self.stds.append(std)

    def anomaly_score_milli(self, sample: List[int]) -> int:
        # 各センサーの |x - mean| / std * 1000 の L2 ノルム近似
        sq_sum = 0
        for x, m, s in zip(sample, self.means, self.stds):
            z = i64((abs(x - m) * 1000) // s)
            sq_sum = i64(sq_sum + z * z)
        return isqrt_i64(sq_sum)

    def is_anomaly(self, sample: List[int]) -> Tuple[bool, int]:
        score = self.anomaly_score_milli(sample)
        return score >= self.threshold_z_milli, score


def run_demo() -> str:
    rng = random.Random(101)
    # 単位: 振動[um/s], 温度[m℃], 電流[mA]
    normal = [
        [i64(1200 + rng.randint(-120, 120)), i64(48000 + rng.randint(-800, 800)), i64(5400 + rng.randint(-150, 150))]
        for _ in range(200)
    ]
    ai = PredictiveMaintenanceAI(threshold_z_milli=3200)
    ai.fit(normal)

    # 評価: 正常 50 件 + 異常予兆 20 件 (軸受摩耗・過熱・過電流)
    tests = [
        ([i64(1200 + rng.randint(-120, 120)), i64(48000 + rng.randint(-800, 800)), i64(5400 + rng.randint(-150, 150))], False)
        for _ in range(50)
    ] + [
        ([i64(1650 + rng.randint(-80, 180)), i64(51500 + rng.randint(-300, 1200)), i64(6050 + rng.randint(-100, 300))], True)
        for _ in range(20)
    ]

    tp = fp = fn = 0
    for sample, expected in tests:
        pred, _ = ai.is_anomaly(sample)
        if pred and expected:
            tp += 1
        elif pred and not expected:
            fp += 1
        elif not pred and expected:
            fn += 1

    return f"[01 予知保全 AI] 異常検知率: {tp}/20 | 誤報: {fp}/50 | 見逃し: {fn}/20"


if __name__ == "__main__":
    print(run_demo())
