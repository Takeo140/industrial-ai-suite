"""03. 自律制御・最適化 AI (工場空調 / 炉温度制御) — 離散 64-bit 整数版

目標温度帯 (22.0℃〜24.0℃) を維持しつつ、消費電力を最小化するように
離散 Q 学習＋安全ガードレールで出力レベルを自律制御する。
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

from i64_core import i64, i64_mul_scale

# 単位: 温度は m℃ (23,000 = 23.0℃)、電力は W
ACTIONS: List[Tuple[int, int]] = [
    (0, 100),     # IDLE (冷却停止・待機電力のみ)
    (-350, 450),  # COOL_LOW
    (-750, 950),  # COOL_MID
    (-1300, 1800),# COOL_HIGH
]


class HvacControlAI:
    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)
        self.q_table: Dict[int, List[int]] = {}
        self.alpha_q10 = 205   # 0.20
        self.gamma_q10 = 870   # 0.85
        self.epsilon_pm = 250  # 25%

    @staticmethod
    def _state(temp_mc: int) -> int:
        if temp_mc < 22_000:
            return 0
        if temp_mc < 23_000:
            return 1
        if temp_mc < 24_000:
            return 2
        if temp_mc < 25_000:
            return 3
        return 4

    def _ensure(self, s: int) -> List[int]:
        if s not in self.q_table:
            self.q_table[s] = [0] * len(ACTIONS)
        return self.q_table[s]

    def select_action(self, temp_mc: int, explore: bool = True) -> int:
        s = self._state(temp_mc)
        q_vals = self._ensure(s)
        if explore and self.rng.randrange(1000) < self.epsilon_pm:
            act = self.rng.randrange(len(ACTIONS))
        else:
            best_q = max(q_vals)
            act = q_vals.index(best_q)
        # 安全ガードレール: 26.0℃ 超は最大冷却、21.5℃ 未満は強制停止
        if temp_mc >= 26_000:
            return 3
        if temp_mc <= 21_500:
            return 0
        return act

    def update(self, temp_mc: int, action: int, reward: int, next_temp_mc: int) -> None:
        s = self._state(temp_mc)
        ns = self._state(next_temp_mc)
        q_vals = self._ensure(s)
        next_q = max(self._ensure(ns))
        td_target = i64(reward + i64_mul_scale(self.gamma_q10, next_q))
        td_err = i64(td_target - q_vals[action])
        q_vals[action] = i64(q_vals[action] + i64_mul_scale(self.alpha_q10, td_err))


def _step_env(temp_mc: int, action: int, heat_gain_mc: int) -> Tuple[int, int, int, bool]:
    cool_mc, power_w = ACTIONS[action]
    next_temp = i64(temp_mc + heat_gain_mc + cool_mc)
    in_band = 22_000 <= next_temp <= 24_000
    comfort_pen = 0 if in_band else i64(abs(next_temp - 23_000) // 2)
    reward = i64(-(power_w + comfort_pen))
    return next_temp, power_w, reward, in_band


def run_demo() -> str:
    rng = random.Random(303)
    ai = HvacControlAI(seed=303)
    for ep in range(80):
        temp = 23_500
        ai.epsilon_pm = max(30, 280 - (250 * ep) // 80)
        for t in range(96):
            heat = i64(320 + (220 if 24 <= t <= 68 else 0) + rng.randint(-60, 60))
            act = ai.select_action(temp, explore=True)
            next_temp, _, reward, _ = _step_env(temp, act, heat)
            ai.update(temp, act, reward, next_temp)
            temp = next_temp

    # 評価: 常時 COOL_MID vs AI
    def eval_run(use_ai: bool) -> Tuple[int, int]:
        erng = random.Random(909)
        temp = 23_500
        total_w = 0
        ok = 0
        for t in range(96):
            heat = i64(320 + (220 if 24 <= t <= 68 else 0) + erng.randint(-60, 60))
            act = ai.select_action(temp, explore=False) if use_ai else 2
            temp, pw, _, in_band = _step_env(temp, act, heat)
            total_w = i64(total_w + pw)
            if in_band:
                ok += 1
        return total_w, ok

    base_w, _ = eval_run(use_ai=False)
    ai_w, ai_ok = eval_run(use_ai=True)
    saving_pm = i64(((base_w - ai_w) * 1000) // base_w)
    return f"[03 自律制御 AI] 電力削減: {saving_pm // 10}.{saving_pm % 10}% | 適正温度維持: {ai_ok}/96 ステップ"


if __name__ == "__main__":
    print(run_demo())
