"""
基地局自律最適化 AI システム (離散型 64-bit 整数 / 固定小数点版)

特徴:
  - 制御ループ・トラフィック予測・報酬・Qテーブル・遅延計算をすべて
    64-bit 符号付き整数 (int64: -2^63 〜 2^63 - 1) の離散演算で実行
  - 浮動小数点 (float) に依存せず、異なるハードウェア (ARM/x86/DSP/FPGA) でも
    ビット完全一致の再現性を確保
  - Python 標準ライブラリのみで動作

単位 (固定スケール):
  - トラフィック容量 / 需要 : kbps (1 Mbps = 1,000 kbps)
  - 消費電力                : W (整数)
  - 遅延                    : us (1 ms = 1,000 us)
  - 比率 / 学習係数         : 1/1024 刻みの固定小数点 (SCALE = 1024, シフト 10bit)
  - 累積電力量              : mWh (15分 = 1/4時間 -> 250 * W = mWh)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# 0. 64-bit 符号付き整数 (int64) ユーティリティ
# ---------------------------------------------------------------------------
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
SHIFT = 10
SCALE = 1 << SHIFT  # 1024 (1.0 を 1024 として離散表現)


def i64(value: int) -> int:
    """値を 64-bit 符号付き整数範囲に飽和クランプする。"""
    if value > I64_MAX:
        return I64_MAX
    if value < I64_MIN:
        return I64_MIN
    return int(value)


def i64_mul_scale(a: int, b: int) -> int:
    """(a * b) // SCALE を int64 範囲で計算 (整数右シフト相当)。"""
    return i64((a * b) >> SHIFT)


# ---------------------------------------------------------------------------
# 1. 離散 64-bit 制御アクション定義
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CellAction:
    name: str
    capacity_kbps: int   # 提供容量 (kbps)
    power_watt: int      # 消費電力 (W)
    offload_q10: int     # 隣接セルへ逃がせる比率 (0..1024 = 0%..100%)


ACTIONS: List[CellAction] = [
    CellAction("DEEP_SLEEP", capacity_kbps=10_000,  power_watt=80,  offload_q10=0),    # 0%
    CellAction("ECO_LOW",    capacity_kbps=60_000,  power_watt=220, offload_q10=102),  # 約10%
    CellAction("BALANCED",   capacity_kbps=140_000, power_watt=420, offload_q10=154),  # 約15%
    CellAction("HIGH_BOOST", capacity_kbps=240_000, power_watt=720, offload_q10=205),  # 約20%
    CellAction("OFFLOAD",    capacity_kbps=130_000, power_watt=400, offload_q10=358),  # 約35%
]


# ---------------------------------------------------------------------------
# 2. 離散 64-bit 周期テーブル (sin の代わり: 24時間を96ステップに量子化)
#    値域: 0..1024 (0.0 .. 1.0)
# ---------------------------------------------------------------------------
SEASONAL_LUT_96: Tuple[int, ...] = tuple(
    # 96点 (15分刻み) の離散ピーク曲線 (三角波近似 + 平滑化、完全整数)
    # idx=32 (08:00) 付近が谷、idx=80 (20:00) 付近が山になる整数テーブル
    int(
        min(
            SCALE,
            max(
                0,
                (
                    # 0..47 -> 0..1024, 48..95 -> 1024..0 の滑らかな二次曲線近似
                    ((t * (96 - t) * SCALE) // (48 * 48))
                ),
            ),
        )
    )
    for t in range(96)
)


def lookup_seasonal_q10(step: int, phase_steps: int) -> int:
    """位相シフト付きで周期テーブルを参照 (0..1024)。"""
    idx = (step + phase_steps) % 96
    return SEASONAL_LUT_96[idx]


# ---------------------------------------------------------------------------
# 3. 離散 64-bit トラフィック予測器
# ---------------------------------------------------------------------------
class TrafficPredictorI64:
    """直近の負荷と傾きから次ステップの需要 (kbps) を int64 で先読み。"""

    def __init__(self, alpha_q10: int = 666) -> None:  # 約 0.65
        self.alpha_q10 = i64(alpha_q10)
        self.one_minus_alpha_q10 = i64(SCALE - alpha_q10)
        self.last_estimate_kbps: int = i64(50_000)

    def update_and_predict(self, observed_kbps: int, prev_kbps: int) -> int:
        trend = i64(observed_kbps - prev_kbps)
        smoothed = i64(
            i64_mul_scale(self.alpha_q10, observed_kbps)
            + i64_mul_scale(self.one_minus_alpha_q10, self.last_estimate_kbps)
        )
        # 0.35 ≒ 358 / 1024
        pred = i64(smoothed + i64_mul_scale(358, trend))
        self.last_estimate_kbps = max(0, pred)
        return self.last_estimate_kbps


# ---------------------------------------------------------------------------
# 4. 離散 64-bit 基地局クラスタ環境シミュレータ (24時間 / 15分刻み = 96ステップ)
# ---------------------------------------------------------------------------
class BaseStationEnvI64:
    def __init__(self, num_cells: int = 3, steps_per_day: int = 96, seed: int = 42) -> None:
        self.num_cells = num_cells
        self.steps_per_day = steps_per_day
        self.rng = random.Random(seed)
        self.step_idx = 0
        # 1時間 = 4ステップ。位相シフト (例: 繁華街, オフィス街, 住宅街)
        self.phase_steps = [0, -14, 18]
        self.base_loads_kbps = [110_000, 95_000, 80_000]

    def reset(self) -> List[int]:
        self.step_idx = 0
        return self._generate_demands(self.step_idx)

    def _generate_demands(self, step: int) -> List[int]:
        demands: List[int] = []
        for i in range(self.num_cells):
            seasonal_q10 = lookup_seasonal_q10(step, self.phase_steps[i])
            # 0.18 + 1.35 * seasonal ≒ (184 + (1382 * seasonal_q10 >> 10)) / 1024
            factor_q10 = i64(184 + i64_mul_scale(1382, seasonal_q10))
            burst_kbps = self.rng.randint(-18_000, 18_000)
            # 約 4% の確率でイベント・急増スパイク
            spike_kbps = self.rng.randint(45_000, 90_000) if self.rng.randrange(100) < 4 else 0
            load_kbps = i64(i64_mul_scale(self.base_loads_kbps[i], factor_q10) + burst_kbps + spike_kbps)
            demands.append(max(5_000, load_kbps))
        return demands

    def evaluate_step(
        self, demands_kbps: List[int], action_indices: List[int]
    ) -> Tuple[List[int], List[int], List[bool], List[int]]:
        """
        完全 int64 演算で (報酬, 消費電力[W], SLA違反, 遅延[us]) を算出。
        """
        actions = [ACTIONS[idx] for idx in action_indices]

        effective_loads = list(demands_kbps)
        spare_caps = [i64(max(0, a.capacity_kbps - d)) for a, d in zip(actions, demands_kbps)]

        # オフロードによる負荷再配分
        for i, act in enumerate(actions):
            if act.offload_q10 <= 0:
                continue
            threshold = i64((act.capacity_kbps * 3) >> 2)  # 75%
            excess = i64(max(0, effective_loads[i] - threshold))
            if excess <= 0:
                continue
            want_offload = i64(min(excess, i64_mul_scale(demands_kbps[i], act.offload_q10)))
            neighbors = [j for j in range(self.num_cells) if j != i]
            best_j = max(neighbors, key=lambda j: spare_caps[j])
            # 空き容量の 85% (≒ 870 / 1024) まで逃がす
            moved = i64(min(want_offload, i64_mul_scale(spare_caps[best_j], 870)))
            effective_loads[i] = i64(effective_loads[i] - moved)
            effective_loads[best_j] = i64(effective_loads[best_j] + moved)
            spare_caps[best_j] = i64(spare_caps[best_j] - moved)

        rewards: List[int] = []
        powers: List[int] = []
        sla_violations: List[bool] = []
        latencies_us: List[int] = []

        for load, act in zip(effective_loads, actions):
            # 利用率 (0..1024+ の固定小数点)
            util_q10 = i64((load << SHIFT) // max(1, act.capacity_kbps))
            if util_q10 >= SCALE:
                over = i64(util_q10 - SCALE)
                latency_us = i64(120_000 + ((over * 180_000) >> SHIFT))
                violation = True
            else:
                denom = i64((SCALE - util_q10) + 154)  # +0.15
                latency_us = i64(8_000 + (18_000 * util_q10) // denom)
                violation = latency_us > 55_000  # 55 ms

            # 報酬スケール: すべて int64 整数 (1.0 = 1000 相当のコスト単位)
            power_cost = i64(act.power_watt * 10)  # 420W -> 4200
            latency_cost = i64((latency_us * 120) // 1000)  # 0.12 * ms * 1000
            penalty = 30_000 if violation else 0
            over_cap_penalty = i64(max(0, load - act.capacity_kbps) // 2)
            reward = i64(-(power_cost + latency_cost + penalty + over_cap_penalty))

            rewards.append(reward)
            powers.append(act.power_watt)
            sla_violations.append(violation)
            latencies_us.append(latency_us)

        return rewards, powers, sla_violations, latencies_us

    def step(self) -> Tuple[List[int], bool]:
        self.step_idx += 1
        done = self.step_idx >= self.steps_per_day
        return self._generate_demands(self.step_idx), done


# ---------------------------------------------------------------------------
# 5. 離散 64-bit 安全ガードレール
# ---------------------------------------------------------------------------
def apply_safety_guardrail_i64(
    predicted_kbps: List[int], chosen_actions: List[int]
) -> List[int]:
    """
    バースト変動に備え、予測需要の 1.35 倍 (1382 / 1024) の容量ヘッドルームを
    整数演算のみで確保し、全セル同時スリープを防ぐ。
    """
    safe_actions = list(chosen_actions)
    for i, (pred, act_idx) in enumerate(zip(predicted_kbps, safe_actions)):
        required_kbps = i64_mul_scale(pred, 1382)
        if ACTIONS[act_idx].capacity_kbps < required_kbps:
            candidates = [
                idx for idx, a in enumerate(ACTIONS) if a.capacity_kbps >= required_kbps
            ]
            safe_actions[i] = min(candidates, key=lambda idx: ACTIONS[idx].power_watt) if candidates else 3

    if all(ACTIONS[idx].name == "DEEP_SLEEP" for idx in safe_actions):
        busiest = max(range(len(predicted_kbps)), key=lambda i: predicted_kbps[i])
        safe_actions[busiest] = 1  # ECO_LOW を最低限維持

    return safe_actions


# ---------------------------------------------------------------------------
# 6. 離散 64-bit Q学習エージェント
# ---------------------------------------------------------------------------
class CellQLearningAgentI64:
    """Q値・学習率 alpha・割引率 gamma・探索率 epsilon をすべて整数演算で管理。"""

    def __init__(
        self,
        alpha_q10: int = 205,    # 約 0.20
        gamma_q10: int = 870,    # 約 0.85
        epsilon_permille: int = 250,  # 250 / 1000 = 25%
        seed: int = 0,
    ) -> None:
        self.alpha_q10 = i64(alpha_q10)
        self.gamma_q10 = i64(gamma_q10)
        self.epsilon_permille = i64(epsilon_permille)
        self.rng = random.Random(seed)
        self.q_table: Dict[Tuple[int, int], List[int]] = {}

    @staticmethod
    def discretize_state(predicted_kbps: int, neighbor_spare_kbps: int) -> Tuple[int, int]:
        if predicted_kbps < 12_000:
            d_bin = 0
        elif predicted_kbps < 55_000:
            d_bin = 1
        elif predicted_kbps < 115_000:
            d_bin = 2
        elif predicted_kbps < 185_000:
            d_bin = 3
        else:
            d_bin = 4
        spare_bin = 1 if neighbor_spare_kbps > 40_000 else 0
        return (d_bin, spare_bin)

    def _ensure_state(self, state: Tuple[int, int]) -> List[int]:
        if state not in self.q_table:
            self.q_table[state] = [0] * len(ACTIONS)
        return self.q_table[state]

    def select_action(self, state: Tuple[int, int], explore: bool = True) -> int:
        q_vals = self._ensure_state(state)
        if explore and self.rng.randrange(1000) < self.epsilon_permille:
            return self.rng.randrange(len(ACTIONS))
        max_q = max(q_vals)
        best = [i for i, q in enumerate(q_vals) if q == max_q]
        return self.rng.choice(best)

    def update(
        self,
        state: Tuple[int, int],
        action: int,
        reward: int,
        next_state: Tuple[int, int],
    ) -> None:
        q_vals = self._ensure_state(state)
        next_q = max(self._ensure_state(next_state))
        td_target = i64(reward + i64_mul_scale(self.gamma_q10, next_q))
        td_error = i64(td_target - q_vals[action])
        q_vals[action] = i64(q_vals[action] + i64_mul_scale(self.alpha_q10, td_error))


# ---------------------------------------------------------------------------
# 7. 学習 & ベースライン比較ベンチマーク (完全 int64 パイプライン)
# ---------------------------------------------------------------------------
def run_benchmark(train_days: int = 120) -> None:
    env = BaseStationEnvI64(num_cells=3, steps_per_day=96, seed=42)
    agents = [CellQLearningAgentI64(seed=i) for i in range(env.num_cells)]
    predictors = [TrafficPredictorI64() for _ in range(env.num_cells)]

    for day in range(train_days):
        demands = env.reset()
        prev_demands = list(demands)
        # 探索率を 300‰ -> 30‰ へ線形減衰 (整数演算)
        eps = max(30, 300 - (270 * day) // train_days)
        for ag in agents:
            ag.epsilon_permille = eps

        done = False
        while not done:
            preds = [
                predictors[i].update_and_predict(demands[i], prev_demands[i])
                for i in range(env.num_cells)
            ]
            states = []
            for i in range(env.num_cells):
                neighbor_spare = max(
                    max(0, 140_000 - preds[j]) for j in range(env.num_cells) if j != i
                )
                states.append(agents[i].discretize_state(preds[i], neighbor_spare))

            raw_actions = [agents[i].select_action(states[i], explore=True) for i in range(env.num_cells)]
            safe_actions = apply_safety_guardrail_i64(preds, raw_actions)
            rewards, _, _, _ = env.evaluate_step(demands, safe_actions)

            next_demands, done = env.step()
            next_preds = [
                predictors[i].update_and_predict(next_demands[i], demands[i])
                for i in range(env.num_cells)
            ]
            next_states = []
            for i in range(env.num_cells):
                neighbor_spare = max(
                    max(0, 140_000 - next_preds[j]) for j in range(env.num_cells) if j != i
                )
                next_states.append(agents[i].discretize_state(next_preds[i], neighbor_spare))

            for i in range(env.num_cells):
                agents[i].update(states[i], safe_actions[i], rewards[i], next_states[i])

            prev_demands = demands
            demands = next_demands

    def eval_policy(use_ai: bool, seed: int = 999) -> Tuple[int, int, int]:
        eval_env = BaseStationEnvI64(num_cells=3, steps_per_day=96, seed=seed)
        eval_preds = [TrafficPredictorI64() for _ in range(eval_env.num_cells)]
        demands = eval_env.reset()
        prev_demands = list(demands)

        total_mwh = 0
        total_violations = 0
        total_samples = 0
        total_latency_us = 0

        done = False
        while not done:
            preds = [
                eval_preds[i].update_and_predict(demands[i], prev_demands[i])
                for i in range(eval_env.num_cells)
            ]
            if use_ai:
                states = []
                for i in range(eval_env.num_cells):
                    neighbor_spare = max(
                        max(0, 140_000 - preds[j]) for j in range(eval_env.num_cells) if j != i
                    )
                    states.append(agents[i].discretize_state(preds[i], neighbor_spare))
                raw_actions = [agents[i].select_action(states[i], explore=False) for i in range(eval_env.num_cells)]
                actions = apply_safety_guardrail_i64(preds, raw_actions)
            else:
                actions = [3] * eval_env.num_cells

            _, powers_w, violations, latencies_us = eval_env.evaluate_step(demands, actions)
            # 1ステップ = 15分 = 0.25時間 -> power_watt * 250 = mWh
            total_mwh = i64(total_mwh + sum(powers_w) * 250)
            total_violations = i64(total_violations + sum(1 for v in violations if v))
            total_latency_us = i64(total_latency_us + sum(latencies_us))
            total_samples = i64(total_samples + len(latencies_us))

            prev_demands = demands
            demands, done = eval_env.step()

        avg_latency_us = i64(total_latency_us // total_samples)
        sla_ok_permille = i64(((total_samples - total_violations) * 1000) // total_samples)
        return total_mwh, avg_latency_us, sla_ok_permille

    base_mwh, base_lat_us, base_sla_pm = eval_policy(use_ai=False)
    ai_mwh, ai_lat_us, ai_sla_pm = eval_policy(use_ai=True)
    saving_permille = i64(((base_mwh - ai_mwh) * 1000) // base_mwh)

    print("=== 離散型 64-bit 基地局自律最適化 AI 評価結果 (24時間 / 3セル / float不使用) ===")
    print(
        f"[従来方式: 常時高出力] 消費電力: {base_mwh // 1000}.{base_mwh % 1000:03d} Wh "
        f"| 平均遅延: {base_lat_us // 1000}.{base_lat_us % 1000:03d} ms "
        f"| SLA遵守率: {base_sla_pm // 10}.{base_sla_pm % 10}%"
    )
    print(
        f"[AI自律最適化 + 安全装置] 消費電力: {ai_mwh // 1000}.{ai_mwh % 1000:03d} Wh "
        f"| 平均遅延: {ai_lat_us // 1000}.{ai_lat_us % 1000:03d} ms "
        f"| SLA遵守率: {ai_sla_pm // 10}.{ai_sla_pm % 10}%"
    )
    print(f"-> 消費電力削減率: {saving_permille // 10}.{saving_permille % 10}%")


if __name__ == "__main__":
    run_benchmark(train_days=120)
