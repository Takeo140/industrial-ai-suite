"""04. 生産計画・スケジューリング AI — 離散 64-bit 整数版

多品種少量生産のジョブ順序に対して、
「段取り替え時間 + 納期遅延ペナルティ」の総コストを
整数ベースの局所探索 (2-opt / swap) で最適化する。
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List

from i64_core import i64


@dataclass(frozen=True)
class Job:
    job_id: int
    product_type: int
    duration_min: int
    due_min: int


class ProductionSchedulerAI:
    def __init__(self, changeover_min: int = 25, delay_weight: int = 4) -> None:
        self.changeover_min = i64(changeover_min)
        self.delay_weight = i64(delay_weight)

    def evaluate(self, order: List[Job]) -> int:
        time_min = 0
        total_delay = 0
        total_changeover = 0
        prev_type = -1
        for job in order:
            if prev_type != -1 and job.product_type != prev_type:
                time_min = i64(time_min + self.changeover_min)
                total_changeover = i64(total_changeover + self.changeover_min)
            time_min = i64(time_min + job.duration_min)
            if time_min > job.due_min:
                total_delay = i64(total_delay + (time_min - job.due_min))
            prev_type = job.product_type
        return i64(total_changeover + self.delay_weight * total_delay)

    def optimize(self, jobs: List[Job], iterations: int = 600, seed: int = 404) -> List[Job]:
        rng = random.Random(seed)
        best = list(jobs)
        best_cost = self.evaluate(best)
        curr = list(best)
        curr_cost = best_cost

        for _ in range(iterations):
            i = rng.randrange(len(curr))
            j = rng.randrange(len(curr))
            if i == j:
                continue
            cand = list(curr)
            cand[i], cand[j] = cand[j], cand[i]
            cand_cost = self.evaluate(cand)
            if cand_cost <= curr_cost:
                curr = cand
                curr_cost = cand_cost
                if cand_cost < best_cost:
                    best = cand
                    best_cost = cand_cost
        return best


def run_demo() -> str:
    jobs = [
        Job(1, 0, 40, 120),
        Job(2, 1, 35, 160),
        Job(3, 0, 50, 140),
        Job(4, 2, 30, 260),
        Job(5, 1, 45, 210),
        Job(6, 2, 25, 300),
        Job(7, 0, 30, 190),
        Job(8, 1, 40, 280),
    ]
    ai = ProductionSchedulerAI()
    init_cost = ai.evaluate(jobs)
    opt_order = ai.optimize(jobs, iterations=800)
    opt_cost = ai.evaluate(opt_order)
    imp_pm = i64(((init_cost - opt_cost) * 1000) // max(1, init_cost))
    return f"[04 生産計画 AI] コスト: {init_cost} -> {opt_cost} ({imp_pm // 10}.{imp_pm % 10}% 改善)"


if __name__ == "__main__":
    print(run_demo())
