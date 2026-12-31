"""02. 外観検査（ビジョン AI）— 離散 64-bit 整数版

8x8 グレースケール製品画像 (0..255) に対して、
良品テンプレートとの差分エネルギー＋3x3 整数エッジ強調フィルタで
傷・異物・塗装ムラを高速判定する。
"""

from __future__ import annotations

import random
from typing import List, Tuple

from i64_core import i64

Image = List[List[int]]


class VisualInspectionAI:
    def __init__(self, diff_threshold: int = 160, edge_threshold: int = 420) -> None:
        self.diff_threshold = i64(diff_threshold)
        self.edge_threshold = i64(edge_threshold)
        self.template: Image = []

    def fit(self, good_images: List[Image]) -> None:
        h = len(good_images[0])
        w = len(good_images[0][0])
        n = len(good_images)
        self.template = [
            [i64(sum(img[y][x] for img in good_images) // n) for x in range(w)]
            for y in range(h)
        ]

    @staticmethod
    def _laplacian_peak(diff_img: Image) -> int:
        """3x3 整数ラプラシアン風カーネルで局所的な傷・異物を強調。"""
        h = len(diff_img)
        w = len(diff_img[0])
        peak = 0
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                resp = i64(
                    abs(
                        4 * diff_img[y][x]
                        - diff_img[y - 1][x]
                        - diff_img[y + 1][x]
                        - diff_img[y][x - 1]
                        - diff_img[y][x + 1]
                    )
                )
                if resp > peak:
                    peak = resp
        return peak

    def inspect(self, img: Image) -> Tuple[bool, int, int]:
        h = len(img)
        w = len(img[0])
        diff_img = [[i64(img[y][x] - self.template[y][x]) for x in range(w)] for y in range(h)]
        total_abs_diff = i64(sum(abs(diff_img[y][x]) for y in range(h) for x in range(w)))
        edge_peak = self._laplacian_peak(diff_img)
        is_ng = (total_abs_diff >= self.diff_threshold) or (edge_peak >= self.edge_threshold)
        return is_ng, total_abs_diff, edge_peak


def _make_product_image(rng: random.Random, defect: bool) -> Image:
    img = [[i64(180 + rng.randint(-3, 3)) for _ in range(8)] for _ in range(8)]
    if defect:
        cy = rng.randint(1, 6)
        cx = rng.randint(1, 6)
        # 局所的な傷 / 異物 (暗点または線傷)
        img[cy][cx] = i64(max(0, img[cy][cx] - rng.randint(110, 145)))
        if rng.random() < 0.5 and cx + 1 < 7:
            img[cy][cx + 1] = i64(max(0, img[cy][cx + 1] - rng.randint(70, 100)))
    return img


def run_demo() -> str:
    rng = random.Random(202)
    good_samples = [_make_product_image(rng, defect=False) for _ in range(30)]
    ai = VisualInspectionAI(diff_threshold=220, edge_threshold=340)
    ai.fit(good_samples)

    ok_ng = ng_ng = 0
    for _ in range(40):
        pred, _, _ = ai.inspect(_make_product_image(rng, defect=False))
        if pred:
            ok_ng += 1
    for _ in range(40):
        pred, _, _ = ai.inspect(_make_product_image(rng, defect=True))
        if pred:
            ng_ng += 1

    return f"[02 外観検査 AI] 不良検出率: {ng_ng}/40 | 過検出(良品NG): {ok_ng}/40"


if __name__ == "__main__":
    print(run_demo())
