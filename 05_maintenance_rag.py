"""05. 設備診断・技術継承 AI (オンプレミス閉域 RAG) — 離散 64-bit 整数版

外部クラウドを使わず、保守記録・過去トラブル事例を
整数ベースの TF-IDF 風スコアで検索し、根拠ID付きで対処手順を返す。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from i64_core import i64


@dataclass(frozen=True)
class MaintenanceDoc:
    doc_id: str
    symptom: str
    keywords: Tuple[str, ...]
    action: str


class MaintenanceRagAI:
    def __init__(self, docs: List[MaintenanceDoc]) -> None:
        self.docs = docs
        # 希少な語ほど重みが高くなる整数 IDF (1000 / df)
        df: Dict[str, int] = {}
        for d in docs:
            for kw in set(d.keywords):
                df[kw] = df.get(kw, 0) + 1
        self.idf_milli: Dict[str, int] = {kw: i64(1000 // cnt) for kw, cnt in df.items()}

    def diagnose(self, query_keywords: List[str]) -> Tuple[MaintenanceDoc, int]:
        best_doc = self.docs[0]
        best_score = -1
        for d in self.docs:
            score = 0
            for q in query_keywords:
                if q in d.keywords:
                    score = i64(score + self.idf_milli.get(q, 100))
            if score > best_score:
                best_score = score
                best_doc = d
        return best_doc, best_score


def run_demo() -> str:
    docs = [
        MaintenanceDoc("M-001", "軸受の異常振動と発熱", ("振動", "発熱", "軸受", "モーター", "異音"), "グリース補充・芯出し確認、再発時は軸受交換"),
        MaintenanceDoc("M-002", "インバータ過電流トリップ", ("過電流", "停止", "インバータ", "モーター"), "絶縁抵抗測定および負荷詰まりを点検"),
        MaintenanceDoc("M-003", "コンプレッサー圧力低下", ("圧力", "漏れ", "エアー", "低下"), "継ぎ手リーク検査とエアフィルタ清掃"),
        MaintenanceDoc("M-004", "冷却ファン停止による過熱", ("過熱", "温度", "ファン", "停止"), "ファン電源・サーマルリレーを復旧し清掃"),
    ]
    ai = MaintenanceRagAI(docs)
    hit, score = ai.diagnose(["軸受", "振動", "異音"])
    return f"[05 設備診断 RAG AI] 根拠: {hit.doc_id} (スコア {score}) -> {hit.action}"


if __name__ == "__main__":
    print(run_demo())
