# 離散 64-bit 産業用 AI パッケージ

浮動小数点 (`float`) を完全に排除し、すべて `int64` 飽和クランプと固定小数点演算 (`SCALE = 1024`) で動作する産業用 AI プロトタイプ一式です。Python 標準ライブラリのみで動作します。

## 収録ファイル

- `i64_core.py` — 共通の 64-bit 符号付き整数・固定小数点演算基盤
- `01_predictive_maintenance.py` — **予知保全（異常検知）AI**：正常データのみで学習し、振動・温度・電流の異常予兆を検知
- `02_visual_inspection.py` — **外観検査（ビジョン AI）**：テンプレート差分＋3×3整数ラプラシアンで傷・異物を高速判定
- `03_autonomous_control.py` — **自律制御・最適化 AI**：工場空調／炉温度を離散 Q 学習＋安全ガードレールで省エネ制御
- `04_production_scheduler.py` — **生産計画・スケジューリング AI**：段取り替え時間＋納期遅延コストを局所探索で最適化
- `05_maintenance_rag.py` — **設備診断・技術継承 AI（閉域 RAG）**：保守事例を整数 IDF スコアで検索し、根拠ID付きで対処手順を提示
- `06_edge_base_station_ai.py` — **エッジ / 通信基地局 AI**：省電力・低遅延・負荷分散を自律制御する基地局最適化 AI（離散 64-bit 版）
- `HotokuShiho.lean` — 二宮尊徳の報徳仕法（至誠・勤労・分度・推譲・一円融合）の Lean 4 形式検証コード（Mathlib 不要）
- `run_all.py` — 上記 6 つの AI モジュールを一括実行する検証スクリプト

## 実行方法

```bash
# 産業用 AI 全 6 モジュールを一括検証
python3 run_all.py

# 個別実行例
python3 01_predictive_maintenance.py
python3 06_edge_base_station_ai.py

# Lean 4 型チェック (要 Lean 4 環境)
lean HotokuShiho.lean
```
