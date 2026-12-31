"""産業用 AI スイート（全6モジュール・離散 64-bit 整数版）一括実行ランナー。"""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def run_module_demo(filename: str) -> None:
    path = HERE / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"モジュールの読み込みに失敗: {filename}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    sys.path.insert(0, str(HERE))
    spec.loader.exec_module(mod)
    if hasattr(mod, "run_demo"):
        print(mod.run_demo())


def main() -> None:
    print("=== 離散 64-bit 産業用 AI パッケージ 一括検証 ===")
    for name in [
        "01_predictive_maintenance.py",
        "02_visual_inspection.py",
        "03_autonomous_control.py",
        "04_production_scheduler.py",
        "05_maintenance_rag.py",
    ]:
        run_module_demo(name)

    res = subprocess.run(
        [sys.executable, str(HERE / "06_edge_base_station_ai.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    print(res.stdout.strip())


if __name__ == "__main__":
    main()
