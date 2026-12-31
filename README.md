# Discrete 64-bit Industrial AI Package

A set of industrial AI prototypes that completely eliminate floating-point arithmetic (`float`) and run entirely on `int64` saturating clamps and fixed-point arithmetic (`SCALE = 1024`). They run using only the Python standard library.

## Included Files

- `i64_core.py` — Shared 64-bit signed-integer and fixed-point arithmetic foundation
- `01_predictive_maintenance.py` — **Predictive maintenance (anomaly detection) AI**: learns from normal data only and detects early signs of anomalies in vibration, temperature, and current
- `02_visual_inspection.py` — **Visual inspection (vision AI)**: uses template differencing plus a 3x3 integer Laplacian for fast detection of scratches and foreign objects
- `03_autonomous_control.py` — **Autonomous control and optimization AI**: energy-saving control of factory air conditioning and furnace temperature using discrete Q-learning with safety guardrails
- `04_production_scheduler.py` — **Production planning and scheduling AI**: optimizes changeover time and delivery-delay costs using local search
- `05_maintenance_rag.py` — **Equipment diagnostics and knowledge-transfer AI (closed-domain RAG)**: searches maintenance cases with integer IDF scores and presents remediation steps with supporting evidence IDs
- `06_edge_base_station_ai.py` — **Edge / mobile base station AI**: base-station optimization AI that autonomously controls power saving, low latency, and load balancing (discrete 64-bit version)
- `Flow_Safe_Ai_0_48wt.py` - FlowSafeKernel v0.1 module
 - `Flow_Safe_Industrial_0_j24t.py` — **Flow-safe industrial runtime**: industrial runtime module for flow safety
- `Flow_Safe_V2_0_5hyj.py` - Flow-safe runtime V2: updated flow-safety module for industrial use
- `Flow_Safe_V3_1_1bnx.py` - Flow-safe runtime V3.1 module
- `Handoff_Spec_2_sfhf.md` - FlowSafeKernel handoff specification document
- `HotokuShiho.lean` — Lean 4 formal verification code for Ninomiya Sontoku's Hotoku Shiho (sincerity, diligence, moderation, yielding, and unity) (Mathlib not required)
- `run_all.py` — Verification script that runs all six AI modules above in one go

## How to Run

```bash
# Verify all six industrial AI modules in one go
python3 run_all.py

# Examples of running modules individually
python3 01_predictive_maintenance.py
python3 06_edge_base_station_ai.py

# Lean 4 type check (requires a Lean 4 environment)
lean HotokuShiho.lean
```

## Continuous Integration

GitHub Actions runs `python3 run_all.py` on every push to `main` and on manual dispatch.

## License

Apache License 2.0. See [LICENSE](LICENSE).
