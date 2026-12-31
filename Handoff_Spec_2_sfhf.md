# FlowSafeKernel — Engineering Handoff Specification

**License:** Apache License, Version 2.0 (`SPDX-License-Identifier: Apache-2.0`)
**Version:** v1.0 Reference Architecture
**Status:** Verified Python reference (`flow_safe_ai.py`, `flow_safe_industrial.py`); ready for production porting and hardware/gateway integration.

---

## 1. Purpose & Design Philosophy

FlowSafeKernel is a **non-Transformer, conservation-law-enforced, two-timescale AI kernel** built for discrete, real-time domains where latency, determinism, and hard safety guarantees matter more than generative language modeling:

- **Financial Exchanges:** Micro-execution, inventory control, pre-trade risk enforcement.
- **Large-Scale Robotics Factories:** Multi-AGV/robot coordination, collision avoidance, emergency stop.
- **Dual-Domain ("Double") Systems:** Battery + power market arbitrage, telecom queue + spot bandwidth trading.

Core rule: **Learned adaptation never mutates conservation laws or safety constraints.**

---

## 2. Verified Reference Baseline

Run both reference scripts in Python 3.11+ (`numpy`, `scipy`):

```bash
python3 flow_safe_ai.py
python3 flow_safe_industrial.py
```

| Module | Verified Metric | Measured Latency (Python) | Fault / Constraint Result |
| :--- | :--- | :--- | :--- |
| `FlowSafeKernel` (Battery + Power) | Net `+256.8`, conservation err `3.6e-12` | `0.283 ms/tick` | `0` violations |
| `FlowSafeKernel` (Telecom + BW) | Budget capped at `2000`, err `6.8e-13` | `0.272 ms/tick` | `0` violations |
| `ExchangeExecutionEngine` | `18` fills / `37` risk rejections | `p50=4.8 us`, `p99=40.6 us`, `max=203.8 us` | Fat-finger, collar, rate & NaN blocked; `HALTED_ESTOP` triggered |
| `FactoryFleetController` (4 AGVs) | Min separation `2.18 m` (safe `1.50 m`) | `p50=159.6 us`, `p99=213.1 us`, `max=350.5 us` | Zero breach on head-on cross; instant E-STOP on NaN |
| `AuditLogger` | `56` hash-chained entries | — | `sha256_chain_valid = True` |

---

## 3. Architecture Contract (Must Preserve in Production Port)

1. **Conserved State Layer (`ConservationState`)**
   - Strictly enforce `s_{t+1} = s_t + B * u_t + d_t` (energy, packet queue, position, cash).
2. **Latent State Estimator (`DiscreteSSM`)**
   - Fixed $O(1)$ per-tick update (Kalman / state-space filter). No quadratic attention or dynamic heap allocation in the hot loop.
3. **Online Residual Adapter (`OnlineResidualAdapter`)**
   - Recursive Least Squares (RLS) or bounded online regression estimating only unknown friction, slippage, or adversary reaction.
4. **Hard Safety / Stability Projection (`SafetyProjector` / CBF)**
   - Linear/convex inequality enforcement `G * u <= h(s_t)`, tick/lot quantization *before* final risk check, braking-distance-aware Control Barrier Function (CBF) for robotics.
5. **Runtime Hardening**
   - `WatchdogAndKillSwitch`: Dead-man heartbeat timeout, NaN/Inf rejection, max drawdown/fault trip -> `HALTED_ESTOP`.
   - `AuditLogger`: Append-only SHA-256 hash-chained log for regulatory & safety traceability.

---

## 4. Implementation Backlog for Contributors

### A. Core Performance Port (Rust / C++20)
- [ ] Port `ExchangeExecutionEngine` and `FactoryFleetController` hot loops to **zero-allocation** Rust or C++20.
- [ ] Target latency: `< 10 us` p99 (Exchange) / `< 1 ms` p99 for 64+ AGVs (Factory).
- [ ] Bind hot loop to isolated CPU cores (`isolcpus` / RT-PREEMPT Linux) and lock memory (`mlockall`).
- [ ] Replace SciPy `SLSQP` in v0.1 with an embedded deterministic QP solver (e.g., OSQP / Clarabel) for hard-constrained continuous domains.

### B. External Gateway Adapters
- [ ] **Financial Exchanges:** Implement FIX 4.2/4.4/5.0 or native binary protocol adapter behind a clean `OrderGateway` trait/interface. Add live order cancel-on-disconnect.
- [ ] **Robotics Factories:** Implement ROS 2 (`rclcpp`/`rclrs`) and EtherCAT / PLC safety-bridge adapter. Hardware E-STOP must remain independent of software.

### C. Validation & Compliance
- [ ] Replay harness for historical Limit Order Book (LOB) CSV/PCAP data with conservative queue-position fill simulation.
- [ ] Digital-twin scenario suite (Gazebo / Isaac Sim) covering 10–100 AGVs, sensor dropouts, wheel slip, and communication delay.
- [ ] Fuzz/property-based tests proving `0` constraint violations and unbroken SHA-256 audit chains across 1M+ ticks.
- [ ] Add `LICENSE` (full Apache License 2.0 text) and `NOTICE` file at repository root before public release.

---

## 5. Non-Goals & Legal Notice

- This codebase does **not** include live exchange connectivity, investment advice, or hardware safety certification (e.g., ISO 3691-4 / ISO 13849). Deployers are solely responsible for shadow testing, exchange pre-trade certification, and independent hardware safety interlocks.
- All code and specifications in this handoff package are intended to be distributed under **Apache License 2.0** (`http://www.apache.org/licenses/LICENSE-2.0`). Include the full Apache-2.0 `LICENSE` text in the target Git repository.
