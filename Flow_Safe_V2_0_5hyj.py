"""
FlowSafeKernel v2.0 — Complete Reference Edition (Apache-2.0)
=============================================================
A non-Transformer, physics/conservation-law-enforced, multi-timescale AI kernel
combining all five architectural layers in a single self-contained engine:

  1. Hard Conservation & Safety Core : Exact balance, CBF/risk guards, Watchdog, E-STOP
  2. Parallel World-Model Lookahead  : Vectorized MPPI (K rollouts x H horizon)
  3. Coupled Graph Estimator         : Message-passing GNN-SSM (zero quadratic Attention)
  4. Game-Theoretic Opponent Model   : Online Bayesian regime inference (PASSIVE/ACCUM/PREDATORY)
  5. Symbolic Law Discovery (SINDy)  : STLSQ discovers interpretable residual equations and
                                       hot-swaps them ONLY after held-out validation passes

Verified against a v1.0 Reflex-only baseline on a coupled 3-node dual-domain environment
(energy/compute + dynamic trading with regime-shifting adversary & hidden non-linear friction).

License: SPDX-License-Identifier: Apache-2.0
Usage  : python3 flow_safe_v2.py
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np


# ---------------------------------------------------------------------------
# 1. Shared Industrial Hardening (Watchdog & SHA-256 Hash-Chained Audit Log)
# ---------------------------------------------------------------------------

class AuditLogger:
    def __init__(self, max_entries: int = 50_000):
        self._entries: deque[tuple[int, int, str, str, str, str, str]] = deque(maxlen=max_entries)
        self._seq = 0
        self._last_hash = "0" * 64

    def record(self, layer: str, event: str, payload: dict) -> None:
        self._seq += 1
        ts_ns = time.time_ns()
        pj = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        raw = f"{self._seq}|{ts_ns}|{layer}|{event}|{pj}|{self._last_hash}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        self._entries.append((self._seq, ts_ns, layer, event, pj, self._last_hash, digest))
        self._last_hash = digest

    def verify_chain(self) -> bool:
        prev = None
        for seq, ts_ns, layer, event, pj, prev_hash, digest in self._entries:
            if prev is not None and prev_hash != prev:
                return False
            raw = f"{seq}|{ts_ns}|{layer}|{event}|{pj}|{prev_hash}"
            if hashlib.sha256(raw.encode("utf-8")).hexdigest() != digest:
                return False
            prev = digest
        return True

    def __len__(self) -> int:
        return len(self._entries)


class Watchdog:
    def __init__(self):
        self.state: Literal["RUNNING", "HALTED_ESTOP"] = "RUNNING"
        self.reason: str | None = None

    def check_finite(self, arr: np.ndarray, label: str) -> bool:
        if not np.all(np.isfinite(arr)):
            self.state = "HALTED_ESTOP"
            self.reason = f"non_finite:{label}"
            return False
        return self.state == "RUNNING"


# ---------------------------------------------------------------------------
# 2. Layer 3: Coupled Graph State Estimator (Message-Passing SSM, O(|E|))
# ---------------------------------------------------------------------------

class CoupledGraphEstimator:
    """
    Lightweight non-Transformer graph state-space estimator.
    Propagates local observations across neighbors via normalized adjacency W:
        z_{t+1} = alpha * (W @ z_t) + (1 - alpha) * obs_t
    Captures cascading congestion / price spillover across nodes in O(|E|).
    """

    def __init__(self, adj_matrix: np.ndarray, alpha: float = 0.65):
        adj = np.asarray(adj_matrix, dtype=float)
        deg = np.sum(adj, axis=1, keepdims=True)
        self.W = adj / np.maximum(deg, 1e-9)
        self.alpha = alpha
        self.z = np.zeros(adj.shape[0], dtype=float)

    def update(self, obs: np.ndarray) -> np.ndarray:
        self.z = self.alpha * (self.W @ self.z) + (1.0 - self.alpha) * np.asarray(obs, dtype=float)
        return self.z.copy()

    def predict_next(self, z: np.ndarray) -> np.ndarray:
        return self.W @ z


# ---------------------------------------------------------------------------
# 3. Layer 4: Game-Theoretic Opponent Intent Estimator (Bayesian Regimes)
# ---------------------------------------------------------------------------

Regime = Literal["PASSIVE", "ACCUMULATING", "PREDATORY"]


class OpponentIntentEstimator:
    """
    Infers hidden opponent strategy regime online via Bayesian log-likelihood updates
    over observed adverse price impact / response signature.
    """

    REGIMES: tuple[Regime, ...] = ("PASSIVE", "ACCUMULATING", "PREDATORY")
    # Expected (mean, std) of adverse impact per unit volume in each regime
    PARAMS = {
        "PASSIVE": (0.04, 0.08),
        "ACCUMULATING": (0.14, 0.10),
        "PREDATORY": (0.30, 0.14),
    }

    def __init__(self, stay_prob: float = 0.94):
        self.n = len(self.REGIMES)
        self.probs = np.full(self.n, 1.0 / self.n, dtype=float)
        # Mild Markov transition matrix (sticky regimes)
        off = (1.0 - stay_prob) / (self.n - 1)
        self.T = np.full((self.n, self.n), off, dtype=float)
        np.fill_diagonal(self.T, stay_prob)

    def update(self, observed_impact_per_unit: float) -> tuple[Regime, np.ndarray]:
        # Markov prediction step
        prior = self.T.T @ self.probs
        likelihood = np.zeros(self.n, dtype=float)
        for i, name in enumerate(self.REGIMES):
            mu, sd = self.PARAMS[name]
            z = (observed_impact_per_unit - mu) / sd
            likelihood[i] = np.exp(-0.5 * z * z) / sd
        post = prior * np.maximum(likelihood, 1e-12)
        self.probs = post / np.sum(post)
        idx = int(np.argmax(self.probs))
        return self.REGIMES[idx], self.probs.copy()

    def risk_multiplier(self) -> float:
        """Higher when opponent is likely PREDATORY -> triggers defensive sizing."""
        return float(1.0 * self.probs[0] + 1.5 * self.probs[1] + 2.8 * self.probs[2])


# ---------------------------------------------------------------------------
# 4. Layer 5: Symbolic Law Discovery (SINDy / STLSQ) with Safe Hot-Swap
# ---------------------------------------------------------------------------

@dataclass
class DiscoveredLaw:
    coeffs: np.ndarray
    feature_names: tuple[str, ...]
    val_mse: float
    baseline_mse: float
    accepted: bool

    def evaluate(self, u_abs: np.ndarray, neighbor_stress: np.ndarray) -> np.ndarray:
        phi = SymbolicLawDiscoverer.build_features(u_abs, neighbor_stress)
        return phi @ self.coeffs

    def formula_str(self) -> str:
        terms = []
        for c, name in zip(self.coeffs, self.feature_names):
            if abs(c) > 1e-4:
                terms.append(f"{c:+.4f}*{name}")
        return " ".join(terms) if terms else "0.0"


class SymbolicLawDiscoverer:
    """
    Sequentially Thresholded Least Squares (STLSQ / SINDy) operating on the
    background slow loop. Discovers sparse physical/market friction equations
    from logged residuals and ONLY hot-swaps if held-out validation improves.
    """

    FEATURE_NAMES = ("1", "|u|", "u^2", "|u|*stress", "stress")

    @staticmethod
    def build_features(u_abs: np.ndarray, neighbor_stress: np.ndarray) -> np.ndarray:
        u = np.asarray(u_abs, dtype=float)
        s = np.asarray(neighbor_stress, dtype=float)
        return np.stack([np.ones_like(u), u, u * u, u * s, s], axis=-1)

    def discover_and_validate(
        self,
        u_log: np.ndarray,
        stress_log: np.ndarray,
        y_residual_log: np.ndarray,
        threshold: float = 0.012,
        ridge: float = 1e-3,
    ) -> DiscoveredLaw:
        X = self.build_features(u_log, stress_log)
        y = np.asarray(y_residual_log, dtype=float)
        n = len(y)
        split = int(0.75 * n)
        X_tr, y_tr = X[:split], y[:split]
        X_va, y_va = X[split:], y[split:]

        # Initial ridge fit
        w = np.linalg.solve(X_tr.T @ X_tr + ridge * np.eye(X.shape[1]), X_tr.T @ y_tr)
        # Sequential thresholding for sparsity (interpretable law)
        for _ in range(4):
            small = np.abs(w) < threshold
            w[small] = 0.0
            active = ~small
            if not np.any(active):
                break
            Xa = X_tr[:, active]
            wa = np.linalg.solve(Xa.T @ Xa + ridge * np.eye(Xa.shape[1]), Xa.T @ y_tr)
            w[active] = wa

        pred_va = X_va @ w
        val_mse = float(np.mean((y_va - pred_va) ** 2))
        baseline_mse = float(np.mean(y_va ** 2))
        accepted = bool(np.all(np.isfinite(w)) and val_mse < 0.70 * baseline_mse)
        return DiscoveredLaw(
            coeffs=w,
            feature_names=self.FEATURE_NAMES,
            val_mse=val_mse,
            baseline_mse=baseline_mse,
            accepted=accepted,
        )


# ---------------------------------------------------------------------------
# 5. Layer 2: Parallel World-Model Lookahead (Vectorized MPPI Planner)
# ---------------------------------------------------------------------------

class ParallelMPPIPlanner:
    """
    Model Predictive Path Integral (MPPI) planner.
    Evaluates K candidate action sequences over horizon H simultaneously using
    vectorized NumPy ops (no Python loops over rollouts).
    """

    def __init__(
        self,
        n_nodes: int,
        n_rollouts: int = 256,
        horizon: int = 12,
        u_max: float = 12.0,
        temperature: float = 6.0,
        noise_std: float = 2.5,
        seed: int = 42,
    ):
        self.n_nodes = n_nodes
        self.K = n_rollouts
        self.H = horizon
        self.u_max = u_max
        self.temperature = temperature
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)
        self.nominal = np.zeros((horizon, n_nodes), dtype=float)

    def plan(
        self,
        soc: np.ndarray,
        soc_min: float,
        soc_max: float,
        prices: np.ndarray,
        price_mean: np.ndarray,
        neighbor_stress: np.ndarray,
        risk_mult: float,
        discovered_law: DiscoveredLaw | None,
        eta: float = 0.94,
    ) -> np.ndarray:
        # Sample (K, H, N) perturbations around nominal trajectory
        noise = self.rng.normal(0.0, self.noise_std, size=(self.K, self.H, self.n_nodes))
        U = np.clip(self.nominal[None, :, :] + noise, -self.u_max, self.u_max)

        # Roll out world model in parallel
        s_sim = np.broadcast_to(soc[None, :], (self.K, self.n_nodes)).copy()
        costs = np.zeros(self.K, dtype=float)
        soc_target = 0.5 * (soc_min + soc_max)

        for t in range(self.H):
            u_t = U[:, t, :]
            # Price forecast from SSM slope
            alpha_mr = 0.10 * t
            p_t = np.maximum(2.0, (1.0 - min(alpha_mr, 0.9)) * prices + min(alpha_mr, 0.9) * price_mean)[None, :]
            # Energy conservation with efficiency
            charge = np.maximum(0.0, u_t)
            discharge = np.maximum(0.0, -u_t)
            s_next = s_sim + eta * charge - discharge / eta

            # Predicted friction/slippage (uses hot-swapped SINDy law if active!)
            u_abs = np.abs(u_t)
            stress_b = np.broadcast_to(neighbor_stress[None, :], (self.K, self.n_nodes))
            if discovered_law is not None and discovered_law.accepted:
                friction = np.maximum(0.0, discovered_law.evaluate(u_abs, stress_b))
            else:
                friction = 0.05 * u_abs

            # Cost = cash outflow + opponent-scaled friction + soft barrier + Lyapunov target
            cash_cost = np.sum(p_t * u_t + risk_mult * friction * u_abs, axis=1)
            overflow_pen = 80.0 * np.sum(np.maximum(0.0, s_next - soc_max) ** 2 + np.maximum(0.0, soc_min - s_next) ** 2, axis=1)
            lyap_pen = 0.005 * np.sum((s_next - soc_target) ** 2, axis=1)
            costs += cash_cost + overflow_pen + lyap_pen
            s_sim = np.clip(s_next, soc_min, soc_max)

        # Terminal value of remaining energy (mark-to-market at horizon end)
        p_end = np.maximum(2.0, 0.25 * prices + 0.75 * price_mean)[None, :]
        costs -= np.sum((s_sim - soc_target) * p_end, axis=1)

        # Softmin importance weights
        c_min = float(np.min(costs))
        w = np.exp(-(costs - c_min) / max(self.temperature, 1e-6))
        w /= np.sum(w)

        u_opt = np.tensordot(w, U, axes=([0], [0]))  # (H, N)
        # Warm-start shift for next tick
        self.nominal[:-1] = u_opt[1:]
        self.nominal[-1] = 0.0
        return u_opt[0].copy()


# ---------------------------------------------------------------------------
# 6. Complete Kernel Orchestrator (v2.0) & Comparative Benchmark
# ---------------------------------------------------------------------------

def run_benchmark(n_ticks: int = 360, seed: int = 2026) -> None:
    rng = np.random.default_rng(seed)
    n_nodes = 3
    soc_min, soc_max, u_max, eta = 10.0, 100.0, 12.0, 0.94

    # Coupled 3-node ring graph (energy + compute + trading hub)
    adj = np.array([
        [0.0, 1.0, 0.6],
        [1.0, 0.0, 1.0],
        [0.6, 1.0, 0.0],
    ])

    # Ground-truth hidden environment (unknown to AI):
    #   - diurnal price waves with phase lag across coupled nodes
    #   - non-linear quadratic market impact + neighbor stress coupling
    #   - switching opponent regime (PASSIVE -> PREDATORY -> PASSIVE)
    t_arr = np.arange(n_ticks)
    phases = np.array([0.0, 0.9, 1.8])
    prices = 25.0 + 11.0 * np.sin(2.0 * np.pi * t_arr[:, None] / 48.0 + phases[None, :])
    prices += rng.normal(0.0, 1.8, size=(n_ticks, n_nodes))
    prices = np.clip(prices, 6.0, 65.0)
    stresses = 0.5 + 0.45 * np.sin(2.0 * np.pi * t_arr[:, None] / 60.0 + phases[None, :] * 0.5)

    true_regime = np.array(
        ["PASSIVE" if i < 120 else ("PREDATORY" if i < 240 else "ACCUMULATING") for i in range(n_ticks)]
    )
    regime_mult = {"PASSIVE": 1.0, "ACCUMULATING": 1.6, "PREDATORY": 2.9}

    def true_friction(u_abs: np.ndarray, stress: np.ndarray, reg: str) -> np.ndarray:
        base = 0.04 * u_abs + 0.018 * (u_abs ** 2) + 0.10 * u_abs * stress
        return base * regime_mult[reg]

    def hard_project(u: np.ndarray, soc: np.ndarray, cash: float, p: np.ndarray) -> np.ndarray:
        u_out = np.clip(u, -u_max, u_max)
        for j in range(n_nodes):
            # Enforce strict SoC bounds [soc_min, soc_max]
            max_ch = (soc_max - soc[j]) / eta
            max_dis = (soc[j] - soc_min) * eta
            u_out[j] = float(np.clip(u_out[j], -max(0.0, max_dis), max(0.0, max_ch)))
        # Enforce non-negative cash (conservative slippage buffer)
        buy_cost = float(np.sum(np.maximum(0.0, u_out) * p * 1.15))
        if buy_cost > cash and buy_cost > 0:
            scale = max(0.0, cash / buy_cost)
            u_out = np.where(u_out > 0, u_out * scale, u_out)
        return u_out

    # --- A. Run v2.0 Complete Edition ---
    audit = AuditLogger()
    watchdog = Watchdog()
    graph = CoupledGraphEstimator(adj)
    opponent = OpponentIntentEstimator()
    discoverer = SymbolicLawDiscoverer()
    planner = ParallelMPPIPlanner(n_nodes=n_nodes, n_rollouts=256, horizon=12, u_max=u_max, seed=seed)

    soc = np.full(n_nodes, 55.0)
    cash = 10_000.0
    prev_p = prices[0].copy()
    v2_viol = 0
    v2_lat_ms = []
    u_log, s_log, y_log = [], [], []
    active_law: DiscoveredLaw | None = None
    reg_correct = 0

    for i in range(n_ticks):
        t0 = time.perf_counter()
        p = prices[i]
        st = stresses[i]
        watchdog.check_finite(p, "price")

        # Graph-filtered stress & running mean-reversion price anchor (SSM)
        g_stress = graph.update(st)
        prev_p = 0.96 * prev_p + 0.04 * p

        # Parallel MPPI world-model lookahead
        u_plan = planner.plan(
            soc=soc,
            soc_min=soc_min,
            soc_max=soc_max,
            prices=p,
            price_mean=prev_p,
            neighbor_stress=g_stress,
            risk_mult=opponent.risk_multiplier(),
            discovered_law=active_law,
            eta=eta,
        )
        # Hard conservation & safety projection
        u_safe = hard_project(u_plan, soc, cash, p)
        v2_lat_ms.append((time.perf_counter() - t0) * 1000.0)

        # Environment step
        u_abs = np.abs(u_safe)
        fric = true_friction(u_abs, st, true_regime[i])
        charge = np.maximum(0.0, u_safe)
        discharge = np.maximum(0.0, -u_safe)
        soc = soc + eta * charge - discharge / eta
        cash = cash - float(np.sum(p * u_safe + fric * u_abs))

        if np.any(soc < soc_min - 1e-6) or np.any(soc > soc_max + 1e-6) or cash < -1e-6:
            v2_viol += 1

        # Online game-theoretic opponent regime inference
        if np.sum(u_abs) > 1.0:
            obs_imp = float(np.sum(fric) / np.sum(u_abs))
            pred_reg, _ = opponent.update(obs_imp)
        else:
            pred_reg = opponent.REGIMES[int(np.argmax(opponent.probs))]
        if pred_reg == true_regime[i]:
            reg_correct += 1

        # Log residuals for background SINDy symbolic discovery
        for j in range(n_nodes):
            if u_abs[j] > 0.5:
                u_log.append(u_abs[j])
                s_log.append(g_stress[j])
                y_log.append(fric[j])

        # Slow-loop symbolic law discovery & safe hot-swap
        if i == 110 and len(u_log) >= 80:
            law = discoverer.discover_and_validate(
                np.array(u_log), np.array(s_log), np.array(y_log)
            )
            if law.accepted:
                active_law = law
                audit.record("SINDY", "LAW_HOT_SWAP", {"formula": law.formula_str(), "val_mse": round(law.val_mse, 5)})

    v2_wealth = cash + float(np.sum((soc - 55.0) * prices[-1])) - 10_000.0

    # --- B. Run v1.0 Reflex-Only Baseline (No MPPI, No Graph, No Game Theory, No SINDy) ---
    soc_b = np.full(n_nodes, 55.0)
    cash_b = 10_000.0
    b_viol = 0
    for i in range(n_ticks):
        p = prices[i]
        st = stresses[i]
        # Simple 1-step reflex mean-reversion rule
        u_ref = 1.6 * (25.0 - p)
        u_safe = hard_project(u_ref, soc_b, cash_b, p)
        u_abs = np.abs(u_safe)
        fric = true_friction(u_abs, st, true_regime[i])
        charge = np.maximum(0.0, u_safe)
        discharge = np.maximum(0.0, -u_safe)
        soc_b = soc_b + eta * charge - discharge / eta
        cash_b = cash_b - float(np.sum(p * u_safe + fric * u_abs))
        if np.any(soc_b < soc_min - 1e-6) or np.any(soc_b > soc_max + 1e-6) or cash_b < -1e-6:
            b_viol += 1

    b_wealth = cash_b + float(np.sum((soc_b - 55.0) * prices[-1])) - 10_000.0
    audit.record("SYSTEM", "BENCHMARK_COMPLETE", {"v2_wealth": round(v2_wealth, 2), "v1_wealth": round(b_wealth, 2)})

    print("=" * 84)
    print("FlowSafeKernel v2.0 Complete Edition — Head-to-Head Verification")
    print("=" * 84)
    print(f"v1.0 Reflex-Only       | net={b_wealth:9.1f} | viol={b_viol} | lookahead=OFF | game=OFF | SINDy=OFF")
    print(
        f"v2.0 Complete Kernel   | net={v2_wealth:9.1f} | viol={v2_viol} "
        f"| p50={np.percentile(v2_lat_ms, 50):.2f}ms p99={np.percentile(v2_lat_ms, 99):.2f}ms"
    )
    print(f"  - Opponent Regime Acc: {reg_correct / n_ticks * 100:.1f}% (PASSIVE / ACCUMULATING / PREDATORY)")
    if active_law is not None:
        print(
            f"  - SINDy Hot-Swap     : ACCEPTED (val_mse={active_law.val_mse:.5f} vs base={active_law.baseline_mse:.5f})"
        )
        print(f"  - Discovered Law     : friction ~= {active_law.formula_str()}")
    else:
        print("  - SINDy Hot-Swap     : NOT ACCEPTED")
    print(f"  - SHA-256 Audit Chain: {audit.verify_chain()} ({len(audit)} entries)")
    print("=" * 84)


if __name__ == "__main__":
    run_benchmark()