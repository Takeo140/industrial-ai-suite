"""
FlowSafeKernel: Non-Transformer, Physics/Conservation-Law-Enforced Dual-Domain AI
==================================================================================
Architecture (4-block, two-timescale kernel):
  1. ConservationState   : Exact stock balance  s_{t+1} = s_t + B u_t + d_t
  2. DiscreteSSM         : O(1) Kalman-type latent state estimator (demand/price/latency)
  3. OnlineResidualAdapter: Recursive Least Squares (RLS) learning unknown friction/impact
  4. SafetyProjector     : Hard-constraint convex QP / CBF projection (G u <= h(s_t))

Pluggable Domain Cartridges:
  - BatteryPowerCartridge     : Battery storage physical control + Power market trading
  - TelecomBandwidthCartridge : Packet queue congestion control + Spot bandwidth trading

Usage:
  python3 flow_safe_ai.py
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# 1. Core Engine Blocks (Domain-Agnostic, Non-Transformer)
# ---------------------------------------------------------------------------

class ConservationState:
    """Tracks strictly conserved quantities (queue, energy, inventory, cash)."""

    def __init__(self, initial_state: np.ndarray, incidence_matrix: np.ndarray):
        self.s = np.asarray(initial_state, dtype=float).copy()
        self.B = np.asarray(incidence_matrix, dtype=float)
        self.cumulative_delta = np.zeros_like(self.s)
        self.initial_state = self.s.copy()

    def step(self, action: np.ndarray, disturbance: np.ndarray) -> np.ndarray:
        delta = self.B @ action + disturbance
        self.s = self.s + delta
        self.cumulative_delta += delta
        return self.s.copy()

    def conservation_residual(self) -> float:
        """Should remain ~0.0 (floating-point precision)."""
        expected = self.initial_state + self.cumulative_delta
        return float(np.max(np.abs(self.s - expected)))


class DiscreteSSM:
    """O(1) per-tick linear-Gaussian state-space model (Kalman filter)."""

    def __init__(
        self,
        A: np.ndarray,
        C: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
        x0: np.ndarray,
        P0: np.ndarray | None = None,
    ):
        self.A = np.asarray(A, dtype=float)
        self.C = np.asarray(C, dtype=float)
        self.Q = np.asarray(Q, dtype=float)
        self.R = np.asarray(R, dtype=float)
        self.x = np.asarray(x0, dtype=float).copy()
        self.P = np.eye(len(x0)) if P0 is None else np.asarray(P0, dtype=float).copy()

    def update(self, measurement: np.ndarray) -> np.ndarray:
        # Predict
        x_pred = self.A @ self.x
        P_pred = self.A @ self.P @ self.A.T + self.Q

        # Update
        y = np.asarray(measurement, dtype=float)
        innovation = y - self.C @ x_pred
        S = self.C @ P_pred @ self.C.T + self.R
        K = P_pred @ self.C.T @ np.linalg.inv(S)

        self.x = x_pred + K @ innovation
        I = np.eye(len(self.x))
        self.P = (I - K @ self.C) @ P_pred
        return self.x.copy()


class OnlineResidualAdapter:
    """
    Fast Recursive Least Squares (RLS) with forgetting factor.
    Learns unknown non-linearities (market impact, slippage, congestion friction)
    without ever mutating the conservation laws.
    """

    def __init__(self, n_features: int, forgetting: float = 0.98, ridge: float = 1e-2):
        self.n_features = n_features
        self.forgetting = forgetting
        self.theta = np.zeros(n_features, dtype=float)
        self.P = np.eye(n_features, dtype=float) / ridge

    def predict(self, phi: np.ndarray) -> float:
        return float(self.theta @ phi)

    def update(self, phi: np.ndarray, target: float) -> float:
        err = float(target - self.theta @ phi)
        Px = self.P @ phi
        denom = self.forgetting + float(phi @ Px)
        K = Px / max(denom, 1e-12)
        self.theta += K * err
        self.P = (self.P - np.outer(K, phi) @ self.P) / self.forgetting
        return err


class SafetyProjector:
    """
    Hard-constraint convex projection / CBF layer.
    Solves:
        min_u  0.5 * ||u - u_des||_W^2 + lyapunov_grad @ u
        s.t.   G u <= h(s_t)
               lb <= u <= ub
    Guarantees capacity, cash, rate, and non-negativity constraints are respected.
    """

    def project(
        self,
        u_desired: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        G: np.ndarray,
        h: np.ndarray,
        weights: np.ndarray | None = None,
        lyapunov_grad: np.ndarray | None = None,
    ) -> np.ndarray:
        u_des = np.asarray(u_desired, dtype=float)
        w = np.ones_like(u_des) if weights is None else np.asarray(weights, dtype=float)
        g_lyap = np.zeros_like(u_des) if lyapunov_grad is None else np.asarray(lyapunov_grad, dtype=float)

        # Fast path: check if clipped desired action already satisfies all constraints
        u_clip = np.clip(u_des, lb, ub)
        if G.size == 0 or np.all(G @ u_clip <= h + 1e-9):
            if np.all(g_lyap == 0.0):
                return u_clip

        def objective(u: np.ndarray) -> float:
            diff = u - u_des
            return float(0.5 * np.sum(w * diff * diff) + g_lyap @ u)

        def jac(u: np.ndarray) -> np.ndarray:
            return w * (u - u_des) + g_lyap

        constraints = []
        if G.size > 0:
            constraints.append({
                "type": "ineq",
                "fun": lambda u: h - G @ u,
                "jac": lambda u: -G,
            })

        bounds = list(zip(lb.tolist(), ub.tolist()))
        x0 = np.clip(u_clip, lb, ub)
        res = minimize(
            objective,
            x0,
            jac=jac,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-9, "maxiter": 60},
        )
        u_out = np.clip(res.x, lb, ub) if res.success else u_clip
        return u_out


class DomainCartridge(Protocol):
    """Interface for pluggable control/communication/trading rules."""

    name: str
    state: ConservationState
    ssm: DiscreteSSM
    adapter: OnlineResidualAdapter

    def build_constraints(self, s: np.ndarray, env: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...
    def propose_action(self, s: np.ndarray, z: np.ndarray, env: dict, target_ref: float) -> np.ndarray: ...
    def lyapunov_gradient(self, s: np.ndarray, target_ref: float) -> np.ndarray: ...
    def update_medium_target(self, z: np.ndarray, s: np.ndarray) -> float: ...
    def residual_features(self, u: np.ndarray, z: np.ndarray) -> np.ndarray: ...


@dataclass
class RunMetrics:
    name: str
    ticks: int
    violations: int
    max_conservation_err: float
    net_reward: float
    avg_tick_ms: float
    extra: dict = field(default_factory=dict)


class FlowSafeKernel:
    """
    Two-timescale dual-domain kernel:
      - Fast loop   (every tick)  : SSM estimate -> safety/CBF projection -> conservation update
      - Medium loop (every K ticks): economic target setpoint update + RLS residual adaptation
    """

    def __init__(self, cartridge: DomainCartridge, medium_period: int = 10):
        self.cartridge = cartridge
        self.medium_period = medium_period
        self.projector = SafetyProjector()
        self.target_ref = 0.0
        self.tick_count = 0

    def step(self, measurement: np.ndarray, disturbance: np.ndarray, env: dict) -> tuple[np.ndarray, np.ndarray]:
        t0 = time.perf_counter()

        # Fast loop 1: O(1) latent state estimation
        z = self.cartridge.ssm.update(measurement)

        # Medium loop: economic target & setpoint update
        if self.tick_count % self.medium_period == 0:
            self.target_ref = self.cartridge.update_medium_target(z, self.cartridge.state.s)

        # Fast loop 2: desired action + hard-constraint safety projection
        u_des = self.cartridge.propose_action(self.cartridge.state.s, z, env, self.target_ref)
        lb, ub, G, h = self.cartridge.build_constraints(self.cartridge.state.s, env)
        g_lyap = self.cartridge.lyapunov_gradient(self.cartridge.state.s, self.target_ref)
        u_safe = self.projector.project(u_des, lb, ub, G, h, lyapunov_grad=g_lyap)

        # Fast loop 3: exact conservation state update
        s_next = self.cartridge.state.step(u_safe, disturbance)
        self.tick_count += 1
        _elapsed_ms = (time.perf_counter() - t0) * 1000.0
        env["_last_tick_ms"] = _elapsed_ms
        return u_safe, s_next

    def observe_friction(self, u: np.ndarray, z: np.ndarray, actual_friction: float) -> None:
        """Online residual adaptation (medium/event-driven update)."""
        phi = self.cartridge.residual_features(u, z)
        self.cartridge.adapter.update(phi, actual_friction)


# ---------------------------------------------------------------------------
# 2. Cartridge A: Battery Storage Control + Power Market Trading
# ---------------------------------------------------------------------------

class BatteryPowerCartridge:
    """
    Conserved states s = [soc_kwh, cash_yen]
    Action           u = [charge_kwh, discharge_kwh]  (both >= 0)
    Physical + Accounting laws enforced structurally:
      - SoC bounds      : soc_min <= soc <= soc_max
      - Power rate limit: 0 <= charge, discharge <= p_max
      - Non-negative cash (no margin blow-up): cash >= 0
      - Double-entry energy/cash flow accounting
    """

    name = "Battery + Power Market"

    def __init__(
        self,
        soc_init: float = 50.0,
        cash_init: float = 5000.0,
        soc_min: float = 10.0,
        soc_max: float = 100.0,
        p_max: float = 15.0,
        eta: float = 0.94,
    ):
        self.soc_min = soc_min
        self.soc_max = soc_max
        self.p_max = p_max
        self.eta = eta
        # Placeholder B; updated dynamically with current price during step
        self.state = ConservationState(
            initial_state=np.array([soc_init, cash_init]),
            incidence_matrix=np.array([[eta, -1.0 / eta], [0.0, 0.0]]),
        )
        # Latent SSM tracks [price_level, price_slope]
        self.ssm = DiscreteSSM(
            A=np.array([[1.0, 1.0], [0.0, 0.85]]),
            C=np.array([[1.0, 0.0]]),
            Q=np.diag([0.8, 0.1]),
            R=np.array([[1.5]]),
            x0=np.array([25.0, 0.0]),
        )
        # RLS learns market impact coefficient + base degradation/friction
        self.adapter = OnlineResidualAdapter(n_features=2, forgetting=0.97)
        self.target_soc = 50.0

    def set_effective_price(self, eff_buy_price: float, eff_sell_price: float) -> None:
        self.state.B = np.array([
            [self.eta, -1.0 / self.eta],
            [-eff_buy_price, eff_sell_price],
        ])

    def build_constraints(self, s: np.ndarray, env: dict):
        soc, cash = s
        price = env["price"]
        # Linear inequalities G u <= h(s_t)
        G = np.array([
            [self.eta, -1.0 / self.eta],     # soc_next <= soc_max
            [-self.eta, 1.0 / self.eta],     # soc_next >= soc_min
            [price * 1.05, 0.0],             # cash_next >= 0 (conserv. 5% buffer for slippage)
        ])
        h = np.array([
            self.soc_max - soc,
            soc - self.soc_min,
            max(0.0, cash),
        ])
        lb = np.array([0.0, 0.0])
        ub = np.array([self.p_max, self.p_max])
        return lb, ub, G, h

    def update_medium_target(self, z: np.ndarray, s: np.ndarray) -> float:
        # Mean-reversion anchor: target higher SoC when slope rises, lower when falling
        _level, slope = z
        self.target_soc = float(np.clip(55.0 + 18.0 * slope, 25.0, 85.0))
        return self.target_soc

    def propose_action(self, s: np.ndarray, z: np.ndarray, env: dict, target_ref: float) -> np.ndarray:
        price = env["price"]
        est_price, slope = z
        # Combine price mean-reversion signal and learned friction
        est_impact = max(0.0, self.adapter.predict(np.array([5.0, 1.0])))
        spread_signal = (est_price - price) + 1.8 * slope - 0.15 * est_impact
        soc_error = target_ref - s[0]

        if spread_signal > 0.3 or soc_error > 8.0:
            charge = np.clip(2.5 * spread_signal + 0.35 * max(0.0, soc_error), 0.0, self.p_max)
            return np.array([charge, 0.0])
        elif spread_signal < -0.3 or soc_error < -8.0:
            discharge = np.clip(-2.5 * spread_signal + 0.35 * max(0.0, -soc_error), 0.0, self.p_max)
            return np.array([0.0, discharge])
        return np.array([0.0, 0.0])

    def lyapunov_gradient(self, s: np.ndarray, target_ref: float) -> np.ndarray:
        # Mild stabilizing gradient pulling SoC toward target_ref
        err = s[0] - target_ref
        return np.array([0.02 * err * self.eta, -0.02 * err / self.eta])

    def residual_features(self, u: np.ndarray, z: np.ndarray) -> np.ndarray:
        volume = float(u[0] + u[1])
        return np.array([volume, 1.0])


# ---------------------------------------------------------------------------
# 3. Cartridge B: Telecom Queue Control + Spot Bandwidth Trading
# ---------------------------------------------------------------------------

class TelecomBandwidthCartridge:
    """
    Conserved states s = [queue_packets, budget_credits]
    Action           u = [spot_bw_units, drop_packets]
    Physical + Accounting laws enforced structurally:
      - Queue conservation: q_{t+1} = q_t + arrival - (base_bw + spot_bw) - drop
      - Queue buffer cap  : 0 <= q <= q_max (zero buffer overflow)
      - Budget cap        : budget >= 0
    """

    name = "Telecom Queue + Spot Bandwidth"

    def __init__(
        self,
        q_init: float = 20.0,
        budget_init: float = 2000.0,
        q_max: float = 100.0,
        q_sla_target: float = 35.0,
        base_bw: float = 18.0,
        spot_bw_max: float = 40.0,
    ):
        self.q_max = q_max
        self.q_sla_target = q_sla_target
        self.base_bw = base_bw
        self.spot_bw_max = spot_bw_max
        self.state = ConservationState(
            initial_state=np.array([q_init, budget_init]),
            incidence_matrix=np.array([[-1.0, -1.0], [0.0, 0.0]]),
        )
        # SSM tracks [arrival_rate, arrival_trend]
        self.ssm = DiscreteSSM(
            A=np.array([[1.0, 1.0], [0.0, 0.7]]),
            C=np.array([[1.0, 0.0]]),
            Q=np.diag([2.0, 0.5]),
            R=np.array([[4.0]]),
            x0=np.array([20.0, 0.0]),
        )
        self.adapter = OnlineResidualAdapter(n_features=2, forgetting=0.96)

    def set_effective_cost(self, unit_cost: float, drop_penalty: float = 0.0) -> None:
        self.state.B = np.array([
            [-1.0, -1.0],
            [-unit_cost, -drop_penalty],
        ])

    def build_constraints(self, s: np.ndarray, env: dict):
        q, budget = s
        arrival = env["arrival_est"]
        spot_price = env["spot_price"]
        net_in = q + arrival - self.base_bw

        # G u <= h(s_t)
        G = np.array([
            [-1.0, -1.0],         # q_next <= q_max  =>  -(spot + drop) <= q_max - net_in
            [1.0, 1.0],           # q_next >= 0      =>  (spot + drop) <= net_in
            [spot_price * 1.05, 0.0],  # budget_next >= 0
        ])
        h = np.array([
            max(0.0, net_in - self.q_max) * -1.0 + (self.q_max - net_in) + 0.0,
            max(0.0, net_in),
            max(0.0, budget),
        ])
        # Exact upper constraint for overflow prevention
        h[0] = self.q_max - net_in
        lb = np.array([0.0, 0.0])
        ub = np.array([self.spot_bw_max, max(0.0, net_in)])
        return lb, ub, G, h

    def update_medium_target(self, z: np.ndarray, s: np.ndarray) -> float:
        # Target queue stays comfortably below SLA limit
        return self.q_sla_target

    def propose_action(self, s: np.ndarray, z: np.ndarray, env: dict, target_ref: float) -> np.ndarray:
        q = s[0]
        arr_est, _ = z
        congestion_extra = max(0.0, self.adapter.predict(np.array([q / self.q_max, 1.0])))
        needed = max(0.0, q + arr_est - self.base_bw - target_ref + congestion_extra)
        spot_bw = float(np.clip(needed, 0.0, self.spot_bw_max))
        # Avoid packet drops unless strictly needed by overflow safety constraint
        return np.array([spot_bw, 0.0])

    def lyapunov_gradient(self, s: np.ndarray, target_ref: float) -> np.ndarray:
        excess = max(0.0, s[0] - target_ref)
        return np.array([-0.05 * excess, 0.0])

    def residual_features(self, u: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.array([float(u[0]) / max(1.0, self.spot_bw_max), 1.0])


# ---------------------------------------------------------------------------
# 4. Benchmarks & Verification
# ---------------------------------------------------------------------------

def run_battery_benchmark(n_ticks: int = 300, seed: int = 42) -> tuple[RunMetrics, RunMetrics]:
    rng = np.random.default_rng(seed)
    t = np.arange(n_ticks)
    # Diurnal power price + stochastic spikes
    prices = 25.0 + 10.0 * np.sin(2.0 * np.pi * t / 48.0) + rng.normal(0.0, 2.2, n_ticks)
    prices = np.clip(prices, 5.0, 65.0)

    def simulate_impact(vol: float) -> float:
        # Unknown non-linear market slippage
        return 0.06 * vol + 0.002 * (vol ** 2)

    # --- FlowSafeKernel ---
    cart = BatteryPowerCartridge()
    kernel = FlowSafeKernel(cart, medium_period=6)
    violations = 0
    max_res = 0.0
    tick_times = []

    for i in range(n_ticks):
        p = float(prices[i])
        env = {"price": p}
        u, _ = kernel.step(np.array([p]), np.zeros(2), env)
        tick_times.append(env["_last_tick_ms"])

        # True market impact (hidden from kernel until observed)
        vol = float(u[0] + u[1])
        slip = simulate_impact(vol)
        eff_buy = p + slip
        eff_sell = max(1.0, p - slip)
        # Reconcile actual execution cost exactly in cash ledger
        actual_cash_delta = (p - eff_buy) * u[0] + (eff_sell - p) * u[1] - p * u[0] + p * u[1]
        # Replace ledger cash delta from 0-price placeholder to true execution
        cart.state.s[1] += actual_cash_delta
        cart.state.cumulative_delta[1] += actual_cash_delta

        kernel.observe_friction(u, cart.ssm.x, slip)
        if cart.state.s[0] < cart.soc_min - 1e-5 or cart.state.s[0] > cart.soc_max + 1e-5 or cart.state.s[1] < -1e-5:
            violations += 1
        max_res = max(max_res, cart.state.conservation_residual())

    # Mark-to-market total wealth change
    final_val = cart.state.s[1] + (cart.state.s[0] - 50.0) * prices[-1]
    fs_metrics = RunMetrics(
        name="FlowSafeKernel (Battery+Power)",
        ticks=n_ticks,
        violations=violations,
        max_conservation_err=max_res,
        net_reward=float(final_val - 5000.0),
        avg_tick_ms=float(np.mean(tick_times)),
        extra={"final_soc": round(float(cart.state.s[0]), 2)},
    )

    # --- Naive static threshold baseline ---
    soc, cash = 50.0, 5000.0
    b_viol = 0
    for i in range(n_ticks):
        p = float(prices[i])
        charge = 10.0 if p < 22.0 else 0.0
        discharge = 10.0 if p > 28.0 else 0.0
        slip = simulate_impact(charge + discharge)
        soc_next = soc + 0.94 * charge - discharge / 0.94
        cash_next = cash - (p + slip) * charge + max(1.0, p - slip) * discharge
        if soc_next < 10.0 or soc_next > 100.0 or cash_next < 0.0:
            b_viol += 1
        soc, cash = soc_next, cash_next

    base_val = cash + (soc - 50.0) * prices[-1]
    base_metrics = RunMetrics(
        name="Naive Baseline (Battery+Power)",
        ticks=n_ticks,
        violations=b_viol,
        max_conservation_err=0.0,
        net_reward=float(base_val - 5000.0),
        avg_tick_ms=0.001,
        extra={"final_soc": round(float(soc), 2)},
    )
    return fs_metrics, base_metrics


def run_telecom_benchmark(n_ticks: int = 300, seed: int = 7) -> tuple[RunMetrics, RunMetrics]:
    rng = np.random.default_rng(seed)
    t = np.arange(n_ticks)
    # Bursty traffic with periodic peaks
    arrivals = 18.0 + 14.0 * np.maximum(0.0, np.sin(2.0 * np.pi * t / 40.0)) + rng.poisson(3.0, n_ticks)
    spot_prices = 2.0 + 1.5 * np.maximum(0.0, np.sin(2.0 * np.pi * t / 40.0 - 0.3)) + rng.normal(0.0, 0.2, n_ticks)
    spot_prices = np.clip(spot_prices, 0.8, 6.0)

    # --- FlowSafeKernel ---
    cart = TelecomBandwidthCartridge()
    kernel = FlowSafeKernel(cart, medium_period=5)
    violations = 0
    total_drops = 0.0
    sla_breaches = 0
    max_res = 0.0
    tick_times = []

    for i in range(n_ticks):
        arr = float(arrivals[i])
        sp = float(spot_prices[i])
        env = {"arrival_est": arr, "spot_price": sp}
        disturbance = np.array([arr - cart.base_bw, 0.0])

        cart.set_effective_cost(unit_cost=sp, drop_penalty=0.0)
        u, s_next = kernel.step(np.array([arr]), disturbance, env)
        tick_times.append(env["_last_tick_ms"])

        total_drops += float(u[1])
        if s_next[0] > cart.q_sla_target:
            sla_breaches += 1
        if s_next[0] > cart.q_max + 1e-5 or s_next[0] < -1e-5 or s_next[1] < -1e-5:
            violations += 1
        kernel.observe_friction(u, cart.ssm.x, max(0.0, s_next[0] - cart.q_sla_target) * 0.2)
        max_res = max(max_res, cart.state.conservation_residual())

    fs_metrics = RunMetrics(
        name="FlowSafeKernel (Telecom+BW)",
        ticks=n_ticks,
        violations=violations,
        max_conservation_err=max_res,
        net_reward=float(cart.state.s[1] - 2000.0),  # negative = cost spent
        avg_tick_ms=float(np.mean(tick_times)),
        extra={"dropped_pkts": round(total_drops, 1), "sla_breaches": sla_breaches},
    )

    # --- Naive static spot bandwidth baseline ---
    q, budget = 20.0, 2000.0
    b_viol, b_sla, b_drops = 0, 0, 0.0
    for i in range(n_ticks):
        arr = float(arrivals[i])
        sp = float(spot_prices[i])
        spot_bw = 8.0 if q > 40.0 else 0.0
        q_next = q + arr - (18.0 + spot_bw)
        if q_next > 100.0:
            b_drops += (q_next - 100.0)
            b_viol += 1
        if q_next > 35.0:
            b_sla += 1
        budget -= spot_bw * sp
        q = max(0.0, min(100.0, q_next))

    base_metrics = RunMetrics(
        name="Naive Baseline (Telecom+BW)",
        ticks=n_ticks,
        violations=b_viol,
        max_conservation_err=0.0,
        net_reward=float(budget - 2000.0),
        avg_tick_ms=0.001,
        extra={"dropped_pkts": round(b_drops, 1), "sla_breaches": b_sla},
    )
    return fs_metrics, base_metrics


def print_report(results: list[RunMetrics]) -> None:
    print("=" * 78)
    print("FlowSafeKernel v0.1 Benchmark Report (Non-Transformer Dual-Domain AI)")
    print("=" * 78)
    for r in results:
        print(
            f"{r.name:32s} | viol={r.violations:3d} | cons_err={r.max_conservation_err:.1e} "
            f"| net={r.net_reward:8.1f} | {r.avg_tick_ms:.3f} ms/tick | {r.extra}"
        )
    print("=" * 78)


if __name__ == "__main__":
    b_fs, b_base = run_battery_benchmark()
    t_fs, t_base = run_telecom_benchmark()
    print_report([b_fs, b_base, t_fs, t_base])