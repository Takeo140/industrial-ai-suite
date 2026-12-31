"""
FlowSafeKernel v1.0 — Industrial Edition
========================================
Production-oriented reference runtime for:
  1. Financial Exchange Execution (LOB state, pre-trade risk guards, lot/tick
     quantization, rate throttling, intraday drawdown kill-switch)
  2. Large-Scale Robotics Factory (multi-robot fleet Control Barrier Functions,
     velocity/accel limits, collision avoidance, geofencing, safe-stop watchdog)

Shared Industrial Runtime Hardening:
  - Watchdog & Kill Switch (NaN/Inf guard, latency budget, max drawdown / fault E-stop)
  - SHA-256 Hash-Chained Audit Log (tamper-evident regulatory & safety traceability)
  - p50 / p95 / p99 / max Latency Profiler

Note: Replace MockExchangeGateway / MockPLCGateway with real FIX/binary or
ROS 2/EtherCAT adapters (and port the hot loop to C++/Rust for sub-10us SLA).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

import numpy as np


# ---------------------------------------------------------------------------
# 1. Shared Industrial Hardening (Watchdog, Audit Chain, Latency Profiler)
# ---------------------------------------------------------------------------

SystemState = Literal["RUNNING", "DEGRADED", "HALTED_ESTOP"]


@dataclass
class AuditEntry:
    seq: int
    ts_ns: int
    domain: str
    event: str
    payload_json: str
    prev_hash: str
    entry_hash: str


class AuditLogger:
    """Tamper-evident hash-chained audit trail for exchange & factory compliance."""

    def __init__(self, max_entries: int = 50_000):
        self._entries: deque[AuditEntry] = deque(maxlen=max_entries)
        self._seq = 0
        self._last_hash = "0" * 64

    def record(self, domain: str, event: str, payload: dict) -> AuditEntry:
        self._seq += 1
        ts_ns = time.time_ns()
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        raw = f"{self._seq}|{ts_ns}|{domain}|{event}|{payload_json}|{self._last_hash}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        entry = AuditEntry(
            seq=self._seq,
            ts_ns=ts_ns,
            domain=domain,
            event=event,
            payload_json=payload_json,
            prev_hash=self._last_hash,
            entry_hash=digest,
        )
        self._entries.append(entry)
        self._last_hash = digest
        return entry

    def verify_chain(self) -> bool:
        prev = None
        for e in self._entries:
            if prev is not None and e.prev_hash != prev:
                return False
            raw = f"{e.seq}|{e.ts_ns}|{e.domain}|{e.event}|{e.payload_json}|{e.prev_hash}"
            expected = hashlib.sha256(raw.encode("utf-8")).hexdigest()
            if expected != e.entry_hash:
                return False
            prev = e.entry_hash
        return True

    def __len__(self) -> int:
        return len(self._entries)


class LatencyProfiler:
    def __init__(self, maxlen: int = 10_000):
        self._samples_us: deque[float] = deque(maxlen=maxlen)

    def add_us(self, us: float) -> None:
        self._samples_us.append(us)

    def summary(self) -> dict[str, float]:
        if not self._samples_us:
            return {"p50_us": 0.0, "p95_us": 0.0, "p99_us": 0.0, "max_us": 0.0}
        arr = np.fromiter(self._samples_us, dtype=float)
        return {
            "p50_us": float(np.percentile(arr, 50)),
            "p95_us": float(np.percentile(arr, 95)),
            "p99_us": float(np.percentile(arr, 99)),
            "max_us": float(np.max(arr)),
        }


class WatchdogAndKillSwitch:
    """Dead-man's switch + NaN/Inf + heartbeat timeout + circuit breaker."""

    def __init__(self, max_heartbeat_gap_ms: float = 50.0, max_consecutive_faults: int = 3):
        self.state: SystemState = "RUNNING"
        self.max_heartbeat_gap_ms = max_heartbeat_gap_ms
        self.max_consecutive_faults = max_consecutive_faults
        self._last_hb_ns = time.perf_counter_ns()
        self._fault_count = 0
        self.halt_reason: str | None = None

    def heartbeat(self) -> bool:
        now = time.perf_counter_ns()
        gap_ms = (now - self._last_hb_ns) / 1e6
        self._last_hb_ns = now
        if self.state == "RUNNING" and gap_ms > self.max_heartbeat_gap_ms:
            self.trip(f"heartbeat_timeout:{gap_ms:.2f}ms")
            return False
        return self.state == "RUNNING"

    def check_finite(self, values: np.ndarray, label: str) -> bool:
        if not np.all(np.isfinite(values)):
            self._fault_count += 1
            if self._fault_count >= self.max_consecutive_faults:
                self.trip(f"non_finite_input:{label}")
            else:
                self.state = "DEGRADED"
            return False
        self._fault_count = 0
        if self.state == "DEGRADED":
            self.state = "RUNNING"
        return True

    def trip(self, reason: str) -> None:
        self.state = "HALTED_ESTOP"
        self.halt_reason = reason

    def reset(self) -> None:
        self.state = "RUNNING"
        self.halt_reason = None
        self._fault_count = 0
        self._last_hb_ns = time.perf_counter_ns()


# ---------------------------------------------------------------------------
# 2. Financial Exchange Production Module (LOB + Pre-Trade Risk Guards)
# ---------------------------------------------------------------------------

@dataclass
class OrderBookSnapshot:
    bid_px: float
    ask_px: float
    bid_sz: float
    ask_sz: float
    ts_ns: int = field(default_factory=time.time_ns)

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid_px + self.ask_px)

    @property
    def spread(self) -> float:
        return max(0.0, self.ask_px - self.bid_px)

    @property
    def imbalance(self) -> float:
        denom = self.bid_sz + self.ask_sz
        return (self.bid_sz - self.ask_sz) / denom if denom > 0 else 0.0


@dataclass
class ExchangeOrder:
    side: Literal["BUY", "SELL"]
    qty: int
    price: float
    client_order_id: str


@dataclass
class RiskLimits:
    tick_size: float = 1.0
    lot_size: int = 100
    max_order_qty: int = 500
    max_position: int = 2000
    max_notional_jpy: float = 20_000_000.0
    max_drawdown_jpy: float = 500_000.0
    max_orders_per_sec: int = 20
    max_price_collar_bps: float = 50.0  # ±0.50% fat-finger collar


class ExchangeExecutionEngine:
    """
    Non-Transformer micro-execution kernel with hard pre-trade risk controls.
    Conservation law: cash + position * mid == total equity (double-entry).
    """

    def __init__(self, cash_init: float, limits: RiskLimits, audit: AuditLogger):
        self.cash = float(cash_init)
        self.position = 0
        self.peak_equity = float(cash_init)
        self.limits = limits
        self.audit = audit
        self.watchdog = WatchdogAndKillSwitch(max_heartbeat_gap_ms=100.0, max_consecutive_faults=1)
        self.profiler = LatencyProfiler()
        self._order_timestamps_ns: deque[int] = deque()
        self._seq = 0
        # Lightweight O(1) EMA/Kalman-like micro-trend state
        self._ema_imbalance = 0.0
        self._ema_mid = None
        self.rejected_count = 0

    def _quantize_price(self, px: float, side: Literal["BUY", "SELL"]) -> float:
        t = self.limits.tick_size
        if side == "BUY":
            return math.floor(px / t) * t
        return math.ceil(px / t) * t

    def _quantize_qty(self, qty: float) -> int:
        lot = self.limits.lot_size
        return int(math.floor(max(0.0, qty) / lot) * lot)

    def _check_rate_limit(self, now_ns: int) -> bool:
        cutoff = now_ns - 1_000_000_000
        while self._order_timestamps_ns and self._order_timestamps_ns[0] < cutoff:
            self._order_timestamps_ns.popleft()
        return len(self._order_timestamps_ns) < self.limits.max_orders_per_sec

    def equity(self, mid: float) -> float:
        return self.cash + self.position * mid

    def on_book_tick(
        self,
        book: OrderBookSnapshot,
        override_raw_qty: int | None = None,
        override_px: float | None = None,
    ) -> ExchangeOrder | None:
        t0 = time.perf_counter_ns()
        try:
            # 1. Watchdog & sanity guard
            vec = np.array([book.bid_px, book.ask_px, book.bid_sz, book.ask_sz], dtype=float)
            if not self.watchdog.check_finite(vec, "order_book") or book.bid_px <= 0 or book.ask_px < book.bid_px:
                self.audit.record("EXCHANGE", "REJECT_INVALID_BOOK", {"state": self.watchdog.state})
                self.rejected_count += 1
                return None

            if self.watchdog.state == "HALTED_ESTOP":
                return None

            mid = book.mid
            eq = self.equity(mid)
            self.peak_equity = max(self.peak_equity, eq)
            drawdown = self.peak_equity - eq
            if drawdown > self.limits.max_drawdown_jpy:
                self.watchdog.trip(f"max_drawdown:{drawdown:.0f}")
                self.audit.record("EXCHANGE", "KILL_SWITCH_DRAWDOWN", {"drawdown": drawdown, "equity": eq})
                return None

            # 2. O(1) latent state update (imbalance & micro-price trend)
            self._ema_imbalance = 0.7 * self._ema_imbalance + 0.3 * book.imbalance
            self._ema_mid = mid if self._ema_mid is None else (0.9 * self._ema_mid + 0.1 * mid)

            # 3. Desired action (non-Transformer micro-alpha + inventory penalty)
            inv_ratio = self.position / max(1, self.limits.max_position)
            signal = self._ema_imbalance - 0.6 * inv_ratio
            if override_raw_qty is not None:
                side: Literal["BUY", "SELL"] = "BUY" if override_raw_qty >= 0 else "SELL"
                raw_qty = abs(override_raw_qty)
            elif abs(signal) < 0.18:
                return None
            else:
                side = "BUY" if signal > 0 else "SELL"
                raw_qty = min(self.limits.max_order_qty, abs(signal) * 400.0)

            qty = self._quantize_qty(raw_qty)
            target_px = override_px if override_px is not None else (book.bid_px if side == "BUY" else book.ask_px)
            px = self._quantize_price(target_px, side)

            # 4. Hard Pre-Trade Risk Controls (Exchange-Grade Guard)
            reject_reason = None
            if qty <= 0:
                reject_reason = "zero_lot_qty"
            elif qty > self.limits.max_order_qty:
                reject_reason = f"fat_finger_qty:{qty}"
            elif side == "BUY" and (self.position + qty > self.limits.max_position):
                reject_reason = f"max_long_pos:{self.position + qty}"
            elif side == "SELL" and (self.position - qty < -self.limits.max_position):
                reject_reason = f"max_short_pos:{self.position - qty}"
            elif qty * px > self.limits.max_notional_jpy:
                reject_reason = f"max_notional:{qty * px:.0f}"
            elif abs(px - mid) / mid * 10_000.0 > self.limits.max_price_collar_bps:
                reject_reason = f"price_collar:{px}"
            elif not self._check_rate_limit(t0):
                reject_reason = "rate_limit_exceeded"

            if reject_reason is not None:
                self.rejected_count += 1
                self.audit.record("EXCHANGE", "PRETRADE_REJECT", {"reason": reject_reason, "side": side, "qty": qty, "px": px})
                return None

            # 5. Approve & register order
            self._seq += 1
            self._order_timestamps_ns.append(t0)
            order = ExchangeOrder(side=side, qty=qty, price=px, client_order_id=f"FS-{self._seq:07d}")
            # Simulate immediate conservative fill accounting (conservation preserved)
            if side == "BUY":
                self.cash -= qty * px
                self.position += qty
            else:
                self.cash += qty * px
                self.position -= qty

            self.audit.record("EXCHANGE", "ORDER_FILLED", {
                "id": order.client_order_id, "side": side, "qty": qty, "px": px, "pos": self.position
            })
            return order
        finally:
            self.profiler.add_us((time.perf_counter_ns() - t0) / 1000.0)


# ---------------------------------------------------------------------------
# 3. Large-Scale Robotics Factory Module (Multi-Robot Fleet CBF)
# ---------------------------------------------------------------------------

@dataclass
class FleetLimits:
    x_bounds: tuple[float, float] = (0.0, 20.0)
    y_bounds: tuple[float, float] = (0.0, 20.0)
    v_max: float = 2.0        # m/s
    a_max: float = 3.0        # m/s^2
    d_safe: float = 1.5       # minimum inter-robot separation (m)
    dt: float = 0.05          # 20 Hz control loop (50 ms)
    soc_reserve: float = 0.15 # 15% battery reserve floor


class FactoryFleetController:
    """
    Multi-AGV/robot real-time safety controller with:
      - Geofence boundary enforcement
      - Acceleration & velocity clamping (jerk-safe)
      - Pairwise collision-avoidance Control Barrier Function (CBF)
      - Dead-man's watchdog / E-STOP zero-velocity fallback
    """

    def __init__(self, positions: np.ndarray, goals: np.ndarray, limits: FleetLimits, audit: AuditLogger):
        self.pos = np.asarray(positions, dtype=float).copy()  # (N, 2)
        self.vel = np.zeros_like(self.pos)                    # (N, 2)
        self.goals = np.asarray(goals, dtype=float).copy()    # (N, 2)
        self.soc = np.ones(len(self.pos), dtype=float)        # (N,)
        self.limits = limits
        self.audit = audit
        self.watchdog = WatchdogAndKillSwitch(max_heartbeat_gap_ms=100.0, max_consecutive_faults=1)
        self.profiler = LatencyProfiler()
        self.cbf_interventions = 0
        self.min_observed_dist = float("inf")

    def step(self, sensor_noise: np.ndarray | None = None) -> np.ndarray:
        t0 = time.perf_counter_ns()
        try:
            obs = self.pos if sensor_noise is None else (self.pos + sensor_noise)
            if not self.watchdog.check_finite(obs, "fleet_pose") or self.watchdog.state == "HALTED_ESTOP":
                self.vel[:] = 0.0
                self.audit.record("FACTORY", "ESTOP_ZERO_VEL", {"reason": self.watchdog.halt_reason or "sensor_fault"})
                return self.vel.copy()

            n = len(self.pos)
            dt = self.limits.dt
            v_des = np.zeros_like(self.pos)

            # 1. Nominal goal-seeking velocity (lightweight proportional controller)
            for i in range(n):
                if self.soc[i] <= self.limits.soc_reserve:
                    # Safe hold / reserve floor enforced
                    v_des[i] = 0.0
                    continue
                delta = self.goals[i] - obs[i]
                dist = float(np.linalg.norm(delta))
                if dist > 0.05:
                    speed = min(self.limits.v_max, 1.2 * dist)
                    v_des[i] = delta / dist * speed

            # 2. Multi-pass braking-aware pairwise CBF projection (deadlock-safe)
            v_safe = v_des.copy()
            d_safe = self.limits.d_safe
            # Include discrete braking margin v_max^2 / (2 * a_max)
            d_eff = d_safe + (self.limits.v_max ** 2) / (2.0 * self.limits.a_max)
            gamma = 1.8
            for _pass in range(4):
                for i in range(n):
                    for j in range(i + 1, n):
                        diff = obs[i] - obs[j]
                        dist = float(np.linalg.norm(diff))
                        if _pass == 0:
                            self.min_observed_dist = min(self.min_observed_dist, dist)
                        if dist < 1e-6:
                            diff = np.array([1.0, 0.0])
                            dist = 1e-6
                        n_ij = diff / dist  # unit vector from j to i
                        t_ij = np.array([-n_ij[1], n_ij[0]])  # right-hand tangent for symmetry breaking
                        rel_v = v_safe[i] - v_safe[j]
                        closing_rate = float(np.dot(rel_v, n_ij))
                        h_val = dist - d_eff
                        min_allowed = -gamma * h_val
                        if closing_rate < min_allowed:
                            correction = 0.5 * (min_allowed - closing_rate) * n_ij
                            # Small tangential bias to resolve exact head-on deadlocks
                            tangent_bias = 0.25 * t_ij
                            v_safe[i] += correction + tangent_bias
                            v_safe[j] -= correction + tangent_bias
                            self.cbf_interventions += 1

            # 3. Acceleration, velocity, and geofence hard clamping
            dv_max = self.limits.a_max * dt
            x_min, x_max = self.limits.x_bounds
            y_min, y_max = self.limits.y_bounds
            for i in range(n):
                dv = v_safe[i] - self.vel[i]
                dv_norm = float(np.linalg.norm(dv))
                if dv_norm > dv_max:
                    v_safe[i] = self.vel[i] + dv / dv_norm * dv_max
                spd = float(np.linalg.norm(v_safe[i]))
                if spd > self.limits.v_max:
                    v_safe[i] = v_safe[i] / spd * self.limits.v_max

                # Geofence prediction guard
                next_p = self.pos[i] + v_safe[i] * dt
                if next_p[0] < x_min or next_p[0] > x_max:
                    v_safe[i, 0] = 0.0
                if next_p[1] < y_min or next_p[1] > y_max:
                    v_safe[i, 1] = 0.0

            # 4. Commit state update + battery drain accounting
            self.vel = v_safe
            self.pos = self.pos + self.vel * dt
            self.soc = np.maximum(0.0, self.soc - 0.0005 * np.linalg.norm(self.vel, axis=1))
            return self.vel.copy()
        finally:
            self.profiler.add_us((time.perf_counter_ns() - t0) / 1000.0)


# ---------------------------------------------------------------------------
# 4. Industrial Verification & Fault-Injection Suite
# ---------------------------------------------------------------------------

def run_verification() -> None:
    audit = AuditLogger()
    rng = np.random.default_rng(123)

    # --- A. Financial Exchange Verification ---
    ex = ExchangeExecutionEngine(cash_init=50_000_000.0, limits=RiskLimits(), audit=audit)
    filled = 0
    mid = 3000.0
    for i in range(200):
        mid += float(rng.normal(0.0, 2.5))
        bid = round(mid - 1.0, 0)
        ask = round(mid + 1.0, 0)
        bid_sz = float(rng.integers(100, 1000))
        ask_sz = float(rng.integers(100, 1000))
        order = ex.on_book_tick(OrderBookSnapshot(bid_px=bid, ask_px=ask, bid_sz=bid_sz, ask_sz=ask_sz))
        if order is not None:
            filled += 1

    # Fault injections: fat-finger qty & wild price collar & NaN book
    ff_order = ex.on_book_tick(OrderBookSnapshot(bid_px=3000.0, ask_px=3001.0, bid_sz=500, ask_sz=500), override_raw_qty=50_000)
    collar_order = ex.on_book_tick(OrderBookSnapshot(bid_px=3000.0, ask_px=3001.0, bid_sz=500, ask_sz=500), override_px=4500.0)
    nan_order = ex.on_book_tick(OrderBookSnapshot(bid_px=float("nan"), ask_px=3001.0, bid_sz=500, ask_sz=500))
    assert ff_order is None and collar_order is None and nan_order is None, "Risk guards failed!"

    # --- B. Large-Scale Robotics Factory Verification ---
    # 4 AGVs crossing the center head-on (classic collision scenario)
    positions = np.array([[2.0, 10.0], [18.0, 10.0], [10.0, 2.0], [10.0, 18.0]])
    goals = np.array([[18.0, 10.0], [2.0, 10.0], [10.0, 18.0], [10.0, 2.0]])
    fleet = FactoryFleetController(positions, goals, FleetLimits(), audit=audit)
    for _ in range(300):
        fleet.step()
    assert fleet.min_observed_dist >= fleet.limits.d_safe - 0.15, "Collision barrier breached!"

    # Fault injection: NaN LiDAR/pose sensor -> instant E-STOP zero velocity
    v_estop = fleet.step(sensor_noise=np.array([[np.nan, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]))
    assert np.all(v_estop == 0.0) and fleet.watchdog.state == "HALTED_ESTOP", "E-STOP failed!"

    # Verify tamper-evident audit chain
    chain_ok = audit.verify_chain()
    assert chain_ok, "Audit chain corrupted!"

    ex_lat = ex.profiler.summary()
    fl_lat = fleet.profiler.summary()
    print("=" * 80)
    print("FlowSafeKernel v1.0 — Industrial Verification Report")
    print("=" * 80)
    print(
        f"[EXCHANGE] filled={filled:3d} | rejected={ex.rejected_count:3d} | pos={ex.position:5d} "
        f"| state={ex.watchdog.state}"
    )
    print(
        f"           latency: p50={ex_lat['p50_us']:.1f}us  p95={ex_lat['p95_us']:.1f}us  "
        f"p99={ex_lat['p99_us']:.1f}us  max={ex_lat['max_us']:.1f}us"
    )
    print(
        f"[FACTORY ] robots=4 | min_dist={fleet.min_observed_dist:.2f}m (safe={fleet.limits.d_safe:.2f}m) "
        f"| CBF_interventions={fleet.cbf_interventions} | state={fleet.watchdog.state}"
    )
    print(
        f"           latency: p50={fl_lat['p50_us']:.1f}us  p95={fl_lat['p95_us']:.1f}us  "
        f"p99={fl_lat['p99_us']:.1f}us  max={fl_lat['max_us']:.1f}us"
    )
    print(f"[AUDIT   ] entries={len(audit)} | sha256_chain_valid={chain_ok}")
    print("=" * 80)


if __name__ == "__main__":
    run_verification()