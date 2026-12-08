"""暂态稳定后处理：COI 坐标、失步判据、极限切除时间（CCT）。

约定：
  - 功角 δ 从状态向量里取（二阶/三阶有 `i_delta`，其余机型 δ 在前 m 个状态）
  - COI（惯量中心）按 `H_i` 加权；失步判据用 `max|δ_i − δ_COI| > 180°`
  - CCT 用二分搜索，`build` 必须是「返回全新系统」的工厂——事件会改拓扑，
    同一个 system 不能重复用
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np

from .timesim import simulate_events


def _delta_indices(system):
    idx = getattr(system, "i_delta", None)
    if idx is not None:
        return list(idx)
    m = getattr(system, "m", len(getattr(system, "machines", [])))
    return list(range(m))


def rotor_angles(system, X):
    """从状态轨迹里取各机功角（弧度），形状 (n_steps+1, m)。"""
    X = np.asarray(X, dtype=float)
    return X[:, _delta_indices(system)]


def coi_angles(system, X):
    """返回 (相对 COI 的功角 / deg, COI 功角 / deg)。"""
    delta = rotor_angles(system, X)
    H = np.array([mac.H for mac in system.machines], dtype=float)
    if H.sum() <= 0:
        raise ValueError("机组惯量之和必须为正")
    coi = (delta * H).sum(axis=1) / H.sum()
    return np.degrees(delta - coi[:, None]), np.degrees(coi)


def slip_criterion(system, t, X, angle_limit: float = 180.0) -> Dict:
    """失步判据：任一 `|δ_i − δ_COI|` 超过 `angle_limit` 即判不稳定。"""
    rel, coi = coi_angles(system, X)
    abs_rel = np.abs(rel)
    worst = abs_rel.max(axis=1)
    spread = rel.max(axis=1) - rel.min(axis=1)
    over = np.where(worst > angle_limit)[0]
    unstable = bool(over.size)
    return {
        "unstable": unstable,
        # 首次越过限值的时刻，而不是整个区间里功角最大的时刻
        "t_critical": float(t[over[0]]) if unstable else None,
        "max_angle_deg": float(worst.max()),
        "max_spread_deg": float(spread.max()),
        "coi_deg": coi,
        "relative_deg": rel,
    }


def _run_trial(build, fault_bus, yfault, tc, t_end, dt, integrator, angle_limit):
    system = build()
    t, X, _marks, info = simulate_events(
        system,
        [(0.0, lambda s: s.apply_fault(fault_bus, yfault)),
         (tc, lambda s: s.clear_faults())],
        t_end=t_end, dt=dt, integrator=integrator)
    if not info["converged"]:
        return False, {"unstable": True, "reason": info.get("reason"),
                       "t_diverged": info.get("t_diverged")}
    res = slip_criterion(system, t, X, angle_limit)
    return not res["unstable"], res


def critical_clearing_time(build: Callable[[], object], fault_bus: int,
                           yfault: float = 10.0, t_end: float = 1.5,
                           dt: float = 5e-3, integrator: str = "trapz",
                           t_max: Optional[float] = None, tol: float = 0.02,
                           angle_limit: float = 180.0) -> Dict:
    """二分搜索极限切除时间 CCT（秒）。

    `build()` 每次返回一个全新系统；`dt` 同时是 CCT 的分辨率（事件按步对齐）。
    返回 `{"cct": float|None, "lower": ..., "upper": ..., "trials": n}`；
    到 `t_max` 仍稳定时 `cct=None`（故障不够严重 / 系统足够稳）。
    """
    if t_max is None:
        t_max = 0.5 * t_end
    # 事件按整步对齐，分辨率就是 dt；tol 比 dt 小只会做重复试探
    tol = max(float(tol), float(dt))
    trials = 0

    def stable(tc):
        nonlocal trials
        trials += 1
        return _run_trial(build, fault_bus, yfault, tc, t_end, dt,
                          integrator, angle_limit)[0]

    if not stable(0.0):
        raise RuntimeError("切除时间为 0 都不稳定，检查故障设置")

    lo, hi = 0.0, min(0.05, t_max)
    ok = stable(hi)
    while ok and hi < t_max:
        lo, hi = hi, min(hi * 1.5, t_max)
        ok = stable(hi)

    if ok:
        return {"cct": None, "lower": lo, "upper": hi, "trials": trials,
                "note": f"{t_max:.3f}s 内切除仍稳定"}

    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if stable(mid):
            lo = mid
        else:
            hi = mid

    return {"cct": lo, "lower": lo, "upper": hi, "trials": trials}
