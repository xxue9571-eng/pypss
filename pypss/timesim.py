"""时域仿真：对动态模型做数值积分。

状态方程由 TwoAxisSystem / SixthOrderSystem / ThirdOrder 提供（rhs(x)），
这里只负责积分。默认四阶龙格-库塔（RK4），固定步长。

主要用途：
  1. 看扰动后的动态过程（振荡、衰减）；
  2. 用线性化响应校验非线性仿真——小扰动下二者必须一致，
     这把"特征值"和"时域"两条路对上了。

    from pypss.timesim import simulate, linear_response
    ss = TwoAxisSystem(...)
    dx0 = np.zeros(ss.n_states); dx0[0] = 1e-6
    t, X = simulate(ss, dx0=dx0, t_end=0.5, dt=1e-3)
    X_lin = linear_response(ss, dx0, t)
    # X - ss.x0 应与 X_lin 在 1e-6 量级上吻合
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def _rk4_step(f, x, dt):
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def _trapz_solver(system, dt):
    """缓存 `I − dt/2·A` 的稀疏 LU。A 和 dt 不变时整段仿真只分解一次。"""
    class _Solver:
        def __init__(self):
            A = np.asarray(system.A, dtype=float)
            self.M = np.eye(len(A)) - 0.5 * dt * A
            self.lu = None
            try:
                from scipy.sparse import csc_matrix
                from scipy.sparse.linalg import splu
                self.lu = splu(csc_matrix(self.M))
            except Exception:      # scipy 不可用时退回密集解
                self.lu = None

        def solve(self, r):
            r = np.asarray(r, dtype=float)
            if self.lu is not None:
                return self.lu.solve(r)
            return np.linalg.solve(self.M, r)

    return _Solver()


def _trapz_step(system, x, dt, solver=None, tol=1e-10, max_iter=25):
    """隐式梯形法：x1 = x + dt/2·(f(x) + f(x1))。

    电力系统含 AVR（Tr≈1e-3）、次暂态（0.03 s）这类快时间常数，是刚性
    DAE；显式 RK4 的步长被最快时间常数卡死。梯形法是 A-stable 的，步长
    可以放大一个数量级以上。这里用 `I − dt/2·A` 作近似雅可比做牛顿迭代，
    每次迭代只需一次 `rhs`（含一次电压求解）。

    迭代不收敛时必须抛错：静默返回未收敛的 `x1` 会让上层误报
    `converged=True`。失败时请减小 `dt` 或改用 `rk4`。
    """
    f0 = system.rhs(x)
    if solver is None:
        solver = _trapz_solver(system, dt)
    x1 = x + dt * f0
    scale = max(1.0, float(np.max(np.abs(x1))))
    limit = tol * scale
    converged = False
    for _ in range(max_iter):
        r = x1 - x - 0.5 * dt * (f0 + system.rhs(x1))
        if float(np.max(np.abs(r))) < limit:
            converged = True
            break
        step = solver.solve(r)
        x1 = x1 - step
        if float(np.max(np.abs(step))) < limit:
            # 步长已经不动了：再核一次残差，够小才算收敛
            r = x1 - x - 0.5 * dt * (f0 + system.rhs(x1))
            converged = float(np.max(np.abs(r))) < limit
            break
    if not converged:
        r = x1 - x - 0.5 * dt * (f0 + system.rhs(x1))
        raise RuntimeError(
            f"梯形法未收敛（残差 {float(np.max(np.abs(r))):.2e}）；"
            f"请减小 dt 或改用 rk4")
    return x1


def _step(system, x, dt, integrator, solver=None):
    if integrator == "euler":
        return x + dt * system.rhs(x)
    if integrator in ("trapz", "trapezoidal"):
        return _trapz_step(system, x, dt, solver)
    return _rk4_step(system.rhs, x, dt)


def _limit_states(system, x):
    """积分步后钳位带限幅的状态（AVR 的 vr1 / vf）。

    PSAT 在 `fcall` 里直接改 `DAE.x`；显式积分器只能在这里补一次，
    效果等价于把状态投影回限幅区间。
    """
    fn = getattr(system, "enforce_state_limits", None)
    return fn(x) if fn is not None else x


def _capture(system, x):
    fn = getattr(system, "outputs", None)
    if fn is None:
        raise TypeError(
            f"{type(system).__name__} 不支持 record=True（没有 outputs()）")
    return fn(x)


def _output_meta(system):
    meta = {}
    net = getattr(system, "net", None)
    if net is not None:
        meta["bus"] = [b.i for b in net.buses]
    machs = getattr(system, "machines", None)
    if machs is not None:
        meta["machine_bus"] = [m.bus for m in machs]
    return meta


def _collect(samples, system):
    out = {key: np.asarray([s[key] for s in samples], dtype=float)
           for key in samples[0]}
    out.update(_output_meta(system))
    return out


def simulate(system, dx0: Optional[np.ndarray] = None, t_end: float = 1.0,
             dt: float = 1e-3, integrator: str = "rk4", record: bool = False):
    """从平衡点出发、施加初始扰动 dx0 后积分。

    integrator = "rk4"（默认，显式四阶）/ "trapz"（隐式梯形，A-stable，
    适合带 AVR 的刚性系统）/ "euler"。

    record=True 时额外返回代数轨迹 dict：`vm`、`va`（形状 (n_steps+1, 母线数)）、
    `pe`（形状 (n_steps+1, 机组数)），以及 `bus` / `machine_bus` 标签。

    返回 (t, X) 或 (t, X, outputs)。
    """
    x0 = np.array(system.x0, dtype=float)
    if dx0 is not None:
        x0 = x0 + np.asarray(dx0, dtype=float)

    n_steps = int(round(t_end / dt))
    t = np.linspace(0.0, n_steps * dt, n_steps + 1)
    X = np.zeros((n_steps + 1, len(x0)))
    X[0] = x0
    x = x0
    samples = [_capture(system, x)] if record else None
    solver = (_trapz_solver(system, dt)
              if integrator in ("trapz", "trapezoidal") else None)
    for k in range(n_steps):
        x = _step(system, x, dt, integrator, solver)
        x = _limit_states(system, x)
        X[k + 1] = x
        if samples is not None:
            samples.append(_capture(system, x))
    if samples is not None:
        return t, X, _collect(samples, system)
    return t, X


def simulate_events(system, events, t_end, dt=1e-3, dx0=None, integrator="rk4",
                    record: bool = False):
    """带事件的时间仿真。

    events 是 [(时刻, 动作)]，动作接收 system 作参数，例如：
        (0.1, lambda s: s.apply_fault(5))     # 母线 5 短路
        (0.2, lambda s: s.clear_faults())     # 切除故障
        (0.3, lambda s: s.trip_branch(3))     # 断开第 3 条支路

    事件在对应时刻的积分步之前生效；t=0 的事件在记录初始点之前生效，
    因此 record=True 时第一条输出就是故障后的电压。返回 (t, X, marks, info)
    或 (t, X, marks, info, outputs)。
    """
    x0 = np.array(system.x0, dtype=float)
    if dx0 is not None:
        x0 = x0 + np.asarray(dx0, dtype=float)
    ev = sorted(events, key=lambda e: e[0])
    n_steps = int(round(t_end / dt))
    t = np.linspace(0.0, n_steps * dt, n_steps + 1)
    X = np.zeros((n_steps + 1, len(x0)))
    X[0] = x0
    x = x0
    marks = []
    k = 0
    # 先处理 t=0 的事件，保证第一条代数输出反映的是故障后的网络
    while k < len(ev) and ev[k][0] <= 1e-12:
        ev[k][1](system)
        marks.append((ev[k][0], 0))
        k += 1
    samples = None
    if record:
        try:
            samples = [_capture(system, x)]
        except RuntimeError as exc:
            # t=0 的代数方程就无解（例如金属性短路），没有可记录的轨迹
            info = {"converged": False, "t_diverged": 0.0, "reason": str(exc)}
            return t[:1], X[:1], marks, info, {}
    solver = (_trapz_solver(system, dt)
              if integrator in ("trapz", "trapezoidal") else None)
    for step in range(n_steps):
        now = step * dt
        while k < len(ev) and now >= ev[k][0] - 1e-12:
            ev[k][1](system)
            marks.append((ev[k][0], step))
            k += 1
        try:
            x = _step(system, x, dt, integrator, solver)
        except RuntimeError as exc:
            # 失败步的 x 从未赋值，不能把它塞进返回值：只返回到最后一个
            # 成功积分的时刻（t[step]），否则末尾会多出一行全 0。
            if samples is not None:
                return (t[:step + 1], X[:step + 1], marks,
                        {"converged": False, "t_diverged": now,
                         "reason": str(exc)},
                        _collect(samples, system))
            return t[:step + 1], X[:step + 1], marks, {"converged": False,
                                                       "t_diverged": now, "reason": str(exc)}
        x = _limit_states(system, x)
        X[step + 1] = x
        if samples is not None:
            samples.append(_capture(system, x))
    info = {"converged": True, "t_diverged": None, "reason": None}
    if samples is not None:
        return t, X, marks, info, _collect(samples, system)
    return t, X, marks, info


def linear_response(system, dx0, t):
    """线性化系统的响应：dx(t) = exp(A·t)·dx0（用特征分解算矩阵指数）。"""
    A = np.asarray(system.A, dtype=float)
    dx0 = np.asarray(dx0, dtype=float)
    w, V = np.linalg.eig(A)
    Vinv = np.linalg.inv(V)
    c = Vinv @ dx0
    out = np.zeros((len(t), len(dx0)))
    for k, tk in enumerate(t):
        out[k] = np.real(V @ (np.exp(w * tk) * c))
    return out


def oscillation_metrics(t, dx):
    """从状态轨迹里量取振荡频率与衰减率（过零点计数 + 包络拟合）。"""
    dx = np.asarray(dx, dtype=float)
    # 去均值
    y = dx - dx.mean()
    # 过零点
    sign = np.signbit(y)
    crossings = np.where(sign[1:] != sign[:-1])[0]
    if len(crossings) < 2:
        return {"freq_hz": 0.0, "decay": 0.0}
    periods = 2.0 * np.diff(t[crossings])
    freq = 1.0 / np.mean(periods) if np.mean(periods) > 0 else 0.0
    # 峰值包络做指数拟合
    peaks = []
    for k in range(1, len(y) - 1):
        if abs(y[k]) > abs(y[k - 1]) and abs(y[k]) > abs(y[k + 1]):
            peaks.append((t[k], abs(y[k])))
    decay = 0.0
    if len(peaks) >= 3:
        ts = np.array([p[0] for p in peaks])
        vs = np.log(np.array([p[1] for p in peaks]) + 1e-300)
        slope = np.polyfit(ts, vs, 1)[0]
        decay = float(-slope)
    return {"freq_hz": float(freq), "decay": decay}
