"""潮流求解器：Newton-Raphson（极坐标）与快速解耦（XB）。

有 numpy 时用 numpy 解线性方程组，没有就退回纯 Python 的高斯消元。
功能不因依赖而打折扣，只是速度不同。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

from .network import PQ, PV, SLACK, Network

try:                                    # 有就用，没有也能跑
    import numpy as _np
    HAVE_NUMPY = True
except Exception:                       # pragma: no cover
    _np = None
    HAVE_NUMPY = False

VM_MIN_DEFAULT = 0.95
VM_MAX_DEFAULT = 1.05
LOADING_MAX_DEFAULT = 100.0


@dataclass
class PFOptions:
    algorithm: str = "nr"          # "nr" | "fd"
    tol: float = 1e-10
    max_iter: int = 30
    init: str = "flat"             # "flat" | "warm"（warm=用算例里给的初值）
    enforce_q_limits: bool = False
    verbose: bool = False
    vm_min: Optional[float] = None      # None = 用算例自带的母线限值
    vm_max: Optional[float] = None
    loading_max: float = LOADING_MAX_DEFAULT
    check_pv_buses: bool = False        # PV 母线电压是设定值，默认不判越限


class PFError(RuntimeError):
    pass


# ---------------------- 线性求解 ----------------------

def _solve(a: List[List[float]], b: List[float]) -> List[float]:
    if HAVE_NUMPY:
        return _np.linalg.solve(_np.asarray(a, dtype=float), _np.asarray(b, dtype=float)).tolist()
    n = len(b)
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-14:
            raise ZeroDivisionError(f"矩阵在第 {col} 列奇异")
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            b[col], b[piv] = b[piv], b[col]
        pivot = a[col][col]
        row_c = a[col]
        for r in range(col + 1, n):
            factor = a[r][col] / pivot
            if factor == 0.0:
                continue
            a[r][col] = 0.0
            row_r = a[r]
            for c in range(col + 1, n):
                row_r[c] -= factor * row_c[c]
            b[r] -= factor * b[col]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = b[r] - sum(a[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / a[r][r]
    return x


# ---------------------- 功率与雅可比 ----------------------

def calc_pq(net: Network, vm, va):
    """返回各节点注入功率 (P, Q)，pu。注意是“由电压算出来的”，不是给定值。"""
    n = net.n
    y = net.ybus
    p = [0.0] * n
    q = [0.0] * n
    if HAVE_NUMPY:
        v = _np.asarray(vm) * _np.exp(1j * _np.asarray(va))
        s = v * _np.conj(_np.asarray(y) @ v)
        return s.real.tolist(), s.imag.tolist()
    for i in range(n):
        vi = vm[i]
        acc_p = 0.0
        acc_q = 0.0
        row = y[i]
        for j in range(n):
            yij = row[j]
            if yij == 0j:
                continue
            theta = va[i] - va[j]
            g = yij.real
            b = yij.imag
            cos_t = math.cos(theta)
            sin_t = math.sin(theta)
            vj = vm[j]
            acc_p += vj * (g * cos_t + b * sin_t)
            acc_q += vj * (g * sin_t - b * cos_t)
        p[i] = vi * acc_p
        q[i] = vi * acc_q
    return p, q


def jacobian(net: Network, vm, va, p, q, angle_idx, vmag_idx):
    n = net.n
    y = net.ybus
    na = len(angle_idx)
    nv = len(vmag_idx)
    size = na + nv
    if HAVE_NUMPY:
        return _jacobian_numpy(net, vm, va, p, q, angle_idx, vmag_idx)
    j = [[0.0] * size for _ in range(size)]
    for a, i in enumerate(angle_idx):
        for b, k in enumerate(angle_idx):
            if i == k:
                j[a][b] = -q[i] - y[i][i].imag * vm[i] * vm[i]
            else:
                yik = y[i][k]
                if yik == 0j:
                    continue
                theta = va[i] - va[k]
                j[a][b] = vm[i] * vm[k] * (yik.real * math.sin(theta) - yik.imag * math.cos(theta))
        for b, k in enumerate(vmag_idx):
            if i == k:
                j[a][na + b] = p[i] / vm[i] + y[i][i].real * vm[i]
            else:
                yik = y[i][k]
                if yik == 0j:
                    continue
                theta = va[i] - va[k]
                j[a][na + b] = vm[i] * (yik.real * math.cos(theta) + yik.imag * math.sin(theta))
    for a, i in enumerate(vmag_idx):
        for b, k in enumerate(angle_idx):
            if i == k:
                j[na + a][b] = p[i] - y[i][i].real * vm[i] * vm[i]
            else:
                yik = y[i][k]
                if yik == 0j:
                    continue
                theta = va[i] - va[k]
                j[na + a][b] = -vm[i] * vm[k] * (yik.real * math.cos(theta) + yik.imag * math.sin(theta))
        for b, k in enumerate(vmag_idx):
            if i == k:
                j[na + a][na + b] = q[i] / vm[i] - y[i][i].imag * vm[i]
            else:
                yik = y[i][k]
                if yik == 0j:
                    continue
                theta = va[i] - va[k]
                j[na + a][na + b] = vm[i] * (yik.real * math.sin(theta) - yik.imag * math.cos(theta))
    return j


def _jacobian_numpy(net, vm, va, p, q, angle_idx, vmag_idx):
    """向量化版本，与上面的标量版本逐项等价。"""
    np = _np
    y = np.asarray(net.ybus)
    vm = np.asarray(vm, dtype=float)
    va = np.asarray(va, dtype=float)
    p = np.asarray(p)
    q = np.asarray(q)

    ai = np.asarray(angle_idx, dtype=int)
    vi = np.asarray(vmag_idx, dtype=int)
    na, nv = len(ai), len(vi)

    theta = va[ai][:, None] - va[ai][None, :]
    Y = y[np.ix_(ai, ai)]
    G, B = Y.real, Y.imag
    Vm = vm[ai][:, None] * vm[ai][None, :]
    H = Vm * (G * np.sin(theta) - B * np.cos(theta))
    np.fill_diagonal(H, -q[ai] - np.diag(y)[ai].imag * vm[ai] ** 2)
    H[np.abs(Y) == 0] = 0.0
    np.fill_diagonal(H, -q[ai] - np.diag(y)[ai].imag * vm[ai] ** 2)

    Yav = y[np.ix_(ai, vi)]
    G2, B2 = Yav.real, Yav.imag
    th2 = va[ai][:, None] - va[vi][None, :]
    N = vm[ai][:, None] * (G2 * np.cos(th2) + B2 * np.sin(th2))
    eqmask = ai[:, None] == vi[None, :]
    N[eqmask] = (p[ai] / vm[ai] + np.diag(y)[ai].real * vm[ai])[:, None].repeat(nv, axis=1)[eqmask]

    Yva = y[np.ix_(vi, ai)]
    G3, B3 = Yva.real, Yva.imag
    th3 = va[vi][:, None] - va[ai][None, :]
    M = -vm[vi][:, None] * vm[ai][None, :] * (G3 * np.cos(th3) + B3 * np.sin(th3))
    eqmask3 = vi[:, None] == ai[None, :]
    M[eqmask3] = (p[vi] - np.diag(y)[vi].real * vm[vi] ** 2)[:, None].repeat(na, axis=1)[eqmask3]

    Yvv = y[np.ix_(vi, vi)]
    G4, B4 = Yvv.real, Yvv.imag
    th4 = va[vi][:, None] - va[vi][None, :]
    L = vm[vi][:, None] * (G4 * np.sin(th4) - B4 * np.cos(th4))
    eqmask4 = vi[:, None] == vi[None, :]
    L[eqmask4] = (q[vi] / vm[vi] - np.diag(y)[vi].imag * vm[vi])[:, None].repeat(nv, axis=1)[eqmask4]

    return np.block([[H, N], [M, L]])


# ---------------------- 结果对象 ----------------------

class PFResult:
    def __init__(self, net: Network, vm, va, iterations: int, converged: bool,
                 history: List[float], options: PFOptions, q_limited=()):
        self.net = net
        self.vm = vm
        self.va = va
        self.iterations = iterations
        self.converged = converged
        self.history = history
        self.options = options
        self.q_limited = tuple(q_limited)
        self.branch_flows = []
        self.loading_percent = []
        self._compute_flows()

    def _compute_flows(self):
        net = self.net
        v = [self.vm[k] * complex(math.cos(self.va[k]), math.sin(self.va[k]))
             for k in range(net.n)]
        flows = []
        loading = []
        for br, (yff, yft, ytf, ytt) in zip(net.branches, net.br_adm):
            if not br.in_service:
                flows.append((br.f, br.t, 0.0, 0.0, 0.0, 0.0))
                loading.append(0.0)
                continue
            f = net.pos[br.f]
            t = net.pos[br.t]
            i_f = yff * v[f] + yft * v[t]
            i_t = ytf * v[f] + ytt * v[t]
            s_f = v[f] * i_f.conjugate()
            s_t = v[t] * i_t.conjugate()
            flows.append((br.f, br.t, s_f.real, s_f.imag, s_t.real, s_t.imag))
            smax = max(abs(s_f), abs(s_t)) * net.baseMVA
            loading.append(smax / br.rate_a * 100.0 if br.rate_a > 0 else 0.0)
        self.branch_flows = flows
        self.loading_percent = loading

    # ---- 派生量 ----
    @property
    def total_loss_mw(self) -> float:
        return sum(f[2] + f[4] for f in self.branch_flows) * self.net.baseMVA

    @property
    def total_loss_mvar(self) -> float:
        return sum(f[3] + f[5] for f in self.branch_flows) * self.net.baseMVA

    def bus_injections(self):
        return calc_pq(self.net, self.vm, self.va)

    def gen_output(self):
        """各机出力 (bus, P_MW, Q_Mvar)。

        同一母线挂多台机时，母线总出力按各机 `Pg`/`Qg` 设定值的比例分摊
        （设定值全为 0 时均分），保证求和等于母线总注入，不会重复计数。
        """
        p_inj, q_inj = self.bus_injections()
        base = self.net.baseMVA
        by_bus = {}
        for g in self.net.gens:
            if g.in_service:
                by_bus.setdefault(g.bus, []).append(g)
        out = []
        for g in self.net.gens:
            if not g.in_service:
                out.append((g.bus, 0.0, 0.0))
                continue
            k = self.net.pos[g.bus]
            p_tot = (p_inj[k] + self.net.buses[k].pd) * base
            q_tot = (q_inj[k] + self.net.buses[k].qd) * base
            peers = by_bus[g.bus]
            if len(peers) == 1:
                p_g, q_g = p_tot, q_tot
            else:
                def share(total, key):
                    vals = [getattr(x, key) for x in peers]
                    # 平衡机/部分 PV 机的设定值可能是 0（实际出力由潮流解出），
                    # 这种时候按台数均分，避免把全部出力都判给非零的那台
                    if any(v <= 0 for v in vals) or sum(vals) <= 0:
                        return total / len(peers)
                    return total * (getattr(g, key) / sum(vals))

                p_g = share(p_tot, "pg")
                q_g = share(q_tot, "qg")
            out.append((g.bus, p_g, q_g))
        return out

    def voltages(self):
        return [(b.i, self.vm[k], self.va[k] * 180.0 / math.pi)
                for k, b in enumerate(self.net.buses)]

    def max_mismatch(self) -> float:
        p_spec, q_spec = self.net.injections()
        p, q = self.bus_injections()
        slack = self.net.slack_index
        errs = [abs(p_spec[i] - p[i]) for i in range(self.net.n) if i != slack]
        errs += [abs(q_spec[i] - q[i]) for i in self.net.pq]
        return max(errs) if errs else 0.0

    # ---- 越限 ----
    def violations(self):
        """越限检查。默认用算例自带的母线限值，options 里显式给了就覆盖。"""
        opt = self.options
        vm = self.vm
        low, high = [], []
        for k, b in enumerate(self.net.buses):
            if not opt.check_pv_buses and b.type != PQ:
                continue
            lo = opt.vm_min if opt.vm_min is not None else b.vmin
            hi = opt.vm_max if opt.vm_max is not None else b.vmax
            if vm[k] < lo:
                low.append((b.i, vm[k]))
            elif vm[k] > hi:
                high.append((b.i, vm[k]))
        overload = [(self.net.branches[i].f, self.net.branches[i].t, p)
                    for i, p in enumerate(self.loading_percent) if p > opt.loading_max]
        return {"vm_low": low, "vm_high": high, "overload": overload}

    def summary(self) -> str:
        vm = self.vm
        out = [f"[{self.net.name}] {'收敛' if self.converged else '未收敛'} · "
               f"{self.options.algorithm.upper()} · 迭代 {self.iterations} 次 · "
               f"最大不平衡 {self.history[-1]:.2e} pu"]
        out.append(f"电压 {min(vm):.4f} ~ {max(vm):.4f} pu"
                   f"（最低母线 {self.net.buses[vm.index(min(vm))].i}，"
                   f"最高 {self.net.buses[vm.index(max(vm))].i}）")
        out.append(f"损耗 {self.total_loss_mw:.4f} MW / {self.total_loss_mvar:.4f} Mvar")
        v = self.violations()
        if v["vm_low"]:
            out.append(f"电压越下限 {len(v['vm_low'])} 条："
                       + "，".join(f"#{i}={x:.4f}" for i, x in v["vm_low"][:8]))
        if v["vm_high"]:
            out.append(f"电压越上限 {len(v['vm_high'])} 条："
                       + "，".join(f"#{i}={x:.4f}" for i, x in v["vm_high"][:8]))
        if v["overload"]:
            out.append(f"支路过载 {len(v['overload'])} 条："
                       + "，".join(f"{f}-{t}={p:.1f}%" for f, t, p in v["overload"][:8]))
        if self.q_limited:
            out.append(f"PV 转 PQ（无功越限）：{sorted(self.q_limited)}")
        return "\n".join(out)


# ---------------------- 初值 ----------------------

def _initial_state(net: Network, options: PFOptions):
    """初值。PV/平衡母线的电压设定值取自机组 Vg（与 MATPOWER 一致），
    因为同一母线上可能挂多台机，bus 表里的 Vm 未必是最新的设定。"""
    vg_by_bus = {}
    for g in net.gens:
        if g.in_service and g.bus not in vg_by_bus:
            vg_by_bus[g.bus] = g.vg

    if options.init == "flat":
        vm = [1.0] * net.n
        va = [0.0] * net.n
    else:
        vm = [b.vm for b in net.buses]
        va = [b.va for b in net.buses]
    for b in net.buses:
        k = net.pos[b.i]
        if b.type == SLACK:
            # MATPOWER 的约定：平衡节点的相角保持算例给定值（不强制归零）
            vm[k] = vg_by_bus.get(b.i, b.vm)
            va[k] = b.va
        elif b.type == PV:
            vm[k] = vg_by_bus.get(b.i, b.vm)
    return vm, va


def _apply_q_limits(net, vm, va, q_spec, limited, qg_by_bus):
    """检查 PV 节点的无功越限，越限的转成 PQ 并固定 Q。返回是否有改动。"""
    changed = False
    q_solved = calc_pq(net, vm, va)[1]
    for k, b in enumerate(net.buses):
        if b.type != PV:
            continue
        qmin, qmax = qg_by_bus.get(b.i, (None, None))
        if qmin is None:
            continue
        qg = q_solved[k] + b.qd
        if qg > qmax + 1e-9:
            b.type = PQ
            q_spec[k] = qmax - b.qd
            limited.add(b.i)
            changed = True
        elif qg < qmin - 1e-9:
            b.type = PQ
            q_spec[k] = qmin - b.qd
            limited.add(b.i)
            changed = True
    return changed


def _q_limits_by_bus(net):
    out = {}
    for g in net.gens:
        if not g.in_service:
            continue
        lo, hi = out.get(g.bus, (0.0, 0.0))
        out[g.bus] = (lo + g.qmin, hi + g.qmax)
    return out


# ---------------------- Newton-Raphson ----------------------

def newton_raphson(net: Network, options: Optional[PFOptions] = None) -> PFResult:
    opt = options or PFOptions()
    if opt.algorithm not in ("nr", "fd"):
        opt = PFOptions(**{**opt.__dict__, "algorithm": "nr"})
    net.check_connected()

    p_spec, q_spec = net.injections()
    vm, va = _initial_state(net, opt)
    slack = net.slack_index
    angle_idx = [k for k in range(net.n) if k != slack]
    q_limits = _q_limits_by_bus(net)
    limited = set()
    history: List[float] = []
    it = 0

    for outer in range(6):
        vmag_idx = net.pq
        converged = False
        for it in range(1, opt.max_iter + 1):
            p, q = calc_pq(net, vm, va)
            mis = [p_spec[i] - p[i] for i in angle_idx]
            mis += [q_spec[i] - q[i] for i in vmag_idx]
            err = max(abs(m) for m in mis) if mis else 0.0
            history.append(err)
            if opt.verbose:
                print(f"  [NR] iter {it:2d}  max|Δ| = {err:.3e}")
            if err < opt.tol:
                converged = True
                break
            jac = jacobian(net, vm, va, p, q, angle_idx, vmag_idx)
            dx = _solve(jac, mis)
            na = len(angle_idx)
            for a, i in enumerate(angle_idx):
                va[i] += dx[a]
            for b, i in enumerate(vmag_idx):
                vm[i] += dx[na + b]

        if not opt.enforce_q_limits or not net.pv:
            break
        if not _apply_q_limits(net, vm, va, q_spec, limited, q_limits):
            break
        # 有节点转成 PQ，需要收缩平衡机出力后重解
        vm, va = _initial_state(net, opt)

    return PFResult(net, vm, va, it, converged, history or [float("inf")], opt, limited)


# ---------------------- 快速解耦（XB） ----------------------

def _bp_matrix(net: Network):
    """B'：只取支路电抗 1/x（不含电阻、并联、变比）。"""
    n = net.n
    b = [[0.0] * n for _ in range(n)]
    for br in net.branches:
        if not br.in_service or br.x == 0.0:
            continue
        f, t = net.pos[br.f], net.pos[br.t]
        val = 1.0 / br.x
        b[f][f] += val
        b[t][t] += val
        b[f][t] -= val
        b[t][f] -= val
    return b


def _bpp_matrix(net: Network):
    """B''：取 -imag(Ybus)，含并联与变比。"""
    return [[(-y.imag) for y in row] for row in net.ybus]


def fast_decoupled(net: Network, options: Optional[PFOptions] = None) -> PFResult:
    opt = options or PFOptions()
    opt = PFOptions(**{**opt.__dict__, "algorithm": "fd", "tol": max(opt.tol, 1e-9)})
    net.check_connected()

    p_spec, q_spec = net.injections()
    vm, va = _initial_state(net, opt)
    slack = net.slack_index
    angle_idx = [k for k in range(net.n) if k != slack]
    q_limits = _q_limits_by_bus(net)
    limited = set()
    history = []
    it = 0

    bp_full = _bp_matrix(net)
    bpp_full = _bpp_matrix(net)

    for outer in range(6):
        vmag_idx = net.pq
        converged = False
        # 子矩阵
        bp = [[bp_full[i][j] for j in angle_idx] for i in angle_idx]
        bpp = [[bpp_full[i][j] for j in vmag_idx] for i in vmag_idx]

        for it in range(1, opt.max_iter + 1):
            p, q = calc_pq(net, vm, va)
            dp = [p_spec[i] - p[i] for i in angle_idx]
            dq = [q_spec[i] - q[i] for i in vmag_idx]
            err = max(max((abs(x) for x in dp), default=0.0),
                      max((abs(x) for x in dq), default=0.0))
            history.append(err)
            if opt.verbose:
                print(f"  [FD] iter {it:2d}  max|Δ| = {err:.3e}")
            if err < opt.tol:
                converged = True
                break

            # Δθ = H⁻¹ ΔP，其中 H ≈ Bbus（diag=Σ1/x, off=-1/x）
            rhs_p = [dp[a] / vm[i] for a, i in enumerate(angle_idx)]
            d_theta = _solve(bp, rhs_p)
            for a, i in enumerate(angle_idx):
                va[i] += d_theta[a]

            p, q = calc_pq(net, vm, va)
            dq = [q_spec[i] - q[i] for i in vmag_idx]
            # ΔV = L⁻¹ ΔQ，其中 L ≈ -imag(Ybus)
            rhs_q = [dq[b] / vm[i] for b, i in enumerate(vmag_idx)]
            d_v = _solve(bpp, rhs_q)
            for b, i in enumerate(vmag_idx):
                vm[i] += d_v[b]

        if not opt.enforce_q_limits or not net.pv:
            break
        if not _apply_q_limits(net, vm, va, q_spec, limited, q_limits):
            break
        vm, va = _initial_state(net, opt)

    return PFResult(net, vm, va, it, converged, history or [float("inf")], opt, limited)


# ---------------------- 统一入口 ----------------------

def solve(net: Network, options: Optional[PFOptions] = None) -> PFResult:
    opt = options or PFOptions()
    if opt.algorithm == "fd":
        return fast_decoupled(net, opt)
    return newton_raphson(net, opt)
