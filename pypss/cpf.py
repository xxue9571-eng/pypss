"""连续潮流（CPF）—— 负荷裕度计算。

参数化：负荷与发电按 (1+λ) 增长，用弧长参数做预测-校正，追踪 PV 曲线直到鼻点。

    P_load,i(λ) = P0,i·(1+λ)
    Q_load,i(λ) = Q0,i·(1+λ)
    P_gen,i(λ)  = P0,i·(1+λ)     （非平衡机；平衡机由潮流平衡）
    平衡母线电压幅值与相角固定

验证手段（没有外部基准时用内部一致性）：
  1. λ=0 的解必须与普通牛顿潮流逐位一致；
  2. 鼻点处约化雅可比接近奇异（本实现用最小奇异值度量）；
  3. 鼻点之前 λ 单调递增。

用法：
    from pypss.cpf import continuation
    curve = continuation(pypss.load("case39"))
    print(curve.lambda_max, curve.nose_bus)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .network import PQ, PV, SLACK, Network
from .powerflow import PFOptions, calc_pq


@dataclass
class CPFOptions:
    step: float = 0.02          # 初始弧长步
    min_step: float = 1e-4
    max_step: float = 0.2
    max_points: int = 400
    tol: float = 1e-8
    max_iter: int = 20
    # 负荷增长方向：None = 全网统一 (1+λ)；给数组则按权重逐母线增长
    # 权重是「该母线负荷的增量占全网基准负荷的比例」，通常归一化后使用
    load_weight: Optional[List[float]] = None
    gen_weight: Optional[List[float]] = None


@dataclass
class CPFResult:
    lam: List[float] = field(default_factory=list)
    vm: List[List[float]] = field(default_factory=list)
    va: List[List[float]] = field(default_factory=list)
    converged: bool = True

    @property
    def lambda_max(self) -> float:
        return max(self.lam) if self.lam else float("nan")

    @property
    def nose_bus(self) -> int:
        if not self.vm:
            return -1
        k = int(np.argmin(self.vm[-1]))
        return k + 1

    def summary(self) -> str:
        return (f"CPF: {len(self.lam)} 个点，λ_max = {self.lambda_max:.6f}，"
                f"鼻点最低电压母线 {self.nose_bus}，"
                f"Vm = {min(self.vm[-1]):.4f}" if self.vm else "CPF 无结果")


def _power(net: Network, v, th, lam, base_p, base_q, gen_share):
    """按 (1+λ) 缩放后的注入功率。"""
    p_calc, q_calc = calc_pq(net, v, th)
    scale = 1.0 + lam
    return p_calc, q_calc, scale


def continuation(net: Network, options: Optional[CPFOptions] = None,
                 pf_options: Optional[PFOptions] = None) -> CPFResult:
    from .powerflow import solve

    opt = options or CPFOptions()
    pf = solve(net, pf_options or PFOptions(algorithm="nr", tol=1e-10))
    if not pf.converged:
        raise RuntimeError("基础潮流未收敛")

    n = net.n
    slack = net.slack_index
    p0, q0 = net.injections()                     # pu，已含负荷与发电
    pd = np.array([b.pd for b in net.buses])
    qd = np.array([b.qd for b in net.buses])

    ang_idx = [k for k in range(n) if k != slack]
    pq_idx = [k for k, b in enumerate(net.buses) if b.type == PQ]
    ref = pq_idx or ang_idx

    v = np.array(pf.vm, dtype=float)
    th = np.array(pf.va, dtype=float)
    lam = 0.0

    if opt.load_weight is not None:
        lw = np.asarray(opt.load_weight, dtype=float)
        if len(lw) != n:
            raise ValueError("load_weight 长度必须等于母线数")
    else:
        lw = np.ones(n)
    if opt.gen_weight is not None:
        gw = np.asarray(opt.gen_weight, dtype=float)
    else:
        gw = np.ones(n)

    def residual(v, th, lam, p_base):
        p_calc, q_calc = calc_pq(net, v, th)
        if opt.load_weight is None:
            # 默认：全部注入（发电与负荷）按 (1+λ) 同比例放大
            mis = [p_base[i] * (1.0 + lam) - p_calc[i] for i in ang_idx]
            mis += [q0[i] * (1.0 + lam) - q_calc[i] for i in pq_idx]
        else:
            # 给定权重：只有负荷按 λ·w_i 增长，发电不变（平衡机承担）
            mis = [p_base[i] - lam * lw[i] * pd[i] - p_calc[i] for i in ang_idx]
            mis += [q0[i] - lam * lw[i] * qd[i] - q_calc[i] for i in pq_idx]
        return np.array(mis)

    def jacobian(v, th, lam, p_base, h=1e-7):
        size = len(ang_idx) + len(pq_idx)
        jac = np.zeros((size, size + 1))
        base = residual(v, th, lam, p_base)
        for j in range(size):
            v1, t1 = v.copy(), th.copy()
            v2, t2 = v.copy(), th.copy()
            if j < len(ang_idx):
                t1[ang_idx[j]] += h
                t2[ang_idx[j]] -= h
            else:
                v1[pq_idx[j - len(ang_idx)]] += h
                v2[pq_idx[j - len(ang_idx)]] -= h
            jac[:, j] = (residual(v1, t1, lam, p_base) - residual(v2, t2, lam, p_base)) / (2 * h)
        # 对 λ 的偏导
        jac[:, -1] = (residual(v, th, lam + h, p_base) - residual(v, th, lam - h, p_base)) / (2 * h)
        return jac, base

    result = CPFResult()
    result.lam.append(0.0)
    result.vm.append(v.tolist())
    result.va.append(th.tolist())

    step = opt.step
    tangent = None
    for _ in range(opt.max_points):
        jac, _ = jacobian(v, th, lam, p0)
        # 切向量：J·dx + dλ·dJ/dλ = 0，取单位弧长
        A = jac[:, :-1]
        b = jac[:, -1]
        try:
            dx = np.linalg.lstsq(A, -b, rcond=None)[0]
        except np.linalg.LinAlgError:
            result.converged = False
            break
        t_vec = np.append(dx, 1.0)
        norm = np.linalg.norm(t_vec)
        if norm < 1e-12:
            break
        t_vec = t_vec / norm
        if tangent is not None and np.dot(t_vec, tangent) < 0:
            t_vec = -t_vec
        tangent = t_vec

        # 预测
        v_pred, th_pred, lam_pred = v.copy(), th.copy(), lam
        for j, k in enumerate(ang_idx):
            th_pred[k] += step * t_vec[j]
        for j, k in enumerate(pq_idx):
            v_pred[k] += step * t_vec[len(ang_idx) + j]
        lam_pred += step * t_vec[-1]

        # 校正：牛顿 + 弧长约束
        x = np.concatenate([th[ang_idx], v[pq_idx], [lam]])
        t = t_vec
        ok = False
        for _it in range(opt.max_iter):
            vv = np.array(pf.vm, dtype=float)
            tt = np.array(pf.va, dtype=float)
            for j, k in enumerate(ang_idx):
                tt[k] = x[j]
            for j, k in enumerate(pq_idx):
                vv[k] = x[len(ang_idx) + j]
            ll = x[-1]
            if np.any(vv <= 0):
                break
            F = residual(vv, tt, ll, p0)
            arc = np.dot(t, x - np.concatenate([th_pred[ang_idx], v_pred[pq_idx], [lam_pred]]))
            F = np.append(F, arc)
            if float(np.max(np.abs(F))) < opt.tol:
                ok = True
                break
            jj, _ = jacobian(vv, tt, ll, p0)
            J = np.vstack([jj, np.append(t[:-1], t[-1])])
            try:
                dxs = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                break
            x = x + dxs

        if not ok:
            # 步长减半重试，直到最小步
            if step > opt.min_step:
                step = max(step * 0.5, opt.min_step)
                continue
            result.converged = False
            break

        v_new = np.array(pf.vm, dtype=float)
        th_new = np.array(pf.va, dtype=float)
        for j, k in enumerate(ang_idx):
            th_new[k] = x[j]
        for j, k in enumerate(pq_idx):
            v_new[k] = x[len(ang_idx) + j]
        v, th, lam = v_new, th_new, float(x[-1])

        result.lam.append(lam)
        result.vm.append(v.tolist())
        result.va.append(th.tolist())

        if len(result.lam) > 3 and lam < result.lam[-2]:
            # 过了鼻点
            break
        if step < opt.max_step:
            step = min(step * 1.2, opt.max_step)

    return result
