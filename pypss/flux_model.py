"""Model V Type 3（5.3 阶）—— 磁链形式的同步机模型。

状态（每台机 5 个）：δ, ω, e'q, ψd, ψq

来源：@SYclass/fcall.m 的 is53 分支、gcall.m、setx0.m

定子（用磁链表示）：
    I_d = (e'q - ψd) / xd
    I_q = -ψq / xq

微分：
    dψd/dt = rad·(v·sin(δ-θ) + ra·Iq + ω·ψq)
    dψq/dt = rad·(v·cos(δ-θ) + ra·Id - ω·ψd)
    de'q/dt = ( a534·(Vf - e'q) - a531·dψd/dt ) / (1 - a531)
    a531 = (xd - x'd)/xd,  a534 = 1/T'd0

初始化（setx0.m is53）：
    ψd = ra·Iq + vq
    ψq = -(ra·Id + vd)
    e'q = ψd + xd·Id

特征值已与 PSAT 对齐（15/15，见 tests/test_model_v3.py）。
注意磁链方程里的电阻项：dψd 用 Id、dψq 用 Iq（fcall.m is53）；
基准算例 Ra=0 时这一项为零，因此必须用 Ra>0 的算例才能覆盖
（tests/test_armature_resistance.py）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from .dynamics import ModeDict, check_unique_machine_buses

from . import loads
from .events import EventMixin
from .network import Network
from .powerflow import PFOptions, solve


@dataclass
class FluxMachine:
    bus: int
    H: float
    D: float = 0.0
    Ra: float = 0.0
    Xd: float = 1.5
    Xq: float = 1.5
    Xd_prime: float = 0.3
    Td0: float = 6.0


class FluxLinkageSystem(EventMixin):
    """Model V.3：每台机 5 个状态，代数变量为各母线 (v, θ)。"""

    def __init__(self, net: Network, machines: List[FluxMachine],
                 freq: float = 50.0, pf_options: Optional[PFOptions] = None,
                 load_model: str = "constant", zip_weights=(0.0, 0.0, 1.0),
                 v_switch: float = 0.0):
        self.net = net
        self.machines = machines
        check_unique_machine_buses(machines)
        self.m = len(machines)
        self.freq = freq
        self.rad = 2.0 * math.pi * freq
        loads.check_model(load_model, zip_weights)
        self.load_model = load_model
        self.zip_weights = tuple(float(w) for w in zip_weights)
        self.v_switch = float(v_switch)
        self.pf = solve(net, pf_options or PFOptions(algorithm="nr", tol=1e-10))
        if not self.pf.converged:
            raise RuntimeError("潮流未收敛")
        self.n = net.n
        self.slack = net.slack_index
        self.machine_at_slack = any(mac.bus == net.buses[self.slack].i
                                    for mac in machines)
        self.Y = np.array(net.ybus, dtype=complex)
        self.p_load = np.array([b.pd for b in net.buses], dtype=float)
        self.q_load = np.array([b.qd for b in net.buses], dtype=float)
        self.v0 = np.array(self.pf.vm, dtype=float)   # 负荷模型的参考电压
        self.v_slack = float(self.pf.vm[self.slack])
        self.th_slack = float(self.pf.va[self.slack])
        self._init_events()
        self.n_states = 5 * self.m
        self._steady_state()
        self.x0 = self._equilibrium()
        self.A = self._state_matrix()

    def _load_power(self, v):
        """当前电压下的负荷功率（ZIP / 低压恒阻抗切换）。"""
        return loads.load_power(v, self.p_load, self.q_load, self.v0,
                                self.load_model, self.zip_weights, self.v_switch)

    # ---------------- 代数 ----------------
    def _injections(self, delta, e1q, psid, psiq, v, th):
        p = np.zeros(self.m); q = np.zeros(self.m)
        i_d = np.zeros(self.m); i_q = np.zeros(self.m)
        for k, mac in enumerate(self.machines):
            b = self.net.bus_index(mac.bus)
            i_d[k] = (e1q[k] - psid[k]) / mac.Xd
            i_q[k] = -psiq[k] / mac.Xq
            ss = math.sin(delta[k] - th[b]); cc = math.cos(delta[k] - th[b])
            vv = v[b]
            p[k] = vv * (i_d[k] * ss + i_q[k] * cc)
            q[k] = vv * (i_d[k] * cc - i_q[k] * ss)
        return p, q, i_d, i_q

    def _network_power(self, v, th):
        V = v * np.exp(1j * th)
        S = V * np.conj(self.Y @ V)
        return S.real, S.imag

    def _y_layout(self):
        n = self.n
        if self.machine_at_slack:
            return list(range(n)), list(range(n))
        idx = [k for k in range(n) if k != self.slack]
        return idx, idx

    def _unpack_y(self, y):
        ang, vol = self._y_layout()
        v = np.ones(self.n); th = np.zeros(self.n)
        if not self.machine_at_slack:
            v[self.slack] = self.v_slack; th[self.slack] = self.th_slack
        na = len(ang)
        for j, b in enumerate(ang):
            th[b] = y[j]
        for j, b in enumerate(vol):
            v[b] = y[na + j]
        return v, th

    def _balance(self, x, v, th):
        delta = x[0:self.m]
        e1q = x[2 * self.m:3 * self.m]
        psid = x[3 * self.m:4 * self.m]
        psiq = x[4 * self.m:5 * self.m]
        ang, _vol = self._y_layout()
        p_m, q_m, _id, _iq = self._injections(delta, e1q, psid, psiq, v, th)
        p_net, q_net = self._network_power(v, th)
        p_load, q_load = self._load_power(v)
        p_tot = p_net + p_load
        q_tot = q_net + q_load
        for k, mac in enumerate(self.machines):
            b = self.net.bus_index(mac.bus)
            p_tot[b] -= p_m[k]; q_tot[b] -= q_m[k]
        return np.concatenate([p_tot[ang], q_tot[ang]])

    def _balance_jacobian(self, delta, e1q, psid, psiq, v, th):
        """代数平衡方程对 (θ, v) 的解析雅可比。"""
        from .analytic import flux_injection_partials, network_jacobian

        ang, vol = self._y_layout()
        na = len(ang)
        dP_dth, dP_dv, dQ_dth, dQ_dv = network_jacobian(self.Y, v, th)
        J = np.zeros((2 * na, 2 * na))
        for a, b in enumerate(ang):
            J[a, :na] = dP_dth[b, ang]
            J[a + na, :na] = dQ_dth[b, ang]
            J[a, na:] = dP_dv[b, vol]
            J[a + na, na:] = dQ_dv[b, vol]

        dp_dv, dq_dv = loads.load_derivative(
            v, self.p_load, self.q_load, self.v0,
            self.load_model, self.zip_weights, self.v_switch)
        for a, b in enumerate(ang):
            J[a, na + a] += dp_dv[b]
            J[a + na, na + a] += dq_dv[b]

        for k, mac in enumerate(self.machines):
            b = self.net.bus_index(mac.bus)
            if b not in ang:
                continue
            a = ang.index(b)
            pt = flux_injection_partials(
                mac.Xd, mac.Xq, e1q[k], 0.0, psid[k], psiq[k],
                v[b], th[b], delta[k])
            J[a, a] += pt["p_phi"]
            J[a, na + a] -= pt["p_v"]
            J[a + na, a] += pt["q_phi"]
            J[a + na, na + a] -= pt["q_v"]
        return J

    def solve_voltages(self, delta, e1q, psid, psiq, v0=None, th0=None,
                       tol=1e-10, max_iter=80):
        ang, vol = self._y_layout()
        v = np.array(v0 if v0 is not None else np.ones(self.n))
        th = np.array(th0 if th0 is not None else np.zeros(self.n))
        if not self.machine_at_slack:
            v[self.slack] = self.v_slack; th[self.slack] = self.th_slack
        x = np.concatenate([th[ang], v[vol]])
        x_full = np.concatenate([delta, np.zeros(self.m), e1q, psid, psiq])

        for _ in range(max_iter):
            vv, tt = self._unpack_y(x)
            F = self._balance(x_full, vv, tt)
            if float(np.max(np.abs(F))) < tol:
                return vv, tt
            J = self._balance_jacobian(delta, e1q, psid, psiq, vv, tt)
            dx = np.linalg.lstsq(J, F, rcond=None)[0]
            f0 = float(np.max(np.abs(F)))
            step, improved = 1.0, False
            while step > 1e-6:
                cand = x - step * dx
                v2, t2 = self._unpack_y(cand)
                if np.all(v2 > 1e-4):
                    fn = float(np.max(np.abs(self._balance(x_full, v2, t2))))
                    if fn < f0:
                        x, improved = cand, True
                        break
                step *= 0.5
            if not improved:
                raise RuntimeError(f"电压求解未收敛（残差 {f0:.2e}）")
        raise RuntimeError("电压求解未收敛")

    # ---------------- 稳态 ----------------
    def _steady_state(self):
        net, pf = self.net, self.pf
        m = self.m
        self.delta0 = np.zeros(m); self.e1q0 = np.zeros(m)
        self.psid0 = np.zeros(m); self.psiq0 = np.zeros(m)
        self.pm = np.zeros(m); self.vf = np.zeros(m)
        gen_out = {}
        for bus, pg, qg in pf.gen_output():
            p0, q0 = gen_out.get(bus, (0.0, 0.0))
            gen_out[bus] = (p0 + pg, q0 + qg)
        for k, mac in enumerate(self.machines):
            b = net.bus_index(mac.bus)
            v, th = pf.vm[b], pf.va[b]
            p, q = gen_out.get(mac.bus, (0.0, 0.0))
            p /= net.baseMVA; q /= net.baseMVA
            i_net = np.conj(complex(p, q) / (v * np.exp(1j * th)))
            i_loc = i_net * np.exp(-1j * th)
            ix, iy = i_loc.real, i_loc.imag

            # PSAT @SYclass/setx0.m: delta = angle(V + (ra + j*xq)*I)
            e_theta = v * np.exp(1j * th) + complex(mac.Ra, mac.Xq) * i_net
            delta = math.atan2(e_theta.imag, e_theta.real)
            phi = delta - th
            self.delta0[k] = delta
            i_d = ix * math.sin(phi) - iy * math.cos(phi)
            i_q = ix * math.cos(phi) + iy * math.sin(phi)
            vq, vd = v * math.cos(phi), v * math.sin(phi)
            self.psid0[k] = mac.Ra * i_q + vq
            self.psiq0[k] = -(mac.Ra * i_d + vd)
            self.e1q0[k] = self.psid0[k] + mac.Xd * i_d
            self.vf[k] = self.e1q0[k]
            self.pm[k] = p + mac.Ra * (i_d ** 2 + i_q ** 2)

    # ---------------- 状态方程 ----------------
    def _split(self, x):
        m = self.m
        return (x[0:m], x[m:2 * m], x[2 * m:3 * m],
                x[3 * m:4 * m], x[4 * m:5 * m])

    def _diff(self, x, v, th):
        m = self.m
        delta, omega, e1q, psid, psiq = self._split(x)
        p, _q, i_d, i_q = self._injections(delta, e1q, psid, psiq, v, th)
        dx = np.zeros(self.n_states)
        for k, mac in enumerate(self.machines):
            b = self.net.bus_index(mac.bus)
            ss = math.sin(delta[k] - th[b]); cc = math.cos(delta[k] - th[b])
            a531 = (mac.Xd - mac.Xd_prime) / mac.Xd
            a534 = 1.0 / mac.Td0
            # PSAT @SYclass/fcall.m is53：dpsid 用 Id，dpsiq 用 Iq
            dpsid = self.rad * (v[b] * ss + mac.Ra * i_d[k] + omega[k] * psiq[k])
            dpsq = self.rad * (v[b] * cc + mac.Ra * i_q[k] - omega[k] * psid[k])
            dx[0 + k] = self.rad * (omega[k] - 1.0)
            dx[m + k] = (self.pm[k] - p[k] - mac.Ra * (i_d[k] ** 2 + i_q[k] ** 2)
                         - mac.D * (omega[k] - 1.0)) / (2.0 * mac.H)
            dx[2 * m + k] = (a534 * (self.vf[k] - e1q[k]) - a531 * dpsid) / (1.0 - a531)
            dx[3 * m + k] = dpsid
            dx[4 * m + k] = dpsq
        return dx

    def rhs(self, x):
        delta, _o, e1q, psid, psiq = self._split(x)
        v, th = self.solve_voltages(delta, e1q, psid, psiq,
                                    getattr(self, "_v_last", None),
                                    getattr(self, "_th_last", None))
        self._v_last, self._th_last = v, th
        return self._diff(x, v, th)

    def _jacobian(self, x, h=1e-6):
        n = self.n_states
        J = np.zeros((n, n))
        for j in range(n):
            d = np.zeros(n); d[j] = h
            J[:, j] = (self.rhs(x + d) - self.rhs(x - d)) / (2 * h)
        return J

    def _equilibrium(self, tol=1e-9, max_iter=80):
        m = self.m
        x = np.concatenate([self.delta0, np.ones(m), self.e1q0,
                            self.psid0, self.psiq0])
        self._v_last = np.array(self.pf.vm)
        self._th_last = np.array(self.pf.va)
        for _ in range(max_iter):
            f = self.rhs(x)
            if float(np.max(np.abs(f))) < tol:
                return x
            J = self._jacobian(x, h=1e-7)
            x = x + np.linalg.lstsq(J, -f, rcond=None)[0]
        raise RuntimeError(f"平衡点未收敛，残差 {float(np.max(np.abs(self.rhs(x)))):.2e}")

    def _state_matrix(self):
        return self._jacobian(self.x0, h=1e-6)

    # ---------------- 结果 ----------------
    def check_against_pf(self):
        delta, _o, e1q, psid, psiq = self._split(self.x0)
        v, th = self.solve_voltages(delta, e1q, psid, psiq,
                                    np.array(self.pf.vm), np.array(self.pf.va))
        return {"vm_error": np.abs(v - np.array(self.pf.vm)),
                "va_error": np.abs(th - np.array(self.pf.va))}

    def outputs(self, x):
        """给定状态，返回代数轨迹量：母线电压幅值/相角、各机电磁功率。"""
        delta, _o, e1q, psid, psiq = self._split(x)
        v, th = self.solve_voltages(delta, e1q, psid, psiq,
                                    self._v_last, self._th_last)
        p, _q, _id, _iq = self._injections(delta, e1q, psid, psiq, v, th)
        return {"vm": np.array(v, dtype=float),
                "va": np.array(th, dtype=float),
                "pe": np.array(p, dtype=float)}


    def modes(self):
        """特征值、阻尼比、频率与参与因子（与其他系统类接口一致）。"""
        w, vr = np.linalg.eig(self.A)
        vl = np.linalg.inv(vr)
        out = []
        for k in range(len(w)):
            lam = w[k]
            mag = abs(lam)
            raw = [abs(vr[i, k] * vl[k, i]) for i in range(self.A.shape[0])]
            tot = sum(raw) or 1.0
            out.append(ModeDict({
                "real": float(lam.real), "imag": float(lam.imag),
                "damping": float(-lam.real / mag) if mag > 1e-12 else 0.0,
                "freq_hz": float(abs(lam.imag) / (2 * math.pi)),
                "participation": [r / tot for r in raw],
            }))
        out.sort(key=lambda md: (md["damping"], -md["freq_hz"]))
        return out
    def eigenvalues(self):
        return np.linalg.eigvals(self.A)

    def summary(self) -> str:
        chk = self.check_against_pf()
        return (f"[{self.net.name}] Model V.3（5.3 阶，磁链模型）：{self.m} 台机，"
                f"{self.n_states} 个状态；与潮流校核 "
                + "  ".join(f"{k}={float(np.max(v)):.1e}" for k, v in chk.items()))
