"""Model VIII（8 阶）—— 磁链 + 暂态电势的完整同步机模型。

状态（每台机 8 个）：δ, ω, e'q, e'd, e''q, e''d, ψd, ψq

来源：@SYclass/fcall.m 的 is8 分支、gcall.m、setx0.m

定子（用次暂态电势与磁链）：
    I_d = (e''q - ψd) / x''d
    I_q = -(e''d + ψq) / x''q

微分：
    de'q/dt  = -a48·e'q - a58·I_d + a68·Vf
    de'd/dt  = -b38·e'd + b48·I_q
    de''q/dt = -a18·e''q + a18·e'q - a28·I_d + a38·Vf
    de''d/dt = -b18·e''d + b18·e'd + b28·I_q
    dψd/dt   = rad·(v·sin(δ-θ) + ra·I_d + ω·ψq)
    dψq/dt   = rad·(v·cos(δ-θ) + ra·I_q - ω·ψd)

其中
    gd = x''d/x'd·T''d0/T'd0·(xd-x'd),   gq = x''q/x'q·T''q0/T'q0·(xq-x'q)
    a18 = 1/T''d0, a28 = a18(x'd-x''d+gd), a38 = Taa/(T'd0·T''d0)
    a48 = 1/T'd0,  a58 = a48(xd-x'd-gd),  a68 = a48(1-Taa/T'd0)
    b18 = 1/T''q0, b28 = b18(x'q-x''q+gq)
    b38 = 1/T'q0,  b48 = b38(xq-x'q-gq)

初始化（setx0.m is8）：
    ψd = ra·Iq + vq,   ψq = -ra·Id - vd
    e''d = -ψq - x''q·Iq,   e''q = ψd + x''d·Id
    e'd = (xq-x'q-gq)·Iq,   e'q = e''q + k2·Id  (Taa=0)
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
class EightOrderMachine:
    bus: int
    H: float
    D: float = 0.0
    Ra: float = 0.0
    Xd: float = 1.8
    Xq: float = 1.7
    Xd_prime: float = 0.3
    Xq_prime: float = 0.5
    Xd_pp: float = 0.2
    Xq_pp: float = 0.3
    Td0: float = 8.0
    Tq0: float = 0.4
    Td0_pp: float = 0.03
    Tq0_pp: float = 0.05
    Taa: float = 0.0


class EightOrderSystem(EventMixin):
    def __init__(self, net: Network, machines: List[EightOrderMachine],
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
        self.n_states = 8 * self.m
        self._steady_state()
        self.x0 = self._equilibrium()
        self.A = self._state_matrix()

    def _load_power(self, v):
        """当前电压下的负荷功率（ZIP / 低压恒阻抗切换）。"""
        return loads.load_power(v, self.p_load, self.q_load, self.v0,
                                self.load_model, self.zip_weights, self.v_switch)

    # ---------------- 代数 ----------------
    def _injections(self, delta, e2q, e2d, psid, psiq, v, th):
        p = np.zeros(self.m); q = np.zeros(self.m)
        i_d = np.zeros(self.m); i_q = np.zeros(self.m)
        for k, mac in enumerate(self.machines):
            b = self.net.bus_index(mac.bus)
            i_d[k] = (e2q[k] - psid[k]) / mac.Xd_pp
            i_q[k] = -(e2d[k] + psiq[k]) / mac.Xq_pp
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

    def _balance(self, delta, e2q, e2d, psid, psiq, v, th):
        ang, _vol = self._y_layout()
        p_m, q_m, _id, _iq = self._injections(delta, e2q, e2d, psid, psiq, v, th)
        p_net, q_net = self._network_power(v, th)
        p_load, q_load = self._load_power(v)
        p_tot = p_net + p_load
        q_tot = q_net + q_load
        for k, mac in enumerate(self.machines):
            b = self.net.bus_index(mac.bus)
            p_tot[b] -= p_m[k]; q_tot[b] -= q_m[k]
        return np.concatenate([p_tot[ang], q_tot[ang]])

    def _balance_jacobian(self, delta, e2q, e2d, psid, psiq, v, th):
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
                mac.Xd_pp, mac.Xq_pp, e2q[k], e2d[k], psid[k], psiq[k],
                v[b], th[b], delta[k])
            J[a, a] += pt["p_phi"]
            J[a, na + a] -= pt["p_v"]
            J[a + na, a] += pt["q_phi"]
            J[a + na, na + a] -= pt["q_v"]
        return J

    def solve_voltages(self, delta, e2q, e2d, psid, psiq, v0=None, th0=None,
                       tol=1e-10, max_iter=80):
        ang, vol = self._y_layout()
        v = np.array(v0 if v0 is not None else np.ones(self.n))
        th = np.array(th0 if th0 is not None else np.zeros(self.n))
        if not self.machine_at_slack:
            v[self.slack] = self.v_slack; th[self.slack] = self.th_slack
        x = np.concatenate([th[ang], v[vol]])

        for _ in range(max_iter):
            vv, tt = self._unpack_y(x)
            F = self._balance(delta, e2q, e2d, psid, psiq, vv, tt)
            if float(np.max(np.abs(F))) < tol:
                return vv, tt
            J = self._balance_jacobian(delta, e2q, e2d, psid, psiq, vv, tt)
            dx = np.linalg.lstsq(J, F, rcond=None)[0]
            f0 = float(np.max(np.abs(F)))
            step, improved = 1.0, False
            while step > 1e-6:
                cand = x - step * dx
                v2, t2 = self._unpack_y(cand)
                if np.all(v2 > 1e-4):
                    fn = float(np.max(np.abs(
                        self._balance(delta, e2q, e2d, psid, psiq, v2, t2))))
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
        for name in ("delta0", "e1q0", "e1d0", "e2q0", "e2d0", "psid0", "psiq0", "pm", "vf"):
            setattr(self, name, np.zeros(m))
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

            gd = (mac.Xd_pp / mac.Xd_prime * mac.Td0_pp / mac.Td0
                  * (mac.Xd - mac.Xd_prime))
            gq = (mac.Xq_pp / mac.Xq_prime * mac.Tq0_pp / mac.Tq0
                  * (mac.Xq - mac.Xq_prime))
            k1 = (mac.Xd - mac.Xd_prime) - gd
            k2 = (mac.Xd_prime - mac.Xd_pp) + gd

            self.psid0[k] = mac.Ra * i_q + vq
            self.psiq0[k] = -mac.Ra * i_d - vd
            self.e2d0[k] = -self.psiq0[k] - mac.Xq_pp * i_q
            self.e2q0[k] = self.psid0[k] + mac.Xd_pp * i_d
            self.e1d0[k] = ((mac.Xq - mac.Xq_prime) - gq) * i_q
            self.e1q0[k] = self.e2q0[k] + k2 * i_d
            self.vf[k] = self.e1q0[k] + k1 * i_d
            self.pm[k] = p + mac.Ra * (i_d ** 2 + i_q ** 2)

    # ---------------- 状态方程 ----------------
    def _split(self, x):
        m = self.m
        return (x[0:m], x[m:2 * m], x[2 * m:3 * m], x[3 * m:4 * m],
                x[4 * m:5 * m], x[5 * m:6 * m], x[6 * m:7 * m], x[7 * m:8 * m])

    def _diff(self, x, v, th):
        m = self.m
        delta, omega, e1q, e1d, e2q, e2d, psid, psiq = self._split(x)
        p, _q, i_d, i_q = self._injections(delta, e2q, e2d, psid, psiq, v, th)
        dx = np.zeros(self.n_states)
        for k, mac in enumerate(self.machines):
            b = self.net.bus_index(mac.bus)
            ss = math.sin(delta[k] - th[b]); cc = math.cos(delta[k] - th[b])
            gd = (mac.Xd_pp / mac.Xd_prime * mac.Td0_pp / mac.Td0
                  * (mac.Xd - mac.Xd_prime))
            gq = (mac.Xq_pp / mac.Xq_prime * mac.Tq0_pp / mac.Tq0
                  * (mac.Xq - mac.Xq_prime))
            a18 = 1.0 / mac.Td0_pp
            a28 = a18 * (mac.Xd_prime - mac.Xd_pp + gd)
            a38 = mac.Taa / (mac.Td0 * mac.Td0_pp)
            a48 = 1.0 / mac.Td0
            a58 = a48 * (mac.Xd - mac.Xd_prime - gd)
            a68 = a48 * (1.0 - mac.Taa / mac.Td0)
            b18 = 1.0 / mac.Tq0_pp
            b28 = b18 * (mac.Xq_prime - mac.Xq_pp + gq)
            b38 = 1.0 / mac.Tq0
            b48 = b38 * (mac.Xq - mac.Xq_prime - gq)

            dx[0 * m + k] = self.rad * (omega[k] - 1.0)
            dx[1 * m + k] = (self.pm[k] - p[k] - mac.Ra * (i_d[k] ** 2 + i_q[k] ** 2)
                             - mac.D * (omega[k] - 1.0)) / (2.0 * mac.H)
            dx[2 * m + k] = -a48 * e1q[k] - a58 * i_d[k] + a68 * self.vf[k]
            dx[3 * m + k] = -b38 * e1d[k] + b48 * i_q[k]
            dx[4 * m + k] = -a18 * e2q[k] + a18 * e1q[k] - a28 * i_d[k] + a38 * self.vf[k]
            dx[5 * m + k] = -b18 * e2d[k] + b18 * e1d[k] + b28 * i_q[k]
            dx[6 * m + k] = self.rad * (v[b] * ss + mac.Ra * i_d[k] + omega[k] * psiq[k])
            dx[7 * m + k] = self.rad * (v[b] * cc + mac.Ra * i_q[k] - omega[k] * psid[k])
        return dx

    def rhs(self, x):
        delta, _o, _e1q, _e1d, e2q, e2d, psid, psiq = self._split(x)
        v, th = self.solve_voltages(delta, e2q, e2d, psid, psiq,
                                    getattr(self, "_v_last", None),
                                    getattr(self, "_th_last", None))
        self._v_last, self._th_last = v, th
        return self._diff(x, v, th)

    def _dae_blocks(self, x=None):
        """返回 (Fx, Fy, Gx, Gy)，供状态矩阵与调试/测试使用。"""
        from .analytic import flux_injection_partials

        m = self.m
        x = self.x0 if x is None else np.asarray(x, dtype=float)
        delta = x[0:m]
        omega = x[m:2 * m]
        e1q = x[2 * m:3 * m]
        e1d = x[3 * m:4 * m]
        e2q = x[4 * m:5 * m]
        e2d = x[5 * m:6 * m]
        psid = x[6 * m:7 * m]
        psiq = x[7 * m:8 * m]
        v, th = self.solve_voltages(delta, e2q, e2d, psid, psiq,
                                    self._v_last, self._th_last)
        ang, vol = self._y_layout()
        na = len(ang)
        N = self.n_states
        Gy = self._balance_jacobian(delta, e2q, e2d, psid, psiq, v, th)
        Gx = np.zeros((2 * na, N))
        Fx = np.zeros((N, N))
        Fy = np.zeros((N, 2 * na))

        for k, mac in enumerate(self.machines):
            b = self.net.bus_index(mac.bus)
            a = ang.index(b)
            vc = na + a
            phi = delta[k] - th[b]
            ss, cc = math.sin(phi), math.cos(phi)
            vb = v[b]
            xdp, xqp = mac.Xd_pp, mac.Xq_pp
            id_ = (e2q[k] - psid[k]) / xdp
            iq_ = -(e2d[k] + psiq[k]) / xqp
            pt = flux_injection_partials(xdp, xqp, e2q[k], e2d[k],
                                         psid[k], psiq[k], vb, th[b], delta[k])
            # 机端 P/Q 对磁链状态的偏导
            p_e2q = vb * ss / xdp
            p_pd = -vb * ss / xdp
            p_e2d = -vb * cc / xqp
            p_pq = -vb * cc / xqp
            q_e2q = vb * cc / xdp
            q_pd = -vb * cc / xdp
            q_e2d = vb * ss / xqp
            q_pq = vb * ss / xqp

            i_d = k
            i_w = m + k
            i_q1 = 2 * m + k
            i_d1 = 3 * m + k
            i_q2 = 4 * m + k
            i_d2 = 5 * m + k
            i_pd = 6 * m + k
            i_pq = 7 * m + k
            Ra = mac.Ra
            H2 = 2.0 * mac.H

            Fx[i_d, i_w] = self.rad

            # dω/dt
            Fx[i_w, i_d] = -pt["p_phi"] / H2
            Fx[i_w, i_w] = -mac.D / H2
            Fx[i_w, i_q2] = (-p_e2q - 2 * Ra * id_ / xdp) / H2
            Fx[i_w, i_pd] = (-p_pd + 2 * Ra * id_ / xdp) / H2
            Fx[i_w, i_d2] = (-p_e2d + 2 * Ra * iq_ / xqp) / H2
            Fx[i_w, i_pq] = (-p_pq + 2 * Ra * iq_ / xqp) / H2
            Fy[i_w, a] = pt["p_phi"] / H2
            Fy[i_w, vc] = -pt["p_v"] / H2

            gd = (xdp / mac.Xd_prime * mac.Td0_pp / mac.Td0
                  * (mac.Xd - mac.Xd_prime))
            gq = (xqp / mac.Xq_prime * mac.Tq0_pp / mac.Tq0
                  * (mac.Xq - mac.Xq_prime))
            a18 = 1.0 / mac.Td0_pp
            a28 = a18 * (mac.Xd_prime - xdp + gd)
            a38 = mac.Taa / (mac.Td0 * mac.Td0_pp)
            a48 = 1.0 / mac.Td0
            a58 = a48 * (mac.Xd - mac.Xd_prime - gd)
            a68 = a48 * (1.0 - mac.Taa / mac.Td0)
            b18 = 1.0 / mac.Tq0_pp
            b28 = b18 * (mac.Xq_prime - xqp + gq)
            b38 = 1.0 / mac.Tq0
            b48 = b38 * (mac.Xq - mac.Xq_prime - gq)

            Fx[i_q1, i_q1] = -a48
            Fx[i_q1, i_q2] = -a58 / xdp
            Fx[i_q1, i_pd] = a58 / xdp

            Fx[i_d1, i_d1] = -b38
            Fx[i_d1, i_d2] = -b48 / xqp
            Fx[i_d1, i_pq] = -b48 / xqp

            Fx[i_q2, i_q2] = -a18 - a28 / xdp
            Fx[i_q2, i_q1] = a18
            Fx[i_q2, i_pd] = a28 / xdp

            Fx[i_d2, i_d2] = -b18 - b28 / xqp
            Fx[i_d2, i_d1] = b18
            Fx[i_d2, i_pq] = -b28 / xqp

            # dψd/dt / dψq/dt
            Fx[i_pd, i_d] = self.rad * vb * cc
            Fx[i_pd, i_q2] = self.rad * Ra / xdp
            Fx[i_pd, i_pd] = -self.rad * Ra / xdp
            Fx[i_pd, i_pq] = self.rad * omega[k]
            Fx[i_pd, i_w] = self.rad * psiq[k]
            Fy[i_pd, a] = -self.rad * vb * cc
            Fy[i_pd, vc] = self.rad * ss

            Fx[i_pq, i_d] = -self.rad * vb * ss
            Fx[i_pq, i_d2] = -self.rad * Ra / xqp
            Fx[i_pq, i_pq] = -self.rad * Ra / xqp
            Fx[i_pq, i_pd] = -self.rad * omega[k]
            Fx[i_pq, i_w] = -self.rad * psid[k]
            Fy[i_pq, a] = self.rad * vb * ss
            Fy[i_pq, vc] = self.rad * cc

            # G 对 x
            Gx[a, i_d] = -pt["p_phi"]
            Gx[a, i_q2] = -p_e2q
            Gx[a, i_pd] = -p_pd
            Gx[a, i_d2] = -p_e2d
            Gx[a, i_pq] = -p_pq
            Gx[vc, i_d] = -pt["q_phi"]
            Gx[vc, i_q2] = -q_e2q
            Gx[vc, i_pd] = -q_pd
            Gx[vc, i_d2] = -q_e2d
            Gx[vc, i_pq] = -q_pq

        return Fx, Fy, Gx, Gy

    def _state_matrix_analytic(self, x=None):
        Fx, Fy, Gx, Gy = self._dae_blocks(x)
        try:
            return Fx - Fy @ np.linalg.solve(Gy, Gx)
        except np.linalg.LinAlgError:
            return Fx - Fy @ np.linalg.lstsq(Gy, Gx, rcond=None)[0]

    def _state_matrix(self, h=1e-6):
        try:
            return self._state_matrix_analytic(self.x0)
        except NotImplementedError:
            return self._jacobian(self.x0, h)

    def _jacobian(self, x, h=1e-6):
        n = self.n_states
        J = np.zeros((n, n))
        for j in range(n):
            d = np.zeros(n); d[j] = h
            J[:, j] = (self.rhs(x + d) - self.rhs(x - d)) / (2 * h)
        return J

    def _equilibrium(self, tol=1e-9, max_iter=80):
        m = self.m
        x = np.concatenate([self.delta0, np.ones(m), self.e1q0, self.e1d0,
                            self.e2q0, self.e2d0, self.psid0, self.psiq0])
        self._v_last = np.array(self.pf.vm)
        self._th_last = np.array(self.pf.va)
        for _ in range(max_iter):
            f = self.rhs(x)
            if float(np.max(np.abs(f))) < tol:
                return x
            try:
                J = self._state_matrix_analytic(x)
            except NotImplementedError:
                J = self._jacobian(x, h=1e-7)
            x = x + np.linalg.lstsq(J, -f, rcond=None)[0]
        raise RuntimeError(f"平衡点未收敛，残差 {float(np.max(np.abs(self.rhs(x)))):.2e}")

    # ---------------- 结果 ----------------
    def check_against_pf(self):
        delta, _o, _e1q, _e1d, e2q, e2d, psid, psiq = self._split(self.x0)
        v, th = self.solve_voltages(delta, e2q, e2d, psid, psiq,
                                    np.array(self.pf.vm), np.array(self.pf.va))
        return {"vm_error": np.abs(v - np.array(self.pf.vm)),
                "va_error": np.abs(th - np.array(self.pf.va))}

    def outputs(self, x):
        """给定状态，返回代数轨迹量：母线电压幅值/相角、各机电磁功率。"""
        delta, _o, _e1q, _e1d, e2q, e2d, psid, psiq = self._split(x)
        v, th = self.solve_voltages(delta, e2q, e2d, psid, psiq,
                                    self._v_last, self._th_last)
        p, _q, _id, _iq = self._injections(delta, e2q, e2d, psid, psiq, v, th)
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
        return (f"[{self.net.name}] Model VIII（8 阶）：{self.m} 台机，"
                f"{self.n_states} 个状态；与潮流校核 "
                + "  ".join(f"{k}={float(np.max(v)):.1e}" for k, v in chk.items()))
