"""六阶同步机模型（PSAT Model VI）—— 按 PSAT 源码逐式转写。

来源：
    @SYclass/fcall.m   第 121-144 行（Model VI 微分方程）
    @SYclass/gcall.m   第 85-92 行（定子代数方程）
    @SYclass/setx0.m   is6 分支（c1/c2/c3 与初始化）

状态（每台机 6 个）：δ, ω, E'q, E'd, E''q, E''d

常量：
    K  = 1/(Ra² + X''q·X''d)
    c1 = Ra·K        c2 = X''d·K        c3 = X''q·K

定子（ss = sin(δ-θ)，cc = cos(δ-θ)，v = |V|）：
    I_d = -v·(c1·ss + c3·cc) + c1·E''d + c3·E''q
    I_q =  v·(c2·ss - c1·cc) - c2·E''d + c1·E''q
    P   =  v·(I_d·ss + I_q·cc)
    Q   =  v·(I_d·cc - I_q·ss)

微分（Taa = con(:,24)）：
    gd = X''d/X'd · T''d0/T'd0 · (Xd - X'd)
    gq = X''q/X'q · T''q0/T'q0 · (Xq - X'q)
    a1 = 1/T''d0 ; a2 = a1(X'd - X''d + gd) ; a3 = Taa/(T'd0·T''d0)
    a4 = 1/T'd0  ; a5 = a4(Xd - X'd - gd)   ; a6 = a4(1 - Taa/T'd0)
    b1 = 1/T''q0 ; b2 = b1(X'q - X''q + gq)
    b3 = 1/T'q0  ; b4 = b3(Xq - X'q - gq)

    dE'q/dt  = -a4·E'q  - a5·I_d + a6·Vf
    dE'd/dt  = -b3·E'd  + b4·I_q
    dE''q/dt = -a1·E''q + a1·E'q - a2·I_d + a3·Vf
    dE''d/dt = -b1·E''d + b1·E'd + b2·I_q
    dδ/dt    = 2πf·(ω-1)
    dω/dt    = (Pm - P - Ra(Id²+Iq²) - D(ω-1)) / M     （M = 2H）

负荷按恒功率处理（PSAT 的 PQ.con 语义），不折算成导纳。

基准：data/psat_smib6.m（单机）与 data/psat_wscc9_6.m（三机）。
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
from .two_axis import AVR, PSS, TG


@dataclass
class SixthOrderMachine:
    bus: int
    H: float                  # PSAT 的 M = 2H
    D: float = 0.0
    Ra: float = 0.0
    Xd: float = 0.20
    Xq: float = 1.70
    Xd_prime: float = 0.20
    Xq_prime: float = 0.50
    Xd_pp: float = 0.10       # X''d
    Xq_pp: float = 0.20       # X''q
    Td0: float = 5.0          # T'd0
    Tq0: float = 0.8          # T'q0
    Td0_pp: float = 0.03      # T''d0
    Tq0_pp: float = 0.05      # T''q0
    Taa: float = 0.0


class SixthOrderSystem(EventMixin):
    """多机六阶模型，代数变量为各母线 (v, θ)。"""

    def __init__(self, net: Network, machines: List[SixthOrderMachine],
                 freq: float = 50.0, pf_options: Optional[PFOptions] = None,
                 avr: Optional[List[AVR]] = None,
                 tg: Optional[List[TG]] = None,
                 pss: Optional[List[PSS]] = None,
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

        self.avr = {a.bus: a for a in (avr or [])}
        self.tg = {g.bus: g for g in (tg or [])}
        self.pss = {s.bus: s for s in (pss or [])}
        # 六阶目前只实现了 Type 2 的控制器方程；其它类型必须显式拒绝，
        # 否则会静默按 Type 2 算出一个看起来合理、实际错误的结果。
        for av in self.avr.values():
            if av.type != 2:
                raise NotImplementedError(
                    f"SixthOrderSystem 暂只支持 AVR Type 2（母线 {av.bus} 给的是 Type {av.type}）")
        for gv in self.tg.values():
            if gv.type != 2:
                raise NotImplementedError(
                    f"SixthOrderSystem 暂只支持调速器 Type 2（母线 {gv.bus} 给的是 Type {gv.type}）")
        for ps in self.pss.values():
            if ps.type != 2:
                raise NotImplementedError(
                    f"SixthOrderSystem 暂只支持 PSS Type 2（母线 {ps.bus} 给的是 Type {ps.type}）")
        self._index_states()
        self.n = net.n
        self.slack = net.slack_index
        slack_bus = net.buses[self.slack].i
        # 平衡母线上若挂有机组，幅值自由、只作相角参考（与 PSAT 一致）
        self.machine_at_slack = any(mac.bus == slack_bus for mac in machines)
        self._build_network()
        self._steady_state()
        self.x0 = self._equilibrium()
        self.A = self._state_matrix()

    def _index_states(self):
        m = self.m
        idx = 6 * m
        self.i_vm, self.i_vr1, self.i_vr2, self.i_vf = [], [], [], []
        for mac in self.machines:
            if mac.bus in self.avr:
                self.i_vm.append(idx); idx += 1
                self.i_vr1.append(idx); idx += 1
                self.i_vr2.append(idx); idx += 1
                self.i_vf.append(idx); idx += 1
            else:
                self.i_vm.append(-1); self.i_vr1.append(-1)
                self.i_vr2.append(-1); self.i_vf.append(-1)
        self.i_tg = []
        for mac in self.machines:
            if mac.bus in self.tg:
                self.i_tg.append(idx); idx += 1
            else:
                self.i_tg.append(-1)
        self.i_v1, self.i_v2, self.i_v3 = [], [], []
        for mac in self.machines:
            if mac.bus in self.pss:
                self.i_v1.append(idx); idx += 1
                self.i_v2.append(idx); idx += 1
                self.i_v3.append(idx); idx += 1
            else:
                self.i_v1.append(-1); self.i_v2.append(-1); self.i_v3.append(-1)
        self.has_avr = any(i >= 0 for i in self.i_vf)
        self.has_gov = any(i >= 0 for i in self.i_tg)
        self.has_pss = any(i >= 0 for i in self.i_v1)
        self.n_states = idx

    # ---------------- 网络 ----------------
    def _build_network(self):
        pf = self.pf
        self.Y = np.array(self.net.ybus, dtype=complex)
        self.p_load = np.array([b.pd for b in self.net.buses], dtype=float)
        self.q_load = np.array([b.qd for b in self.net.buses], dtype=float)
        self.v0 = np.array(pf.vm, dtype=float)   # 负荷模型的参考电压
        self.v_slack = float(pf.vm[self.slack])
        self.th_slack = float(pf.va[self.slack])
        self._init_events()

    def _load_power(self, v):
        """当前电压下的负荷功率（ZIP / 低压恒阻抗切换）。"""
        return loads.load_power(v, self.p_load, self.q_load, self.v0,
                                self.load_model, self.zip_weights, self.v_switch)

    def _constants(self, mac: SixthOrderMachine):
        K = 1.0 / (mac.Ra ** 2 + mac.Xq_pp * mac.Xd_pp)
        return mac.Ra * K, mac.Xd_pp * K, mac.Xq_pp * K

    # ---------------- 代数 ----------------
    def _injections(self, delta, e2q, e2d, v, th):
        p = np.zeros(self.m)
        q = np.zeros(self.m)
        i_d = np.zeros(self.m)
        i_q = np.zeros(self.m)
        for k, mac in enumerate(self.machines):
            b = self.net.bus_index(mac.bus)
            c1, c2, c3 = self._constants(mac)
            ss = math.sin(delta[k] - th[b])
            cc = math.cos(delta[k] - th[b])
            vv = v[b]
            i_d[k] = -vv * (c1 * ss + c3 * cc) + c1 * e2d[k] + c3 * e2q[k]
            i_q[k] = vv * (c2 * ss - c1 * cc) - c2 * e2d[k] + c1 * e2q[k]
            p[k] = vv * (i_d[k] * ss + i_q[k] * cc)
            q[k] = vv * (i_d[k] * cc - i_q[k] * ss)
        return p, q, i_d, i_q

    def _network_power(self, v, th):
        V = v * np.exp(1j * th)
        S = V * np.conj(self.Y @ V)
        return S.real, S.imag

    # ---------------- 代数布局与雅可比 ----------------
    def _y_layout(self):
        n = self.n
        if self.machine_at_slack:
            return list(range(n)), list(range(n))
        idx = [k for k in range(n) if k != self.slack]
        return idx, idx

    def _unpack_y(self, y):
        ang, vol = self._y_layout()
        v = np.ones(self.n)
        th = np.zeros(self.n)
        if not self.machine_at_slack:
            v[self.slack] = self.v_slack
            th[self.slack] = self.th_slack
        na = len(ang)
        for j, b in enumerate(ang):
            th[b] = y[j]
        for j, b in enumerate(vol):
            v[b] = y[na + j]
        return v, th

    def _balance(self, delta, e2q, e2d, v, th):
        ang, _vol = self._y_layout()
        p_m, q_m, _id, _iq = self._injections(delta, e2q, e2d, v, th)
        p_net, q_net = self._network_power(v, th)
        p_load, q_load = self._load_power(v)
        p_tot = p_net + p_load
        q_tot = q_net + q_load
        for k, mac in enumerate(self.machines):
            b = self.net.bus_index(mac.bus)
            p_tot[b] -= p_m[k]
            q_tot[b] -= q_m[k]
        return np.concatenate([p_tot[ang], q_tot[ang]])

    def _balance_jacobian(self, delta, e2q, e2d, v, th):
        """代数平衡方程对 (θ, v) 的解析雅可比。"""
        from .analytic import injection_partials, network_jacobian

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
            pt = injection_partials(mac, delta[k], e2q[k], e2d[k], v[b], th[b],
                                    constants=self._constants(mac))
            J[a, a] += pt["p_phi"]
            J[a, na + a] -= pt["p_v"]
            J[a + na, a] += pt["q_phi"]
            J[a + na, na + a] -= pt["q_v"]
        return J

    def solve_voltages(self, delta, e2q, e2d, v0=None, th0=None, tol=1e-12, max_iter=60):
        """牛顿法解母线电压（解析雅可比）。

        平衡母线无机组：幅值、相角都固定；
        平衡母线有机组：只作相角参考，幅值与功率平衡照常参与
        （全部相角作为未知量，角度整体平移的零方向由最小二乘吸收）。
        """
        n = self.n
        v_init = np.array(v0 if v0 is not None else np.full(n, 1.0), dtype=float)
        th_init = np.array(th0 if th0 is not None else np.zeros(n), dtype=float)
        ang_idx, vol_idx = self._y_layout()
        if not self.machine_at_slack:
            th_init[self.slack] = self.th_slack
            v_init[self.slack] = self.v_slack
        x = np.concatenate([th_init[ang_idx], v_init[vol_idx]])

        for _ in range(max_iter):
            vv, tt = self._unpack_y(x)
            F = self._balance(delta, e2q, e2d, vv, tt)
            if float(np.max(np.abs(F))) < tol:
                return vv, tt
            J = self._balance_jacobian(delta, e2q, e2d, vv, tt)
            dx = np.linalg.lstsq(J, F, rcond=None)[0]
            f0 = float(np.max(np.abs(F)))
            step, improved = 1.0, False
            while step > 1e-6:
                cand = x - step * dx
                v2, t2 = self._unpack_y(cand)
                if np.all(v2 > 1e-4):
                    fn = float(np.max(np.abs(self._balance(delta, e2q, e2d, v2, t2))))
                    if fn < f0:
                        x, improved = cand, True
                        break
                step *= 0.5
            if not improved:
                raise RuntimeError(f"电压求解未收敛（残差 {f0:.2e}）")
        vv, tt = self._unpack_y(x)
        raise RuntimeError(f"电压求解未收敛，残差 {float(np.max(np.abs(self._balance(delta, e2q, e2d, vv, tt)))):.2e}")

    # ---------------- 稳态 ----------------
    def _steady_state(self):
        net, pf = self.net, self.pf
        m = self.m
        self.delta0 = np.zeros(m)
        self.e1q0 = np.zeros(m)
        self.e1d0 = np.zeros(m)
        self.e2q0 = np.zeros(m)
        self.e2d0 = np.zeros(m)
        self.pm = np.zeros(m)
        self.vf = np.zeros(m)
        self.vm0 = np.zeros(m)
        self.vr10 = np.zeros(m)
        self.vr20 = np.zeros(m)
        self.vref = np.zeros(m)
        self.G1 = np.zeros(m)
        self.G2 = np.zeros(m)
        self.Ga2 = np.zeros(m)
        self.tg0 = np.zeros(m)
        gen_out = {}
        for bus, pg, qg in pf.gen_output():
            p0, q0 = gen_out.get(bus, (0.0, 0.0))
            gen_out[bus] = (p0 + pg, q0 + qg)
        self.gen_out = gen_out

        for k, mac in enumerate(self.machines):
            b = net.bus_index(mac.bus)
            v = pf.vm[b]
            th = pf.va[b]
            p, q = gen_out.get(mac.bus, (0.0, 0.0))
            p /= net.baseMVA
            q /= net.baseMVA
            i_net = np.conj(complex(p, q) / (v * np.exp(1j * th)))
            i_local = i_net * np.exp(-1j * th)
            i_x, i_y = i_local.real, i_local.imag

            # PSAT @SYclass/setx0.m: delta = angle(V + (ra + j*xq)*I)
            e_theta = v * np.exp(1j * th) + complex(mac.Ra, mac.Xq) * i_net
            delta = math.atan2(e_theta.imag, e_theta.real)
            phi = delta - th

            self.delta0[k] = delta
            i_d = i_x * math.sin(phi) - i_y * math.cos(phi)
            i_q = i_x * math.cos(phi) + i_y * math.sin(phi)
            vq = v * math.cos(phi)
            vd = v * math.sin(phi)
            # setx0.m is6：E'' 由次暂态电抗定义
            self.e2q0[k] = vq + mac.Ra * i_q + mac.Xd_pp * i_d
            self.e2d0[k] = vd + mac.Ra * i_d - mac.Xq_pp * i_q
            gd = mac.Xd_pp / mac.Xd_prime * mac.Td0_pp / mac.Td0 * (mac.Xd - mac.Xd_prime)
            a1 = 1.0 / mac.Td0_pp
            a2 = a1 * (mac.Xd_prime - mac.Xd_pp + gd)
            self.e1q0[k] = self.e2q0[k] + (a2 / a1) * i_d
            self.e1d0[k] = self.e2d0[k]
            # setx0.m: pm0 含定子铜耗 ra*(id^2+iq^2)，否则 Ra>0 时平衡点不成立
            self.pm[k] = p + mac.Ra * (i_d ** 2 + i_q ** 2)
            self.vf[k] = self.e1q0[k] + (mac.Xd - mac.Xd_prime - gd) * i_d
            self.vm0[k] = v
            if mac.bus in self.avr:
                av = self.avr[mac.bus]
                k5 = av.Kf / av.Tf
                se = av.A * math.exp(av.B * abs(self.vf[k]))
                self.vr20[k] = -k5 * self.vf[k]
                self.vr10[k] = (av.Ke + se) * self.vf[k]
                self.vref[k] = (self.vm0[k] + self.vr20[k] + k5 * self.vf[k]
                                + self.vr10[k] / av.Ka)
            if mac.bus in self.tg:
                gv = self.tg[mac.bus]
                gain = 1.0 / gv.R
                self.Ga2[k] = 1.0 / gv.T2
                self.G1[k] = gain * gv.T1 * self.Ga2[k]
                self.G2[k] = gain - self.G1[k]
                self.tg0[k] = 0.0

    # ---------------- 状态方程 ----------------
    def rhs(self, x):
        m = self.m
        delta, omega = x[0:m], x[m:2 * m]
        e1q, e1d = x[2 * m:3 * m], x[3 * m:4 * m]
        e2q, e2d = x[4 * m:5 * m], x[5 * m:6 * m]

        v, th = self.solve_voltages(delta, e2q, e2d, self._v_last, self._th_last)
        self._v_last, self._th_last = v, th
        p, _q, i_d, i_q = self._injections(delta, e2q, e2d, v, th)

        vm_s = np.array([x[i] if i >= 0 else 0.0 for i in self.i_vm])
        vr1 = np.array([x[i] if i >= 0 else 0.0 for i in self.i_vr1])
        vr2 = np.array([x[i] if i >= 0 else 0.0 for i in self.i_vr2])
        vf_s = np.array([x[i] if i >= 0 else 0.0 for i in self.i_vf])
        vt = np.array([v[self.net.bus_index(mac.bus)] for mac in self.machines])
        tgs = np.array([x[i] if i >= 0 else 0.0 for i in self.i_tg])
        ps1 = np.array([x[i] if i >= 0 else 0.0 for i in self.i_v1])
        ps2 = np.array([x[i] if i >= 0 else 0.0 for i in self.i_v2])
        ps3 = np.array([x[i] if i >= 0 else 0.0 for i in self.i_v3])

        dx = np.zeros(self.n_states)
        for k, mac in enumerate(self.machines):
            gd = mac.Xd_pp / mac.Xd_prime * mac.Td0_pp / mac.Td0 * (mac.Xd - mac.Xd_prime)
            gq = mac.Xq_pp / mac.Xq_prime * mac.Tq0_pp / mac.Tq0 * (mac.Xq - mac.Xq_prime)
            a1 = 1.0 / mac.Td0_pp
            a2 = a1 * (mac.Xd_prime - mac.Xd_pp + gd)
            a3 = mac.Taa / (mac.Td0 * mac.Td0_pp)
            a4 = 1.0 / mac.Td0
            a5 = a4 * (mac.Xd - mac.Xd_prime - gd)
            a6 = a4 * (1.0 - mac.Taa / mac.Td0)
            b1 = 1.0 / mac.Tq0_pp
            b2 = b1 * (mac.Xq_prime - mac.Xq_pp + gq)
            b3 = 1.0 / mac.Tq0
            b4 = b3 * (mac.Xq - mac.Xq_prime - gq)

            dx[k] = self.rad * (omega[k] - 1.0)
            pm_k = self.pm[k]
            if mac.bus in self.tg:
                gv = self.tg[mac.bus]
                pm_k = tgs[k] - self.G1[k] * (omega[k] - gv.wref) + self.pm[k]
                pm_k = min(max(pm_k, gv.tmin), gv.tmax)
                dx[self.i_tg[k]] = -self.Ga2[k] * (tgs[k] + self.G2[k] * (omega[k] - gv.wref))
            dx[m + k] = (pm_k - p[k] - mac.Ra * (i_d[k] ** 2 + i_q[k] ** 2)
                         - mac.D * (omega[k] - 1.0)) / (2.0 * mac.H)
            vf_k = vf_s[k] if mac.bus in self.avr else self.vf[k]
            dx[2 * m + k] = -a4 * e1q[k] - a5 * i_d[k] + a6 * vf_k
            dx[3 * m + k] = -b3 * e1d[k] + b4 * i_q[k]
            dx[4 * m + k] = -a1 * e2q[k] + a1 * e1q[k] - a2 * i_d[k] + a3 * vf_k
            dx[5 * m + k] = -b1 * e2d[k] + b1 * e1d[k] + b2 * i_q[k]

            vs_k = 0.0
            if mac.bus in self.pss:
                ps = self.pss[mac.bus]
                A_ = ps.T1 / ps.T2
                B_ = 1.0 - A_
                C_ = ps.T3 / ps.T4
                D_ = 1.0 - C_
                y_ = (ps.Kw * omega[k] + ps.Kp * p[k] + ps.Kv * vt[k] + ps1[k])
                dx[self.i_v1[k]] = -y_ / ps.Tw
                dx[self.i_v2[k]] = (B_ * y_ - ps2[k]) / ps.T2
                dx[self.i_v3[k]] = (D_ * (ps2[k] + A_ * y_) - ps3[k]) / ps.T4
                vs_k = ps3[k] + C_ * (ps2[k] + A_ * y_)
                vs_k = min(max(vs_k, ps.vsmin), ps.vsmax)

            if mac.bus in self.avr:
                av = self.avr[mac.bus]
                k5 = av.Kf / av.Tf
                se = av.A * math.exp(min(av.B * abs(vf_s[k]), 40.0))
                dx[self.i_vm[k]] = (vt[k] - vm_s[k]) / av.Tr
                dx[self.i_vr1[k]] = (av.Ka * (self.vref[k] + vs_k - vm_s[k] - vr2[k]
                                              - k5 * vf_s[k]) - vr1[k]) / av.Ta
                dx[self.i_vr2[k]] = -(k5 * vf_s[k] + vr2[k]) / av.Tf
                vr1_eff = min(max(vr1[k], av.vrmin), av.vrmax)
                dx[self.i_vf[k]] = (vr1_eff - av.Ke * vf_s[k] - se * vf_s[k]) / av.Te
        self._apply_avr_limits(x, dx)
        return dx

    def _apply_avr_limits(self, x, dx):
        """PSAT @AVclass/fcall.m 的 Type 2 非风阻限幅：顶到限幅且继续外推时冻结导数。"""
        for k, mac in enumerate(self.machines):
            av = self.avr.get(mac.bus)
            if av is None or self.i_vr1[k] < 0:
                continue
            idx = self.i_vr1[k]
            val = x[idx]
            if (val >= av.vrmax and dx[idx] > 0) or (val <= av.vrmin and dx[idx] < 0):
                dx[idx] = 0.0

    def enforce_state_limits(self, x):
        """把 AVR 的 vr1 钳到 [vrmin, vrmax]（PSAT 在 fcall 里直接改 DAE.x）。"""
        x = np.array(x, dtype=float, copy=True)
        for k, mac in enumerate(self.machines):
            av = self.avr.get(mac.bus)
            if av is None or self.i_vr1[k] < 0:
                continue
            idx = self.i_vr1[k]
            x[idx] = min(max(x[idx], av.vrmin), av.vrmax)
        return x

    # ---------------- 平衡点与状态矩阵 ----------------
    def _state_matrix_analytic(self, x=None):
        """手推 Fx/Fy/Gx/Gy，拼成 A = Fx − Fy·Gy⁻¹·Gx。

        覆盖机组 + 网络 + AVR/调速/PSS（六阶只支持 Type 2 控制器）。
        `x` 默认取平衡点；平衡点牛顿迭代时也用它，避免数值差分的 O(N²) 次 rhs。
        正确性由 tests/test_sixth_order_analytic.py 与数值差分逐元素比对把关。
        """
        from .analytic import injection_partials

        m = self.m
        x = self.x0 if x is None else np.asarray(x, dtype=float)
        delta = x[0:m]
        omega = x[m:2 * m]
        e1q = x[2 * m:3 * m]
        e1d = x[3 * m:4 * m]
        e2q = x[4 * m:5 * m]
        e2d = x[5 * m:6 * m]
        v, th = self.solve_voltages(delta, e2q, e2d, self._v_last, self._th_last)
        ang, vol = self._y_layout()
        na = len(ang)
        N = self.n_states
        Gy = self._balance_jacobian(delta, e2q, e2d, v, th)
        Gx = np.zeros((2 * na, N))
        Fx = np.zeros((N, N))
        Fy = np.zeros((N, 2 * na))

        for k, mac in enumerate(self.machines):
            b = self.net.bus_index(mac.bus)
            a = ang.index(b)
            vc = na + a
            pt = injection_partials(mac, delta[k], e2q[k], e2d[k], v[b], th[b],
                                    constants=self._constants(mac))
            id_, iq_ = pt["i_d"], pt["i_q"]
            Ra = mac.Ra
            H2 = 2.0 * mac.H
            i_d = k
            i_w = m + k
            i_q1 = 2 * m + k
            i_d1 = 3 * m + k
            i_q2 = 4 * m + k
            i_d2 = 5 * m + k

            # ---- dδ/dt
            Fx[i_d, i_w] = self.rad

            # ---- dω/dt = (Pm − P − Ra(Id²+Iq²) − D(ω−1)) / 2H
            c_d = -pt["p_phi"] - 2 * Ra * (id_ * pt["id_phi"] + iq_ * pt["iq_phi"])
            c_q = -pt["p_eq"] - 2 * Ra * (id_ * pt["id_eq"] + iq_ * pt["iq_eq"])
            c_e = -pt["p_ed"] - 2 * Ra * (id_ * pt["id_ed"] + iq_ * pt["iq_ed"])
            Fx[i_w, i_d] = c_d / H2
            Fx[i_w, i_q2] = c_q / H2
            Fx[i_w, i_d2] = c_e / H2
            Fx[i_w, i_w] = -mac.D / H2
            Fy[i_w, a] = -c_d / H2
            Fy[i_w, vc] = (-pt["p_v"]
                           - 2 * Ra * (id_ * pt["id_v"] + iq_ * pt["iq_v"])) / H2

            # ---- e'q / e'd / e''q / e''d
            gd = (mac.Xd_pp / mac.Xd_prime * mac.Td0_pp / mac.Td0
                  * (mac.Xd - mac.Xd_prime))
            gq = (mac.Xq_pp / mac.Xq_prime * mac.Tq0_pp / mac.Tq0
                  * (mac.Xq - mac.Xq_prime))
            a1 = 1.0 / mac.Td0_pp
            a2 = a1 * (mac.Xd_prime - mac.Xd_pp + gd)
            a3 = mac.Taa / (mac.Td0 * mac.Td0_pp)
            a4 = 1.0 / mac.Td0
            a5 = a4 * (mac.Xd - mac.Xd_prime - gd)
            a6 = a4 * (1.0 - mac.Taa / mac.Td0)
            b1 = 1.0 / mac.Tq0_pp
            b2 = b1 * (mac.Xq_prime - mac.Xq_pp + gq)
            b3 = 1.0 / mac.Tq0
            b4 = b3 * (mac.Xq - mac.Xq_prime - gq)

            Fx[i_q1, i_q1] = -a4
            Fx[i_q1, i_d] = -a5 * pt["id_phi"]
            Fx[i_q1, i_q2] = -a5 * pt["id_eq"]
            Fx[i_q1, i_d2] = -a5 * pt["id_ed"]
            if mac.bus in self.avr:
                Fx[i_q1, self.i_vf[k]] = a6
            Fy[i_q1, a] = a5 * pt["id_phi"]
            Fy[i_q1, vc] = -a5 * pt["id_v"]

            Fx[i_d1, i_d1] = -b3
            Fx[i_d1, i_d] = b4 * pt["iq_phi"]
            Fx[i_d1, i_q2] = b4 * pt["iq_eq"]
            Fx[i_d1, i_d2] = b4 * pt["iq_ed"]
            Fy[i_d1, a] = -b4 * pt["iq_phi"]
            Fy[i_d1, vc] = b4 * pt["iq_v"]

            Fx[i_q2, i_q2] = -a1 - a2 * pt["id_eq"]
            Fx[i_q2, i_q1] = a1
            Fx[i_q2, i_d] = -a2 * pt["id_phi"]
            Fx[i_q2, i_d2] = -a2 * pt["id_ed"]
            if mac.bus in self.avr:
                Fx[i_q2, self.i_vf[k]] = a3
            Fy[i_q2, a] = a2 * pt["id_phi"]
            Fy[i_q2, vc] = -a2 * pt["id_v"]

            Fx[i_d2, i_d2] = -b1 + b2 * pt["iq_ed"]
            Fx[i_d2, i_d1] = b1
            Fx[i_d2, i_d] = b2 * pt["iq_phi"]
            Fx[i_d2, i_q2] = b2 * pt["iq_eq"]
            Fy[i_d2, a] = -b2 * pt["iq_phi"]
            Fy[i_d2, vc] = b2 * pt["iq_v"]

            # ---- G 对 x（只有 e2q/e2d/δ 进入机端注入）
            Gx[a, i_d] = -pt["p_phi"]
            Gx[a, i_q2] = -pt["p_eq"]
            Gx[a, i_d2] = -pt["p_ed"]
            Gx[vc, i_d] = -pt["q_phi"]
            Gx[vc, i_q2] = -pt["q_eq"]
            Gx[vc, i_d2] = -pt["q_ed"]

            # ---- 调速器 Type 2
            if self.i_tg[k] >= 0:
                it = self.i_tg[k]
                Fx[it, it] = -self.Ga2[k]
                Fx[it, i_w] = -self.Ga2[k] * self.G2[k]
                Fx[i_w, i_w] += -self.G1[k] / H2
                Fx[i_w, it] = 1.0 / H2

            # ---- AVR Type 2
            if mac.bus in self.avr:
                av = self.avr[mac.bus]
                ivm, ivr1, ivr2, ivf = (self.i_vm[k], self.i_vr1[k],
                                        self.i_vr2[k], self.i_vf[k])
                k5 = av.Kf / av.Tf
                se = av.A * math.exp(min(av.B * abs(x[ivf]), 40.0))
                vf = x[ivf]
                dse = se * (1.0 + av.B * vf) if vf > 0 else se * (1.0 - av.B * vf)

                Fx[ivm, ivm] = -1.0 / av.Tr
                Fy[ivm, vc] = 1.0 / av.Tr

                Fx[ivr1, ivr1] = -1.0 / av.Ta
                Fx[ivr1, ivm] = -av.Ka / av.Ta
                Fx[ivr1, ivr2] = -av.Ka / av.Ta
                Fx[ivr1, ivf] = -av.Ka * k5 / av.Ta

                Fx[ivr2, ivr2] = -1.0 / av.Tf
                Fx[ivr2, ivf] = -k5 / av.Tf

                Fx[ivf, ivr1] = 1.0 / av.Te
                Fx[ivf, ivf] = -(av.Ke + dse) / av.Te

                if mac.bus in self.pss:
                    ps = self.pss[mac.bus]
                    A_ = ps.T1 / ps.T2
                    C_ = ps.T3 / ps.T4
                    gain = av.Ka / av.Ta
                    vs_w = C_ * A_ * ps.Kw
                    vs_1 = C_ * A_
                    vs_2 = C_
                    vs_3 = 1.0
                    vs_p = C_ * A_ * ps.Kp
                    vs_vt = C_ * A_ * ps.Kv
                    Fx[ivr1, i_w] += gain * vs_w
                    Fx[ivr1, self.i_v1[k]] += gain * vs_1
                    Fx[ivr1, self.i_v2[k]] += gain * vs_2
                    Fx[ivr1, self.i_v3[k]] += gain * vs_3
                    Fx[ivr1, i_d] += gain * vs_p * pt["p_phi"]
                    Fx[ivr1, i_q2] += gain * vs_p * pt["p_eq"]
                    Fx[ivr1, i_d2] += gain * vs_p * pt["p_ed"]
                    Fy[ivr1, a] += gain * vs_p * (-pt["p_phi"])
                    Fy[ivr1, vc] += gain * (vs_p * pt["p_v"] + vs_vt)

            # ---- PSS Type 2（速度/功率/电压输入）
            if mac.bus in self.pss:
                ps = self.pss[mac.bus]
                A_ = ps.T1 / ps.T2
                B_ = 1.0 - A_
                C_ = ps.T3 / ps.T4
                D_ = 1.0 - C_
                i1, i2, i3 = self.i_v1[k], self.i_v2[k], self.i_v3[k]
                y_w = ps.Kw
                y_d = ps.Kp * pt["p_phi"]
                y_q2 = ps.Kp * pt["p_eq"]
                y_d2 = ps.Kp * pt["p_ed"]
                y_th = -ps.Kp * pt["p_phi"]
                y_v = ps.Kp * pt["p_v"] + ps.Kv

                Fx[i1, i_w] = -y_w / ps.Tw
                Fx[i1, i1] = -1.0 / ps.Tw
                Fx[i1, i_d] = -y_d / ps.Tw
                Fx[i1, i_q2] = -y_q2 / ps.Tw
                Fx[i1, i_d2] = -y_d2 / ps.Tw
                Fy[i1, a] = -y_th / ps.Tw
                Fy[i1, vc] = -y_v / ps.Tw

                Fx[i2, i_w] = B_ * y_w / ps.T2
                Fx[i2, i1] = B_ / ps.T2
                Fx[i2, i2] = -1.0 / ps.T2
                Fx[i2, i_d] = B_ * y_d / ps.T2
                Fx[i2, i_q2] = B_ * y_q2 / ps.T2
                Fx[i2, i_d2] = B_ * y_d2 / ps.T2
                Fy[i2, a] = B_ * y_th / ps.T2
                Fy[i2, vc] = B_ * y_v / ps.T2

                Fx[i3, i_w] = D_ * A_ * y_w / ps.T4
                Fx[i3, i1] = D_ * A_ / ps.T4
                Fx[i3, i2] = D_ / ps.T4
                Fx[i3, i3] = -1.0 / ps.T4
                Fx[i3, i_d] = D_ * A_ * y_d / ps.T4
                Fx[i3, i_q2] = D_ * A_ * y_q2 / ps.T4
                Fx[i3, i_d2] = D_ * A_ * y_d2 / ps.T4
                Fy[i3, a] = D_ * A_ * y_th / ps.T4
                Fy[i3, vc] = D_ * A_ * y_v / ps.T4

        try:
            return Fx - Fy @ np.linalg.solve(Gy, Gx)
        except np.linalg.LinAlgError:
            return Fx - Fy @ np.linalg.lstsq(Gy, Gx, rcond=None)[0]

    def _state_matrix(self, h=1e-6):
        """优先用解析状态矩阵；万一将来加了未覆盖的控制器再回退差分。"""
        try:
            return self._state_matrix_analytic(self.x0)
        except NotImplementedError:
            return self._jacobian(self.x0, h)

    def _jacobian(self, x, h=1e-6):
        n = self.n_states
        jac = np.zeros((n, n))
        for j in range(n):
            d = np.zeros(n)
            d[j] = h
            jac[:, j] = (self.rhs(x + d) - self.rhs(x - d)) / (2 * h)
        return jac

    def _equilibrium(self, tol=1e-9, max_iter=80):
        m = self.m
        x = np.zeros(self.n_states)
        x[0:m] = self.delta0
        x[m:2 * m] = 1.0
        x[2 * m:3 * m] = self.e1q0
        x[3 * m:4 * m] = self.e1d0
        x[4 * m:5 * m] = self.e2q0
        x[5 * m:6 * m] = self.e2d0
        for k in range(m):
            if self.i_vm[k] >= 0:
                x[self.i_vm[k]] = self.vm0[k]
                x[self.i_vr1[k]] = self.vr10[k]
                x[self.i_vr2[k]] = self.vr20[k]
                x[self.i_vf[k]] = self.vf[k]
            if self.i_tg[k] >= 0:
                x[self.i_tg[k]] = self.tg0[k]
            if self.i_v1[k] >= 0:
                ps_k = self.pss[self.machines[k].bus]
                x[self.i_v1[k]] = -(ps_k.Kw + ps_k.Kp * self.pm[k]
                                    + ps_k.Kv * self.vm0[k])
                x[self.i_v2[k]] = 0.0
                x[self.i_v3[k]] = 0.0
        self._v_last = np.array(self.pf.vm)
        self._th_last = np.array(self.pf.va)
        for it in range(max_iter):
            f = self.rhs(x)
            if float(np.max(np.abs(f))) < tol:
                self.eq_iterations = it
                return x
            try:
                jac = self._state_matrix_analytic(x)
            except NotImplementedError:
                jac = self._jacobian(x, h=1e-7)
            dx = np.linalg.lstsq(jac, -f, rcond=None)[0]
            step = 1.0
            improved = False
            while step > 1e-3:
                cand = x + step * dx
                try:
                    val = float(np.max(np.abs(self.rhs(cand))))
                except RuntimeError:
                    step *= 0.5
                    continue
                if val < float(np.max(np.abs(f))):
                    x = cand
                    improved = True
                    break
                step *= 0.5
            if not improved:
                break
        raise RuntimeError(f"平衡点未收敛，残差 {float(np.max(np.abs(self.rhs(x)))):.2e}")

    # ---------------- 结果 ----------------
    def check_against_pf(self):
        v, th = self.solve_voltages(self.x0[0:self.m], self.x0[4 * self.m:5 * self.m],
                                    self.x0[5 * self.m:6 * self.m])
        return {
            "vm_error": np.abs(v - np.array(self.pf.vm)),
            "va_error": np.abs(th - np.array(self.pf.va)),
        }

    def outputs(self, x):
        """给定状态，返回代数轨迹量：母线电压幅值/相角、各机电磁功率。"""
        m = self.m
        delta = x[0:m]
        e2q, e2d = x[4 * m:5 * m], x[5 * m:6 * m]
        v, th = self.solve_voltages(delta, e2q, e2d, self._v_last, self._th_last)
        p, _q, _id, _iq = self._injections(delta, e2q, e2d, v, th)
        return {"vm": np.array(v, dtype=float),
                "va": np.array(th, dtype=float),
                "pe": np.array(p, dtype=float)}

    def eigenvalues(self):
        return np.linalg.eigvals(self.A)

    def modes(self):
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

    def summary(self) -> str:
        chk = self.check_against_pf()
        lines = [f"[{self.net.name}] 六阶模型（PSAT Model VI）：{self.m} 台机，"
                 f"{self.n_states} 个状态，f0={self.freq:.0f} Hz"]
        lines.append("与潮流校核：" +
                     "  ".join(f"{k}={float(np.max(v)):.2e}" for k, v in chk.items()))
        lines.append("")
        lines.append(f"{'实部':>12}{'虚部':>12}{'阻尼比':>10}{'频率Hz':>9}")
        for md in self.modes():
            lines.append(f"{md['real']:>12.6f}{md['imag']:>12.6f}"
                         f"{md['damping']:>10.4f}{md['freq_hz']:>9.4f}")
        return "\n".join(lines)
