"""双轴（四阶）同步机 + 可选 AVR / 调速器 —— 按 PSAT 源码逐式转写。

来源：
    @SYclass/setx0.m, gcall.m, fcall.m   机组（Model IV）
    @AVclass/fcall.m, ceiling.m          励磁（Type 2）
    @TGclass/fcall.m, setx0.m, pmech.m   调速器（Type 2）

状态（每台机）：
    机组 4 个：δ, ω, E'q, E'd
    励磁 4 个：vm, vr1, vr2, Vf      （只有装了 AVR 的机组才有）
    调速 1 个：tg                    （只有装了 TG 的机组才有）

机组：
    dδ/dt   = 2πf(ω-1)
    dω/dt   = (Pm - P - Ra(Id²+Iq²) - D(ω-1)) / M
    dE'q/dt = (Vf - E'q - (Xd-X'd)I_d) / T'd0
    dE'd/dt = (-E'd + (Xq-X'q)I_q) / T'q0

励磁（Type 2）：
    K5 = Kf/Tf,  Se = A·exp(B|Vf|)
    dvm/dt  = (|V_t| - vm)/Tr
    dvr1/dt = (Ka(Vref - vm - vr2 - K5·Vf) - vr1)/Ta
    dvr2/dt = -(K5·Vf + vr2)/Tf
    dVf/dt  = (vr1 - Ke·Vf - Se·Vf)/Te

调速器（Type 2）：
    a2 = 1/T2,  K1 = gain·T1·a2,  K2 = gain - K1,  gain = 1/R
    d(tg)/dt = -a2·(tg + K2·(ω - wref))
    Pm = tg - K1·(ω - wref) + Porder     （限幅 tmin~tmax）

负荷按恒功率。平衡母线挂机组时幅值自由、只作相角参考。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from .dynamics import ModeDict, check_unique_machine_buses

from . import loads
from .network import Network
from .powerflow import PFOptions, solve


@dataclass
class TwoAxisMachine:
    bus: int
    H: float
    D: float = 0.0
    Ra: float = 0.0
    Xd: float = 0.20
    Xq: float = 1.70
    Xd_prime: float = 0.20
    Xq_prime: float = 0.50
    Td0: float = 5.0
    Tq0: float = 0.8
    Tq0_pp: float = 0.05     # 次暂态 q 轴时间常数
    Xd_pp: float = 0.03
    Xq_pp: float = 0.04
    Td0_pp: float = 0.03
    Taa: float = 0.0
    order: float = 4.0       # 4 / 5.1 / 5.2


@dataclass
class AVR:
    """PSAT @AVclass，支持 Type 1 / 2 / 3。

    列映射（con 第 3 列起）：
        Type 1: vrmax vrmin m0 T1 T2 T3 T4 Te Tr A B
        Type 2: vrmax vrmin Ka Ta Kf Tf Ke Te Tr A B
        Type 3: vrmax vrmin Kr T2r T1r vf0 v0 Te Tr A B
    """
    bus: int
    type: int = 2
    vrmax: float = 5.0
    vrmin: float = -5.0
    # Type 1
    m0: float = 20.0
    T1: float = 0.2
    T2: float = 0.1
    T3: float = 0.3
    T4: float = 0.1
    # Type 2
    Ka: float = 20.0
    Ta: float = 0.2
    Kf: float = 0.063
    Tf: float = 0.35
    Ke: float = 1.0
    # Type 3
    Kr: float = 20.0
    T2r: float = 0.1
    T1r: float = 0.3
    vf0: float = 0.0
    v0: float = 1.0
    # 公共
    Te: float = 0.314
    Tr: float = 0.001
    A: float = 0.0039
    B: float = 1.555

    @property
    def n_states(self) -> int:
        return 3 if self.type == 3 else 4


@dataclass
class TG:
    """PSAT @TGclass Type 2（con 第 3~8 列）。

    ⚠️ 注意：con 第 1 列是 **Syn.con 的行号**，不是母线号。
    PSAT 的 d_009_tg 里 Syn.con 行序为 [母线2, 母线3, 母线1]，
    所以 syn 索引 2/3 对应母线 3/1。把列号当母线号用，特征值会差 0.1~5%。
    """
    bus: int
    type: int = 2
    R: float = 0.05          # con(4) 调差系数
    tmax: float = 1.0        # con(5)
    tmin: float = 0.1        # con(6)
    T1: float = 0.1          # con(8)
    T2: float = 0.1          # con(7)
    wref: float = 1.0        # con(3)
    # Type 3（con 4~17）
    Tg: float = 0.2
    Gmax: float = 1.2
    Gmin: float = 0.1
    vmax: float = 1.5
    vmin: float = -1.5
    Tp: float = 0.5
    Tr: float = 0.3
    sigma: float = 0.05
    delta: float = 0.3
    Tw: float = 1.0
    a11: float = 1.0
    a13: float = 1.0
    a21: float = 1.0
    a23: float = 1.0
    # Type 1（con 4~11）
    Ts: float = 0.3
    Tc: float = 0.2
    T3c: float = 0.1
    T4c: float = 0.1
    T5c: float = 0.1
    # Type 4/5/6
    Kp: float = 0.0
    Ki: float = 0.0
    zmax: float = 1.2
    zmin: float = 0.1
    # Type 6
    Ka: float = 1.0
    Ta: float = 0.1
    beta: float = 0.0
    Kd: float = 0.0
    Td: float = 0.1
    Rp: float = 1.0

    @property
    def n_states(self) -> int:
        return {1: 3, 2: 1, 3: 4, 4: 5, 5: 4, 6: 5}.get(self.type, 1)

    # ⚠️ Type 5 与 PSAT 的 SSSA 结果对不上，原因是 PSAT 自己的 bug：
    # @TGclass/Fxcall.m 第 122/123/131 行用了 p.dat5(:,4)（tg4 的状态"索引"）
    # 而不是状态"值"，于是 ∂f(tg4)/∂tg4 被算成 -2·aw·index/z² 而不是 -2·aw·tg4/z²。
    # 实测：Tw=1.0 时 PSAT 给 -25（正确值 -2.5），Tw=0.5 时给 -50（正确值 -5），
    # 两个都精确等于「用索引 8 代入」的结果。
    # ✅ 已修复 PSAT 本地副本（备份 @TGclass/Fxcall.m.bak_dsh），修后 PSAT 给出 -2.5，
    #    与本实现 8/8 一致。
    #
    # ⚠️ Type 6 无法用 PSAT 对标：PSAT 自身矛盾。
    #   - fcall.m 用 dat6(:,18)（ω 的状态"索引"）当"值"，写成冻结常数 → 无转速反馈
    #   - Fxcall.m 把它当索引列，等价于有转速反馈
    #   - 且 Fxcall 里 tg5、tg4 也当值平方，与 Type 5 是同一类 bug
    # 本实现取「有转速反馈」——因为 dat6(:,18) 在 setx0 里明确是 Syn.omega 的索引，
    # fcall 把它当值用可判定为笔误，而带反馈才是调速器应有的行为。
    # 仍未与任何外部基准对上，标为未验证。


@dataclass
class PSS:
    """PSAT @PSclass Type 2（转速输入）。con 第 1 列同样是 Syn 行号。

    方程（speed input，故 Kp = Kv = 0）：
        y     = Kw·ω + v1
        d(v1)/dt = -y/Tw
        A = T1/T2, B = 1-A, C = T3/T4, D = 1-C
        d(v2)/dt = (B·y - v2)/T2
        d(v3)/dt = (D·(v2 + A·y) - v3)/T4
        Vs    = v3 + C·(v2 + A·y)，限幅 vsmin~vsmax
    输出叠加到励磁参考：Vref_eff = Vref + Vs
    """
    bus: int
    type: int = 2
    input: int = 1          # 1=转速 2=功率 3=电压
    Kw: float = 10.0
    Kp: float = 0.0         # 功率输入增益
    Kv: float = 0.0         # 电压输入增益
    Tw: float = 10.0
    T1: float = 0.10
    T2: float = 0.05
    T3: float = 0.10
    T4: float = 0.05
    Ka: float = 1.0
    Ta: float = 0.01
    vathr: float = 0.0
    v3max: float = 0.0
    v3min: float = 0.0
    ETHR: float = 0.0
    WTHR: float = 0.0
    S2: float = 0.0
    vsmax: float = 0.20
    vsmin: float = -0.20

    @property
    def n_states(self) -> int:
        if self.type == 1:
            return 1
        if self.type in (4, 5):
            return 4
        return 3


class TwoAxisSystem:
    """多机双轴模型，可选 AVR 与调速器（均可只装部分机组）。"""

    def __init__(self, net: Network, machines: List[TwoAxisMachine],
                 freq: float = 50.0, pf_options: Optional[PFOptions] = None,
                 avr: Optional[List[AVR]] = None, tg: Optional[List[TG]] = None,
                 pss: Optional[List[PSS]] = None,
                 load_model: str = "constant", zip_weights=(0.0, 0.0, 1.0),
                 v_switch: float = 0.0):
        self.net = net
        self.machines = machines
        check_unique_machine_buses(machines)
        self.m = len(machines)
        self.freq = freq
        self.ws = 2.0 * math.pi * freq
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
        slack_bus = net.buses[net.slack_index].i
        self.machine_at_slack = any(mac.bus == slack_bus for mac in machines)

        self._index_states()
        self._build_network()
        self._steady_state()
        self.x0 = self._equilibrium()
        self.A = self._state_matrix()

    # ---------------- 状态索引 ----------------
    def _index_states(self):
        m = self.m
        idx = 0
        self.i_delta = list(range(idx, idx + m)); idx += m
        self.i_omega = list(range(idx, idx + m)); idx += m
        self.i_eq = list(range(idx, idx + m)); idx += m
        self.i_ed = []
        for mac in self.machines:
            if getattr(mac, "order", 4.0) == 5.2:
                self.i_ed.append(-1)     # Model V.2 没有 e1d
            else:
                self.i_ed.append(idx); idx += 1
        self.i_e2d = []
        self.i_e2q = []
        for mac in self.machines:
            o = getattr(mac, "order", 4.0)
            if o in (5.1, 5.2):
                self.i_e2d.append(idx); idx += 1
            else:
                self.i_e2d.append(-1)
            if o == 5.2:
                self.i_e2q.append(idx); idx += 1
            else:
                self.i_e2q.append(-1)

        self.i_vm, self.i_vr1, self.i_vr2, self.i_vf = [], [], [], []
        for mac in self.machines:
            av = self.avr.get(mac.bus)
            if av is None:
                self.i_vm.append(-1); self.i_vr1.append(-1)
                self.i_vr2.append(-1); self.i_vf.append(-1)
                continue
            self.i_vm.append(idx); idx += 1
            self.i_vr1.append(idx); idx += 1
            if av.type != 3:
                self.i_vr2.append(idx); idx += 1
            else:
                self.i_vr2.append(-1)
            self.i_vf.append(idx); idx += 1

        self.i_tg = []
        for mac in self.machines:
            gv = self.tg.get(mac.bus)
            if gv is None:
                self.i_tg.append([])
                continue
            n = gv.n_states
            self.i_tg.append(list(range(idx, idx + n)))
            idx += n

        self.i_v1, self.i_v2, self.i_v3, self.i_va = [], [], [], []
        for mac in self.machines:
            ps = self.pss.get(mac.bus)
            if ps is None:
                self.i_v1.append(-1); self.i_v2.append(-1)
                self.i_v3.append(-1); self.i_va.append(-1)
                continue
            self.i_v1.append(idx); idx += 1
            if ps.n_states >= 3:
                self.i_v2.append(idx); idx += 1
                self.i_v3.append(idx); idx += 1
            else:
                self.i_v2.append(-1); self.i_v3.append(-1)
            if ps.n_states == 4:
                self.i_va.append(idx); idx += 1
            else:
                self.i_va.append(-1)

        self.has_avr = any(i >= 0 for i in self.i_vf)
        self.has_pss = any(i >= 0 for i in self.i_v1)
        self.has_gov = any(len(v) > 0 for v in self.i_tg)
        self.n_states = idx

    # ---------------- 网络 ----------------
    def _build_network(self):
        pf = self.pf
        self.Y = np.array(self.net.ybus, dtype=complex)
        self.p_load = np.array([b.pd for b in self.net.buses], dtype=float)
        self.q_load = np.array([b.qd for b in self.net.buses], dtype=float)
        self.v0 = np.array(pf.vm, dtype=float)   # 负荷模型的参考电压
        self._v_last = None
        self._th_last = None
        self._x_last = None      # 最近一次 rhs 的状态，供故障延拓做暖启动
        self.n = self.net.n
        self.slack = self.net.slack_index
        self.Y_base = np.array(self.Y, dtype=complex)
        self.faulted = set()      # 故障母线（索引），电压被钉为 0
        self._fault_y = {}        # 故障母线 -> 并联导纳（可为复数）
        self._tripped = set()     # 已断开的支路序号
        self.v_slack = float(pf.vm[self.slack])
        self.th_slack = float(pf.va[self.slack])

    def _constants(self, mac: TwoAxisMachine):
        if getattr(mac, "order", 4.0) == 5.2:
            K = 1.0 / (mac.Ra ** 2 + mac.Xq_pp * mac.Xd_pp)
            return mac.Ra * K, mac.Xd_pp * K, mac.Xq_pp * K
        if getattr(mac, "order", 4.0) == 5.1:
            # PSAT setx0: K = 1/(ra² + x'd²)，c2 = c3 = x'd·K
            K = 1.0 / (mac.Ra ** 2 + mac.Xd_prime ** 2)
            return mac.Ra * K, mac.Xd_prime * K, mac.Xd_prime * K
        K = 1.0 / (mac.Ra ** 2 + mac.Xd_prime * mac.Xq_prime)
        return mac.Ra * K, mac.Xd_prime * K, mac.Xq_prime * K

    # ---------------- 代数 ----------------
    def _injections(self, delta, eq, ed, v, th):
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
            i_d[k] = -vv * (c1 * ss + c3 * cc) + c1 * ed[k] + c3 * eq[k]
            i_q[k] = vv * (c2 * ss - c1 * cc) - c2 * ed[k] + c1 * eq[k]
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

    def solve_voltages(self, delta, eq, ed, v0=None, th0=None, tol=1e-12, max_iter=80):
        n = self.n
        v = np.array(v0 if v0 is not None else np.full(n, 1.0), dtype=float)
        th = np.array(th0 if th0 is not None else np.zeros(n), dtype=float)
        if not self.machine_at_slack:
            v[self.slack] = self.v_slack
            th[self.slack] = self.th_slack
        ang, vol = self._y_layout()
        na = len(ang)
        x = np.concatenate([th[ang], v[vol]])

        def res_from(xx):
            vv = v.copy(); tt = th.copy()
            for j, b in enumerate(ang):
                tt[b] = xx[j]
            for j, b in enumerate(vol):
                vv[b] = xx[na + j]
            p_m, q_m, _id, _iq = self._injections(delta, eq, ed, vv, tt)
            p_net, q_net = self._network_power(vv, tt)
            p_load, q_load = self._load_power(vv)
            p_tot = p_net + p_load
            q_tot = q_net + q_load
            for k, mac in enumerate(self.machines):
                bb = self.net.bus_index(mac.bus)
                p_tot[bb] -= p_m[k]
                q_tot[bb] -= q_m[k]
            return np.concatenate([p_tot[ang], q_tot[ang]])

        for _ in range(max_iter):
            F = res_from(x)
            if float(np.max(np.abs(F))) < tol:
                return self._unpack_y(x)
            vv, tt = self._unpack_y(x)
            J = self._balance_jacobian(delta, eq, ed, vv, tt)
            direction = -np.linalg.lstsq(J, F, rcond=None)[0]
            step = 1.0
            healthy = [k for k in range(self.n) if k not in self.faulted]
            f0 = float(np.max(np.abs(F)))
            while step > 1e-4:
                cand = x + step * direction
                if np.all(self._unpack_y(cand)[0][healthy] > 1e-4):
                    fn = float(np.max(np.abs(res_from(cand))))
                    if fn < f0:
                        x = cand
                        break
                step *= 0.5
            else:
                # 病态网络（次暂态电抗、大故障导纳）下精度就到 1e-12 量级，
                # 残差已经足够小就接受，不再苛求 tol
                if f0 < 1e-9:
                    return self._unpack_y(x)
                raise RuntimeError(f"电压求解未收敛（残差 {f0:.3e}）")
        f_end = float(np.max(np.abs(res_from(x))))
        if f_end < 1e-9:
            return self._unpack_y(x)
        raise RuntimeError(f"电压求解未收敛，残差 {f_end:.2e}")

    # ---------------- 事件 ----------------
    FAULT_ADMITTANCE = 1e6

    def _rebuild_y(self):
        """按「基准网络 + 断线 + 故障导纳」重建 Y。

        以基准网络为起点重算，而不是在旧 Y 上叠加/回滚，因此事件
        施加顺序（先故障后断线、先断线后清故障……）不会互相覆盖。
        """
        y = np.array(self.Y_base, dtype=complex)
        for index in self._tripped:
            yff, yft, ytf, ytt = self.net.br_adm[index]
            br = self.net.branches[index]
            i = self.net.bus_index(br.f)
            j = self.net.bus_index(br.t)
            y[i, i] -= yff
            y[i, j] -= yft
            y[j, i] -= ytf
            y[j, j] -= ytt
        for fb, yf in self._fault_y.items():
            y[fb, fb] += yf
        self.Y = y

    def _refresh_loads(self):
        self.p_load = np.array([b.pd for b in self.net.buses], dtype=float)
        self.q_load = np.array([b.qd for b in self.net.buses], dtype=float)
        # 恒功率负荷在故障母线上不可行：短路时该母线负荷被短路掉
        for fb in self._fault_y:
            self.p_load[fb] = 0.0
            self.q_load[fb] = 0.0

    def _load_power(self, v):
        """当前电压下的负荷功率（ZIP / 低压恒阻抗切换）。"""
        return loads.load_power(v, self.p_load, self.q_load, self.v0,
                                self.load_model, self.zip_weights, self.v_switch)

    def _homotopy_fault(self, fb: int, target: complex):
        """把故障导纳从很小连续加到目标值，给电压牛顿一个好初值。

        金属性短路时 `Y[fb, fb]` 会被加上 1e6 量级的导纳，电压从 ~1 直接掉到
        ~1e-6；从故障前解一步 Newton 过去会严重过冲（实测会在 0.1~0.4 之间
        来回跳）。按导纳做延拓后，每一步都从上一个成功解出发，1e6 也能收敛。
        """
        x = self._x_last if self._x_last is not None else self.x0
        delta, _o, eq, ed, *_ = self._split(x)
        eq_s, ed_s = self._stator_eq(x), self._stator_ed(x)
        v = (np.array(self._v_last) if self._v_last is not None
             else np.array(self.pf.vm))
        th = (np.array(self._th_last) if self._th_last is not None
              else np.array(self.pf.va))
        mag = max(abs(target), 1e-12)
        lo, y = 0.0, mag * 1e-4
        last = (v.copy(), th.copy())
        fails = 0
        for _ in range(80):
            self._fault_y[fb] = target * (y / mag)
            self._rebuild_y()
            try:
                v, th = self.solve_voltages(delta, eq_s, ed_s, v, th, tol=1e-9)
                last = (np.array(v), np.array(th))
                lo = y
                fails = 0
                if y >= mag * (1.0 - 1e-12):
                    break
                y = min(mag, y * 2.0)
            except RuntimeError:
                fails += 1
                if fails >= 3 or y <= lo * 1.0001:
                    break
                y = 0.5 * (lo + y)
        self._fault_y[fb] = target
        self._rebuild_y()
        # 延拓路径可能翻不过折点（恒功率负荷在某个导纳之后无解），
        # 再从平启动直接解一次目标工况；成功就用它做暖启动。
        try:
            v0, th0 = self.solve_voltages(delta, eq_s, ed_s, tol=1e-9)
            self._v_last, self._th_last = v0, th0
        except RuntimeError:
            self._v_last, self._th_last = last

    def apply_fault(self, bus: int, yfault: complex = 20.0):
        """在指定母线加短路（用并联导纳表示，yfault 单位 pu，可为复数）。

        金属性短路（`yfault` 很大）现在会先做一次导纳延拓求故障后的电压初值；
        恒功率负荷在低压下仍可能不可行，配 `v_switch`（低压转恒阻抗）更稳。
        感性故障阻抗 `Z_f = jX_f` 对应的并联导纳是 `1/(jX_f) = −j/X_f`，
        所以纯感性请传 `-1j*10`（`+1j*10` 是容性）。
        """
        fb = self.net.bus_index(bus)
        if fb in self._fault_y:
            return
        target = complex(yfault)
        self._fault_y[fb] = target
        self.faulted.add(fb)
        self._refresh_loads()
        self._rebuild_y()
        # 先试直接解（绝大多数故障都能一步到位）；失败再走导纳延拓
        x = self._x_last if self._x_last is not None else self.x0
        delta, _o, eq, ed, *_ = self._split(x)
        eq_s, ed_s = self._stator_eq(x), self._stator_ed(x)
        for v0, th0 in ((self._v_last, self._th_last), (None, None)):
            try:
                v, th = self.solve_voltages(delta, eq_s, ed_s, v0, th0, tol=1e-9)
            except RuntimeError:
                continue
            self._v_last, self._th_last = v, th
            return
        # 纯恒功率负荷下金属性短路本来就无解，延拓也翻不过折点；
        # 只有开了低压转恒阻抗（或 ZIP）才值得做延拓。
        if self.v_switch > 0 or self.load_model == "zip":
            self._homotopy_fault(fb, target)
        else:
            self._v_last = None
            self._th_last = None

    def clear_faults(self):
        """清除所有故障，但保留断线等其它拓扑改动。"""
        self._fault_y.clear()
        self.faulted.clear()
        self._rebuild_y()
        self._refresh_loads()
        self._v_last = None
        self._th_last = None

    def trip_branch(self, index: int):
        """断开一条支路（按网络里的支路序号）。重复调用不会重复扣导纳。"""
        if index in self._tripped or not self.net.branches[index].in_service:
            return
        self._tripped.add(index)
        self._rebuild_y()
        self._v_last = None
        self._th_last = None

    def restore_network(self):
        """恢复到基准网络：清掉所有故障、断线，并恢复负荷。"""
        self._tripped.clear()
        self._fault_y.clear()
        self.faulted.clear()
        self._rebuild_y()
        self._refresh_loads()
        self._v_last = None
        self._th_last = None

    # ---------------- 稳态 ----------------
    def _steady_state(self):
        net, pf = self.net, self.pf
        m = self.m
        self.delta0 = np.zeros(m)
        self.eq0 = np.zeros(m)
        self.ed0 = np.zeros(m)
        self.e2d0 = np.zeros(m)
        self.e2q0 = np.zeros(m)
        self.vm0 = np.zeros(m)
        self.vr10 = np.zeros(m)
        self.vr20 = np.zeros(m)
        self.vf0 = np.zeros(m)
        self.vref = np.zeros(m)
        self.pm = np.zeros(m)
        self.tg0 = np.zeros(m)
        self.gain = np.zeros(m)
        self.K1 = np.zeros(m)
        self.K2 = np.zeros(m)
        self.a2 = np.zeros(m)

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
            # （旧实现解 v*sin(phi) = xq*iq，Ra=0 时等价；Ra>0 时会偏）
            e_theta = v * np.exp(1j * th) + complex(mac.Ra, mac.Xq) * i_net
            delta = math.atan2(e_theta.imag, e_theta.real)
            phi = delta - th

            self.delta0[k] = delta
            i_d = i_x * math.sin(phi) - i_y * math.cos(phi)
            i_q = i_x * math.cos(phi) + i_y * math.sin(phi)
            vq = v * math.cos(phi)
            vd = v * math.sin(phi)
            self.eq0[k] = vq + mac.Ra * i_q + mac.Xd_prime * i_d
            _ord = getattr(mac, "order", 4.0)
            if _ord == 5.2:
                gd = (mac.Xd_pp / mac.Xd_prime * mac.Td0_pp / mac.Td0
                      * (mac.Xd - mac.Xd_prime))
                k1 = (mac.Xd - mac.Xd_prime) - gd
                k2 = (mac.Xd_prime - mac.Xd_pp) + gd
                self.e2q0[k] = vq + mac.Ra * i_q + mac.Xd_pp * i_d
                self.e2d0[k] = vd + mac.Ra * i_d - mac.Xq_pp * i_q
                self.eq0[k] = self.e2q0[k] + k2 * i_d
                self.ed0[k] = 0.0
                self.vf0[k] = self.eq0[k] + k1 * i_d
            elif _ord == 5.1:
                gq = (mac.Xd_prime / mac.Xq_prime * mac.Tq0_pp / mac.Tq0
                      * (mac.Xq - mac.Xq_prime))
                self.e2d0[k] = vd + mac.Ra * i_d - mac.Xd_prime * i_q
                self.ed0[k] = ((mac.Xq - mac.Xq_prime) - gq) * i_q
                self.vf0[k] = self.eq0[k] + (mac.Xd - mac.Xd_prime) * i_d
            else:
                self.ed0[k] = vd + mac.Ra * i_d - mac.Xq_prime * i_q
                self.vf0[k] = self.eq0[k] + (mac.Xd - mac.Xd_prime) * i_d
            self.pm[k] = p + mac.Ra * (i_d ** 2 + i_q ** 2)
            self.vm0[k] = v

            if mac.bus in self.avr:
                av = self.avr[mac.bus]
                se = av.A * math.exp(av.B * abs(self.vf0[k]))
                if av.type == 1:
                    K1 = av.m0 * av.T2 / av.T1
                    K2 = av.m0 - K1
                    K3 = av.T4 / av.T3
                    K4 = 1.0 - K3
                    # 平衡点 vr = m0·Δ，而 f(vf)=0 给出 vr = vf(1+Se)
                    delta = self.vf0[k] * (1.0 + se) / av.m0
                    self.vref[k] = self.vm0[k] + delta
                    self.vr10[k] = K2 * delta
                    self.vr20[k] = K4 * delta
                elif av.type == 3:
                    Kr1 = av.Kr * av.T1r / av.T2r
                    Kr2 = av.Kr - Kr1
                    s = self.vm0[k] / av.v0 if av.v0 != 0 else 1.0
                    delta = (self.vf0[k] / s - av.vf0) / av.Kr
                    self.vref[k] = self.vm0[k] + delta
                    self.vr10[k] = Kr2 * delta
                else:
                    k5 = av.Kf / av.Tf
                    self.vr20[k] = -k5 * self.vf0[k]
                    self.vr10[k] = (av.Ke + se) * self.vf0[k]
                    self.vref[k] = (self.vm0[k] + self.vr20[k] + k5 * self.vf0[k]
                                    + self.vr10[k] / av.Ka)

            if mac.bus in self.tg:
                gv = self.tg[mac.bus]
                self.gain[k] = 1.0 / gv.R
                self.a2[k] = 1.0 / gv.T2
                self.K1[k] = self.gain[k] * gv.T1 * self.a2[k]
                self.K2[k] = self.gain[k] - self.K1[k]
                self.tg0[k] = 0.0     # PSAT: DAE.x(a.dat2(:,1)) = 0

    def _stator_ed(self, x):
        """定子方程里用的 d 轴电势：四阶用 e1d，5.x 用 e2d。"""
        # i_ed 里 -1 表示该机型没有 e1d 状态（5.2），不能拿 -1 去索引 x
        ed = np.array([x[i] if i >= 0 else 0.0 for i in self.i_ed])
        for k in range(self.m):
            if self.i_e2d[k] >= 0:
                ed[k] = x[self.i_e2d[k]]
        return ed

    def _stator_eq(self, x):
        """定子方程里用的 q 轴电势：四阶/5.1 用 e1q，5.2 用 e2q。"""
        eq = x[self.i_eq].copy()
        for k in range(self.m):
            if self.i_e2q[k] >= 0:
                eq[k] = x[self.i_e2q[k]]
        return eq

    # ---------------- 状态拆分 ----------------
    def _split(self, x):
        m = self.m
        delta = x[self.i_delta]
        omega = x[self.i_omega]
        eq = x[self.i_eq]
        ed = np.array([x[i] if i >= 0 else 0.0 for i in self.i_ed])
        vm = np.array([x[i] if i >= 0 else 0.0 for i in self.i_vm])
        vr1 = np.array([x[i] if i >= 0 else 0.0 for i in self.i_vr1])
        vr2 = np.array([x[i] if i >= 0 else 0.0 for i in self.i_vr2])
        vf = np.array([x[i] if i >= 0 else 0.0 for i in self.i_vf])
        nmax = max([len(v) for v in self.i_tg] + [1])
        tgs = np.zeros((m, nmax))
        for kk in range(m):
            for jj, ii in enumerate(self.i_tg[kk]):
                tgs[kk, jj] = x[ii]
        return delta, omega, eq, ed, vm, vr1, vr2, vf, tgs

    def _pm_of(self, k, tgs, omega):
        mac = self.machines[k]
        gv = self.tg.get(mac.bus)
        if gv is None:
            return self.pm[k]
        if gv.type == 1:
            ac = 1.0 / gv.Tc
            K1 = gv.T3c * ac
            K3 = gv.T4c * (1.0 / gv.T5c)
            return tgs[k, 2] + K3 * (tgs[k, 1] + K1 * tgs[k, 0])
        if gv.type == 3:
            K1 = 1.0 / gv.a11
            K3 = gv.a13 * gv.a21 / gv.a11
            K4 = gv.a11 * gv.a23 - gv.a13 * gv.a21
            dG = min(max(tgs[k, 1], gv.Gmin - self.pm[k]), gv.Gmax - self.pm[k])
            return tgs[k, 3] + K1 * K4 * (dG + self.pm[k])
        if gv.type == 4:
            K1 = 1.0 / gv.a11
            K4 = gv.a11 * gv.a23 - gv.a13 * gv.a21
            G = min(max(tgs[k, 2], gv.Gmin), gv.Gmax)
            return tgs[k, 4] + K4 * K1 * G
        if gv.type == 5:
            z = min(max(tgs[k, 2], gv.zmin), gv.zmax)
            return tgs[k, 3] ** 3 / (z * z)
        if gv.type == 6:
            K3 = gv.Gmax - gv.Gmin
            g = min(max(tgs[k, 3], gv.Gmin * K3), gv.Gmax * K3)
            G = g / K3
            # PSAT 的 dat6 把 f(ω) 冻结成初值（平衡点处为 0）
            return tgs[k, 4] * ((tgs[k, 4] / G) ** 2 - gv.beta * 0.0)
        pm = tgs[k, 0] - self.K1[k] * (omega[k] - gv.wref) + self.pm[k]
        return min(max(pm, gv.tmin), gv.tmax)

    # ---------------- 微分方程 ----------------
    def _balance_jacobian(self, delta, eq, ed, v, th):
        """母线功率平衡方程对 (θ, v) 的解析雅可比（网络 + 机组注入）。"""
        from .analytic import injection_partials, network_jacobian

        ang, vol = self._y_layout()
        dP_dth, dP_dv, dQ_dth, dQ_dv = network_jacobian(self.Y, v, th)
        na, nv = len(ang), len(vol)
        J = np.zeros((2 * na, 2 * nv))
        for a, b in enumerate(ang):
            for jj, j in enumerate(ang):
                J[a, jj] = dP_dth[b, j]
                J[a + na, jj] = dQ_dth[b, j]
            for jv, bv in enumerate(vol):
                J[a, na + jv] = dP_dv[b, bv]
                J[a + na, na + jv] = dQ_dv[b, bv]

        for k, mac in enumerate(self.machines):
            b = self.net.bus_index(mac.bus)
            if b not in ang:
                continue
            a = ang.index(b)
            pt = injection_partials(mac, delta[k], eq[k], ed[k], v[b], th[b],
                                    constants=self._constants(mac))
            jth = ang.index(b)
            jv = vol.index(b)
            J[a, jth] -= -pt["p_phi"]
            J[a, na + jv] -= pt["p_v"]
            J[a + na, jth] -= -pt["q_phi"]
            J[a + na, na + jv] -= pt["q_v"]
        return J
    def _diff(self, x, v, th):
        m = self.m
        delta, omega, eq, ed, vm, vr1, vr2, vf, tgs = self._split(x)
        p, _q, i_d, i_q = self._injections(delta, self._stator_eq(x), self._stator_ed(x), v, th)
        vt = np.array([v[self.net.bus_index(mac.bus)] for mac in self.machines])
        ps1 = np.array([x[i] if i >= 0 else 0.0 for i in self.i_v1])
        ps2 = np.array([x[i] if i >= 0 else 0.0 for i in self.i_v2])
        ps3 = np.array([x[i] if i >= 0 else 0.0 for i in self.i_v3])
        psa = np.array([x[i] if i >= 0 else 0.0 for i in self.i_va])

        dx = np.zeros(self.n_states)
        for k, mac in enumerate(self.machines):
            pm_k = self._pm_of(k, tgs, omega)
            vf_k = vf[k] if mac.bus in self.avr else self.vf0[k]
            dx[self.i_delta[k]] = self.ws * (omega[k] - 1.0)
            dx[self.i_omega[k]] = (pm_k - p[k] - mac.Ra * (i_d[k] ** 2 + i_q[k] ** 2)
                                   - mac.D * (omega[k] - 1.0)) / (2.0 * mac.H)
            _order = getattr(mac, "order", 4.0)
            if _order == 5.2:
                # Model V.2：e2q/e2d 为次暂态电势，e1d 不存在
                gd = (mac.Xd_pp / mac.Xd_prime * mac.Td0_pp / mac.Td0
                      * (mac.Xd - mac.Xd_prime))
                a521 = 1.0 / mac.Td0_pp
                a522 = a521 * (mac.Xd_prime - mac.Xd_pp + gd)
                a523 = mac.Taa / (mac.Td0 * mac.Td0_pp)
                a524 = 1.0 / mac.Td0
                a525 = a524 * (mac.Xd - mac.Xd_prime - gd)
                a526 = a524 * (1.0 - mac.Taa / mac.Td0)
                b521 = 1.0 / mac.Tq0_pp
                b522 = b521 * (mac.Xq - mac.Xq_pp)
                e2q_k = x[self.i_e2q[k]]
                e2d_k = x[self.i_e2d[k]]
                dx[self.i_eq[k]] = -a524 * eq[k] - a525 * i_d[k] + a526 * vf_k
                dx[self.i_e2q[k]] = (-a521 * e2q_k + a521 * eq[k]
                                     - a522 * i_d[k] + a523 * vf_k)
                dx[self.i_e2d[k]] = -b521 * e2d_k + b522 * i_q[k]
            else:
                dx[self.i_eq[k]] = (vf_k - eq[k] - (mac.Xd - mac.Xd_prime) * i_d[k]) / mac.Td0
            if _order != 5.2 and self.i_e2d[k] >= 0:
                # Model V.1：e1d 与 e2d 两个 q 轴阻尼绕组
                gq = (mac.Xd_prime / mac.Xq_prime * mac.Tq0_pp / mac.Tq0
                      * (mac.Xq - mac.Xq_prime))
                b511 = 1.0 / mac.Tq0_pp
                b512 = b511 * (mac.Xq_prime - mac.Xd_prime + gq)
                b513 = 1.0 / mac.Tq0
                b514 = b513 * (mac.Xq - mac.Xq_prime - gq)
                e2d_k = x[self.i_e2d[k]]
                dx[self.i_ed[k]] = -b513 * ed[k] + b514 * i_q[k]
                dx[self.i_e2d[k]] = -b511 * e2d_k + b511 * ed[k] + b512 * i_q[k]
            elif self.i_ed[k] >= 0:
                dx[self.i_ed[k]] = (-ed[k] + (mac.Xq - mac.Xq_prime) * i_q[k]) / mac.Tq0

            vs_k = 0.0
            if mac.bus in self.pss:
                ps = self.pss[mac.bus]
                # 输入信号：速度输入时就是转速
                y_ = (ps.Kw * omega[k] + ps.Kp * p[k] + ps.Kv * vt[k] + ps1[k])
                dx[self.i_v1[k]] = -y_ / ps.Tw
                if ps.type == 1:
                    vs_k = y_
                else:
                    if ps.type in (3, 5):
                        A_ = ps.T1 / ps.T2
                        B_ = 1.0 - A_
                        C_ = ps.T3 - A_ * ps.T4
                        dx[self.i_v2[k]] = ps3[k]
                        dx[self.i_v3[k]] = (y_ - ps.T4 * ps3[k] - ps2[k]) / ps.T2
                        vs_k = A_ * y_ + C_ * ps3[k] + B_ * ps2[k]
                    else:
                        A_ = ps.T1 / ps.T2
                        B_ = 1.0 - A_
                        C_ = ps.T3 / ps.T4
                        D_ = 1.0 - C_
                        dx[self.i_v2[k]] = (B_ * y_ - ps2[k]) / ps.T2
                        dx[self.i_v3[k]] = (D_ * (ps2[k] + A_ * y_) - ps3[k]) / ps.T4
                        vs_k = ps3[k] + C_ * (ps2[k] + A_ * y_)
                if ps.type in (4, 5):
                    vs_k = min(max(vs_k, ps.v3min), ps.v3max)
                    s1 = 1.0 if (vf[k] < ps.ETHR and omega[k] >= ps.WTHR) else 0.0
                    dx[self.i_va[k]] = s1 * (ps.Ka * omega[k] - psa[k]) / ps.Ta
                    va_eff = min(ps.S2 * psa[k], ps.vathr)
                    va_eff = max(va_eff, 0.0)
                    vs_k = vs_k + va_eff
                vs_k = min(max(vs_k, ps.vsmin), ps.vsmax)

            if mac.bus in self.avr:
                av = self.avr[mac.bus]
                se = av.A * math.exp(min(av.B * abs(vf[k]), 40.0))
                vref_eff = self.vref[k] + vs_k
                dx[self.i_vm[k]] = (vt[k] - vm[k]) / av.Tr
                if av.type == 1:
                    K1 = av.m0 * av.T2 / av.T1
                    K2 = av.m0 - K1
                    K3 = av.T4 / av.T3
                    K4 = 1.0 - K3
                    dlt = vref_eff - vm[k]
                    vr = av.m0 * vr2[k] + K3 * (K1 * dlt + vr1[k])
                    vr = min(max(vr, av.vrmin), av.vrmax)
                    dx[self.i_vr1[k]] = (K2 * dlt - vr1[k]) / av.T1
                    dx[self.i_vr2[k]] = (K4 * (vr1[k] + K1 * dlt) - av.m0 * vr2[k]) / (av.T3 * av.m0)
                    dx[self.i_vf[k]] = (-vf[k] + vr - se * vf[k]) / av.Te
                elif av.type == 3:
                    Kr1 = av.Kr * av.T1r / av.T2r
                    Kr2 = av.Kr - Kr1
                    s = (vt[k] / av.v0) if av.v0 != 0 else 1.0
                    dlt = vref_eff - vm[k]
                    dx[self.i_vr1[k]] = (Kr2 * dlt - vr1[k]) / av.T2r
                    dx[self.i_vf[k]] = ((vr1[k] + Kr1 * dlt + av.vf0) * s - vf[k]) / av.Te
                else:
                    k5 = av.Kf / av.Tf
                    dx[self.i_vr1[k]] = (av.Ka * (vref_eff - vm[k] - vr2[k]
                                                  - k5 * vf[k]) - vr1[k]) / av.Ta
                    dx[self.i_vr2[k]] = -(k5 * vf[k] + vr2[k]) / av.Tf
                    # PSAT 在算 vf 之前把 vr1 钳到限幅内
                    vr1_eff = min(max(vr1[k], av.vrmin), av.vrmax)
                    dx[self.i_vf[k]] = (vr1_eff - av.Ke * vf[k] - se * vf[k]) / av.Te

            if mac.bus in self.tg:
                gv = self.tg[mac.bus]
                if gv.type == 3:
                    K1 = 1.0 / gv.a11
                    K2 = (1.0 / gv.Tw) * K1
                    K3 = gv.a13 * gv.a21 / gv.a11
                    K4 = gv.a11 * gv.a23 - gv.a13 * gv.a21
                    K5 = (1.0 / gv.Tp) * (1.0 / gv.Tg)
                    ap = 1.0 / gv.Tp
                    ar = 1.0 / gv.Tr
                    dG = min(max(tgs[k, 1], gv.Gmin - self.pm[k]), gv.Gmax - self.pm[k])
                    vv2 = min(max(tgs[k, 0], gv.vmin), gv.vmax)
                    dx[self.i_tg[k][0]] = (K5 * (gv.wref - omega[k]
                                                 - (gv.delta + gv.sigma) * dG
                                                 + gv.delta * ar * tgs[k, 2]) - ap * tgs[k, 0])
                    dx[self.i_tg[k][1]] = vv2
                    dx[self.i_tg[k][2]] = dG - ar * tgs[k, 2]
                    dx[self.i_tg[k][3]] = K2 * K3 * (self.pm[k] + dG) - tgs[k, 3] * K2
                elif gv.type == 1:
                    as_ = 1.0 / gv.Ts
                    ac = 1.0 / gv.Tc
                    a5 = 1.0 / gv.T5c
                    K1 = gv.T3c * ac
                    K2 = 1.0 - K1
                    K3 = gv.T4c * a5
                    K4 = 1.0 - K3
                    gain = 1.0 / gv.R
                    tin = self.pm[k] + gain * (gv.wref - omega[k])
                    tin = min(max(tin, gv.tmin), gv.tmax)
                    dx[self.i_tg[k][0]] = as_ * (-tgs[k, 0] + tin)
                    dx[self.i_tg[k][1]] = ac * (-tgs[k, 1] + K2 * tgs[k, 0])
                    dx[self.i_tg[k][2]] = a5 * (-tgs[k, 2] + K4 * (tgs[k, 1] + K1 * tgs[k, 0]))
                elif gv.type == 4:
                    K1 = 1.0 / gv.a11
                    K2 = (1.0 / gv.Tw) * K1
                    K3 = gv.a13 * gv.a21 / gv.a11
                    K4 = gv.a11 * gv.a23 - gv.a13 * gv.a21
                    K5 = (1.0 / gv.Tp) * (1.0 / gv.Tg)
                    ap = 1.0 / gv.Tp
                    ar = 1.0 / gv.Tr
                    G = min(max(tgs[k, 2], gv.Gmin), gv.Gmax)
                    vv2 = min(max(tgs[k, 1], gv.vmin), gv.vmax)
                    dx[self.i_tg[k][0]] = gv.Ki * (gv.wref - omega[k])
                    dx[self.i_tg[k][1]] = (K5 * (tgs[k, 0] + gv.Kp * (gv.wref - omega[k])
                                                 + gv.delta * ar * tgs[k, 3]
                                                 - (gv.sigma + gv.delta) * G) - ap * tgs[k, 1])
                    dx[self.i_tg[k][2]] = vv2
                    dx[self.i_tg[k][3]] = G - ar * tgs[k, 3]
                    dx[self.i_tg[k][4]] = K2 * K3 * G - tgs[k, 4] * K2
                elif gv.type == 6:
                    # PSAT 的 fcall 里把 dat6(:,18)（ω 的状态索引）当成了值，
                    # 而 Fxcall 用的是状态索引列（即真实 ω 反馈）。dat6(:,18) 本身就是
                    # 索引，说明 fcall 是笔误——按 Fxcall 的本意实现：带转速反馈。
                    ad = 1.0 / gv.Td
                    aa = 1.0 / gv.Ta
                    aw = 1.0 / gv.Tw
                    K2 = gv.Kd * ad * ad
                    K4 = gv.Ka * aa
                    K3 = gv.Gmax - gv.Gmin
                    g = min(max(tgs[k, 3], gv.Gmin * K3), gv.Gmax * K3)
                    G = g / K3
                    vv6 = min(max(tgs[k, 2], gv.vmin), gv.vmax)
                    err = (gv.wref - omega[k] - gv.Rp * (p[k] - self.pm[k]))
                    dx[self.i_tg[k][0]] = gv.Ki * err
                    dx[self.i_tg[k][1]] = -K2 * err - ad * tgs[k, 1]
                    dx[self.i_tg[k][2]] = K4 * (tgs[k, 0] + tgs[k, 1] - g
                                                + (gv.Kp + gv.Ki) * err) - aa * tgs[k, 2]
                    dx[self.i_tg[k][3]] = vv6
                    dx[self.i_tg[k][4]] = aw * (1.0 - (tgs[k, 4] / G) ** 2)
                elif gv.type == 5:
                    ap = 1.0 / gv.Tp
                    aw = 1.0 / gv.Tw
                    ag = 1.0 / gv.Tg
                    mm = tgs[k, 1] + tgs[k, 0] * gv.Kp
                    z = min(max(tgs[k, 2], gv.zmin), gv.zmax)
                    vv3 = min(max(ag * (mm - z), gv.vmin), gv.vmax)
                    dx[self.i_tg[k][0]] = ap * (gv.wref - omega[k]
                                                - gv.sigma * (mm - self.pm[k]) - tgs[k, 0])
                    dx[self.i_tg[k][1]] = gv.Ki * tgs[k, 0]
                    dx[self.i_tg[k][2]] = vv3
                    dx[self.i_tg[k][3]] = aw * (1.0 - (tgs[k, 3] / z) ** 2)
                else:
                    dx[self.i_tg[k][0]] = -self.a2[k] * (tgs[k, 0] + self.K2[k] * (omega[k] - gv.wref))
        return dx

    def _alg(self, x, v, th):
        delta, _o, eq, ed, _vm, _v1, _v2, _vf, _tg = self._split(x)
        ang, _vol = self._y_layout()
        p_m, q_m, _id, _iq = self._injections(delta, self._stator_eq(x), self._stator_ed(x), v, th)
        p_net, q_net = self._network_power(v, th)
        p_load, q_load = self._load_power(v)
        p_tot = p_net + p_load
        q_tot = q_net + q_load
        for k, mac in enumerate(self.machines):
            bb = self.net.bus_index(mac.bus)
            p_tot[bb] -= p_m[k]
            q_tot[bb] -= q_m[k]
        return np.concatenate([p_tot[ang], q_tot[ang]])

    # ---------------- 平衡点 ----------------
    def _equilibrium(self, tol=1e-9, max_iter=80):
        m = self.m
        x = np.zeros(self.n_states)
        x[self.i_delta] = self.delta0
        x[self.i_omega] = 1.0
        x[self.i_eq] = self.eq0
        for k, idx in enumerate(self.i_ed):
            if idx >= 0:
                x[idx] = self.ed0[k]
        for k in range(m):
            if self.i_e2d[k] >= 0:
                x[self.i_e2d[k]] = self.e2d0[k]
            if self.i_e2q[k] >= 0:
                x[self.i_e2q[k]] = self.e2q0[k]
            if self.i_vm[k] >= 0:
                x[self.i_vm[k]] = self.vm0[k]
                x[self.i_vr1[k]] = self.vr10[k]
                if self.i_vr2[k] >= 0:
                    x[self.i_vr2[k]] = self.vr20[k]
                x[self.i_vf[k]] = self.vf0[k]
            if self.i_tg[k]:
                gv = self.tg[self.machines[k].bus]
                idx = self.i_tg[k]
                if gv.type == 1:
                    ac = 1.0 / gv.Tc
                    K1 = gv.T3c * ac
                    K2 = 1.0 - K1
                    K3 = gv.T4c * (1.0 / gv.T5c)
                    K4 = 1.0 - K3
                    x[idx[0]] = self.pm[k]
                    x[idx[1]] = K2 * self.pm[k]
                    x[idx[2]] = K4 * self.pm[k]
                elif gv.type == 3:
                    K3 = gv.a13 * gv.a21 / gv.a11
                    for i in idx:
                        x[i] = 0.0
                    x[idx[3]] = K3 * self.pm[k]
                elif gv.type == 4:
                    K3 = gv.a13 * gv.a21 / gv.a11
                    x[idx[0]] = gv.sigma * self.pm[k]
                    x[idx[1]] = 0.0
                    x[idx[2]] = self.pm[k]
                    x[idx[3]] = self.pm[k] * gv.Tr
                    x[idx[4]] = K3 * self.pm[k]
                elif gv.type == 5:
                    x[idx[0]] = 0.0
                    x[idx[1]] = self.pm[k]
                    x[idx[2]] = self.pm[k]
                    x[idx[3]] = self.pm[k]
                elif gv.type == 6:
                    K3 = gv.Gmax - gv.Gmin
                    x[idx[0]] = self.pm[k] * K3
                    x[idx[1]] = 0.0
                    x[idx[2]] = 0.0
                    x[idx[3]] = self.pm[k] * K3
                    x[idx[4]] = self.pm[k]
                else:
                    x[idx[0]] = self.tg0[k]
            if self.i_v1[k] >= 0:
                # PSAT: y 在平衡点为零 → v1 = -(Kw+Kp+Kv)·ω，speed input 下即 -Kw
                ps_k = self.pss[self.machines[k].bus]
                x[self.i_v1[k]] = -(ps_k.Kw + ps_k.Kp * self.pm[k]
                                    + ps_k.Kv * self.vm0[k])
                if self.i_v2[k] >= 0:
                    x[self.i_v2[k]] = 0.0
                if self.i_v3[k] >= 0:
                    x[self.i_v3[k]] = 0.0
                if self.i_va[k] >= 0:
                    x[self.i_va[k]] = 0.0

        self._v_last = np.array(self.pf.vm)
        self._th_last = np.array(self.pf.va)
        for it in range(max_iter):
            f = self.rhs(x)
            if float(np.max(np.abs(f))) < tol:
                self.eq_iterations = it
                return x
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

    def _apply_avr_limits(self, x, dx):
        """PSAT @AVclass/fcall.m 的非风阻限幅。

        Type 1：限幅作用在代数输出 `vr` 上（`_diff` 里已 min/max），没有状态冻结。
        Type 2：`vr1` 到限幅且继续往外推时把导数置 0（PSAT 还会钳位状态）。
        Type 3：PSAT 用 `fm_windup(vf, vrmax, vrmin)`，限的是 `vf` 而不是 `vr3`。
        """
        for k, mac in enumerate(self.machines):
            av = self.avr.get(mac.bus)
            if av is None:
                continue
            if av.type == 2:
                idx = self.i_vr1[k]
            elif av.type == 3:
                idx = self.i_vf[k]
            else:
                continue
            if idx < 0:
                continue
            val = x[idx]
            if (val >= av.vrmax and dx[idx] > 0) or (val <= av.vrmin and dx[idx] < 0):
                dx[idx] = 0.0

    def enforce_state_limits(self, x):
        """把 AVR 限幅状态钳到 [vrmin, vrmax]。

        PSAT 在 `fcall` 里直接改 `DAE.x`；显式积分器里 `rhs` 只能返回导数，
        因此由 `timesim` 在每个积分步之后调用一次，效果等价。
        Type 1 的硬限幅在代数输出 `vr` 上，没有需要钳位的状态。
        """
        x = np.array(x, dtype=float, copy=True)
        for k, mac in enumerate(self.machines):
            av = self.avr.get(mac.bus)
            if av is None:
                continue
            if av.type == 2:
                idx = self.i_vr1[k]
            elif av.type == 3:
                idx = self.i_vf[k]
            else:
                continue
            if idx >= 0:
                x[idx] = min(max(x[idx], av.vrmin), av.vrmax)
        return x

    def rhs(self, x):
        self._x_last = np.array(x, dtype=float)
        delta, _o, eq, ed, _vm, _v1, _v2, _vf, _tg = self._split(x)
        # 故障态下代数方程的病态程度高一个量级，用相对宽松的收敛容差
        tol = 1e-9 if self.faulted else 1e-12
        v, th = self.solve_voltages(delta, self._stator_eq(x), self._stator_ed(x),
                                    self._v_last, self._th_last, tol=tol)
        self._v_last, self._th_last = v, th
        dx = self._diff(x, v, th)
        self._apply_avr_limits(x, dx)
        return dx

    # ---------------- 状态矩阵 ----------------
    def _jacobian(self, x, h=1e-6):
        n = self.n_states
        jac = np.zeros((n, n))
        for j in range(n):
            d = np.zeros(n); d[j] = h
            jac[:, j] = (self.rhs(x + d) - self.rhs(x - d)) / (2 * h)
        return jac

    def _state_matrix_analytic(self):
        """手推的 Fx/Fy/Gx/Gy，拼成 A = Fx - Fy·Gy⁻¹·Gx。

        覆盖机组 + 网络 + AVR + 调速器 + PSS。
        正确性由 tests/test_analytic_matrix.py 与数值差分逐元素比对把关。
        """
        if any(getattr(mac, "order", 4.0) != 4.0 for mac in self.machines):
            raise NotImplementedError("解析雅可比只支持四阶机组")
        if (any(a.type != 2 for a in self.avr.values())
                or any(s.type != 2 or s.Kp or s.Kv for s in self.pss.values())
                or any(t.type != 2 for t in self.tg.values())):
            raise NotImplementedError("解析雅可比暂只支持 AVR Type 2")

        from .analytic import injection_partials, network_jacobian

        m = self.m
        x0 = self.x0
        delta, omega, eq, ed, vm, vr1, vr2, vf, tgs = self._split(x0)
        v, th = self.solve_voltages(delta, eq, ed, self._v_last, self._th_last)
        ang, vol = self._y_layout()

        dP_dth, dP_dv, dQ_dth, dQ_dv = network_jacobian(self.Y, v, th)

        bus_of = [self.net.bus_index(mac.bus) for mac in self.machines]
        part = [injection_partials(mac, delta[k], eq[k], ed[k], v[bus_of[k]], th[bus_of[k]])
                for k, mac in enumerate(self.machines)]

        # PSS 各状态对 Vs 的偏导（speed input，未限幅）
        vs_d = {}
        for k, mac in enumerate(self.machines):
            if mac.bus not in self.pss:
                vs_d[k] = None
                continue
            ps = self.pss[mac.bus]
            A_ = ps.T1 / ps.T2
            C_ = ps.T3 / ps.T4
            vs_d[k] = {"omega": C_ * A_ * ps.Kw, "v1": C_ * A_, "v2": C_, "v3": 1.0}

        N = self.n_states
        M = len(ang) + len(vol)
        Fx = np.zeros((N, N))
        Fy = np.zeros((N, M))
        Gx = np.zeros((M, N))
        Gy = np.zeros((M, M))

        # ---- G 对 x ----
        for k in range(m):
            b = bus_of[k]
            if b not in ang:
                continue
            row = ang.index(b)
            pt = part[k]
            Gx[row, self.i_delta[k]] = -pt["p_phi"]
            Gx[row, self.i_eq[k]] = -pt["p_eq"]
            Gx[row, self.i_ed[k]] = -pt["p_ed"]
            Gx[row + len(ang), self.i_delta[k]] = -pt["q_phi"]
            Gx[row + len(ang), self.i_eq[k]] = -pt["q_eq"]
            Gx[row + len(ang), self.i_ed[k]] = -pt["q_ed"]

        # ---- G 对 y（列索引是 ang/vol 的位置，不是母线号）----
        for a, b in enumerate(ang):
            for jj, j in enumerate(ang):
                Gy[a, jj] = dP_dth[b, j]
                Gy[a + len(ang), jj] = dQ_dth[b, j]
            for jv, bv in enumerate(vol):
                Gy[a, len(ang) + jv] = dP_dv[b, bv]
                Gy[a + len(ang), len(ang) + jv] = dQ_dv[b, bv]
        for k in range(m):
            b = bus_of[k]
            if b not in ang:
                continue
            row = ang.index(b)
            pt = part[k]
            jth = ang.index(b)
            jv = vol.index(b)
            Gy[row, jth] -= -pt["p_phi"]
            Gy[row, len(ang) + jv] -= pt["p_v"]
            Gy[row + len(ang), jth] -= -pt["q_phi"]
            Gy[row + len(ang), len(ang) + jv] -= pt["q_v"]

        # ---- F ----
        for k, mac in enumerate(self.machines):
            pt = part[k]
            H2 = 2.0 * mac.H
            idd, iqq = pt["i_d"], pt["i_q"]
            b = bus_of[k]
            jth = ang.index(b) if b in ang else None
            jv = vol.index(b) if b in ang else None

            Fx[self.i_delta[k], self.i_omega[k]] = self.ws

            # ω 行
            Fx[self.i_omega[k], self.i_delta[k]] = (
                -pt["p_phi"] - 2 * mac.Ra * (idd * pt["id_phi"] + iqq * pt["iq_phi"])) / H2
            Fx[self.i_omega[k], self.i_eq[k]] = (
                -pt["p_eq"] - 2 * mac.Ra * (idd * pt["id_eq"] + iqq * pt["iq_eq"])) / H2
            Fx[self.i_omega[k], self.i_ed[k]] = (
                -pt["p_ed"] - 2 * mac.Ra * (idd * pt["id_ed"] + iqq * pt["iq_ed"])) / H2
            Fx[self.i_omega[k], self.i_omega[k]] = -mac.D / H2
            if mac.bus in self.tg:
                gv = self.tg[mac.bus]
                Fx[self.i_omega[k], self.i_omega[k]] += -self.K1[k] / H2
                Fx[self.i_omega[k], self.i_tg[k]] += 1.0 / H2
            if jth is not None:
                Fy[self.i_omega[k], jth] = (
                    pt["p_phi"] + 2 * mac.Ra * (idd * pt["id_phi"] + iqq * pt["iq_phi"])) / H2
                Fy[self.i_omega[k], len(ang) + jv] = (
                    -pt["p_v"] - 2 * mac.Ra * (idd * pt["id_v"] + iqq * pt["iq_v"])) / H2

            # E'q 行
            kq = (mac.Xd - mac.Xd_prime) / mac.Td0
            Fx[self.i_eq[k], self.i_delta[k]] = -kq * pt["id_phi"]
            Fx[self.i_eq[k], self.i_eq[k]] = -1.0 / mac.Td0 - kq * pt["id_eq"]
            Fx[self.i_eq[k], self.i_ed[k]] = -kq * pt["id_ed"]
            if mac.bus in self.avr:
                Fx[self.i_eq[k], self.i_vf[k]] = 1.0 / mac.Td0
            if jth is not None:
                Fy[self.i_eq[k], jth] = kq * pt["id_phi"]
                Fy[self.i_eq[k], len(ang) + jv] = -kq * pt["id_v"]

            # E'd 行
            kd = (mac.Xq - mac.Xq_prime) / mac.Tq0
            Fx[self.i_ed[k], self.i_delta[k]] = kd * pt["iq_phi"]
            Fx[self.i_ed[k], self.i_eq[k]] = kd * pt["iq_eq"]
            Fx[self.i_ed[k], self.i_ed[k]] = -1.0 / mac.Tq0 + kd * pt["iq_ed"]
            if jth is not None:
                Fy[self.i_ed[k], jth] = -kd * pt["iq_phi"]
                Fy[self.i_ed[k], len(ang) + jv] = kd * pt["iq_v"]

            # ---- AVR ----
            if mac.bus in self.avr:
                av = self.avr[mac.bus]
                k5 = av.Kf / av.Tf
                se = av.A * math.exp(min(av.B * abs(vf[k]), 40.0))
                dse_vf = se * (1.0 + av.B * vf[k]) if vf[k] > 0 else se * (1.0 - av.B * vf[k])
                Fx[self.i_vm[k], self.i_vm[k]] = -1.0 / av.Tr
                if jv is not None:
                    Fy[self.i_vm[k], len(ang) + jv] = 1.0 / av.Tr

                Fx[self.i_vr1[k], self.i_vm[k]] = -av.Ka / av.Ta
                Fx[self.i_vr1[k], self.i_vr2[k]] = -av.Ka / av.Ta
                Fx[self.i_vr1[k], self.i_vf[k]] = -av.Ka * k5 / av.Ta
                Fx[self.i_vr1[k], self.i_vr1[k]] = -1.0 / av.Ta
                vd = vs_d[k]
                if vd is not None:
                    Fx[self.i_vr1[k], self.i_omega[k]] += av.Ka * vd["omega"] / av.Ta
                    Fx[self.i_vr1[k], self.i_v1[k]] += av.Ka * vd["v1"] / av.Ta
                    Fx[self.i_vr1[k], self.i_v2[k]] += av.Ka * vd["v2"] / av.Ta
                    Fx[self.i_vr1[k], self.i_v3[k]] += av.Ka * vd["v3"] / av.Ta

                Fx[self.i_vr2[k], self.i_vf[k]] = -k5 / av.Tf
                Fx[self.i_vr2[k], self.i_vr2[k]] = -1.0 / av.Tf

                Fx[self.i_vf[k], self.i_vr1[k]] = 1.0 / av.Te
                Fx[self.i_vf[k], self.i_vf[k]] = -(av.Ke + dse_vf) / av.Te

            # ---- 调速器 ----
            if mac.bus in self.tg:
                gv = self.tg[mac.bus]
                Fx[self.i_tg[k], self.i_tg[k]] = -self.a2[k]
                Fx[self.i_tg[k], self.i_omega[k]] = -self.a2[k] * self.K2[k]

            # ---- PSS ----
            if mac.bus in self.pss:
                ps = self.pss[mac.bus]
                A_ = ps.T1 / ps.T2
                B_ = 1.0 - A_
                C_ = ps.T3 / ps.T4
                D_ = 1.0 - C_
                Fx[self.i_v1[k], self.i_omega[k]] = -ps.Kw / ps.Tw
                Fx[self.i_v1[k], self.i_v1[k]] = -1.0 / ps.Tw
                Fx[self.i_v2[k], self.i_omega[k]] = B_ * ps.Kw / ps.T2
                Fx[self.i_v2[k], self.i_v1[k]] = B_ / ps.T2
                Fx[self.i_v2[k], self.i_v2[k]] = -1.0 / ps.T2
                Fx[self.i_v3[k], self.i_omega[k]] = D_ * A_ * ps.Kw / ps.T4
                Fx[self.i_v3[k], self.i_v1[k]] = D_ * A_ / ps.T4
                Fx[self.i_v3[k], self.i_v2[k]] = D_ / ps.T4
                Fx[self.i_v3[k], self.i_v3[k]] = -1.0 / ps.T4

        return Fx - Fy @ np.linalg.solve(Gy, Gx)
    def _state_matrix_numeric_safe(self, h=1e-6):
        """强制走数值差分（用于和解析版对照）。"""
        return self._jacobian(self.x0)

    def _state_matrix(self, h=1e-6):
        """状态矩阵。优先用手推的解析雅可比；带控制器时回退到数值差分。"""
        try:
            return self._state_matrix_analytic()
        except NotImplementedError:
            pass
        x0 = self.x0
        delta, _o, _eq, _ed, _vm, _v1, _v2, _vf, _tg = self._split(x0)
        # 5.1/5.2 的定子方程用的是 e2q/e2d 而不是 e1q/e1d，
        # 必须走 _stator_eq/_stator_ed，否则代数解错位、Schur 补出来的 A 全错
        v0, th0 = self.solve_voltages(delta, self._stator_eq(x0),
                                      self._stator_ed(x0),
                                      self._v_last, self._th_last)
        ang, vol = self._y_layout()
        y0 = np.concatenate([th0[ang], v0[vol]])
        N, M = len(x0), len(y0)

        def dae(z):
            x_ = z[:N]
            v_, th_ = self._unpack_y(z[N:])
            return np.concatenate([self._diff(x_, v_, th_), self._alg(x_, v_, th_)])

        z0 = np.concatenate([x0, y0])
        J = np.zeros((N + M, N + M))
        for j in range(N + M):
            d = np.zeros(N + M); d[j] = h
            J[:, j] = (dae(z0 + d) - dae(z0 - d)) / (2 * h)
        return J[:N, :N] - J[:N, N:] @ np.linalg.solve(J[N:, N:], J[N:, :N])

    # ---------------- 结果 ----------------
    def check_against_pf(self):
        delta, _o, eq, _ed, _vm, _v1, _v2, _vf, _tg = self._split(self.x0)
        v, th = self.solve_voltages(delta, self._stator_eq(self.x0), self._stator_ed(self.x0))
        return {"vm_error": np.abs(v - np.array(self.pf.vm)),
                "va_error": np.abs(th - np.array(self.pf.va))}

    def outputs(self, x):
        """给定状态，返回代数轨迹量：母线电压幅值/相角、各机电磁功率。"""
        delta = x[self.i_delta]
        eq = self._stator_eq(x)
        ed = self._stator_ed(x)
        v, th = self.solve_voltages(delta, eq, ed, self._v_last, self._th_last)
        p, _q, _id, _iq = self._injections(delta, eq, ed, v, th)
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
            lam = w[k]; mag = abs(lam)
            raw = [abs(vr[i, k] * vl[k, i]) for i in range(self.A.shape[0])]
            tot = sum(raw) or 1.0
            out.append(ModeDict({"real": float(lam.real), "imag": float(lam.imag),
                        "damping": float(-lam.real / mag) if mag > 1e-12 else 0.0,
                        "freq_hz": float(abs(lam.imag) / (2 * math.pi)),
                        "participation": [r / tot for r in raw]}))
        out.sort(key=lambda md: (md["damping"], -md["freq_hz"]))
        return out

    def summary(self) -> str:
        chk = self.check_against_pf()
        tag = ("+AVR" if self.has_avr else "") + ("+TG" if self.has_gov else "")
        lines = [f"[{self.net.name}] 双轴模型{tag}：{self.m} 台机，"
                 f"{self.n_states} 个状态，f0={self.freq:.0f} Hz"]
        lines.append("与潮流校核：" +
                     "  ".join(f"{k}={float(np.max(v)):.2e}" for k, v in chk.items()))
        lines.append("")
        lines.append(f"{'实部':>12}{'虚部':>12}{'阻尼比':>10}{'频率Hz':>9}")
        for md in self.modes():
            lines.append(f"{md['real']:>12.6f}{md['imag']:>12.6f}"
                         f"{md['damping']:>10.4f}{md['freq_hz']:>9.4f}")
        return "\n".join(lines)
