"""三阶同步机模型（δ, ω, E'q）+ 一阶励磁 + 一阶调速器的小信号分析。

为什么从三阶起步而不是直接六阶：三阶模型的平衡点能和潮流解逐项对齐
（P、Q、|V_t| 都能对），这是最硬的验证锚点；六阶只多两个状态和两个时间常数，
结构完全一样，等这套验证跑通再加。

约定（全程用复数相量，避开 d/q 坐标变换的符号陷阱）：
  - 机内电势   Ė_k = E'q_k · e^(jδ_k)
  - 机内电流   Ī = Y_red · Ė            （Y_red 只保留机内母线）
  - 功率       P_k + jQ_k = Ė_k · conj(Ī_k)
  - d 轴电流   I_d,k = -Q_k / E'q_k      （由 Q = -E'q·I_d 反解）
  - 端电压     V_t = Ė - jX'd·Ī
  - 转子方程   dE'q/dt = (Efd - E'q - (Xd - X'd)·I_d) / T'd0
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from .dynamics import ModeDict, check_unique_machine_buses

from .network import Network
from .powerflow import PFOptions, solve

from .cases import DATA_DIR as MACHINE_DIR


@dataclass
class OneAxisMachine:
    bus: int
    H: float                  # 惯性时间常数 (s)
    D: float = 0.0            # 阻尼 (pu)
    Xd: float = 2.0           # 同步电抗 (pu)
    Xd_prime: float = 0.2     # 暂态电抗 (pu)
    Td0: float = 5.0          # d 轴开路时间常数 (s)
    Ka: float = 0.0           # 励磁增益，0 = 无励磁（Efd 恒定）
    Ta: float = 0.05          # 励磁时间常数 (s)
    Tg: float = 0.0           # 调速时间常数，0 = 机械功率恒定
    Vref: float = 1.0


def load_one_axis(name: str) -> List[OneAxisMachine]:
    from .cases import resolve
    key = resolve(name)
    path = MACHINE_DIR / f"{key}_machines.json"
    if not path.exists():
        raise FileNotFoundError(f"没有 {key} 的机组参数（需要 {path.name}）")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [OneAxisMachine(
        bus=int(m["bus"]), H=float(m["H"]), D=float(m.get("D", 0.0)),
        Xd=float(m.get("Xd", 2.0)), Xd_prime=float(m["xd_prime"]),
        Td0=float(m.get("Td0", 5.0)), Ka=float(m.get("Ka", 0.0)),
        Ta=float(m.get("Ta", 0.05)), Tg=float(m.get("Tg", 0.0)),
        Vref=float(m.get("Vref", 1.0))) for m in raw["machines"]]


def machine_freq(name: str, default: float = 50.0) -> float:
    """读机组参数文件里的系统频率；没有就返回 default。

    三阶模型原先在 CLI 里把频率写死 50 Hz，而 case9 的数据是 60 Hz。
    """
    from .cases import resolve
    path = MACHINE_DIR / f"{resolve(name)}_machines.json"
    if not path.exists():
        return default
    raw = json.loads(path.read_text(encoding="utf-8"))
    return float(raw.get("freq", default))


class ThirdOrder:
    """三阶机组 + 可选励磁/调速器；状态向量按机型装配。"""

    def __init__(self, net: Network, machines: List[OneAxisMachine],
                 freq: float = 60.0, pf_options: Optional[PFOptions] = None):
        self.net = net
        self.machines = machines
        check_unique_machine_buses(machines)
        self.m = len(machines)
        self.ws = 2.0 * math.pi * freq
        self.freq = freq
        self.pf = solve(net, pf_options or PFOptions(algorithm="nr", tol=1e-10))
        if not self.pf.converged:
            raise RuntimeError("潮流未收敛")

        self.has_avr = [mac.Ka > 0 for mac in machines]
        self.has_gov = [mac.Tg > 0 for mac in machines]
        self._index_states()
        self._build_network()
        self._steady_state()
        self.x0 = self._equilibrium()
        self.A = self._jacobian(self.x0)

    # ---------------- 状态装配 ----------------
    def _index_states(self):
        m = self.m
        idx = 0
        self.i_delta = list(range(idx, idx + m)); idx += m
        self.i_omega = list(range(idx, idx + m)); idx += m
        self.i_eq = list(range(idx, idx + m)); idx += m
        self.i_efd, self.i_tm = [], []
        for k in range(m):
            if self.has_avr[k]:
                self.i_efd.append(idx); idx += 1
            else:
                self.i_efd.append(-1)
        for k in range(m):
            if self.has_gov[k]:
                self.i_tm.append(idx); idx += 1
            else:
                self.i_tm.append(-1)
        self.n_states = idx

    # ---------------- 网络 ----------------
    def _build_network(self):
        net, pf, m = self.net, self.pf, self.m
        n = net.n
        gen_out = {}
        for bus, pg, qg in pf.gen_output():
            p0, q0 = gen_out.get(bus, (0.0, 0.0))
            gen_out[bus] = (p0 + pg, q0 + qg)
        self.gen_out = gen_out

        y0 = np.array(net.ybus, dtype=complex)
        for k, b in enumerate(net.buses):
            s = complex(b.pd, b.qd)                       # 恒功率 → 恒阻抗
            if abs(s) > 1e-12:
                y0[k, k] += (s.real - 1j * s.imag) / pf.vm[k] ** 2

        y = np.zeros((n + m, n + m), dtype=complex)
        y[:n, :n] = y0
        for idx, mac in enumerate(self.machines):
            bus = net.bus_index(mac.bus)
            internal = n + idx
            yg = 1.0 / (1j * mac.Xd_prime)
            y[bus, bus] += yg
            y[internal, internal] += yg
            y[bus, internal] -= yg
            y[internal, bus] -= yg

        retained = list(range(n, n + m))
        slack_pos = net.slack_index
        slack_has = any(mac.bus == net.buses[slack_pos].i for mac in self.machines)
        self.has_infinite_bus = not slack_has
        if self.has_infinite_bus:
            retained.append(slack_pos)
        drop = [k for k in range(n + m) if k not in retained]
        y_rr = y[np.ix_(retained, retained)]
        y_rd = y[np.ix_(retained, drop)]
        y_dd = y[np.ix_(drop, drop)]
        self.yred = y_rr - y_rd @ np.linalg.inv(y_dd) @ y_rd.T
        self.G = self.yred.real
        self.B = self.yred.imag
        # 保留完整网络，用于从状态反算母线电压
        self._y_full = y
        self._retained = retained
        self._drop = drop
        self._y_dd = y_dd
        self._y_dr = y[np.ix_(drop, retained)]
        self.slack_va = pf.va[slack_pos]
        self.slack_vm = pf.vm[slack_pos]

    # ---------------- 稳态 ----------------
    def _steady_state(self):
        """从潮流直接算出各机的 E'q0 / I_d0 / Efd0 / Tm0。"""
        net, pf = self.net, self.pf
        self.delta0 = np.zeros(self.m)
        self.eq0 = np.zeros(self.m)
        self.id0 = np.zeros(self.m)
        self.efd_fixed = np.zeros(self.m)
        self.tm_fixed = np.zeros(self.m)
        self.vref = np.zeros(self.m)
        self.vt0 = np.zeros(self.m)

        for k, mac in enumerate(self.machines):
            b = net.bus_index(mac.bus)
            v = pf.vm[b] * complex(math.cos(pf.va[b]), math.sin(pf.va[b]))
            p, q = self.gen_out.get(mac.bus, (0.0, 0.0))
            p /= net.baseMVA
            q /= net.baseMVA
            i = (p - 1j * q) / v.conjugate()
            e = v + 1j * mac.Xd_prime * i
            self.delta0[k] = math.atan2(e.imag, e.real)
            self.eq0[k] = abs(e)
            # d 轴电流：把机内电流投影到机组坐标系（q 轴实轴、d 轴虚轴）
            i_rot = i * complex(math.cos(-self.delta0[k]), math.sin(-self.delta0[k]))
            self.id0[k] = i_rot.imag
            self.efd_fixed[k] = self.eq0[k] + (mac.Xd - mac.Xd_prime) * self.id0[k]
            self.tm_fixed[k] = p
            self.vt0[k] = abs(v)
            # AVR 的参考电压由潮流工况反推，保证潮流解就是平衡点：
            # 稳态要求 Ka·(Vref - Vt0) = Efd0
            self.vref[k] = (self.vt0[k] + self.efd_fixed[k] / mac.Ka) if mac.Ka > 0 else mac.Vref

    def _initial_guess(self):
        x = np.zeros(self.n_states)
        x[self.i_delta] = self.delta0
        x[self.i_omega] = 1.0
        x[self.i_eq] = self.eq0
        for k in range(self.m):
            if self.i_efd[k] >= 0:
                x[self.i_efd[k]] = self.efd_fixed[k]
            if self.i_tm[k] >= 0:
                x[self.i_tm[k]] = self.tm_fixed[k]
        return x

    # ---------------- 代数部分 ----------------
    def _network_solution(self, delta, eq):
        e = eq * np.exp(1j * delta)
        if self.has_infinite_bus:
            e_full = np.append(e, self.slack_vm * np.exp(1j * self.slack_va))
        else:
            e_full = e
        i_full = self.yred @ e_full
        i = i_full[: self.m]
        s = e * np.conj(i)
        xd = np.array([mac.Xd_prime for mac in self.machines])
        return i, s.real, s.imag, np.abs(e - 1j * xd * i)

    def _bus_voltages(self, delta, eq):
        """由机内电势反算全部母线电压（复数）。"""
        e = np.asarray(eq) * np.exp(1j * np.asarray(delta, dtype=float))
        if self.has_infinite_bus:
            v_r = np.append(e, self.slack_vm * np.exp(1j * self.slack_va))
        else:
            v_r = e
        v_d = -np.linalg.solve(self._y_dd, self._y_dr @ v_r)
        v_full = np.zeros(self.net.n + self.m, dtype=complex)
        v_full[self._retained] = v_r
        v_full[self._drop] = v_d
        return v_full[:self.net.n]

    def outputs(self, x):
        """给定状态，返回代数轨迹量：母线电压幅值/相角、各机电磁功率。"""
        delta = x[self.i_delta]
        eq = x[self.i_eq]
        _i, pe, _qe, _vt = self._network_solution(delta, eq)
        v = self._bus_voltages(delta, eq)
        return {"vm": np.abs(v), "va": np.angle(v),
                "pe": np.asarray(pe, dtype=float)}

    # ---------------- 右端 ----------------
    def _split(self, x):
        delta = x[self.i_delta]
        w = x[self.i_omega]
        eq = x[self.i_eq]
        efd = np.zeros(self.m)
        tm = np.zeros(self.m)
        for k in range(self.m):
            efd[k] = x[self.i_efd[k]] if self.i_efd[k] >= 0 else self.efd_fixed[k]
            tm[k] = x[self.i_tm[k]] if self.i_tm[k] >= 0 else self.tm_fixed[k]
        return delta, w, eq, efd, tm

    def rhs(self, x):
        delta, w, eq, efd, tm = self._split(x)
        eq_safe = np.where(np.abs(eq) < 1e-6, 1e-6, eq)
        _i, pe, qe, vt = self._network_solution(delta, eq)
        i_d = -qe / eq_safe

        dx = np.zeros(self.n_states)
        for k, mac in enumerate(self.machines):
            dx[self.i_delta[k]] = self.ws * (w[k] - 1.0)
            dx[self.i_omega[k]] = (tm[k] - pe[k] - mac.D * (w[k] - 1.0)) / (2.0 * mac.H)
            dx[self.i_eq[k]] = (efd[k] - eq[k] - (mac.Xd - mac.Xd_prime) * i_d[k]) / mac.Td0
            if self.i_efd[k] >= 0:
                dx[self.i_efd[k]] = (mac.Ka * (self.vref[k] - vt[k]) - efd[k]) / mac.Ta
            if self.i_tm[k] >= 0:
                dx[self.i_tm[k]] = (pe[k] - tm[k]) / mac.Tg
        return dx

    # ---------------- 平衡点与状态矩阵 ----------------
    def _jacobian(self, x, h=1e-6):
        n = self.n_states
        jac = np.zeros((n, n))
        for j in range(n):
            d = np.zeros(n)
            d[j] = h
            jac[:, j] = (self.rhs(x + d) - self.rhs(x - d)) / (2.0 * h)
        return jac

    def _equilibrium(self, tol=1e-9, max_iter=60):
        x = self._initial_guess()
        for it in range(max_iter):
            f = self.rhs(x)
            if float(np.max(np.abs(f))) < tol:
                self.eq_iterations = it
                return x
            jac = self._jacobian(x, h=1e-7)
            # 全网功角整体平移是一个零空间方向（无无穷大母线时），
            # 所以雅可比奇异，用最小二乘取最小范数步长。
            dx = np.linalg.lstsq(jac, -f, rcond=None)[0]
            step = 1.0
            improved = False
            while step > 1e-3:
                cand = x + step * dx
                if np.all(cand[self.i_eq] > 1e-3):
                    if float(np.max(np.abs(self.rhs(cand)))) < float(np.max(np.abs(f))):
                        x = cand
                        improved = True
                        break
                step *= 0.5
            if not improved:
                break
        raise RuntimeError(f"平衡点求解未收敛，残差 {float(np.max(np.abs(self.rhs(x)))):.2e}")

    # ---------------- 结果 ----------------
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
        out.sort(key=lambda d: (d["damping"], -d["freq_hz"]))
        return out

    def check_against_pf(self):
        """用模型内部量复算，和潮流解比对——验证模型参数化是否正确。

        注意 Q 要在机端比较：模型算的是机内母线的无功，机端要减去 X'd·|I|²。
        """
        delta, _w, eq, _efd, _tm = self._split(self.x0)
        i, pe, qe, vt = self._network_solution(delta, eq)
        xd = np.array([mac.Xd_prime for mac in self.machines])
        q_terminal = qe - xd * np.abs(i) ** 2
        q_pf = np.array([self.gen_out.get(mac.bus, (0.0, 0.0))[1] / self.net.baseMVA
                         for mac in self.machines])
        return {
            "vm_error": np.abs(vt - self.vt0),
            "p_error": np.abs(pe - self.tm_fixed),
            "q_error": np.abs(q_terminal - q_pf),
        }

    def summary(self) -> str:
        lines = [f"[{self.net.name}] 三阶模型小信号：{self.m} 台机，{self.n_states} 个状态"
                 f"（励磁 {sum(self.has_avr)}，调速 {sum(self.has_gov)}），"
                 f"f0={self.freq:.0f} Hz"]
        ev = self.eigenvalues()
        unstable = [e for e in ev if e.real > 1e-6]
        lines.append(f"特征值 {len(ev)} 个，右半平面 {len(unstable)} → "
                     f"{'不稳定' if unstable else '小扰动稳定'}")
        lines.append("")
        lines.append(f"{'实部':>11}{'虚部':>11}{'阻尼比':>9}{'频率Hz':>9}")
        for md in self.modes():
            if md["imag"] > 1e-6:
                lines.append(f"{md['real']:>11.4f}{md['imag']:>11.4f}"
                             f"{md['damping']:>9.4f}{md['freq_hz']:>9.3f}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "case": self.net.name, "freq": self.freq, "states": self.n_states,
            "equilibrium": {"delta_deg": (self.x0[self.i_delta] * 180 / math.pi).tolist(),
                            "eq_prime": self.x0[self.i_eq].tolist(),
                            "efd": self.efd_fixed.tolist(),
                            "tm": self.tm_fixed.tolist()},
            "state_matrix": self.A.tolist(),
            "modes": self.modes(),
        }
