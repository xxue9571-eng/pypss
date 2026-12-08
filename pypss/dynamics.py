"""小信号稳定分析（经典二阶模型）。

思路：
  1. 潮流解 → 各机内电势 E'∠δ 与机械功率 Pm
  2. 负荷折算成恒阻抗并入 Ybus（Kron 消去的前提：被消母线注入为零）
  3. 发电机暂态电抗 X'd 作为支路接入，Kron 消去所有非机内母线
  4. 摇摆方程线性化 → 状态矩阵 A
  5. A 的特征值 → 阻尼比、频率；左右特征向量 → 参与因子

这是 PSAT `ssa` 在经典模型下的等价物，也是日后扩到 6 阶模型的地基。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from .network import Network
from .powerflow import PFOptions, solve

from .cases import DATA_DIR as MACHINE_DIR


class ModeDict(dict):
    """模态结果容器：同时支持 md["damping"] 与 md.damping 两种访问。"""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)


def check_unique_machine_buses(machines) -> None:
    """动态模型要求每台机占一条母线。

    控制器（AVR/TG/PSS）按母线号挂载，`gen_output` 也按母线汇总；同一母线
    多台机时这些映射会互相覆盖，所以这里显式拒绝，而不是静默算错。
    """
    buses = [m.bus for m in machines]
    dup = sorted({b for b in buses if buses.count(b) > 1})
    if dup:
        raise ValueError(
            f"动态模型要求每台机占一条母线；母线 {dup} 上挂了多台机，"
            f"请先把它们等值成一台再传入")


@dataclass
class Machine:
    bus: int
    H: float                 # 惯性时间常数 (s)
    D: float = 0.0           # 阻尼系数 (pu)
    xd_prime: float = 0.2    # 暂态电抗 (pu)


@dataclass
class Mode:
    index: int
    real: float
    imag: float
    damping: float
    freq_hz: float
    participation: List[float]

    @property
    def stable(self) -> bool:
        return self.real < 0

    # 让 Mode 支持字典式访问（md["damping"]），与其他系统类返回的 dict 用法统一
    _FIELDS = ("real", "imag", "damping", "freq_hz", "participation")

    def __getitem__(self, key):
        if key in self._FIELDS:
            return getattr(self, key)
        raise KeyError(key)

    def keys(self):
        return list(self._FIELDS)

    def get(self, key, default=None):
        return getattr(self, key) if key in self._FIELDS else default

    def as_dict(self):
        return {
            "index": self.index,
            "eigenvalue": [round(self.real, 9), round(self.imag, 9)],
            "damping_ratio": round(self.damping, 6),
            "freq_hz": round(self.freq_hz, 6),
            "participation": [round(p, 4) for p in self.participation],
            "stable": self.stable,
        }


def load_machines(name: str) -> List[Machine]:
    from .cases import resolve
    key = resolve(name)
    path = MACHINE_DIR / f"{key}_machines.json"
    if not path.exists():
        raise FileNotFoundError(
            f"没有 {key} 的机组动态参数（需要 {path.name}）")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [Machine(bus=int(m["bus"]), H=float(m["H"]),
                    D=float(m.get("D", 0.0)), xd_prime=float(m["xd_prime"]))
            for m in raw["machines"]]


class SmallSignal:
    """经典模型小信号分析。"""

    def __init__(self, net: Network, machines: List[Machine], freq: float = 60.0,
                 pf_options: Optional[PFOptions] = None):
        if not machines:
            raise ValueError("至少要有一台机")
        check_unique_machine_buses(machines)
        self.net = net
        self.machines = machines
        self.freq = freq
        self.ws = 2.0 * math.pi * freq
        # 与其他系统类保持统一接口（AI 层按同一套属性取用）
        self.n_states = 2 * len(machines)
        self.pf = solve(net, pf_options or PFOptions(algorithm="nr", tol=1e-10))
        if not self.pf.converged:
            raise RuntimeError("潮流未收敛，无法做小信号分析")
        self._prepare()

    # ------------------------------------------------------------------
    def _prepare(self):
        net = self.net
        m = len(self.machines)
        n = net.n

        # 1) 各机端电压 / 出力 / 内电势
        gen_out = {}
        for bus, pg, qg in self.pf.gen_output():
            p0, q0 = gen_out.get(bus, (0.0, 0.0))
            gen_out[bus] = (p0 + pg, q0 + qg)

        Emag, delta = [], []
        for mac in self.machines:
            k = net.bus_index(mac.bus)
            v = self.pf.vm[k] * complex(math.cos(self.pf.va[k]), math.sin(self.pf.va[k]))
            p, q = gen_out.get(mac.bus, (0.0, 0.0))
            i = (p / net.baseMVA - 1j * q / net.baseMVA) / v.conjugate()
            e = v + 1j * mac.xd_prime * i
            Emag.append(abs(e))
            delta.append(math.atan2(e.imag, e.real))
        self.Pm = np.array([gen_out.get(mac.bus, (0.0, 0.0))[0] / net.baseMVA
                            for mac in self.machines])

        # 2) Ybus + 恒阻抗负荷
        y0 = np.array(net.ybus, dtype=complex)
        for k, b in enumerate(net.buses):
            s = complex(b.pd, b.qd)                     # 消耗的功率，pu
            if abs(s) > 1e-12:
                y0[k, k] += (s.real - 1j * s.imag) / self.pf.vm[k] ** 2

        # 3) 扩展出机内母线，并接 jX'd
        y = np.zeros((n + m, n + m), dtype=complex)
        y[:n, :n] = y0
        for idx, mac in enumerate(self.machines):
            bus = net.bus_index(mac.bus)
            internal = n + idx
            ygen = 1.0 / (1j * mac.xd_prime)
            y[bus, bus] += ygen
            y[internal, internal] += ygen
            y[bus, internal] -= ygen
            y[internal, bus] -= ygen

        # 4) 保留集合：机内母线 + （若平衡母线没有机组）无穷大母线
        retained = list(range(n, n + m))
        slack_pos = net.slack_index
        slack_has_machine = any(mac.bus == net.buses[slack_pos].i for mac in self.machines)
        self.has_infinite_bus = not slack_has_machine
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

        # 5) 节点量（机组 + 可能的无穷大母线）
        self.delta0 = np.array(delta)
        self.Emag = np.array(Emag)
        if self.has_infinite_bus:
            self.delta_nodes = np.append(self.delta0, self.pf.va[slack_pos])
            self.mag_nodes = np.append(self.Emag, self.pf.vm[slack_pos])
        else:
            self.delta_nodes = self.delta0.copy()
            self.mag_nodes = self.Emag.copy()

        # 6) 状态矩阵
        self.K = self._synchronizing_matrix()
        M = np.diag([2.0 * mac.H for mac in self.machines])   # 2H，单位秒
        D = np.diag([mac.D for mac in self.machines])
        Minv = np.linalg.inv(M)
        self.M = M
        self.D = D
        self.A = np.block([
            [np.zeros((m, m)), self.ws * np.eye(m)],
            [-Minv @ self.K, -Minv @ D],
        ])

    # ------------------------------------------------------------------
    def _synchronizing_matrix(self) -> np.ndarray:
        """K_ij = ∂Pe_i/∂δ_j（只取机组那 m×m 块）。"""
        m = len(self.machines)
        N = len(self.mag_nodes)
        E = self.mag_nodes
        theta = self.delta_nodes[:, None] - self.delta_nodes[None, :]
        K = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                K[i, j] = E[i] * E[j] * (self.G[i, j] * math.sin(theta[i, j])
                                         - self.B[i, j] * math.cos(theta[i, j]))
            K[i, i] = -sum(K[i, j] for j in range(N) if j != i)
        return K[:m, :m]

    def electrical_power(self, delta) -> np.ndarray:
        """给定机组功角，返回各机电磁功率（pu）。无穷大母线角度假定不变。"""
        delta = np.asarray(delta, dtype=float)
        if self.has_infinite_bus:
            full = np.append(delta, self.delta_nodes[-1])
        else:
            full = delta
        theta = full[:, None] - full[None, :]
        E = self.mag_nodes
        pe = E * np.sum(E[None, :] * (self.G * np.cos(theta) + self.B * np.sin(theta)), axis=1)
        return pe[: len(self.machines)]

    def _bus_voltages(self, delta) -> np.ndarray:
        """由机组内电势反算全部母线电压（复数）。

        Kron 消去时被消掉的母线注入为零，因此可以由保留节点的电压回代：
            V_d = −Y_dd⁻¹ · Y_dr · V_r
        """
        e = self.Emag * np.exp(1j * np.asarray(delta, dtype=float))
        if self.has_infinite_bus:
            slack = self.net.slack_index
            v_r = np.append(e, self.pf.vm[slack] * np.exp(1j * self.pf.va[slack]))
        else:
            v_r = e
        v_d = -np.linalg.solve(self._y_dd, self._y_dr @ v_r)
        v_full = np.zeros(self.net.n + len(self.machines), dtype=complex)
        v_full[self._retained] = v_r
        v_full[self._drop] = v_d
        return v_full[:self.net.n]

    def outputs(self, x):
        """给定状态，返回代数轨迹量：母线电压幅值/相角、各机电磁功率。"""
        delta = np.asarray(x[:len(self.machines)], dtype=float)
        v = self._bus_voltages(delta)
        return {"vm": np.abs(v), "va": np.angle(v),
                "pe": np.asarray(self.electrical_power(delta), dtype=float)}

    @property
    def x0(self):
        """经典模型的平衡点：[δ, ω] 逐机，ω 恒为 1（惰性计算）。"""
        return np.concatenate([self.delta0, np.ones(len(self.machines))])

    def swing_rhs(self, x) -> np.ndarray:
        """状态方程右端，x = [δ..., ω...]（δ 弧度，ω pu）。"""
        m = len(self.machines)
        delta = np.asarray(x[:m], dtype=float)
        w = np.asarray(x[m:], dtype=float)
        pe = self.electrical_power(delta)
        M = np.array([2.0 * mac.H for mac in self.machines])   # 2H，秒
        D = np.array([mac.D for mac in self.machines])
        return np.concatenate([self.ws * (w - 1.0),
                               (self.Pm - pe - D * (w - 1.0)) / M])

    # ------------------------------------------------------------------
    def eigenvalues(self):
        return np.linalg.eigvals(self.A)

    def modes(self) -> List[Mode]:
        w, vr = np.linalg.eig(self.A)
        vl = np.linalg.inv(vr)
        out: List[Mode] = []
        for k in range(len(w)):
            lam = w[k]
            mag = abs(lam)
            raw = [abs(vr[i, k] * vl[k, i]) for i in range(self.A.shape[0])]
            total = sum(raw) or 1.0
            out.append(Mode(
                index=k, real=float(lam.real), imag=float(lam.imag),
                damping=float(-lam.real / mag) if mag > 1e-12 else 0.0,
                freq_hz=float(abs(lam.imag) / (2 * math.pi)),
                participation=[r / total for r in raw]))
        out.sort(key=lambda md: (md.damping, -md.freq_hz))
        return out

    def oscillation_modes(self) -> List[Mode]:
        """只取共轭对里的正虚部那一支。"""
        return [md for md in self.modes() if md.imag > 1e-6]

    # ------------------------------------------------------------------
    def summary(self, top: int = 10) -> str:
        m = len(self.machines)
        ev = self.eigenvalues()
        unstable = [e for e in ev if e.real > 1e-6]
        zeros = [e for e in ev if abs(e) < 1e-6]
        lines = [f"[{self.net.name}] 经典模型小信号分析：{m} 台机，"
                 f"{2 * m} 个状态，f0={self.freq:.0f} Hz"
                 + ("（含无穷大母线）" if self.has_infinite_bus else "")]
        lines.append(f"特征值 {len(ev)} 个：零模 {len(zeros)}，"
                     f"右半平面 {len(unstable)} → "
                     f"{'不稳定' if unstable else '小扰动稳定'}")
        lines.append("")
        lines.append(f"{'模式':>4}{'实部':>11}{'虚部':>11}{'阻尼比':>9}{'频率Hz':>9}  主导机组")
        osc = self.oscillation_modes()
        for n, md in enumerate(osc[:top], 1):
            part = md.participation[:m]
            lead = int(np.argmax(part))
            lines.append(f"{n:>4}{md.real:>11.4f}{md.imag:>11.4f}"
                         f"{md.damping:>9.4f}{md.freq_hz:>9.3f}  "
                         f"母线 {self.machines[lead].bus}（{part[lead]:.2f}）")
        if osc:
            lines.append("")
            lines.append(f"最弱阻尼模式：ζ={osc[0].damping:.4f}，"
                         f"f={osc[0].freq_hz:.3f} Hz")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "case": self.net.name,
            "freq": self.freq,
            "machines": [{"bus": mac.bus, "H": mac.H, "D": mac.D,
                          "xd_prime": mac.xd_prime} for mac in self.machines],
            "equilibrium": {
                "delta_deg": [d * 180 / math.pi for d in self.delta0.tolist()],
                "e_prime": self.Emag.tolist(),
                "pm": self.Pm.tolist(),
            },
            "state_matrix": self.A.tolist(),
            "modes": [md.as_dict() for md in self.modes()],
        }
