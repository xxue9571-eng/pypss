"""短路计算（经典 Zbus 法）。

模型约定（与常规短路计算一致）：
  * 负荷忽略（短路瞬间负荷电流远小于故障电流）
  * 发电机用次暂态电抗 X''d 后的电压源表示
  * 故障前电压取潮流解，用作叠加原理的初值
  * 金属性三相短路：I_f = V_k^(0) / Z_kk
    带故障阻抗 Z_f 时：I_f = V_k^(0) / (Z_kk + Z_f)

Zbus 由含发电机并联导纳的网络求逆得到：
    Y = Ybus + diag(1/(jX''d))      （发电机支路）
    Z = inv(Y)

这是标准做法——发电机作为对地并联支路，使 Y 非奇异，Z_kk 就是该母线的
戴维南阻抗。

没有在 PSAT 上找到可直接对标的短路命令，因此验证用：
  1. 两母线系统的**手算解析解**；
  2. 物理不变量（故障点电流最大、与 Z_kk 成反比、加 Z_f 后电流变小）。
"""
from __future__ import annotations

import cmath
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .network import Network
from .powerflow import PFOptions, solve


@dataclass
class FaultResult:
    bus: int                 # 母线编号
    zth: complex             # 戴维南阻抗（pu）
    zf: complex              # 故障阻抗（pu）
    v_prefault: complex      # 故障前电压（pu）
    current_pu: complex      # 故障电流（pu）
    base_mva: float
    bus_kv: float

    @property
    def current_ka(self) -> float:
        # MATPOWER 的部分算例（case14 / case57）baseKV 为 0，无法换算成
        # 有名值；返回 nan 而不是 inf，避免静默给出错误数量级。
        if self.bus_kv <= 0:
            return float("nan")
        return abs(self.current_pu) * self.base_mva / (np.sqrt(3.0) * self.bus_kv)

    def summary(self) -> str:
        ka = self.current_ka
        tail = (f" = {ka:.3f} kA" if np.isfinite(ka)
                else "（母线基准电压缺失，无法换算 kA）")
        return (f"母线 {self.bus}: |I_f| = {abs(self.current_pu):.4f} pu"
                f"{tail}   (Z_th = {abs(self.zth):.5f} pu)")


def zbus(net: Network, machines: Optional[Dict[int, float]] = None,
         base_mva: float = 100.0) -> np.ndarray:
    """返回 Zbus（含发电机次暂态电抗）。

    machines: {母线编号: X''d}（pu，系统基准）。缺省时用电抗很小的理想源，
    等价于"无穷大母线"，只适合演示。
    """
    y = np.array(net.ybus, dtype=complex)
    if machines:
        for bus, xpp in machines.items():
            k = net.bus_index(bus)
            y[k, k] += 1.0 / complex(0.0, xpp)
    else:
        # 没有给电抗时，在松弛母线加一个很小的电抗保证可逆
        k = net.slack_index
        y[k, k] += 1.0 / complex(0.0, 1e-4)
    return np.linalg.inv(y)


def fault_current(net: Network, bus: int, zf: complex = 0j,
                  machines: Optional[Dict[int, float]] = None,
                  pf_options: Optional[PFOptions] = None) -> FaultResult:
    """单母线三相短路。"""
    pf = solve(net, pf_options or PFOptions(algorithm="nr", tol=1e-10))
    if not pf.converged:
        raise RuntimeError("潮流未收敛，无法做短路计算")
    k = net.bus_index(bus)
    z = zbus(net, machines)
    zkk = complex(z[k, k])
    v0 = complex(pf.vm[k] * cmath.exp(1j * pf.va[k]))
    i_f = v0 / (zkk + zf)
    return FaultResult(bus=bus, zth=zkk, zf=zf, v_prefault=v0,
                       current_pu=i_f, base_mva=net.baseMVA,
                       bus_kv=net.buses[k].base_kv)


def fault_voltages(net: Network, bus: int, zf: complex = 0j,
                   machines: Optional[Dict[int, float]] = None,
                   pf_options: Optional[PFOptions] = None) -> np.ndarray:
    """故障后各母线电压（叠加原理）：V_i = V_i^0 - Z_ik / (Z_kk + Z_f) · V_k^0。"""
    pf = solve(net, pf_options or PFOptions(algorithm="nr", tol=1e-10))
    k = net.bus_index(bus)
    z = zbus(net, machines)
    v0 = np.array([pf.vm[i] * cmath.exp(1j * pf.va[i]) for i in range(net.n)])
    factor = z[:, k] / (z[k, k] + zf) * v0[k]
    return v0 - factor


def scan(net: Network, machines: Optional[Dict[int, float]] = None,
         zf: complex = 0j) -> List[FaultResult]:
    """每一条母线的三相短路电流，按幅值降序。"""
    out = [fault_current(net, b.i, zf=zf, machines=machines) for b in net.buses]
    out.sort(key=lambda r: -abs(r.current_pu))
    return out
