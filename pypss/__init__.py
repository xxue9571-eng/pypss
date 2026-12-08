"""pypss —— 纯 Python 电力系统仿真内核。

当前能力：
  - 标准算例加载（case9/14/30/39/57/118 + wscc9）
  - Ybus 组装（变压器变比、移相、充电电纳）
  - Newton-Raphson 潮流、快速解耦潮流（XB）、PV 无功越限转 PQ
  - 越限检查、N-1 扫描、JSON/CSV 导出、命令行
  - 连续潮流（弧长法）、Zbus 三相短路
  - 小信号稳定：二阶/三阶/四阶/六阶/5.1/5.2/5.3/8 阶
  - AVR / 调速器 / PSS（四阶与六阶）
  - 时域仿真（RK4 / 隐式梯形 + 故障/断线事件，可记录 V/Pe 轨迹）
  - 负荷模型（恒功率 / ZIP / 低压自动转恒阻抗）
  - COI / 失步判据 / 极限切除时间（CCT）
"""
from . import cases
from . import cpf, loads, shortcircuit, timesim, transient
from .analysis import Contingency, compare, n1_scan
from .cases import available as available_cases
from .cases import load as load_case
from .cpf import CPFOptions, CPFResult, continuation
from .network import PQ, PV, SLACK, Branch, Bus, Gen, IslandError, Network
from .powerflow import (
    HAVE_NUMPY,
    PFError,
    PFOptions,
    PFResult,
    fast_decoupled,
    newton_raphson,
    solve,
)
from .shortcircuit import FaultResult, fault_current, fault_voltages
from .timesim import linear_response, simulate, simulate_events
from .transient import coi_angles, critical_clearing_time, slip_criterion
from .two_axis import AVR, PSS, TG, TwoAxisMachine, TwoAxisSystem

__all__ = [
    "Network", "Bus", "Branch", "Gen", "IslandError", "PQ", "PV", "SLACK",
    "PFOptions", "PFResult", "solve", "newton_raphson", "fast_decoupled",
    "n1_scan", "Contingency", "compare", "load_case", "available_cases",
    "cases", "HAVE_NUMPY", "PFError", "load",
    # 连续潮流 / 短路
    "CPFOptions", "CPFResult", "continuation",
    "FaultResult", "fault_current", "fault_voltages",
    # 动态 / 时域 / 判据
    "TwoAxisSystem", "TwoAxisMachine", "AVR", "TG", "PSS",
    "simulate", "simulate_events", "linear_response",
    "coi_angles", "slip_criterion", "critical_clearing_time",
    "cpf", "loads", "shortcircuit", "timesim", "transient",
]
__version__ = "0.3.1"


def load(name: str = "case14") -> Network:
    """加载算例并返回 Network 对象。"""
    return Network(load_case(name))
