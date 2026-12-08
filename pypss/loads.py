"""负荷模型：恒功率（PQ）/ ZIP / 低压自动转恒阻抗。

背景：时域仿真里全网恒功率负荷在电压跌落时会不可行（金属性短路直接无解）。
常见做法是给负荷加电压依赖性，并在低压段把它切成恒阻抗：

    P(v) = P0 · (wp + wi·v/v0 + wz·(v/v0)²)
    Q(v) = Q0 · 同一系数

低压开关（`v_switch`）在 `v < v_switch` 时把整条负荷按恒阻抗处理，并且
**在切换点连续**：取 `f(vs) · (v/vs)²`，其中 `f(vs)` 是 ZIP 在阈值处的值、
或恒功率时的 1。这样 v=0 时负荷→0，牛顿不会因为恒功率负荷而奇异，
切换点也不会引入跳变。

默认 `model="constant"`、`v_switch=0`，与原来的纯 PQ 语义完全一致。
"""
from __future__ import annotations

import numpy as np


def check_model(model: str, zip_weights) -> None:
    if model not in ("constant", "zip"):
        raise ValueError(f"未知负荷模型 {model!r}（只支持 'constant' / 'zip'）")
    if model == "zip":
        if len(zip_weights) != 3:
            raise ValueError("zip_weights 必须是 (wz, wi, wp) 三个数")
        if abs(float(sum(zip_weights)) - 1.0) > 1e-9:
            raise ValueError("zip_weights 之和必须为 1")


def zip_factor(v, v0, zip_weights=(0.0, 0.0, 1.0)):
    """ZIP 电压系数（不含低压开关）。"""
    v = np.asarray(v, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    wz, wi, wp = zip_weights
    ratio = np.divide(v, v0, out=np.ones_like(v), where=v0 > 0)
    return wp + wi * ratio + wz * ratio * ratio


def load_factor(v, v0, model: str = "constant",
                zip_weights=(0.0, 0.0, 1.0), v_switch: float = 0.0):
    """返回逐母线的负荷电压系数 f(v)，负荷功率 = 基准功率 × f(v)。"""
    v = np.asarray(v, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    if model == "constant" and v_switch <= 0:
        return np.ones_like(v)
    if model == "zip":
        base = zip_factor(v, v0, zip_weights)
    else:
        base = np.ones_like(v)
    if v_switch > 0:
        vs = float(v_switch)
        if model == "zip":
            wz, wi, wp = zip_weights
            safe_v0 = np.where(v0 > 0, v0, 1.0)
            r = vs / safe_v0
            f_sw = wp + wi * r + wz * r * r
        else:
            f_sw = np.ones_like(v)
        low = v < vs
        base = np.where(low, f_sw * (v / vs) ** 2, base)
    return base


def load_power(v, p0, q0, v0, model: str = "constant",
               zip_weights=(0.0, 0.0, 1.0), v_switch: float = 0.0):
    """返回 (P_load(v), Q_load(v))，单位与 p0/q0 一致。"""
    if model == "constant" and v_switch <= 0:
        # 默认路径不分配新数组，避免每个残差求值都多两次拷贝
        return np.asarray(p0, dtype=float), np.asarray(q0, dtype=float)
    f = load_factor(v, v0, model, zip_weights, v_switch)
    return np.asarray(p0, dtype=float) * f, np.asarray(q0, dtype=float) * f


def load_derivative(v, p0, q0, v0, model: str = "constant",
                    zip_weights=(0.0, 0.0, 1.0), v_switch: float = 0.0):
    """返回 (dP_load/dv, dQ_load/dv)，供代数平衡雅可比使用。"""
    v = np.asarray(v, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    if model == "constant" and v_switch <= 0:
        z = np.zeros_like(v)
        return z, z.copy()
    if model == "zip":
        wz, wi, _wp = zip_weights
        safe_v0 = np.where(v0 > 0, v0, 1.0)
        ratio = np.divide(v, safe_v0, out=np.ones_like(v), where=v0 > 0)
        df = (wi + 2.0 * wz * ratio) / safe_v0
    else:
        df = np.zeros_like(v)
    if v_switch > 0:
        vs = float(v_switch)
        if model == "zip":
            wz, wi, wp = zip_weights
            r = vs / np.where(v0 > 0, v0, 1.0)
            f_sw = wp + wi * r + wz * r * r
        else:
            f_sw = np.ones_like(v)
        df = np.where(v < vs, 2.0 * f_sw * v / (vs * vs), df)
    return np.asarray(p0, dtype=float) * df, np.asarray(q0, dtype=float) * df
