"""解析雅可比：把 DAE 的四个分块 Fx/Fy/Gx/Gy 显式写出来。

分块结构（x = 状态，y = [θ, v]）：

    F(x, y) = 0     微分方程
    G(x, y) = 0     代数方程（母线功率平衡）

    A = Fx − Fy·Gy⁻¹·Gx

每一块都由「网络功率偏导」和「机组注入偏导」拼装，
后者再往上是 δ、E'q、E'd、v、θ 的链式法则。
所有中间量都在本文件里显式给出，最后与数值差分逐元素比对验证。
"""
from __future__ import annotations

import math

import numpy as np


def network_jacobian(Y, v, th):
    """返回 (dP/dθ, dP/dv, dQ/dθ, dQ/dv)，均为 n×n，且已含 p、q 的对角修正。"""
    n = len(v)
    G = Y.real
    B = Y.imag
    V = v * np.exp(1j * th)
    S = V * np.conj(Y @ V)
    p, q = S.real, S.imag

    dth = th[:, None] - th[None, :]
    VV = v[:, None] * v[None, :]
    sin_t = np.sin(dth)
    cos_t = np.cos(dth)

    dP_dth = VV * (G * sin_t - B * cos_t)
    dP_dv = v[:, None] * (G * cos_t + B * sin_t)
    dQ_dth = -VV * (G * cos_t + B * sin_t)
    dQ_dv = v[:, None] * (G * sin_t - B * cos_t)

    d = np.diag_indices(n)
    # 故障母线电压为 0，避免除零；这些行列在故障时本来也不参与求解
    vs = np.where(np.abs(v) > 1e-8, v, 1.0)
    dP_dth[d] = -q - np.diag(B) * v ** 2
    dP_dv[d] = p / vs + np.diag(G) * v
    dQ_dth[d] = p - np.diag(G) * v ** 2
    dQ_dv[d] = q / vs - np.diag(B) * v

    # 只保留 Y 非零的耦合项（对角已单独处理）
    mask = (np.abs(Y) == 0)
    mask[d] = False
    dP_dth[mask] = 0.0
    dP_dv[mask] = 0.0
    dQ_dth[mask] = 0.0
    dQ_dv[mask] = 0.0
    return dP_dth, dP_dv, dQ_dth, dQ_dv


def injection_partials(mac, delta, eq, ed, vb, thb, constants=None):
    """单台机组：i_d、i_q、p、q 对 φ=δ-θ、v、E'q、E'd 的偏导。

    `constants` 用于 5.1/5.2：这两种机型的定子常数不是
    `Ra*K, Xd'*K, Xq'*K`，必须由调用方按机型算好传进来。
    """
    if constants is None:
        K = 1.0 / (mac.Ra ** 2 + mac.Xd_prime * mac.Xq_prime)
        c1, c2, c3 = mac.Ra * K, mac.Xd_prime * K, mac.Xq_prime * K
    else:
        c1, c2, c3 = constants
    phi = delta - thb
    ss, cc = math.sin(phi), math.cos(phi)

    i_d = -vb * (c1 * ss + c3 * cc) + c1 * ed + c3 * eq
    i_q = vb * (c2 * ss - c1 * cc) - c2 * ed + c1 * eq

    id_phi = -vb * (c1 * cc - c3 * ss)
    id_v = -(c1 * ss + c3 * cc)
    id_eq, id_ed = c3, c1
    iq_phi = vb * (c2 * cc + c1 * ss)
    iq_v = c2 * ss - c1 * cc
    iq_eq, iq_ed = c1, -c2

    p_phi = vb * (id_phi * ss + i_d * cc + iq_phi * cc - i_q * ss)
    p_v = (i_d * ss + i_q * cc) + vb * (id_v * ss + iq_v * cc)
    p_eq = vb * (id_eq * ss + iq_eq * cc)
    p_ed = vb * (id_ed * ss + iq_ed * cc)

    q_phi = vb * (id_phi * cc - i_d * ss - iq_phi * ss - i_q * cc)
    q_v = (i_d * cc - i_q * ss) + vb * (id_v * cc - iq_v * ss)
    q_eq = vb * (id_eq * cc - iq_eq * ss)
    q_ed = vb * (id_ed * cc - iq_ed * ss)

    return {
        "i_d": i_d, "i_q": i_q,
        "id_phi": id_phi, "id_v": id_v, "id_eq": id_eq, "id_ed": id_ed,
        "iq_phi": iq_phi, "iq_v": iq_v, "iq_eq": iq_eq, "iq_ed": iq_ed,
        "p_phi": p_phi, "p_v": p_v, "p_eq": p_eq, "p_ed": p_ed,
        "q_phi": q_phi, "q_v": q_v, "q_eq": q_eq, "q_ed": q_ed,
        "p": vb * (i_d * ss + i_q * cc), "q": vb * (i_d * cc - i_q * ss),
    }


def flux_injection_partials(Xd, Xq, eq, ed, psid, psiq, vb, thb, delta):
    """磁链定子（5.3 / 8 阶）的机端 p、q 及其对 φ、v 的偏导。

    定子：
        I_d = (eq − ψd) / Xd
        I_q = −(ed + ψq) / Xq
    p = v(I_d sinφ + I_q cosφ)，q = v(I_d cosφ − I_q sinφ)；
    由于 I_d、I_q 不显含 φ，有 dp/dφ = q、dq/dφ = −p。
    """
    phi = delta - thb
    ss, cc = math.sin(phi), math.cos(phi)
    i_d = (eq - psid) / Xd
    i_q = -(ed + psiq) / Xq
    p = vb * (i_d * ss + i_q * cc)
    q = vb * (i_d * cc - i_q * ss)
    return {
        "p": p, "q": q,
        "p_phi": q, "q_phi": -p,
        "p_v": i_d * ss + i_q * cc,
        "q_v": i_d * cc - i_q * ss,
    }
