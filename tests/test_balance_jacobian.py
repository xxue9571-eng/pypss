"""六阶 / 5.3 / 8 阶的代数平衡雅可比：解析 vs 数值差分。

这三个模型原来在 `solve_voltages` 里对 `(θ, v)` 做逐列数值差分，规模
O((2n)²) 次残差求值；现在改成解析雅可比（网络偏导 + 机组注入偏导 +
ZIP 负荷偏导）。本文件逐元素比对，推错一处就会失败。
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss.eighth_order import EightOrderMachine, EightOrderSystem
from pypss.flux_model import FluxLinkageSystem, FluxMachine
from pypss.sixth_order import SixthOrderMachine, SixthOrderSystem

D = ROOT / "data"


def case():
    return json.loads((D / "wscc9.json").read_text(encoding="utf-8"))


def sixth(**kw):
    raw = json.loads((D / "wscc9_sixth.json").read_text(encoding="utf-8"))
    return SixthOrderSystem(pypss.Network(case()),
                            [SixthOrderMachine(**m) for m in raw["machines"]],
                            freq=50.0, **kw)


def flux():
    raw = json.loads((D / "wscc9_fourth.json").read_text(encoding="utf-8"))
    return FluxLinkageSystem(
        pypss.Network(case()),
        [FluxMachine(bus=m["bus"], H=m["H"], Xd=m["Xd"], Xq=m["Xq"],
                     Xd_prime=m["Xd_prime"], Td0=m["Td0"])
         for m in raw["machines"]], freq=50.0)


def eighth():
    raw = json.loads((D / "wscc9_sixth.json").read_text(encoding="utf-8"))
    return EightOrderSystem(pypss.Network(case()),
                            [EightOrderMachine(**m) for m in raw["machines"]],
                            freq=50.0)


def numeric_jacobian(ss, res, v, th, h=1e-7):
    ang, vol = ss._y_layout()
    y0 = np.concatenate([th[ang], v[vol]])
    J = np.zeros((len(y0), len(y0)))
    for j in range(len(y0)):
        d = np.zeros(len(y0))
        d[j] = h
        J[:, j] = (res(y0 + d) - res(y0 - d)) / (2 * h)
    return J


class TestBalanceJacobian(unittest.TestCase):
    def _check_sixth(self, **kw):
        ss = sixth(**kw)
        x = ss.x0
        m = ss.m
        delta = x[0:m]
        e2q, e2d = x[4 * m:5 * m], x[5 * m:6 * m]
        v, th = ss.solve_voltages(delta, e2q, e2d, ss._v_last, ss._th_last)
        J = ss._balance_jacobian(delta, e2q, e2d, v, th)

        def res(y):
            vv, tt = ss._unpack_y(y)
            return ss._balance(delta, e2q, e2d, vv, tt)

        Jn = numeric_jacobian(ss, res, v, th)
        self.assertLess(float(np.max(np.abs(J - Jn))), 1e-6)

    def test_sixth_constant_load(self):
        self._check_sixth()

    def test_sixth_zip_load(self):
        self._check_sixth(load_model="zip", zip_weights=(0.5, 0.0, 0.5),
                          v_switch=0.7)

    def test_flux(self):
        ss = flux()
        x = ss.x0
        m = ss.m
        delta = x[0:m]
        e1q = x[2 * m:3 * m]
        psid = x[3 * m:4 * m]
        psiq = x[4 * m:5 * m]
        v, th = ss.solve_voltages(delta, e1q, psid, psiq,
                                  ss._v_last, ss._th_last)
        J = ss._balance_jacobian(delta, e1q, psid, psiq, v, th)
        x_full = np.concatenate([delta, np.zeros(m), e1q, psid, psiq])

        def res(y):
            vv, tt = ss._unpack_y(y)
            return ss._balance(x_full, vv, tt)

        Jn = numeric_jacobian(ss, res, v, th)
        self.assertLess(float(np.max(np.abs(J - Jn))), 1e-6)

    def test_eighth(self):
        ss = eighth()
        x = ss.x0
        m = ss.m
        delta = x[0:m]
        e2q, e2d = x[4 * m:5 * m], x[5 * m:6 * m]
        psid, psiq = x[6 * m:7 * m], x[7 * m:8 * m]
        v, th = ss.solve_voltages(delta, e2q, e2d, psid, psiq,
                                  ss._v_last, ss._th_last)
        J = ss._balance_jacobian(delta, e2q, e2d, psid, psiq, v, th)

        def res(y):
            vv, tt = ss._unpack_y(y)
            return ss._balance(delta, e2q, e2d, psid, psiq, vv, tt)

        Jn = numeric_jacobian(ss, res, v, th)
        self.assertLess(float(np.max(np.abs(J - Jn))), 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
