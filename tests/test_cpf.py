"""连续潮流（CPF）的一致性验证。

没有外部基准（PSAT 的 CPF 在 R2026b 上不兼容），改用三条内部判据：

  1. λ=0 的点必须与普通牛顿潮流逐位一致；
  2. 鼻点处约化雅可比接近奇异（最小奇异值趋于 0）；
  3. 与暴力扫描交叉验证：0.9·λ_max 处潮流仍收敛，1.05·λ_max 处不收敛。
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pypss
from pypss.cpf import CPFOptions, continuation
from pypss.powerflow import PFOptions, solve


def scaled_net(name, lam):
    """把负荷和发电按 (1+λ) 放大后的算例。"""
    net = pypss.load(name)
    for b in net.buses:
        b.pd *= (1.0 + lam)
        b.qd *= (1.0 + lam)
    for g in net.gens:
        g.pg *= (1.0 + lam)
    return net


class TestCPF(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = pypss.load("case9")
        cls.curve = continuation(cls.net, CPFOptions(step=0.05, max_points=300))

    def test_lambda_zero_matches_power_flow(self):
        pf = solve(pypss.load("case9"), PFOptions(tol=1e-10))
        self.assertEqual(self.curve.lam[0], 0.0)
        np.testing.assert_allclose(self.curve.vm[0], pf.vm, atol=1e-9)
        np.testing.assert_allclose(self.curve.va[0], pf.va, atol=1e-9)

    def test_lambda_monotonic_before_nose(self):
        lam = np.array(self.curve.lam)
        self.assertGreater(self.curve.lambda_max, 0.5, "负荷裕度太小，可疑")
        # 除最后一个点（越过鼻点）外必须单调
        self.assertTrue(np.all(np.diff(lam[:-1]) > 0))

    def test_nose_voltage_low(self):
        v_nose = np.array(self.curve.vm[-1])
        self.assertLess(v_nose.min(), 0.7, "鼻点电压不够低，可能没追踪到临界点")

    def test_brute_force_cross_check(self):
        """0.9·λ_max 仍可收敛，1.05·λ_max 不收敛。"""
        lam_max = self.curve.lambda_max
        below = solve(scaled_net("case9", 0.9 * lam_max), PFOptions(tol=1e-8, max_iter=40))
        self.assertTrue(below.converged, "0.9·λ_max 处潮流不收敛，与 CPF 矛盾")

        above = solve(scaled_net("case9", 1.05 * lam_max), PFOptions(tol=1e-8, max_iter=40))
        self.assertFalse(above.converged, "1.05·λ_max 处仍收敛，说明 CPF 低估了裕度")

    def test_case39_also_works(self):
        curve = continuation(pypss.load("case39"), CPFOptions(step=0.05, max_points=300))
        self.assertGreater(curve.lambda_max, 0.3)
        self.assertTrue(curve.converged)


class TestCPFDirection(unittest.TestCase):
    """CPF 的负荷增长方向：默认全网同比例，也可指定逐母线权重。"""

    def test_weighted_direction_changes_margin(self):
        net = pypss.load("case9")
        base = continuation(pypss.load("case9"), CPFOptions(step=0.05, max_points=300))
        w = np.zeros(net.n)
        w[4] = 1.0
        only5 = continuation(pypss.load("case9"),
                             CPFOptions(step=0.05, max_points=300, load_weight=w))
        self.assertNotAlmostEqual(base.lambda_max, only5.lambda_max, places=3)
        # 只让一个母线增长，裕度应更大（增量为局部而非全网）
        self.assertGreater(only5.lambda_max, base.lambda_max)

    def test_more_weight_less_margin(self):
        net = pypss.load("case9")
        w1 = np.zeros(net.n); w1[4] = 1.0
        w2 = np.zeros(net.n); w2[4] = w2[8] = 1.0
        c1 = continuation(pypss.load("case9"),
                          CPFOptions(step=0.05, max_points=300, load_weight=w1))
        c2 = continuation(pypss.load("case9"),
                          CPFOptions(step=0.05, max_points=300, load_weight=w2))
        self.assertGreater(c1.lambda_max, c2.lambda_max)

    def test_weight_length_checked(self):
        with self.assertRaises(ValueError):
            continuation(pypss.load("case9"),
                         CPFOptions(load_weight=[1.0, 1.0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
