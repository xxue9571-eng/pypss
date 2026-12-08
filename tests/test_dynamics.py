"""小信号分析（经典模型）的验收测试。

三层验证，和潮流那套一脉相承：
  1. 单机无穷大系统（SMIB）与解析解对比 —— 有闭式解，最硬的基准
  2. 状态矩阵 A 与非线性摇摆方程的数值线性化对比 —— 抓符号/下标错误
  3. WSCC 9 节点系统的结构性检查 —— 零模、共轭成对、参与因子归一
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pypss
from pypss.dynamics import Machine, SmallSignal, load_machines
from pypss.powerflow import PFOptions

WS = 2 * math.pi * 60


def make_smib(H=5.0, D=1.0, xd=0.2, x_line=0.1, p=0.8, v_gen=1.0):
    """两母线单机无穷大系统：bus1 发电机，bus2 无穷大母线。"""
    case = {
        "name": "smib",
        "baseMVA": 100.0,
        "bus": [
            # bus_i, type, Pd, Qd, Gs, Bs, area, Vm, Va, baseKV, zone, Vmax, Vmin
            [1, 2, 0.0, 0.0, 0.0, 0.0, 1, v_gen, 0.0, 230.0, 1, 1.10, 0.90],
            [2, 3, 0.0, 0.0, 0.0, 0.0, 1, 1.0, 0.0, 230.0, 1, 1.10, 0.90],
        ],
        "gen": [
            # bus, Pg, Qg, Qmax, Qmin, Vg, mBase, status, Pmax, Pmin
            [1, p * 100.0, 0.0, 300.0, -300.0, v_gen, 100.0, 1, 300.0, 0.0],
        ],
        "branch": [
            # f, t, r, x, b, rateA, rateB, rateC, ratio, angle, status, angmin, angmax
            [1, 2, 0.0, x_line, 0.0, 100.0, 100.0, 100.0, 0.0, 0.0, 1, -360.0, 360.0],
        ],
    }
    net = pypss.Network(case)
    machine = Machine(bus=1, H=H, D=D, xd_prime=xd)
    return net, machine


class TestSMIB(unittest.TestCase):
    """单机无穷大系统有闭式解：λ² + (D/M)λ + ωs·K/M = 0。"""

    def _analytic(self, ss, D):
        M = 2.0 * ss.machines[0].H          # 摇摆方程里惯量就是 2H（秒）
        K = ss.K[0, 0]
        b = D / M
        c = WS * K / M
        disc = b * b - 4 * c
        if disc >= 0:
            r = math.sqrt(disc)
            return sorted([(-b + r) / 2, (-b - r) / 2], key=lambda z: (complex(z).real, complex(z).imag))
        r = math.sqrt(-disc) / 2
        return sorted([complex(-b / 2, r), complex(-b / 2, -r)], key=lambda z: (z.real, z.imag))

    def test_eigenvalues_match_analytic(self):
        net, mac = make_smib(H=5.0, D=1.0)
        ss = SmallSignal(net, [mac])
        ev = sorted(ss.eigenvalues(), key=lambda z: (z.real, z.imag))
        expect = self._analytic(ss, 1.0)
        self.assertEqual(len(ev), 2)
        for a, b in zip(ev, expect):
            self.assertAlmostEqual(a.real, complex(b).real, delta=1e-9)
            self.assertAlmostEqual(a.imag, complex(b).imag, delta=1e-9)

    def test_synchronizing_coefficient(self):
        """K 应等于 E'·V·cos(δ0)/X_total。"""
        net, mac = make_smib(H=5.0, D=0.0, xd=0.2, x_line=0.1)
        ss = SmallSignal(net, [mac])
        x_total = 0.2 + 0.1
        v_slack = 1.0
        expect = ss.Emag[0] * v_slack * math.cos(ss.delta0[0]) / x_total
        self.assertAlmostEqual(ss.K[0, 0], expect, delta=1e-9)

    def test_undamped_oscillation_frequency(self):
        """无阻尼时特征值纯虚，频率 = sqrt(ωs·K/M)/2π。"""
        net, mac = make_smib(H=5.0, D=0.0)
        ss = SmallSignal(net, [mac])
        modes = ss.oscillation_modes()
        self.assertEqual(len(modes), 1)
        M = 2.0 * mac.H
        f_expect = math.sqrt(WS * ss.K[0, 0] / M) / (2 * math.pi)
        self.assertAlmostEqual(modes[0].freq_hz, f_expect, delta=1e-8)
        self.assertAlmostEqual(modes[0].damping, 0.0, delta=1e-8)

    def test_damping_increases_with_D(self):
        freqs = []
        for d in (0.0, 2.0, 5.0):
            net, mac = make_smib(H=5.0, D=d)
            ss = SmallSignal(net, [mac])
            freqs.append(ss.oscillation_modes()[0].damping)
        self.assertLess(freqs[0], freqs[1])
        self.assertLess(freqs[1], freqs[2])


class TestLinearization(unittest.TestCase):
    """状态矩阵必须等于非线性摇摆方程的数值雅可比。"""

    def test_case9_jacobian(self):
        net = pypss.load("case9")
        machines = load_machines("case9")
        ss = SmallSignal(net, machines, freq=60.0)

        m = len(machines)
        x0 = np.concatenate([ss.delta0, np.ones(m)])
        # 平衡点校验：右端应为零
        f0 = ss.swing_rhs(x0)
        self.assertLess(np.max(np.abs(f0)), 1e-8, f"平衡点不成立：{f0}")

        h = 1e-6
        A_fd = np.zeros((2 * m, 2 * m))
        for j in range(2 * m):
            dx = np.zeros(2 * m)
            dx[j] = h
            A_fd[:, j] = (ss.swing_rhs(x0 + dx) - ss.swing_rhs(x0 - dx)) / (2 * h)

        err = np.max(np.abs(A_fd - ss.A))
        self.assertLess(err, 1e-6, f"状态矩阵与数值线性化不符，最大误差 {err:.2e}")

    def test_K_row_sums_zero(self):
        """同步功率矩阵行和为零：整体平移功角不改变功率。"""
        net = pypss.load("case9")
        ss = SmallSignal(net, load_machines("case9"))
        for i in range(len(ss.machines)):
            self.assertAlmostEqual(float(np.sum(ss.K[i, :])), 0.0, delta=1e-10)


class TestCase9Structure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = pypss.load("case9")
        cls.machines = load_machines("case9")
        cls.ss = SmallSignal(cls.net, cls.machines)
        cls.modes = cls.ss.modes()

    def test_state_matrix_shape(self):
        self.assertEqual(self.ss.A.shape, (6, 6))
        self.assertEqual(self.ss.K.shape, (3, 3))
        self.assertEqual(self.ss.yred.shape, (3, 3))

    def test_exactly_one_zero_mode(self):
        """三机系统有一个公共零模（功角整体平移）。"""
        zeros = [md for md in self.modes if abs(md.real) < 1e-6 and abs(md.imag) < 1e-6]
        # 功角整体平移不变 → A 有一个二重零特征值（数值上会裂成一对极小值）
        self.assertEqual(len(zeros), 2, f"零模个数不对：{[(m.real, m.imag) for m in self.modes]}")

    def test_conjugate_pairs(self):
        osc = self.ss.oscillation_modes()
        self.assertEqual(len(osc), 2, "三机系统应有 2 个振荡模式")
        for md in osc:
            self.assertGreater(md.imag, 0)

    def test_participation_normalized(self):
        for md in self.modes:
            self.assertAlmostEqual(sum(md.participation), 1.0, delta=1e-9)

    def test_damping_in_range(self):
        for md in self.ss.oscillation_modes():
            self.assertGreaterEqual(md.damping, -1e-6)   # 允许数值噪声
            self.assertLess(md.damping, 1.0)
            self.assertGreater(md.freq_hz, 0.0)
            self.assertLess(md.freq_hz, 5.0, "机电振荡频率应在低频段")


if __name__ == "__main__":
    unittest.main(verbosity=2)
