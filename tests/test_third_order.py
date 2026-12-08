"""三阶模型（δ, ω, E'q + 励磁/调速）的验收测试。

四层验证：
  1. 平衡点必须与潮流解逐项一致（P、Q、|V_t|）
  2. Td0 → ∞ 时必须退化成已验证的经典二阶模型（特征值逐位对齐）
  3. 物理趋势：阻尼 D 改善振荡阻尼；高增益 AVR 恶化阻尼（教科书结论）
  4. 结构性：状态数随励磁/调速装配，参与因子归一
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pypss
from pypss.dynamics import SmallSignal, load_machines
from pypss.third_order import ThirdOrder, load_one_axis


def build(**overrides):
    machines = load_one_axis("case9")
    for mac in machines:
        for key, value in overrides.items():
            if hasattr(mac, key):
                setattr(mac, key, value)
    return ThirdOrder(pypss.load("case9"), machines)


def osc_modes(ss):
    """机电振荡模式：频率高于 0.1 Hz 的正虚部（排除零模和极低频模）。"""
    return [md for md in ss.modes() if md["imag"] > 1e-6 and md["freq_hz"] > 0.1]


def pick_near(ss, freq=1.334):
    """挑出频率最接近给定值的机电振荡模式（case9 的区间振荡约 1.33 Hz）。"""
    return min(osc_modes(ss), key=lambda md: abs(md["freq_hz"] - freq))


class TestEquilibrium(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = build()

    def test_rhs_is_zero(self):
        self.assertLess(float(np.max(np.abs(self.ss.rhs(self.ss.x0)))), 1e-10)

    def test_matches_power_flow(self):
        chk = self.ss.check_against_pf()
        for key, err in chk.items():
            self.assertLess(float(np.max(err)), 1e-9, f"{key} 与潮流不一致")

    def test_voltage_setpoints(self):
        """case9 三台机端电压设定值都是 1.0。"""
        for k, vt in enumerate(self.ss.vt0):
            self.assertAlmostEqual(float(vt), 1.0, delta=1e-6)


class TestClassicalLimit(unittest.TestCase):
    """Td0 → ∞ 时 E'q 冻结，必须退化成经典模型。"""

    def test_matches_classical_model(self):
        third = build(Td0=1e6, Ka=0.0, Tg=0.0)
        ev3 = [complex(z) for z in third.eigenvalues()]
        osc3 = sorted([z for z in ev3 if z.imag > 1e-4], key=lambda z: z.imag)

        classical = SmallSignal(pypss.load("case9"), load_machines("case9"))
        ev2 = [complex(z) for z in classical.eigenvalues()]
        osc2 = sorted([z for z in ev2 if z.imag > 1e-4], key=lambda z: z.imag)

        self.assertEqual(len(osc3), len(osc2))
        for a, b in zip(osc3, osc2):
            self.assertAlmostEqual(a.real, b.real, delta=1e-5)
            self.assertAlmostEqual(a.imag, b.imag, delta=1e-5)


class TestPhysicalTrends(unittest.TestCase):
    def test_damping_improves_oscillation(self):
        base = pick_near(build())
        with_d = pick_near(build(D=2.0))
        self.assertAlmostEqual(base["freq_hz"], with_d["freq_hz"], delta=0.1)
        self.assertGreater(with_d["damping"], base["damping"], "加阻尼后振荡阻尼没有改善")

    def test_avr_without_pss_degrades_damping(self):
        """教科书结论：没有 PSS 的高增益励磁会让振荡阻尼变差。"""
        base = pick_near(build())
        avr = pick_near(build(Ka=20.0))
        self.assertAlmostEqual(base["freq_hz"], avr["freq_hz"], delta=0.1)
        self.assertLess(avr["damping"], base["damping"],
                        f"AVR 反而改善阻尼了？{base['damping']:.4f} → {avr['damping']:.4f}")

    def test_higher_avr_gain_worse_damping(self):
        low = pick_near(build(Ka=10.0))["damping"]
        high = pick_near(build(Ka=50.0))["damping"]
        self.assertLess(high, low)


class TestStructure(unittest.TestCase):
    def test_state_counts(self):
        self.assertEqual(build().n_states, 9)                    # 3 机 × 3
        self.assertEqual(build(Ka=20.0).n_states, 12)            # + 励磁
        self.assertEqual(build(Ka=20.0, Tg=0.5).n_states, 15)    # + 调速

    def test_participation_normalized(self):
        ss = build(Ka=20.0, Tg=0.5)
        for md in ss.modes():
            self.assertAlmostEqual(sum(md["participation"]), 1.0, delta=1e-8)

    def test_eigenvalue_count(self):
        ss = build(Ka=20.0, Tg=0.5)
        self.assertEqual(len(ss.eigenvalues()), ss.n_states)


if __name__ == "__main__":
    unittest.main(verbosity=2)
