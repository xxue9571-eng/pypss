"""短路计算验证。

验证依据是**手算解析解**（两母线系统的戴维南阻抗可以精确写出），
外加物理不变量（故障点电流最大、串入故障阻抗后电流按比例下降）。
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss.shortcircuit import fault_current, fault_voltages, scan, zbus


def two_bus():
    """母线1（松弛，发电机 X''d=0.2）—线路 x=0.1—母线2（无负荷）。"""
    case = {"name": "sc2", "baseMVA": 100.0,
            "bus": [[1, 3, 0, 0, 0, 0, 1, 1.0, 0, 230, 1, 1.1, 0.9],
                    [2, 1, 0, 0, 0, 0, 1, 1.0, 0, 230, 1, 1.1, 0.9]],
            "gen": [[1, 0, 0, 100, -100, 1.0, 100, 1, 100]],
            "branch": [[1, 2, 0.0, 0.1, 0.0, 0, 0, 0, 0, 0, 1, -360, 360]]}
    return pypss.Network(case)


class TestTwoBusAnalytic(unittest.TestCase):
    """手算：Z_th = X_line + X''d = 0.1 + 0.2 = 0.3j，I_f = 1/0.3。"""

    def setUp(self):
        self.net = two_bus()
        self.mach = {1: 0.2}

    def test_thevenin_impedance(self):
        z = zbus(self.net, self.mach)
        self.assertAlmostEqual(z[1, 1].imag, 0.3, places=10)
        self.assertAlmostEqual(z[1, 1].real, 0.0, places=10)

    def test_fault_current(self):
        r = fault_current(self.net, 2, machines=self.mach)
        self.assertAlmostEqual(abs(r.current_pu), 1.0 / 0.3, places=8)
        self.assertAlmostEqual(r.zth.imag, 0.3, places=10)

    def test_fault_impedance_reduces_current(self):
        r = fault_current(self.net, 2, zf=complex(0, 0.3), machines=self.mach)
        self.assertAlmostEqual(abs(r.current_pu), 1.0 / 0.6, places=8)

    def test_post_fault_voltages(self):
        v = fault_voltages(self.net, 2, machines=self.mach)
        self.assertLess(abs(v[1]), 1e-10, "故障点电压应为 0")
        # V1 = V1^0 - Z11/Z22·V2^0 = 1 - 0.2/0.3

    def test_kiloampere_conversion(self):
        r = fault_current(self.net, 2, machines=self.mach)
        expect = abs(r.current_pu) * 100.0 / (np.sqrt(3.0) * 230.0)
        self.assertAlmostEqual(r.current_ka, expect, places=10)


class TestCase9Scan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = pypss.load("case9")
        cls.mach = {1: 0.1, 2: 0.1, 3: 0.1}
        cls.results = scan(cls.net, machines=cls.mach)

    def test_all_positive(self):
        for r in self.results:
            self.assertGreater(abs(r.current_pu), 0.0)

    def test_sorted_descending(self):
        mags = [abs(r.current_pu) for r in self.results]
        self.assertEqual(mags, sorted(mags, reverse=True))

    def test_higher_admittance_higher_current(self):
        """母线越"硬"（Z_th 越小），短路电流越大。"""
        z = zbus(self.net, self.mach)
        for r in self.results[:3]:
            k = self.net.bus_index(r.bus)
            self.assertAlmostEqual(abs(r.current_pu), abs(1.0 / z[k, k]) * abs(r.v_prefault),
                                   places=6)


class TestMissingBaseKv(unittest.TestCase):
    """case14 / case57 的 bus baseKV=0，kA 换算必须安全降级。"""

    def test_current_ka_is_nan_when_base_kv_zero(self):
        net = pypss.load("case14")
        self.assertEqual(min(b.base_kv for b in net.buses), 0.0)
        r = fault_current(net, 4, machines={1: 0.1})
        self.assertTrue(np.isnan(r.current_ka))
        self.assertIn("无法换算", r.summary())


if __name__ == "__main__":
    unittest.main(verbosity=2)
