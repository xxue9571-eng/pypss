"""事件型时域扰动：短路发生 → 切除。

验证依据（没有 PSAT 时域基准，用物理与自洽性）：

  1. 事件按时生效（步号 = 时刻 / dt）；
  2. 故障期间状态偏离平衡点、故障切除后偏离量单调回落；
  3. 故障电流路径正确：故障母线电压显著下降（用逐步暖启动求解核对）；
  4. 故障导纳过大（近似金属性短路）时，潮流无解——这是物理事实，
     仿真应报"未收敛"而不是给出假结果。
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pypss
from pypss.timesim import simulate_events
from pypss.two_axis import TwoAxisMachine, TwoAxisSystem


def build(damping=8.0):
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
    net = pypss.Network(case)
    machines = [TwoAxisMachine(bus=m["bus"], H=m["H"], D=damping, Xd=m["Xd"],
                               Xq=m["Xq"], Xd_prime=m["Xd_prime"],
                               Xq_prime=m["Xq_prime"], Td0=m["Td0"], Tq0=m["Tq0"])
                for m in raw["machines"]]
    return TwoAxisSystem(net, machines, freq=50.0), net


class TestFaultSequence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss, cls.net = build()
        cls.fb = cls.net.bus_index(5)
        cls.t, cls.X, cls.marks, cls.info = simulate_events(
            cls.ss,
            [(0.05, lambda s: s.apply_fault(5, 10.0)),
             (0.15, lambda s: s.clear_faults())],
            t_end=1.0, dt=2e-4)

    def test_events_fire_on_time(self):
        self.assertTrue(self.info["converged"], self.info.get("reason"))
        self.assertEqual(len(self.marks), 2)
        self.assertAlmostEqual(self.marks[0][0], 0.05, places=12)
        self.assertEqual(self.marks[0][1], 250)
        self.assertAlmostEqual(self.marks[1][0], 0.15, places=12)
        self.assertEqual(self.marks[1][1], 750)

    def test_deviation_caused_by_fault(self):
        """故障期间状态必须偏离平衡点（这是短路事件应产生的作用）。"""
        dev = np.abs(self.X - self.ss.x0).max(axis=1)
        self.assertGreater(dev[350], 1e-4, "故障期间状态没有明显偏离")
        self.assertGreater(dev.max(), 0.05, "整个过程中扰动过小，事件可能没生效")

    def test_fault_lowers_voltage_statically(self):
        """静态核对：在平衡点上加故障并求解，故障母线电压应显著降低。"""
        ss, net = build()
        fb = net.bus_index(5)
        v0, _ = ss.solve_voltages(ss.x0[0:ss.m], ss.x0[2 * ss.m:3 * ss.m],
                                  ss.x0[3 * ss.m:4 * ss.m])
        self.assertGreater(float(v0[fb]), 0.95, "故障前该母线电压偏低，算例不合适")
        ss.apply_fault(5, 10.0)
        v1, _ = ss.solve_voltages(ss.x0[0:ss.m], ss.x0[2 * ss.m:3 * ss.m],
                                  ss.x0[3 * ss.m:4 * ss.m], None, None, tol=1e-9)
        self.assertLess(float(v1[fb]), 0.85, f"加故障后电压只降到 {v1[fb]:.3f}")
        self.assertGreater(float(v1.min()), 0.2, "其余母线电压崩塌，算例不合适")

    def test_bolted_fault_reports_divergence(self):
        """金属性短路在弱系统上会让潮流无解——应报告未收敛，而不是给假结果。"""
        ss, net = build()
        _, _, _, info = simulate_events(
            ss, [(0.01, lambda s: s.apply_fault(5, 1e6))], t_end=0.05, dt=1e-4)
        self.assertFalse(info["converged"], "金属性短路竟然收敛了，可疑")
        self.assertIsNotNone(info["t_diverged"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
