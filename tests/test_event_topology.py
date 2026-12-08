"""事件拓扑的回归测试：故障 / 断线必须互不覆盖。

原实现里 `clear_faults()` 直接把 `Y` 重置成 `Y_base`，于是

    trip_branch(...) -> apply_fault(...) -> clear_faults()

会把断线也一并恢复。工程上“故障切除 + 断开故障线路”是标准流程，
这个顺序必须保住断线。现在改为以基准网络为起点重算：
`Y = Y_base + 断线 + 故障导纳`，与事件顺序无关。
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss.two_axis import TwoAxisMachine, TwoAxisSystem


def build():
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
    return TwoAxisSystem(pypss.Network(case),
                         [TwoAxisMachine(**m) for m in raw["machines"]], freq=50.0)


class TestEventTopology(unittest.TestCase):
    def setUp(self):
        self.ss = build()

    def _after_trip_only(self, index=0):
        ss = build()
        ss.trip_branch(index)
        return ss.Y.copy()

    def test_clear_faults_keeps_tripped_branch(self):
        self.ss.trip_branch(0)
        expected = self.ss.Y.copy()
        self.ss.apply_fault(5, 10.0)
        self.ss.clear_faults()
        np.testing.assert_allclose(self.ss.Y, expected, atol=1e-12)

    def test_order_does_not_matter(self):
        a = build()
        a.trip_branch(0)
        a.apply_fault(5, 10.0)
        a.clear_faults()

        b = build()
        b.apply_fault(5, 10.0)
        b.trip_branch(0)
        b.clear_faults()

        np.testing.assert_allclose(a.Y, b.Y, atol=1e-12)
        np.testing.assert_allclose(a.Y, self._after_trip_only(0), atol=1e-12)

    def test_double_trip_is_idempotent(self):
        once = build()
        once.trip_branch(0)
        twice = build()
        twice.trip_branch(0)
        twice.trip_branch(0)
        np.testing.assert_allclose(twice.Y, once.Y, atol=1e-12)

    def test_clear_faults_restores_faulted_load(self):
        ss = build()
        # 母线 5 在 wscc9 里带负荷
        fb = ss.net.bus_index(5)
        pd0, qd0 = ss.p_load[fb], ss.q_load[fb]
        self.assertGreater(pd0, 0.0)
        ss.apply_fault(5, 10.0)
        self.assertEqual(ss.p_load[fb], 0.0)
        self.assertEqual(ss.q_load[fb], 0.0)
        ss.clear_faults()
        self.assertAlmostEqual(ss.p_load[fb], pd0, places=12)
        self.assertAlmostEqual(ss.q_load[fb], qd0, places=12)

    def test_restore_network_clears_everything(self):
        ss = build()
        base = ss.Y.copy()
        ss.trip_branch(0)
        ss.apply_fault(5, 10.0)
        ss.restore_network()
        np.testing.assert_allclose(ss.Y, base, atol=1e-12)
        self.assertEqual(ss.faulted, set())

    def test_complex_fault_admittance_allowed(self):
        ss = build()
        # 感性 Z_f = jX 的并联导纳是 −j/X（+j 是容性）
        ss.apply_fault(5, -10.0j)
        self.assertEqual(ss._fault_y[ss.net.bus_index(5)], -10.0j)
        ss.clear_faults()


if __name__ == "__main__":
    unittest.main(verbosity=2)
