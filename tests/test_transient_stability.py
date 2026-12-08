"""暂态稳定判据：COI 坐标、失步判据、极限切除时间（CCT）。

没有外部 CCT 基准，用三条自洽性验证：
  1. COI 相对功角按 H 加权求和必须为 0；
  2. 构造一个明显失步的轨迹，判据必须报不稳定并给出首次越限时刻；
  3. CCT 的 lower 侧确实稳定、upper 侧确实失步（用同一套仿真复核）。
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss.timesim import simulate_events
from pypss.transient import coi_angles, critical_clearing_time, slip_criterion
from pypss.two_axis import TwoAxisMachine, TwoAxisSystem

D = ROOT / "data"


def build(damping=8.0):
    case = json.loads((D / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((D / "wscc9_fourth.json").read_text(encoding="utf-8"))
    machs = [TwoAxisMachine(**{**m, "D": damping}) for m in raw["machines"]]
    return TwoAxisSystem(pypss.Network(case), machs, freq=50.0)


def is_stable(build_fn, tc, fault_bus=5, yfault=10.0, t_end=1.2, dt=5e-3):
    ss = build_fn()
    t, X, _marks, info = simulate_events(
        ss,
        [(0.0, lambda s: s.apply_fault(fault_bus, yfault)),
         (tc, lambda s: s.clear_faults())],
        t_end=t_end, dt=dt, integrator="trapz")
    if not info["converged"]:
        return False
    return not slip_criterion(ss, t, X)["unstable"]


class TestCOI(unittest.TestCase):
    def test_weighted_relative_angles_sum_to_zero(self):
        ss = build()
        X = np.tile(ss.x0, (4, 1))
        X[:, ss.i_delta] += np.linspace(0.0, 0.5, 4)[:, None]
        rel, _coi = coi_angles(ss, X)
        H = np.array([m.H for m in ss.machines])
        np.testing.assert_allclose((rel * H).sum(axis=1), 0.0, atol=1e-9)


class TestSlipCriterion(unittest.TestCase):
    def setUp(self):
        self.ss = build()

    def test_detects_loss_of_synchronism(self):
        X = np.tile(self.ss.x0, (4, 1))
        X[2:, self.ss.i_delta[0]] += 2.0 * np.pi   # 第一台机跑飞一圈
        t = np.arange(4, dtype=float)
        res = slip_criterion(self.ss, t, X)
        self.assertTrue(res["unstable"])
        self.assertEqual(res["t_critical"], 2.0)
        self.assertGreater(res["max_angle_deg"], 180.0)

    def test_t_critical_is_first_exceedance(self):
        X = np.tile(self.ss.x0, (4, 1))
        k = self.ss.i_delta[2]          # 小惯量机组，COI 拉不走
        X[1, k] += 1.5 * np.pi
        X[2, k] += 2.0 * np.pi
        X[3, k] += 2.5 * np.pi
        res = slip_criterion(self.ss, np.arange(4.0), X)
        self.assertTrue(res["unstable"])
        self.assertEqual(res["t_critical"], 1.0)

    def test_stable_equilibrium_not_flagged(self):
        X = np.tile(self.ss.x0, (3, 1))
        res = slip_criterion(self.ss, np.arange(3.0), X)
        self.assertFalse(res["unstable"])
        self.assertIsNone(res["t_critical"])


class TestCCT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = critical_clearing_time(
            lambda: build(8.0), 5, yfault=10.0,
            t_end=1.2, dt=5e-3, tol=0.02)

    def test_cct_is_in_plausible_range(self):
        self.assertIsNotNone(self.res["cct"], self.res.get("note"))
        self.assertGreater(self.res["cct"], 0.02)
        self.assertLess(self.res["cct"], 0.6)

    def test_lower_stable_upper_unstable(self):
        self.assertTrue(is_stable(lambda: build(8.0), self.res["lower"]),
                        f"lower={self.res['lower']:.4f} 竟然不稳定")
        self.assertFalse(is_stable(lambda: build(8.0), self.res["upper"]),
                         f"upper={self.res['upper']:.4f} 竟然稳定")


if __name__ == "__main__":
    unittest.main(verbosity=2)
