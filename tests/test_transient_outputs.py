"""暂态代数输出（`record=True`）的回归测试。

`simulate` / `simulate_events` 之前只返回微分状态，画电压/功率曲线还得自己
重解网络。现在 `record=True` 会返回：

    out["vm"]  (n_steps+1, n_bus)   母线电压幅值
    out["va"]  (n_steps+1, n_bus)   母线电压相角
    out["pe"]  (n_steps+1, n_machine) 各机电磁功率
    out["bus"] / out["machine_bus"]  标签

事件仿真里记录必须发生在积分过程中，否则故障期间的电压会用故障后的
拓扑去重算（错的）。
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
from pypss.timesim import simulate, simulate_events
from pypss.two_axis import TwoAxisMachine, TwoAxisSystem

D = ROOT / "data"


def build(damping=8.0):
    case = json.loads((D / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((D / "wscc9_fourth.json").read_text(encoding="utf-8"))
    machs = [TwoAxisMachine(**{**m, "D": damping}) for m in raw["machines"]]
    return TwoAxisSystem(pypss.Network(case), machs, freq=50.0)


class TestRecordOutputs(unittest.TestCase):
    def test_shapes_and_labels(self):
        ss = build()
        t, X, out = simulate(ss, t_end=5e-3, dt=1e-3, record=True)
        n = len(t)
        self.assertEqual(out["vm"].shape, (n, ss.net.n))
        self.assertEqual(out["va"].shape, (n, ss.net.n))
        self.assertEqual(out["pe"].shape, (n, ss.m))
        self.assertEqual(out["bus"], [b.i for b in ss.net.buses])
        self.assertEqual(out["machine_bus"], [m.bus for m in ss.machines])

    def test_initial_outputs_match_power_flow(self):
        ss = build()
        _t, _X, out = simulate(ss, t_end=2e-3, dt=1e-3, record=True)
        np.testing.assert_allclose(out["vm"][0], ss.pf.vm, atol=1e-9)
        # Ra=0 时机端电磁功率就是机械功率
        np.testing.assert_allclose(out["pe"][0], ss.pm, atol=1e-9)

    def test_event_record_uses_faulted_network(self):
        ss = build()
        fb = ss.net.bus_index(5)
        _t, _X, marks, info, out = simulate_events(
            ss,
            [(0.0, lambda s: s.apply_fault(5, 10.0)),
             (0.02, lambda s: s.clear_faults())],
            t_end=0.05, dt=1e-3, record=True)
        self.assertTrue(info["converged"], info.get("reason"))
        # t=0 的事件在记录初始点之前生效：第一条输出就是故障后的电压
        self.assertLess(out["vm"][0, fb], 0.9)
        self.assertLess(float(np.min(out["vm"][:, fb])), 0.85)
        self.assertGreater(float(out["vm"][-1, fb]), 0.95)

    def test_diverged_event_record_shapes_match(self):
        ss = build()
        _t, X, _marks, info, out = simulate_events(
            ss, [(0.0, lambda s: s.apply_fault(5, 1e6))],
            t_end=0.05, dt=1e-3, record=True)
        self.assertFalse(info["converged"])
        # t=0 的代数方程就无解，没有可记录的轨迹
        self.assertEqual(X.shape[0], 1)
        self.assertEqual(out, {})


class TestOutputsForAllModels(unittest.TestCase):
    def _check(self, ss):
        out = ss.outputs(ss.x0)
        self.assertEqual(out["vm"].shape, (ss.net.n,))
        self.assertEqual(out["va"].shape, (ss.net.n,))
        self.assertEqual(out["pe"].shape, (len(ss.machines),))
        self.assertTrue(np.all(np.isfinite(out["vm"])))

    def test_sixth(self):
        case = json.loads((D / "wscc9.json").read_text(encoding="utf-8"))
        raw = json.loads((D / "wscc9_sixth.json").read_text(encoding="utf-8"))
        ss = SixthOrderSystem(pypss.Network(case),
                              [SixthOrderMachine(**m) for m in raw["machines"]],
                              freq=50.0)
        self._check(ss)

    def test_flux(self):
        case = json.loads((D / "wscc9.json").read_text(encoding="utf-8"))
        raw = json.loads((D / "wscc9_fourth.json").read_text(encoding="utf-8"))
        ss = FluxLinkageSystem(
            pypss.Network(case),
            [FluxMachine(bus=m["bus"], H=m["H"], Xd=m["Xd"], Xq=m["Xq"],
                         Xd_prime=m["Xd_prime"], Td0=m["Td0"])
             for m in raw["machines"]], freq=50.0)
        self._check(ss)

    def test_eighth(self):
        case = json.loads((D / "wscc9.json").read_text(encoding="utf-8"))
        raw = json.loads((D / "wscc9_sixth.json").read_text(encoding="utf-8"))
        ss = EightOrderSystem(pypss.Network(case),
                              [EightOrderMachine(**m) for m in raw["machines"]],
                              freq=50.0)
        self._check(ss)


class TestClassicalAndThirdOutputs(unittest.TestCase):
    def test_classical(self):
        from pypss.dynamics import SmallSignal, load_machines
        ss = SmallSignal(pypss.load("case9"), load_machines("case9"))
        out = ss.outputs(ss.x0)
        np.testing.assert_allclose(out["vm"], ss.pf.vm, atol=1e-8)
        np.testing.assert_allclose(out["va"], ss.pf.va, atol=1e-8)
        np.testing.assert_allclose(out["pe"], ss.Pm, atol=1e-9)

    def test_third(self):
        from pypss.third_order import ThirdOrder, load_one_axis
        ss = ThirdOrder(pypss.load("case9"), load_one_axis("case9"))
        out = ss.outputs(ss.x0)
        np.testing.assert_allclose(out["vm"], ss.pf.vm, atol=1e-8)
        np.testing.assert_allclose(out["va"], ss.pf.va, atol=1e-8)
        np.testing.assert_allclose(out["pe"], ss.tm_fixed, atol=1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
