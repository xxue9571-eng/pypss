"""六阶 / 5.3 / 8 阶的事件接口：故障、断线、恢复。

`apply_fault / clear_faults / trip_branch / restore_network` 原先只在
`TwoAxisSystem` 上实现；其它动态模型走 `EventMixin`，因此
`simulate_events` 现在对它们也能用。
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
from pypss.timesim import simulate_events

D = ROOT / "data"


def case():
    return json.loads((D / "wscc9.json").read_text(encoding="utf-8"))


def sixth():
    raw = json.loads((D / "wscc9_sixth.json").read_text(encoding="utf-8"))
    return SixthOrderSystem(pypss.Network(case()),
                            [SixthOrderMachine(**m) for m in raw["machines"]],
                            freq=50.0)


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


class TestEventMixin(unittest.TestCase):
    def _check_model(self, ss):
        fb = ss.net.bus_index(5)
        base = ss.Y_base.copy()
        ss.apply_fault(5, 10.0)
        self.assertAlmostEqual(complex(ss.Y[fb, fb] - base[fb, fb]), 10.0)
        self.assertEqual(ss.p_load[fb], 0.0)
        self.assertEqual(ss.q_load[fb], 0.0)

        ss.clear_faults()
        np.testing.assert_allclose(ss.Y, base, atol=1e-12)
        self.assertGreater(ss.p_load[fb], 0.0)

        ss.trip_branch(0)
        self.assertFalse(np.allclose(ss.Y, base))
        ss.trip_branch(0)          # 幂等
        ss.restore_network()
        np.testing.assert_allclose(ss.Y, base, atol=1e-12)

    def test_sixth(self):
        self._check_model(sixth())

    def test_flux(self):
        self._check_model(flux())

    def test_eighth(self):
        self._check_model(eighth())


class TestSimulateEventsOtherModels(unittest.TestCase):
    def test_sixth_event_simulation(self):
        ss = sixth()
        t, X, marks, info, out = simulate_events(
            ss,
            [(0.0, lambda s: s.apply_fault(5, 10.0)),
             (0.05, lambda s: s.clear_faults())],
            t_end=0.1, dt=2e-3, integrator="trapz", record=True)
        self.assertTrue(info["converged"], info.get("reason"))
        self.assertEqual(len(marks), 2)
        self.assertEqual(out["vm"].shape, (len(t), ss.net.n))
        self.assertEqual(out["pe"].shape, (len(t), ss.m))
        self.assertTrue(np.all(np.isfinite(X)))

    def test_flux_event_interface_runs(self):
        """5.3 本身有正实部模态，时域会真发散；这里只验证事件接口能跑通。"""
        ss = flux()
        _t, X, marks, info = simulate_events(
            ss,
            [(0.0, lambda s: s.apply_fault(5, 1.0)),
             (0.05, lambda s: s.clear_faults())],
            t_end=0.02, dt=1e-4, integrator="rk4")
        self.assertGreaterEqual(len(marks), 1)
        self.assertEqual(marks[0][1], 0)
        self.assertTrue(np.all(np.isfinite(X)))
        self.assertIn("converged", info)


if __name__ == "__main__":
    unittest.main(verbosity=2)
