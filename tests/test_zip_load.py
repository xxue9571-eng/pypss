"""ZIP 负荷 / 低压自动转恒阻抗的回归测试。

默认 `load_model="constant", v_switch=0`，与原来的纯 PQ 语义完全一致。
`load_model="zip"` 用 `(wz, wi, wp)` 加权，并在 `v < v_switch` 时把整条
负荷按恒阻抗处理（切换点连续）。这样金属性短路时负荷随电压一起消失，
代数方程不再因为恒功率负荷而奇异。
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss import loads
from pypss.eighth_order import EightOrderMachine, EightOrderSystem
from pypss.flux_model import FluxLinkageSystem, FluxMachine
from pypss.sixth_order import SixthOrderMachine, SixthOrderSystem
from pypss.timesim import simulate_events
from pypss.two_axis import TwoAxisMachine, TwoAxisSystem

D = ROOT / "data"


def case():
    return json.loads((D / "wscc9.json").read_text(encoding="utf-8"))


def fourth(**kw):
    raw = json.loads((D / "wscc9_fourth.json").read_text(encoding="utf-8"))
    return TwoAxisSystem(pypss.Network(case()),
                         [TwoAxisMachine(**{**m, "D": 8.0}) for m in raw["machines"]],
                         freq=50.0, **kw)


class TestLoadFactor(unittest.TestCase):
    def test_nominal_voltage_is_one(self):
        for model, w in (("constant", (0, 0, 1)), ("zip", (0.5, 0, 0.5)),
                         ("zip", (0.3, 0.4, 0.3))):
            with self.subTest(model=model, w=w):
                f = loads.load_factor(np.array([1.0, 1.0]), np.array([1.0, 1.0]),
                                      model, w)
                np.testing.assert_allclose(f, 1.0)

    def test_zip_quadratic(self):
        v = np.array([0.8])
        f = loads.load_factor(v, np.array([1.0]), "zip", (1.0, 0.0, 0.0))
        np.testing.assert_allclose(f, [0.64])

    def test_low_voltage_continuous_at_switch(self):
        v0 = np.array([1.0])
        w = (0.5, 0.0, 0.5)
        vs = 0.7
        below = loads.load_factor(np.array([vs - 1e-9]), v0, "zip", w, vs)
        above = loads.load_factor(np.array([vs + 1e-9]), v0, "zip", w, vs)
        self.assertAlmostEqual(float(below[0]), float(above[0]), places=6)

    def test_low_voltage_is_impedance(self):
        v = np.array([0.5])
        f = loads.load_factor(v, np.array([1.0]), "zip", (0.5, 0.0, 0.5), 0.7)
        f_sw = 0.5 + 0.5 * 0.7 ** 2
        self.assertAlmostEqual(float(f[0]), f_sw * (0.5 / 0.7) ** 2, places=12)

    def test_zero_reference_voltage_safe(self):
        for model, w in (("constant", (0, 0, 1)), ("zip", (0.5, 0, 0.5))):
            f = loads.load_factor(np.array([0.5]), np.array([0.0]),
                                  model, w, 0.7)
            self.assertTrue(np.all(np.isfinite(f)), model)

    def test_bad_weights_rejected(self):
        with self.assertRaises(ValueError):
            loads.check_model("zip", (0.5, 0.5, 0.5))
        with self.assertRaises(ValueError):
            loads.check_model("nope", (0, 0, 1))


class TestEquilibriumUnchanged(unittest.TestCase):
    def test_default_is_constant_power(self):
        ss = fourth()
        # 默认模型下 _load_power 直接返回基准数组
        p, q = ss._load_power(np.array([0.3] * ss.n))
        np.testing.assert_allclose(p, ss.p_load)
        np.testing.assert_allclose(q, ss.q_load)

    def test_zip_preserves_pf_equilibrium(self):
        ss = fourth(load_model="zip", zip_weights=(0.5, 0.0, 0.5))
        chk = ss.check_against_pf()
        for key, err in chk.items():
            self.assertLess(float(np.max(err)), 1e-9, key)
        self.assertLess(float(np.max(np.abs(ss.rhs(ss.x0)))), 1e-9)


class TestModelsAcceptZip(unittest.TestCase):
    def test_sixth(self):
        raw = json.loads((D / "wscc9_sixth.json").read_text(encoding="utf-8"))
        ss = SixthOrderSystem(pypss.Network(case()),
                              [SixthOrderMachine(**m) for m in raw["machines"]],
                              freq=50.0, load_model="zip",
                              zip_weights=(0.5, 0.0, 0.5))
        self.assertLess(float(np.max(ss.check_against_pf()["vm_error"])), 1e-9)

    def test_eighth(self):
        raw = json.loads((D / "wscc9_sixth.json").read_text(encoding="utf-8"))
        ss = EightOrderSystem(pypss.Network(case()),
                              [EightOrderMachine(**m) for m in raw["machines"]],
                              freq=50.0, load_model="zip",
                              zip_weights=(0.5, 0.0, 0.5))
        self.assertLess(float(np.max(ss.check_against_pf()["vm_error"])), 1e-9)

    def test_flux(self):
        raw = json.loads((D / "wscc9_fourth.json").read_text(encoding="utf-8"))
        ss = FluxLinkageSystem(
            pypss.Network(case()),
            [FluxMachine(bus=m["bus"], H=m["H"], Xd=m["Xd"], Xq=m["Xq"],
                         Xd_prime=m["Xd_prime"], Td0=m["Td0"])
             for m in raw["machines"]],
            freq=50.0, load_model="zip", zip_weights=(0.5, 0.0, 0.5))
        self.assertLess(float(np.max(ss.check_against_pf()["vm_error"])), 1e-9)


class TestBoltedFault(unittest.TestCase):
    def test_bolted_fault_solvable_with_low_voltage_switch(self):
        ss = fourth(v_switch=0.7)
        ss.apply_fault(5, 1e6)
        dx = ss.rhs(ss.x0)
        fb = ss.net.bus_index(5)
        self.assertLess(float(ss._v_last[fb]), 1e-3)
        self.assertTrue(np.all(np.isfinite(dx)))

    def test_bolted_fault_still_infeasible_without_switch(self):
        ss = fourth()
        ss.apply_fault(5, 1e6)
        with self.assertRaises(RuntimeError):
            ss.rhs(ss.x0)

    def test_event_simulation_with_switch_converges(self):
        ss = fourth(v_switch=0.7)
        _t, _X, _marks, info = simulate_events(
            ss, [(0.0, lambda s: s.apply_fault(5, 1e6))],
            t_end=5e-3, dt=1e-3, integrator="trapz")
        self.assertTrue(info["converged"], info.get("reason"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
