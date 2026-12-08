"""接口一致性测试：AI 层要按统一接口调用各系统类，这里锁住不变量。

任何一次改动让某个类丢掉这些属性/方法，测试立刻红。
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
from pypss.dynamics import SmallSignal, load_machines
from pypss.eighth_order import EightOrderMachine, EightOrderSystem
from pypss.flux_model import FluxLinkageSystem, FluxMachine
from pypss.sixth_order import SixthOrderMachine, SixthOrderSystem
from pypss.third_order import ThirdOrder, load_one_axis
from pypss.two_axis import TwoAxisMachine, TwoAxisSystem

D = ROOT / "data"

REQUIRED = ["x0", "n_states", "net", "A", "eigenvalues", "modes", "summary"]
MODE_KEYS = ["real", "imag", "damping", "freq_hz", "participation"]


def build_all():
    case = json.loads((D / "wscc9.json").read_text(encoding="utf-8"))
    raw4 = json.loads((D / "wscc9_fourth.json").read_text(encoding="utf-8"))
    raw6 = json.loads((D / "wscc9_sixth.json").read_text(encoding="utf-8"))
    return {
        "SmallSignal": SmallSignal(pypss.load("case9"), load_machines("case9"), freq=60.0),
        "ThirdOrder": ThirdOrder(pypss.load("case9"), load_one_axis("case9"), freq=60.0),
        "TwoAxisSystem": TwoAxisSystem(
            pypss.Network(case), [TwoAxisMachine(**m) for m in raw4["machines"]], freq=50.0),
        "SixthOrderSystem": SixthOrderSystem(
            pypss.Network(case), [SixthOrderMachine(**m) for m in raw6["machines"]], freq=50.0),
        "FluxLinkageSystem": FluxLinkageSystem(
            pypss.Network(case),
            [FluxMachine(bus=m["bus"], H=m["H"], Xd=m["Xd"], Xq=m["Xq"],
                         Xd_prime=m["Xd_prime"], Td0=m["Td0"]) for m in raw4["machines"]],
            freq=50.0),
        "EightOrderSystem": EightOrderSystem(
            pypss.Network(case), [EightOrderMachine(**m) for m in raw6["machines"]], freq=50.0),
    }


class TestInterfaceConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.systems = build_all()

    def test_all_have_required_members(self):
        for name, ss in self.systems.items():
            for attr in REQUIRED:
                self.assertTrue(hasattr(ss, attr), f"{name} 缺少 {attr}")

    def test_n_states_matches_x0_and_eigenvalues(self):
        for name, ss in self.systems.items():
            n = ss.n_states
            self.assertEqual(len(ss.x0), n, f"{name}: x0 长度与 n_states 不符")
            self.assertEqual(ss.A.shape, (n, n), f"{name}: A 维度与 n_states 不符")
            self.assertEqual(len(ss.eigenvalues()), n, f"{name}: 特征值个数不符")
            self.assertEqual(len(ss.modes()), n, f"{name}: modes 个数不符")

    def test_modes_support_both_access_styles(self):
        for name, ss in self.systems.items():
            md = ss.modes()[0]
            for key in MODE_KEYS:
                by_key = md[key]
                by_attr = getattr(md, key)
                self.assertEqual(by_key, by_attr, f"{name}: {key} 两种访问不一致")

    def test_participation_normalized(self):
        for name, ss in self.systems.items():
            for md in ss.modes()[:5]:
                self.assertAlmostEqual(sum(md["participation"]), 1.0, places=8,
                                       msg=f"{name}: 参与因子未归一")

    def test_summary_is_text(self):
        for name, ss in self.systems.items():
            s = ss.summary()
            self.assertIsInstance(s, str)
            self.assertGreater(len(s), 10, f"{name}: summary 过短")


class TestContingencyStatus(unittest.TestCase):
    def test_status_field_populated(self):
        cs = pypss.n1_scan(pypss.load("case14"))
        allowed = {"ok", "not_converged", "islanded", "failed"}
        for c in cs:
            self.assertIn(c.status, allowed)
            self.assertIn("status", c.as_dict())


if __name__ == "__main__":
    unittest.main(verbosity=2)
