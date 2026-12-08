"""机组 5.1 / 5.2 的**平衡点**验证（动态未验证）。

PSAT 实跑得到的 DAE.x（逐位）：

  wscc9_51（3 机 × 5）：δ, ω, e1q, e1d, e2d 逐机
  wscc9_52（3 机 × 5）：δ, ω, e1q, e2q, e2d 逐机

这两个模型的**状态初值与潮流解**能复现 PSAT 到 1e-8，但小信号特征值对不上
（5.1 3/15、5.2 0/15），原因尚未查明，**因此不验证特征值**，只锁平衡点。
这样将来改动时至少不会把已经对的部分弄坏。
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
from pypss.two_axis import TwoAxisMachine, TwoAxisSystem

PSAT_51 = [
    # δ, ω, e1q, e1d, e2d  逐机
    0.06258262, 1.0, 1.05636396, 0.0, 0.02423187,
    1.06636899, 1.0, 0.78816902, 0.58681814, 0.69405458,
    0.94486222, 1.0, 0.76786113, 0.58651284, 0.66679080,
]
PSAT_52 = [
    0.06258262, 1.0, 1.05640655, 1.04704295, 0.03819373,
    1.06636899, 1.0, 0.79262602, 0.73682116, 0.68454826,
    0.94486222, 1.0, 0.77142977, 0.73344311, 0.67998415,
]


def build_51():
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
    machs = []
    for m in raw["machines"]:
        d = dict(m); d["order"] = 5.1; d["Tq0_pp"] = 0.05
        machs.append(TwoAxisMachine(**d))
    return TwoAxisSystem(pypss.Network(case), machs, freq=50.0)


def build_52():
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "data" / "wscc9_sixth.json").read_text(encoding="utf-8"))
    machs = []
    for m in cfg["machines"]:
        d = dict(m); d["order"] = 5.2
        machs.append(TwoAxisMachine(**d))
    return TwoAxisSystem(pypss.Network(case), machs, freq=50.0)


def reorder(ss, ref):
    """把本库的分块状态序重排成 PSAT 的逐机序。"""
    m = ss.m
    out = []
    for k in range(m):
        out.append(ss.x0[ss.i_delta[k]])
        out.append(ss.x0[ss.i_omega[k]])
        out.append(ss.x0[ss.i_eq[k]])
        if ss.i_ed[k] >= 0:
            out.append(ss.x0[ss.i_ed[k]])
        if ss.i_e2q[k] >= 0:
            out.append(ss.x0[ss.i_e2q[k]])
        if ss.i_e2d[k] >= 0:
            out.append(ss.x0[ss.i_e2d[k]])
    return np.array(out)


class TestModelV1Equilibrium(unittest.TestCase):
    def test_state_count(self):
        self.assertEqual(build_51().n_states, 15)

    def test_matches_psat_dae_x(self):
        ss = build_51()
        got = reorder(ss, PSAT_51)
        self.assertEqual(len(got), len(PSAT_51))
        self.assertLess(float(np.max(np.abs(got - np.array(PSAT_51)))), 1e-7,
                        "5.1 平衡点与 PSAT 不再一致")

    def test_power_flow_consistent(self):
        ss = build_51()
        for key, err in ss.check_against_pf().items():
            self.assertLess(float(np.max(err)), 1e-8, key)


class TestModelV2Equilibrium(unittest.TestCase):
    def test_state_count(self):
        self.assertEqual(build_52().n_states, 15)

    def test_matches_psat_dae_x(self):
        ss = build_52()
        got = reorder(ss, PSAT_52)
        self.assertEqual(len(got), len(PSAT_52))
        self.assertLess(float(np.max(np.abs(got - np.array(PSAT_52)))), 1e-7,
                        "5.2 平衡点与 PSAT 不再一致")

    def test_power_flow_consistent(self):
        ss = build_52()
        for key, err in ss.check_against_pf().items():
            self.assertLess(float(np.max(err)), 1e-8, key)

    def test_no_e1d_state(self):
        """5.2 没有 e1d 状态，索引必须是 -1（曾因缺守卫覆盖掉 e2q）。"""
        ss = build_52()
        self.assertTrue(all(i < 0 for i in ss.i_ed))
        self.assertTrue(all(i >= 0 for i in ss.i_e2q))
        self.assertTrue(all(i >= 0 for i in ss.i_e2d))


if __name__ == "__main__":
    unittest.main(verbosity=2)
