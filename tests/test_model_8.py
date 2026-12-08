"""Model VIII（8 阶）对标 PSAT。

PSAT 基准：data/ctl/wscc9_8.m，24 个状态（3 机 × 8）。

8 阶是完整模型：δ, ω, e'q, e'd, e''q, e''d, ψd, ψq。
定子用 `I_d=(e''q-ψd)/x''d`、`I_q=-(e''d+ψq)/x''q`，含磁链方程（rad 项），
模态量级可达数千，因此比对用**相对误差**；近零模（1e-4 量级）是数值噪声。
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
from pypss.eighth_order import EightOrderMachine, EightOrderSystem

CTL = ROOT / "data" / "ctl"


def build():
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "data" / "wscc9_sixth.json").read_text(encoding="utf-8"))
    machs = [EightOrderMachine(**m) for m in cfg["machines"]]
    return EightOrderSystem(pypss.Network(case), machs, freq=50.0)


class TestModelEight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = build()

    def test_state_count(self):
        self.assertEqual(self.ss.n_states, 24)

    def test_matches_power_flow(self):
        chk = self.ss.check_against_pf()
        for key, err in chk.items():
            self.assertLess(float(np.max(err)), 1e-8, key)

    def test_eigenvalues_match_psat(self):
        mine = [complex(z) for z in self.ss.eigenvalues()]
        ps = [complex(a, b) for a, b in np.loadtxt(CTL / "wscc9_8_eigs.txt",
                                                   delimiter=" ")]
        self.assertEqual(len(mine), len(ps))
        used = [False] * len(ps)
        worst_rel = 0.0
        for a in mine:
            best, bd = -1, 1e9
            for i, b in enumerate(ps):
                if used[i]:
                    continue
                d = abs(a - b)
                if d < bd:
                    bd, best = d, i
            used[best] = True
            worst_rel = max(worst_rel, bd / max(1.0, abs(ps[best])))
        self.assertLess(worst_rel, 1e-3, f"最大相对误差 {worst_rel:.2e}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
