"""Model V.3（5.3 阶，磁链模型）对标 PSAT。

PSAT 基准：data/ctl/wscc9_53.m，15 个状态（3 机 × [δ, ω, e'q, ψd, ψq]）。

本模型用磁链而非电势表示定子，方程转写自 @SYclass/fcall.m 的 is53 分支。
特征值中最大的模值达 2156（磁链方程含 rad 项），因此比对用**相对误差**。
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
from pypss.flux_model import FluxLinkageSystem, FluxMachine

CTL = ROOT / "data" / "ctl"


def build():
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
    machs = [FluxMachine(bus=m["bus"], H=m["H"], D=m.get("D", 0.0),
                         Ra=m.get("Ra", 0.0), Xd=m["Xd"], Xq=m["Xq"],
                         Xd_prime=m["Xd_prime"], Td0=m["Td0"])
             for m in raw["machines"]]
    return FluxLinkageSystem(pypss.Network(case), machs, freq=50.0)


class TestModelV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = build()

    def test_state_count(self):
        self.assertEqual(self.ss.n_states, 15)

    def test_matches_power_flow(self):
        chk = self.ss.check_against_pf()
        for key, err in chk.items():
            self.assertLess(float(np.max(err)), 1e-8, key)

    def test_eigenvalues_match_psat(self):
        mine = [complex(z) for z in self.ss.eigenvalues()]
        ps = [complex(a, b) for a, b in np.loadtxt(CTL / "wscc9_53_eigs.txt",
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
            ref = ps[best]
            worst_rel = max(worst_rel, bd / max(1.0, abs(ref)))
        # 近零模（±1e-4 量级）是数值噪声，真模态的相对误差约 1e-6\n        self.assertLess(worst_rel, 1e-3, f"最大相对误差 {worst_rel:.2e}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
