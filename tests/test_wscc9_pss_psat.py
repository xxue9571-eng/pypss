"""WSCC 9 节点三机 + AVR + 调速器 + PSS：35 个状态对标 PSAT。

PSAT 基准（data/psat_wscc9_pss.m，R2026b 实跑）：
    35 个状态 = 3 机 × 4（机组）+ 3 × 4（AVR）+ 2 × 1（调速器）+ 3 × 3（PSS）

PSS 方程转写自 @PSclass/fcall.m 与 gcall.m 的 Type 2（转速输入）分支：
    y = Kw·ω + v1,  d(v1)/dt = -y/Tw
    A = T1/T2, B = 1-A, C = T3/T4, D = 1-C
    d(v2)/dt = (B·y - v2)/T2
    d(v3)/dt = (D·(v2 + A·y) - v3)/T4
    Vs = v3 + C·(v2 + A·y)，限幅 vsmin~vsmax
    Vref_eff = Vref + Vs

同样注意：con 第 1 列是 Syn.con 的行号，本算例行序为 [母线2, 母线3, 母线1]。
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss.two_axis import AVR, PSS, TG, TwoAxisMachine, TwoAxisSystem


def build():
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "data" / "wscc9_pss.json").read_text(encoding="utf-8"))
    net = pypss.Network(case)
    machines = [TwoAxisMachine(**m) for m in raw["machines"]]
    return TwoAxisSystem(net, machines, freq=float(cfg.get("freq", 50)),
                         avr=[AVR(**a) for a in cfg["avr"]],
                         tg=[TG(**g) for g in cfg["tg"]],
                         pss=[PSS(**s) for s in cfg["pss"]])


class TestWscc9PssAgainstPsat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = build()
        cls.psat = np.loadtxt(ROOT / "data" / "psat_wscc9_pss_eigs.txt", delimiter=" ")

    def test_state_count(self):
        self.assertEqual(self.ss.n_states, 35)

    def test_matches_power_flow(self):
        chk = self.ss.check_against_pf()
        for key, err in chk.items():
            self.assertLess(float(np.max(err)), 1e-8, f"{key} 与潮流不一致")

    def test_all_eigenvalues_match(self):
        mine = [complex(z) for z in self.ss.eigenvalues()]
        ps = [complex(a, b) for a, b in self.psat]
        used = [False] * len(ps)
        worst = 0.0
        for a in mine:
            best, bd = -1, 1e9
            for i, b in enumerate(ps):
                if used[i]:
                    continue
                d = abs(a - b)
                if d < bd:
                    bd, best = d, i
            self.assertGreaterEqual(best, 0)
            used[best] = True
            worst = max(worst, bd)
        self.assertLess(worst, 1e-4, f"最大特征值误差 {worst:.2e}")

if __name__ == "__main__":
    unittest.main(verbosity=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
