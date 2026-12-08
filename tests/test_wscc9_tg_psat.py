"""WSCC 9 节点三机 + AVR + 调速器：26 个状态对标 PSAT。

PSAT 基准（data/psat_wscc9_tg.m，即 PSAT 的 d_009_tg_mdl 数据部分，R2026b 实跑）：
    26 个状态 = 3 机 × 4（机组）+ 3 台 × 4（AVR）+ 2 台 × 1（调速器）

要点：**Tg.con / Exc.con 的第一列是 Syn.con 的行号，不是母线号**。
本算例 Syn.con 的行序是 [母线2, 母线3, 母线1]，所以
    调速器 syn 索引 2、3  →  母线 3、母线 1（平衡机）
    励磁   syn 索引 2、1、3 → 母线 3、2、1
把列号当母线号用，特征值会差 0.1~5%——这是本文件要防止的回归。
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss.two_axis import AVR, TG, TwoAxisMachine, TwoAxisSystem


def build():
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
    ctrl = json.loads((ROOT / "data" / "wscc9_tg.json").read_text(encoding="utf-8"))
    net = pypss.Network(case)
    machines = [TwoAxisMachine(**m) for m in raw["machines"]]
    avrs = [AVR(**a) for a in ctrl["avr"]]
    tgs = [TG(**g) for g in ctrl["tg"]]
    return TwoAxisSystem(net, machines, freq=float(ctrl.get("freq", 50)),
                         avr=avrs, tg=tgs)


class TestWscc9GovernorAgainstPsat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = build()
        cls.psat = np.loadtxt(ROOT / "data" / "psat_wscc9_tg_eigs.txt", delimiter=" ")

    def test_state_count(self):
        self.assertEqual(self.ss.n_states, 26)

    def test_matches_power_flow(self):
        chk = self.ss.check_against_pf()
        for key, err in chk.items():
            self.assertLess(float(np.max(err)), 1e-8, f"{key} 与潮流不一致")

    def test_all_eigenvalues_match(self):
        """26 个特征值逐个用最近邻配对，全部应落在 1e-4 内。"""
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
