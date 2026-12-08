"""六阶模型（PSAT Model VI）对标测试。

基准：PSAT 2.1.10 在 MATLAB R2026b 上实跑 data/psat_smib6.m
    DAE.x     = [1.11864380, 1.0, 0.70338771, 0.56286440, 0.63941871, 0.72162103]
    SSSA.eigs = -43.579410, -33.930050, -0.677250 ± j10.853910, -3.207300, -0.200000

方程逐条转写自 PSAT 源码（fcall.m Model VI、gcall.m、setx0.m）。
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pypss
from pypss.sixth_order import SixthOrderMachine, SixthOrderSystem

PSAT_STATE = [1.11864380, 1.0, 0.70338771, 0.56286440, 0.63941871, 0.72162103]
PSAT_EIG = [-43.579410, -33.930050, -0.677250, 10.853910, -3.207300, -0.200000]


def build():
    case = {
        "name": "psat_smib6",
        "baseMVA": 100.0,
        "bus": [
            [1, 2, 0.0, 0.0, 0.0, 0.0, 1, 1.0, 0.0, 230.0, 1, 1.1, 0.9],
            [2, 3, 0.0, 0.0, 0.0, 0.0, 1, 1.0, 0.0, 230.0, 1, 1.1, 0.9],
        ],
        "gen": [[1, 80.0, 0.0, 1000.0, -1000.0, 1.0, 100.0, 1, 1000.0, 0.0]],
        "branch": [[1, 2, 0.02, 0.20, 0.02, 1000.0, 1000.0, 1000.0, 0.0, 0.0, 1, -360.0, 360.0]],
    }
    net = pypss.Network(case)
    mac = SixthOrderMachine(
        bus=1, H=3.0, D=0.0, Ra=0.0,
        Xd=0.20, Xq=1.70, Xd_prime=0.20, Xq_prime=0.50,
        Xd_pp=0.10, Xq_pp=0.20, Td0=5.0, Tq0=0.8,
        Td0_pp=0.03, Tq0_pp=0.05, Taa=0.0)
    return SixthOrderSystem(net, [mac], freq=50.0)


class TestPsatOrder6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = build()

    def test_state_matches_psat(self):
        for k, ref in enumerate(PSAT_STATE):
            self.assertAlmostEqual(float(self.ss.x0[k]), ref, delta=1e-5,
                                   msg=f"状态 {k}")

    def test_matches_power_flow(self):
        chk = self.ss.check_against_pf()
        for key, err in chk.items():
            self.assertLess(float(np.max(err)), 1e-9, f"{key} 与潮流不一致")

    def test_eigenvalues_match_psat(self):
        ev = [complex(z) for z in self.ss.eigenvalues()]
        osc = sorted([z for z in ev if z.imag > 1e-6], key=lambda z: z.imag)
        self.assertEqual(len(osc), 1, "应有一个振荡模式")
        self.assertAlmostEqual(osc[0].real, PSAT_EIG[2], delta=1e-4)
        self.assertAlmostEqual(osc[0].imag, PSAT_EIG[3], delta=1e-4)

        real_modes = sorted([z.real for z in ev if abs(z.imag) < 1e-9])
        self.assertEqual(len(real_modes), 4)
        self.assertAlmostEqual(real_modes[0], PSAT_EIG[0], delta=1e-4)   # -43.579
        self.assertAlmostEqual(real_modes[1], PSAT_EIG[1], delta=1e-4)   # -33.930
        self.assertAlmostEqual(real_modes[2], PSAT_EIG[4], delta=1e-4)   # -3.207
        self.assertAlmostEqual(real_modes[3], PSAT_EIG[5], delta=1e-4)   # -0.2


if __name__ == "__main__":
    unittest.main(verbosity=2)
