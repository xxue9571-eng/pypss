"""双轴（四阶）模型对标 PSAT。

基准：PSAT 2.1.10 在 MATLAB R2026b 上实跑 data/psat_smib4.m 的结果：
    DAE.x     = [1.118644, 1.0, 0.703388, 0.577297]     % δ, ω, E'q, E'd
    SSSA.eigs = -0.125670 ± j10.734090, -3.137240, -0.200000

方程全部转写自 PSAT 源码（@SYclass/setx0.m、gcall.m、fcall.m），
不是自行推导——这是硬要求。
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pypss
from pypss.two_axis import TwoAxisMachine, TwoAxisSystem

PSAT_DELTA = 1.118644
PSAT_EQ = 0.703388
PSAT_ED = 0.577297
PSAT_EIG = (-0.125670, 10.734090, -3.137240, -0.200000)


def build():
    case = {
        "name": "psat_smib4",
        "baseMVA": 100.0,
        "bus": [
            [1, 2, 0.0, 0.0, 0.0, 0.0, 1, 1.0, 0.0, 230.0, 1, 1.1, 0.9],
            [2, 3, 0.0, 0.0, 0.0, 0.0, 1, 1.0, 0.0, 230.0, 1, 1.1, 0.9],
        ],
        "gen": [[1, 80.0, 0.0, 1000.0, -1000.0, 1.0, 100.0, 1, 1000.0, 0.0]],
        "branch": [[1, 2, 0.02, 0.20, 0.02, 1000.0, 1000.0, 1000.0, 0.0, 0.0, 1, -360.0, 360.0]],
    }
    net = pypss.Network(case)
    # PSAT 四阶的实际参数：Xd=0.2, X'd=0.2（第 9 列）, Xq=1.7, X'q=0.5, T'd0=5, T'q0=0.8, M=6
    mac = TwoAxisMachine(bus=1, H=3.0, D=0.0, Ra=0.0, Xd=0.20, Xq=1.70,
                         Xd_prime=0.20, Xq_prime=0.50, Td0=5.0, Tq0=0.8)
    return TwoAxisSystem(net, [mac], freq=50.0)


class TestPsatOrder4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = build()

    def test_equilibrium_matches_psat(self):
        delta, eq, ed = self.ss.x0[0], self.ss.x0[2], self.ss.x0[3]
        self.assertAlmostEqual(delta, PSAT_DELTA, delta=1e-5)
        self.assertAlmostEqual(eq, PSAT_EQ, delta=1e-5)
        self.assertAlmostEqual(ed, PSAT_ED, delta=1e-5)

    def test_matches_power_flow(self):
        chk = self.ss.check_against_pf()
        for key, err in chk.items():
            self.assertLess(float(np.max(err)), 1e-8, f"{key} 与潮流不一致")

    def test_eigenvalues_match_psat(self):
        ev = sorted([complex(z) for z in self.ss.eigenvalues()],
                    key=lambda z: (round(z.real, 3), -z.imag))
        osc = sorted([z for z in ev if z.imag > 1e-6], key=lambda z: z.imag)
        self.assertEqual(len(osc), 1)
        self.assertAlmostEqual(osc[0].real, PSAT_EIG[0], delta=1e-4)
        self.assertAlmostEqual(osc[0].imag, PSAT_EIG[1], delta=1e-4)

        real_modes = sorted([z.real for z in ev if abs(z.imag) < 1e-9])
        self.assertEqual(len(real_modes), 2)
        self.assertAlmostEqual(real_modes[0], PSAT_EIG[2], delta=1e-4)   # -3.137
        self.assertAlmostEqual(real_modes[1], PSAT_EIG[3], delta=1e-4)   # -0.2


if __name__ == "__main__":
    unittest.main(verbosity=2)
