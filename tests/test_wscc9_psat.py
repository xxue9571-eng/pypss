"""WSCC 9 节点三机系统：四阶模型对标 PSAT（含平衡母线上挂机组）。

PSAT 基准（data/psat_wscc9.m，去掉励磁，R2026b 实跑）：

    DAE.x = [0.06258262, 1, 1.05636396, 0.00000000,
             1.06636899, 1, 0.78816902, 0.62219798,
             0.94486222, 1, 0.76786113, 0.62423759]
    SSSA.eigs = -0.71488 ± j11.61039, -0.19510 ± j7.64259,
                -5.15552, -3.41192, +0.04699, -0.15535,
                -0.17395, 0, 0, -3.22581

这个算例覆盖了两个此前缺失的建模细节：
  1. 负荷必须是恒功率（PSAT 的 PQ.con 语义），不是恒阻抗；
  2. 平衡母线上挂机组时，该母线的幅值是自由的（只作相角参考），
     机组功率照常参与平衡——对应 PSAT 的那两个零模。
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss.two_axis import TwoAxisMachine, TwoAxisSystem

PSAT_VA = [0.0, 0.16196665, 0.08141527, -0.03869025, -0.06961778,
           -0.06435720, 0.06492103, 0.01269790, 0.03432567]
PSAT_VM = [1.04, 1.025, 1.025, 1.02578840, 0.99563086,
           1.01265433, 1.02576937, 1.01588258, 1.03235295]

PSAT_DELTA = [0.06258262, 1.06636899, 0.94486222]
PSAT_EQ = [1.05636396, 0.78816902, 0.76786113]
PSAT_ED = [0.0, 0.62219798, 0.62423759]

PSAT_OSC = [(-0.19510, 7.64259), (-0.71488, 11.61039)]     # 按虚部升序
PSAT_REAL = [-5.15552, -3.41192, -3.22581, -0.17395, -0.15535, 0.0, 0.0, 0.04699]   # 升序


def build():
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
    net = pypss.Network(case)
    machines = [TwoAxisMachine(**m) for m in raw["machines"]]
    return TwoAxisSystem(net, machines, freq=float(raw.get("freq", 50)))


class TestWscc9AgainstPsat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = build()

    def test_power_flow_matches(self):
        pf = self.ss.pf
        for k in range(len(PSAT_VM)):
            self.assertAlmostEqual(pf.vm[k], PSAT_VM[k], delta=1e-7, msg=f"母线 {k+1} 电压")
            self.assertAlmostEqual(pf.va[k], PSAT_VA[k], delta=1e-7, msg=f"母线 {k+1} 相角")

    def test_equilibrium_matches(self):
        x = self.ss.x0
        m = self.ss.m
        for k in range(m):
            self.assertAlmostEqual(float(x[k]), PSAT_DELTA[k], delta=1e-5, msg=f"机 {k+1} 功角")
            self.assertAlmostEqual(float(x[2 * m + k]), PSAT_EQ[k], delta=1e-5, msg=f"机 {k+1} E'q")
            self.assertAlmostEqual(float(x[3 * m + k]), PSAT_ED[k], delta=1e-5, msg=f"机 {k+1} E'd")

    def test_eigenvalues_match(self):
        ev = [complex(z) for z in self.ss.eigenvalues()]
        osc = sorted([z for z in ev if z.imag > 1e-3], key=lambda z: z.imag)
        self.assertEqual(len(osc), len(PSAT_OSC))
        for got, (ref_re, ref_im) in zip(osc, PSAT_OSC):
            self.assertAlmostEqual(got.real, ref_re, delta=1e-4)
            self.assertAlmostEqual(got.imag, ref_im, delta=1e-4)

        real = sorted([z.real for z in ev if abs(z.imag) < 1e-3])
        self.assertEqual(len(real), len(PSAT_REAL))
        for got, ref in zip(real, PSAT_REAL):
            self.assertAlmostEqual(got, ref, delta=1e-4)

    def test_two_zero_modes(self):
        """平衡母线上挂机组会产生两个零模（PSAT 同样如此）。"""
        ev = self.ss.eigenvalues()
        zeros = [z for z in ev if abs(z) < 1e-2]
        self.assertEqual(len(zeros), 2, f"零模个数：{len(zeros)}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
