"""WSCC 9 节点三机，六阶模型对标 PSAT（含平衡母线机组）。

PSAT 基准（data/psat_wscc9_6.m，R2026b 实跑，18 个状态）：

    SSSA.eigs =
      -36.36035  -28.07743  -24.34124  -20.50603  -18.90073  -15.73754
      -1.40203 ± j11.95981     -0.46656 ± j7.71686
      -5.41785  -3.52236  +0.04681  -0.15537  -0.17378  0  0  -3.22581
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss.sixth_order import SixthOrderMachine, SixthOrderSystem

PSAT_OSC = [(-0.46656, 7.71686), (-1.40203, 11.95981)]          # 按虚部升序
PSAT_REAL = [-36.36035, -28.07743, -24.34124, -20.50603, -18.90073, -15.73754,
             -5.41785, -3.52236, -3.22581, -0.17378, -0.15537, 0.0, 0.0, 0.04681]


def build():
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data" / "wscc9_sixth.json").read_text(encoding="utf-8"))
    net = pypss.Network(case)
    machines = [SixthOrderMachine(**m) for m in raw["machines"]]
    return SixthOrderSystem(net, machines, freq=float(raw.get("freq", 50)))


class TestWscc9SixthAgainstPsat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = build()

    def test_state_count(self):
        self.assertEqual(self.ss.n_states if hasattr(self.ss, "n_states") else 6 * self.ss.m, 18)

    def test_matches_power_flow(self):
        chk = self.ss.check_against_pf()
        for key, err in chk.items():
            self.assertLess(float(np.max(err)), 1e-6, f"{key} 与潮流不一致")

    def test_oscillation_modes(self):
        ev = [complex(z) for z in self.ss.eigenvalues()]
        osc = sorted([z for z in ev if z.imag > 1e-3], key=lambda z: z.imag)
        self.assertEqual(len(osc), len(PSAT_OSC))
        for got, (ref_re, ref_im) in zip(osc, PSAT_OSC):
            self.assertAlmostEqual(got.real, ref_re, delta=1e-4)
            self.assertAlmostEqual(got.imag, ref_im, delta=1e-4)

    def test_real_modes(self):
        ev = [complex(z) for z in self.ss.eigenvalues()]
        real = sorted([z.real for z in ev if abs(z.imag) < 1e-3])
        self.assertEqual(len(real), len(PSAT_REAL))
        for got, ref in zip(real, PSAT_REAL):
            # 全网功角平移是解析零模，数值上只能到 1e-4 量级（有限差分噪声）
            tol = 5e-4 if ref == 0.0 else 1e-4
            self.assertAlmostEqual(got, ref, delta=tol)


if __name__ == "__main__":
    unittest.main(verbosity=2)
