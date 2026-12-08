"""WSCC 9 节点三机 + AVR：24 个状态对标 PSAT。

PSAT 基准（data/psat_wscc9_av.m，即 d_009_mdl 的数据部分，R2026b 实跑）：

    n = 24（3 机 × (4 机组 + 4 励磁)）
    SSSA.eigs =
      -999.99996 ×3
      -0.70750 ± j11.60652     -0.18646 ± j7.63242
      -5.48938 ± j7.94734      -5.32664 ± j7.92003
      -5.22360 ± j7.81462      -5.19714
      -3.40392                 -0.44338 ± j1.21114
      -0.43894 ± j0.73953      -0.42550 ± j0.49625
      0, 0, -3.22581

励磁方程转写自 @AVclass/fcall.m 的 Type 2 分支，饱和函数来自 @AVclass/ceiling.m：
    Se = A·exp(B·|Vf|)，d Vf/dt = (vr1 - Ke·Vf - Se·Vf)/Te
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss.two_axis import AVR, TwoAxisMachine, TwoAxisSystem

PSAT_EIG = {
    "fast": -999.99996,
    "osc": [(-0.18646, 7.63242), (-0.70750, 11.60652),
            (-0.42550, 0.49625), (-0.43894, 0.73953), (-0.44338, 1.21114),
            (-5.22360, 7.81462), (-5.32664, 7.92003), (-5.48938, 7.94734)],
    "real": [-5.19714, -3.40392, -3.22581],
}


def build():
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
    avr_raw = json.loads((ROOT / "data" / "wscc9_avr.json").read_text(encoding="utf-8"))
    net = pypss.Network(case)
    machines = [TwoAxisMachine(**m) for m in raw["machines"]]
    avrs = [AVR(**a) for a in avr_raw["avr"]]
    return TwoAxisSystem(net, machines, freq=float(raw.get("freq", 50)), avr=avrs)


class TestWscc9AvrAgainstPsat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = build()

    def test_state_count(self):
        self.assertEqual(self.ss.n_states, 24)

    def test_matches_power_flow(self):
        chk = self.ss.check_against_pf()
        for key, err in chk.items():
            self.assertLess(float(np.max(err)), 1e-8, f"{key} 与潮流不一致")

    def test_fast_modes(self):
        """Tr = 0.001s 的电压测量环节给出 -1000 量级的快模。"""
        ev = [complex(z) for z in self.ss.eigenvalues()]
        fast = [z for z in ev if z.real < -500]
        self.assertEqual(len(fast), 3)
        for z in fast:
            self.assertAlmostEqual(z.real, PSAT_EIG["fast"], delta=0.01)

    def test_oscillation_modes(self):
        ev = [complex(z) for z in self.ss.eigenvalues()]
        osc = sorted([z for z in ev if z.imag > 1e-3 and z.real > -500],
                     key=lambda z: z.imag)
        self.assertEqual(len(osc), len(PSAT_EIG["osc"]))
        ref = sorted(PSAT_EIG["osc"], key=lambda t: t[1])
        for got, (ref_re, ref_im) in zip(osc, ref):
            self.assertAlmostEqual(got.real, ref_re, delta=1e-4)
            self.assertAlmostEqual(got.imag, ref_im, delta=1e-4)

    def test_real_modes(self):
        ev = [complex(z) for z in self.ss.eigenvalues()]
        real = sorted([z.real for z in ev
                       if abs(z.imag) < 1e-3 and z.real > -500])
        ref = sorted(PSAT_EIG["real"] + [0.0, 0.0])
        self.assertEqual(len(real), len(ref))
        for got, want in zip(real, ref):
            self.assertAlmostEqual(got, want, delta=1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
