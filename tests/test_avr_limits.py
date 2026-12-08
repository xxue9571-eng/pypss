"""AVR 限幅 / 非风阻（anti-windup）的回归测试。

pypss 原先只在 `rhs` 里对 `vr1` 做「到限幅且继续外推就冻结导数」，但与
PSAT `@AVclass/fcall.m` 对照后发现三处不一致：

  * Type 2：PSAT 还会把 `vr1` 钳位（`DAE.x(vr1) = min(max(...))`），
    并用钳位后的值去算 `vf` 的导数；
  * Type 1：PSAT 的硬限幅作用在**代数输出 `vr`** 上（pypss 已实现），
    并没有对内部状态 `vr1` 冻结导数——旧代码对所有类型都冻结，是错的；
  * Type 3：PSAT 用 `fm_windup(vf, vrmax, vrmin)`，限的是 `vf`，
    旧代码同样错误地冻结 `vr1`。

本文件锁住 Type 1/2/3 与六阶 Type 2 的行为。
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
from pypss.timesim import simulate
from pypss.two_axis import AVR, TwoAxisMachine, TwoAxisSystem

D = ROOT / "data"


def _build(machines_file, avr_specs):
    case = json.loads((D / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((D / machines_file).read_text(encoding="utf-8"))
    machs = [TwoAxisMachine(**m) for m in raw["machines"]]
    avrs = [AVR(**a) for a in avr_specs]
    return TwoAxisSystem(pypss.Network(case), machs, freq=50.0, avr=avrs)


def _base_avr():
    return json.loads((D / "wscc9_avr.json").read_text(encoding="utf-8"))["avr"]


class TestAvrType2Limiter(unittest.TestCase):
    def setUp(self):
        self.ss = _build("wscc9_fourth.json", _base_avr())
        self.k = 0
        self.av = self.ss.avr[self.ss.machines[self.k].bus]

    def _x_above_max(self):
        x = self.ss.x0.copy()
        x[self.ss.i_vr1[self.k]] = self.av.vrmax + 0.5
        # 把 vm 拉低，让励磁继续往正方向推（否则自然导数是负的，不会触发冻结）
        x[self.ss.i_vm[self.k]] = -50.0
        return x

    def test_derivative_frozen_above_max(self):
        x = self._x_above_max()
        dx = self.ss.rhs(x)
        self.assertEqual(dx[self.ss.i_vr1[self.k]], 0.0)

    def test_vf_uses_clamped_vr1(self):
        x = self._x_above_max()
        dx = self.ss.rhs(x)
        vf = x[self.ss.i_vf[self.k]]
        se = self.av.A * np.exp(self.av.B * abs(vf))
        expect = (self.av.vrmax - self.av.Ke * vf - se * vf) / self.av.Te
        self.assertAlmostEqual(dx[self.ss.i_vf[self.k]], expect, places=10)

    def test_enforce_state_limits_clamps(self):
        x = self._x_above_max()
        y = self.ss.enforce_state_limits(x)
        self.assertEqual(y[self.ss.i_vr1[self.k]], self.av.vrmax)
        # 其它状态不动
        mask = np.ones_like(x, dtype=bool)
        mask[self.ss.i_vr1[self.k]] = False
        np.testing.assert_allclose(y[mask], x[mask])

    def test_simulation_stays_within_limits(self):
        dx0 = np.zeros(self.ss.n_states)
        dx0[self.ss.i_vr1[self.k]] = 1.0     # 故意推过上限
        t, X = simulate(self.ss, dx0=dx0, t_end=0.02, dt=1e-3)
        self.assertLessEqual(float(np.max(X[1:, self.ss.i_vr1[self.k]])),
                             self.av.vrmax + 1e-9)


class TestAvrType1Limiter(unittest.TestCase):
    """Type 1 的硬限幅在输出 vr 上，内部状态 vr1 不应被冻结。"""

    def setUp(self):
        spec = [dict(bus=b, type=1, m0=20, T1=0.2, T2=0.1, T3=0.3, T4=0.1,
                     Te=0.314, Tr=0.001, A=0.0039, B=1.555) for b in (1, 2, 3)]
        self.ss = _build("wscc9_fourth.json", spec)

    def test_internal_state_not_frozen(self):
        k = 0
        x = self.ss.x0.copy()
        x[self.ss.i_vr1[k]] = 99.0           # 远超 vrmax
        dx = self.ss.rhs(x)
        self.assertNotEqual(dx[self.ss.i_vr1[k]], 0.0)


class TestAvrType3Limiter(unittest.TestCase):
    """Type 3 的 anti-windup 限的是 vf，不是 vr3。"""

    def setUp(self):
        base = _build("wscc9_fourth.json", [])
        vf0 = [float(v) for v in base.vf0]
        vm0 = [float(v) for v in base.vm0]
        spec = [dict(bus=b, type=3, Kr=20, T2r=0.1, T1r=0.3, vf0=vf0[b - 1],
                     v0=vm0[b - 1], Te=0.314, Tr=0.001, A=0.0039, B=1.555)
                for b in (1, 2, 3)]
        self.ss = _build("wscc9_fourth.json", spec)

    def test_vf_frozen_above_max(self):
        k = 0
        av = self.ss.avr[self.ss.machines[k].bus]
        x = self.ss.x0.copy()
        x[self.ss.i_vf[k]] = av.vrmax + 0.5
        x[self.ss.i_vm[k]] = -50.0     # 让 vf 的导数继续为正
        dx = self.ss.rhs(x)
        self.assertEqual(dx[self.ss.i_vf[k]], 0.0)

    def test_vr3_not_frozen(self):
        k = 0
        x = self.ss.x0.copy()
        x[self.ss.i_vr1[k]] = 99.0
        dx = self.ss.rhs(x)
        self.assertNotEqual(dx[self.ss.i_vr1[k]], 0.0)

    def test_enforce_state_limits_clamps_vf(self):
        k = 0
        av = self.ss.avr[self.ss.machines[k].bus]
        x = self.ss.x0.copy()
        x[self.ss.i_vf[k]] = av.vrmax + 0.5
        y = self.ss.enforce_state_limits(x)
        self.assertEqual(y[self.ss.i_vf[k]], av.vrmax)


class TestSixthOrderLimiter(unittest.TestCase):
    def setUp(self):
        case = json.loads((D / "wscc9.json").read_text(encoding="utf-8"))
        raw = json.loads((D / "wscc9_sixth.json").read_text(encoding="utf-8"))
        self.ss = SixthOrderSystem(
            pypss.Network(case),
            [SixthOrderMachine(**m) for m in raw["machines"]],
            freq=50.0,
            avr=[AVR(bus=b, Ka=20, Ta=0.2, Kf=0.063, Tf=0.35, Ke=0.01,
                     Te=0.314, Tr=0.001, A=0.0039, B=1.555) for b in (1, 2, 3)])

    def test_freeze_and_clamp(self):
        k = 0
        av = self.ss.avr[self.ss.machines[k].bus]
        x = self.ss.x0.copy()
        x[self.ss.i_vr1[k]] = av.vrmax + 0.5
        x[self.ss.i_vm[k]] = -50.0     # 让 vr1 的导数继续为正
        dx = self.ss.rhs(x)
        self.assertEqual(dx[self.ss.i_vr1[k]], 0.0)
        y = self.ss.enforce_state_limits(x)
        self.assertEqual(y[self.ss.i_vr1[k]], av.vrmax)


if __name__ == "__main__":
    unittest.main(verbosity=2)
