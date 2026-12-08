"""大规模实测：case118（118 母线 / 54 台机）。

注意：这里没有 54 台机的真实动态参数，机组用统一的一组，
**结果不代表真实电网**。本文件只验证实现层面的性质：

  1. 能构造到 216 / 512 个状态不崩
  2. 解析雅可比与数值差分一致（抽若干列）
  3. 特征值个数正确、参与因子归一
  4. 时域积分与线性化响应一致（小扰动）
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss.timesim import linear_response, simulate
from pypss.two_axis import AVR, PSS, TG, TwoAxisMachine, TwoAxisSystem


def build(n_extra=0, damping=2.0):
    net = pypss.load("case118")
    ids = [g.bus for g in net.gens]
    machs = [TwoAxisMachine(bus=b, H=5.0, D=damping, Xd=2.0, Xq=1.9,
                            Xd_prime=0.30, Xq_prime=0.35, Td0=6.0, Tq0=0.5)
             for b in ids]
    # 这组 AVR 参数纯属占位：把限幅放到 ±99、饱和系数置零，避免 54 台
    # 合成机组的 vf0 把 AVR 顶到限幅（那会让潮流点不再是平衡点）。
    avrs = [AVR(bus=b, Ka=20, Ta=0.2, Kf=0.063, Tf=0.35, Ke=1.0, Te=0.314,
                Tr=0.01, A=0.0, B=0.0, vrmax=99.0, vrmin=-99.0)
            for b in ids] if n_extra else None
    tgs = [TG(bus=b, R=0.05, tmax=99, tmin=-99, T1=0.3, T2=0.1)
           for b in ids[:n_extra]] if n_extra else None
    psss = [PSS(bus=b, Kw=10, Tw=10, T1=0.1, T2=0.05, T3=0.1, T4=0.05)
            for b in ids[:n_extra]] if n_extra else None
    return TwoAxisSystem(net, machs, freq=50.0, avr=avrs, tg=tgs, pss=psss)


class TestLargeScale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = build(n_extra=0)

    def test_state_count(self):
        self.assertEqual(self.ss.n_states, 216)

    def test_analytic_matches_numeric_on_sample_columns(self):
        ss = self.ss
        x0, N = ss.x0, ss.n_states
        delta, _o, eq, ed, *_ = ss._split(x0)
        v, th = ss.solve_voltages(delta, eq, ed, ss._v_last, ss._th_last)
        A = ss.A
        h = 1e-6
        worst = 0.0
        for j in range(0, N, N // 10):
            xp, xm = x0.copy(), x0.copy()
            xp[j] += h
            xm[j] -= h
            dp, _o1, eqp, edp, *_ = ss._split(xp)
            dm, _o2, eqm, edm, *_ = ss._split(xm)
            vp, tp = ss.solve_voltages(dp, eqp, edp, v, th)
            vm_, tm_ = ss.solve_voltages(dm, eqm, edm, v, th)
            col = (ss._diff(xp, vp, tp) - ss._diff(xm, vm_, tm_)) / (2 * h)
            worst = max(worst, float(np.abs(col - A[:, j]).max()))
        self.assertLess(worst, 1e-6, f"解析 vs 差分最大差异 {worst:.2e}")

    def test_eigenvalue_count(self):
        self.assertEqual(len(self.ss.eigenvalues()), self.ss.n_states)

    def test_participation_normalized(self):
        for md in self.ss.modes()[:20]:
            self.assertAlmostEqual(sum(md["participation"]), 1.0, delta=1e-8)


class TestLargeScaleWithControllers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = build(n_extra=20)

    def test_state_count(self):
        # 216 机组 + 216 AVR + 20 调速 + 60 PSS = 512
        self.assertEqual(self.ss.n_states, 512)

    def test_analytic_matches_numeric_on_sample_columns(self):
        ss = self.ss
        x0, N = ss.x0, ss.n_states
        delta, _o, eq, ed, *_ = ss._split(x0)
        v, th = ss.solve_voltages(delta, eq, ed, ss._v_last, ss._th_last)
        A = ss.A
        h = 1e-6
        worst = 0.0
        for j in range(0, N, N // 4):
            xp, xm = x0.copy(), x0.copy()
            xp[j] += h
            xm[j] -= h
            dp, _o1, eqp, edp, *_ = ss._split(xp)
            dm, _o2, eqm, edm, *_ = ss._split(xm)
            vp, tp = ss.solve_voltages(dp, eqp, edp, v, th)
            vm_, tm_ = ss.solve_voltages(dm, eqm, edm, v, th)
            col = (ss._diff(xp, vp, tp) - ss._diff(xm, vm_, tm_)) / (2 * h)
            worst = max(worst, float(np.abs(col - A[:, j]).max()))
        self.assertLess(worst, 1e-6, f"解析 vs 差分最大差异 {worst:.2e}")


class TestLargeScaleTimeDomain(unittest.TestCase):
    def test_nonlinear_matches_linear(self):
        ss = build(n_extra=0, damping=8.0)
        dx0 = np.zeros(ss.n_states)
        dx0[ss.i_delta[2]] = 1e-8
        t, X = simulate(ss, dx0=dx0, t_end=0.004, dt=1e-4)
        lin = linear_response(ss, dx0, t)
        rel = np.abs((X - ss.x0) - lin).max() / max(np.abs(lin).max(), 1e-15)
        self.assertLess(rel, 1e-3, f"非线性 vs 线性化相对偏差 {rel:.2e}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
