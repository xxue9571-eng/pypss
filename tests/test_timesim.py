"""时域仿真的验证。

核心判据：**小扰动下，非线性仿真的轨迹必须收敛到线性化响应**。
这把"特征值分析"和"时域积分"两条独立的路对上了——
特征值算错了，时域对不上；积分器写错了，也对不上。
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss.timesim import (
    _trapz_step,
    linear_response,
    oscillation_metrics,
    simulate,
    simulate_events,
)
from pypss.two_axis import AVR, TwoAxisMachine, TwoAxisSystem


def build_wscc9(avr=False):
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
    net = pypss.Network(case)
    machines = [TwoAxisMachine(**m) for m in raw["machines"]]
    if avr:
        araw = json.loads((ROOT / "data" / "wscc9_avr.json").read_text(encoding="utf-8"))
        avrs = [AVR(**a) for a in araw["avr"]]
        return TwoAxisSystem(net, machines, freq=50.0, avr=avrs)
    return TwoAxisSystem(net, machines, freq=50.0)


class TestTimeSimulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = build_wscc9()

    def test_nonlinear_matches_linear_for_small_perturbation(self):
        """1e-6 的初始扰动：非线性轨迹应与 exp(At)·dx0 吻合到 1e-6 相对量级。"""
        dx0 = np.zeros(self.ss.n_states)
        dx0[self.ss.i_delta[0]] = 1e-6
        t, X = simulate(self.ss, dx0=dx0, t_end=0.3, dt=5e-4)
        dX = X - self.ss.x0
        lin = linear_response(self.ss, dx0, t)
        err = np.abs(dX - lin)
        scale = max(np.abs(lin).max(), 1e-12)
        self.assertLess(err.max() / scale, 1e-4,
                        f"非线性与线性化偏差过大：{err.max():.3e} / {scale:.3e}")

    def test_equilibrium_is_stationary(self):
        """不加扰动时，平衡点必须静止不动。"""
        t, X = simulate(self.ss, dx0=None, t_end=0.2, dt=1e-3)
        drift = np.abs(X - self.ss.x0).max()
        self.assertLess(drift, 1e-6, f"平衡点漂移 {drift:.2e}")

    def test_oscillation_frequency_matches_eigenvalue(self):
        """时域量出的振荡频率应接近特征值给出的频率。"""
        ev = [complex(z) for z in self.ss.eigenvalues()]
        osc = sorted([z for z in ev if z.imag > 1e-3], key=lambda z: abs(z.imag))
        expect = abs(osc[0].imag) / (2 * np.pi)

        dx0 = np.zeros(self.ss.n_states)
        dx0[self.ss.i_delta[1]] = 1e-4
        t, X = simulate(self.ss, dx0=dx0, t_end=2.0, dt=2e-3)
        metrics = oscillation_metrics(t, X[:, self.ss.i_omega[1]] - self.ss.x0[self.ss.i_omega[1]])
        self.assertAlmostEqual(metrics["freq_hz"], expect, delta=0.15,
                               msg=f"时域 {metrics['freq_hz']:.3f} Hz vs 特征值 {expect:.3f} Hz")

    def test_with_avr_also_consistent(self):
        ss = build_wscc9(avr=True)
        dx0 = np.zeros(ss.n_states)
        dx0[ss.i_vf[0]] = 1e-5
        t, X = simulate(ss, dx0=dx0, t_end=0.1, dt=2e-4)
        dX = X - ss.x0
        lin = linear_response(ss, dx0, t)
        err = np.abs(dX - lin).max()
        scale = max(np.abs(lin).max(), 1e-12)
        self.assertLess(err / scale, 1e-3, f"带励磁时偏差过大：{err:.3e}")


class TestEventDivergenceShape(unittest.TestCase):
    """发散返回的 (t, X) 必须仍然一一对应，且不能含全 0 的假行。"""

    def test_diverged_arrays_stay_aligned(self):
        ss = build_wscc9()
        t, X, marks, info = simulate_events(
            ss, [(0.01, lambda s: s.apply_fault(5, 1e6))],
            t_end=0.05, dt=1e-3)
        self.assertFalse(info["converged"])
        self.assertEqual(len(t), len(X))
        self.assertAlmostEqual(float(t[-1]), float(info["t_diverged"]), places=12)
        self.assertFalse(np.allclose(X[-1], 0.0), "返回了未赋值的全 0 末行")


class TestTrapezoidalIntegrator(unittest.TestCase):
    """隐式梯形法：A-stable，用来对付 AVR 的 1e-3 级快时间常数。"""

    def test_trapz_matches_rk4_on_smooth_case(self):
        ss = build_wscc9()
        dx0 = np.zeros(ss.n_states)
        dx0[ss.i_delta[0]] = 1e-6
        t, X_rk = simulate(ss, dx0=dx0, t_end=0.02, dt=1e-4)
        _t, X_tr = simulate(ss, dx0=dx0, t_end=0.02, dt=1e-4, integrator="trapz")
        scale = max(float(np.max(np.abs(X_rk - ss.x0))), 1e-15)
        # 梯形法是二阶、RK4 是四阶；dt=1e-4 下 1e-4 的相对差就是离散误差
        self.assertLess(float(np.max(np.abs(X_rk - X_tr))) / scale, 1e-4)

    def test_trapz_stable_on_stiff_avr(self):
        """Tr=2e-4 时 RK4 在 dt=1e-3 下会发散，梯形法必须仍然有界。"""
        case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
        raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
        ss = TwoAxisSystem(
            pypss.Network(case),
            [TwoAxisMachine(**m) for m in raw["machines"]],
            freq=50.0,
            avr=[AVR(bus=b, Ka=20, Ta=0.2, Kf=0.063, Tf=0.35, Ke=0.01,
                     Te=0.314, Tr=2e-4, A=0.0039, B=1.555) for b in (1, 2, 3)])
        dx0 = np.zeros(ss.n_states)
        dx0[ss.i_vf[0]] = 1e-3
        _t, X_tr = simulate(ss, dx0=dx0, t_end=0.01, dt=1e-3, integrator="trapz")
        self.assertTrue(np.all(np.isfinite(X_tr)))
        self.assertLess(float(np.max(np.abs(X_tr - ss.x0))), 0.5)

        _t, X_rk = simulate(ss, dx0=dx0, t_end=0.01, dt=1e-3, integrator="rk4")
        self.assertGreater(float(np.max(np.abs(X_rk))), 1e3,
                           "RK4 竟然没发散，这个刚性算例不够刚")

    def test_trapz_with_events(self):
        ss = build_wscc9()
        _t, X, marks, info = simulate_events(
            ss, [(0.005, lambda s: s.apply_fault(5, 10.0)),
                 (0.008, lambda s: s.clear_faults())],
            t_end=0.02, dt=5e-4, integrator="trapz")
        self.assertTrue(info["converged"], info.get("reason"))
        self.assertEqual(len(marks), 2)
        self.assertTrue(np.all(np.isfinite(X)))


class TestTrapezoidalConvergence(unittest.TestCase):
    def test_raises_when_not_converged(self):
        class Divergent:
            A = np.zeros((1, 1))

            def rhs(self, x):
                return -1e6 * x

        with self.assertRaises(RuntimeError):
            _trapz_step(Divergent(), np.array([1.0]), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
