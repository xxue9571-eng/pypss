"""解析雅可比 vs 数值差分：逐块、逐元素验证。

只要有一项对不上就说明手推有错，这里是唯一的把关点。
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pypss
from pypss.analytic import injection_partials, network_jacobian


class TestNetworkJacobian(unittest.TestCase):
    def test_matches_finite_difference(self):
        net = pypss.load("case9")
        pf = pypss.solve(net)
        Y = np.array(net.ybus)
        v = np.array(pf.vm)
        th = np.array(pf.va)
        dP_dth, dP_dv, dQ_dth, dQ_dv = network_jacobian(Y, v, th)

        def pq(v, th):
            V = v * np.exp(1j * th)
            S = V * np.conj(Y @ V)
            return S.real, S.imag

        h = 1e-7
        for j in range(len(v)):
            th1, th2 = th.copy(), th.copy()
            th1[j] += h
            th2[j] -= h
            p1, q1 = pq(v, th1)
            p2, q2 = pq(v, th2)
            self.assertLess(np.abs(dP_dth[:, j] - (p1 - p2) / (2 * h)).max(), 1e-5,
                            f"P/θ 第 {j} 列")
            self.assertLess(np.abs(dQ_dth[:, j] - (q1 - q2) / (2 * h)).max(), 1e-5,
                            f"Q/θ 第 {j} 列")
            v1, v2 = v.copy(), v.copy()
            v1[j] += h
            v2[j] -= h
            p1, q1 = pq(v1, th)
            p2, q2 = pq(v2, th)
            self.assertLess(np.abs(dP_dv[:, j] - (p1 - p2) / (2 * h)).max(), 1e-5,
                            f"P/v 第 {j} 列")
            self.assertLess(np.abs(dQ_dv[:, j] - (q1 - q2) / (2 * h)).max(), 1e-5,
                            f"Q/v 第 {j} 列")


class TestInjectionPartials(unittest.TestCase):
    def test_matches_finite_difference(self):
        from pypss.two_axis import TwoAxisMachine

        mac = TwoAxisMachine(bus=1, H=5.0, Xd=0.9, Xq=1.2, Xd_prime=0.25,
                             Xq_prime=0.35, Td0=5.0, Tq0=0.5)
        delta, eq, ed, vb, thb = 0.35, 0.95, 0.12, 1.02, 0.10
        part = injection_partials(mac, delta, eq, ed, vb, thb)

        def calc(delta, eq, ed, vb, thb):
            K = 1.0 / (mac.Ra ** 2 + mac.Xd_prime * mac.Xq_prime)
            c1, c2, c3 = mac.Ra * K, mac.Xd_prime * K, mac.Xq_prime * K
            phi = delta - thb
            ss, cc = np.sin(phi), np.cos(phi)
            i_d = -vb * (c1 * ss + c3 * cc) + c1 * ed + c3 * eq
            i_q = vb * (c2 * ss - c1 * cc) - c2 * ed + c1 * eq
            return i_d, i_q, vb * (i_d * ss + i_q * cc), vb * (i_d * cc - i_q * ss)

        h = 1e-7
        for name, idx in (("phi", 0), ("eq", 1), ("ed", 2), ("v", 3)):
            a1 = [delta, eq, ed, vb, thb]
            a2 = [delta, eq, ed, vb, thb]
            a1[idx] += h
            a2[idx] -= h
            r1 = calc(*a1)
            r2 = calc(*a2)
            for k, key in enumerate(("id", "iq", "p", "q")):
                fd = (r1[k] - r2[k]) / (2 * h)
                an = part[key + "_" + name]
                self.assertLess(abs(fd - an), 1e-6,
                                f"{key}/{name}: 解析 {an:.8f} vs 差分 {fd:.8f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
