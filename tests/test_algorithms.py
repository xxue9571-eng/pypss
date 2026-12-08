"""算法一致性：快速解耦（FD）必须收敛到与牛顿法（NR）相同的解。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pypss
from pypss.powerflow import PFOptions, fast_decoupled, newton_raphson


class TestFastDecoupled(unittest.TestCase):
    def _compare(self, name):
        net_nr = pypss.load(name)
        nr = newton_raphson(net_nr, PFOptions(algorithm="nr", tol=1e-10))
        self.assertTrue(nr.converged, f"{name} NR 未收敛")

        net_fd = pypss.load(name)
        fd = fast_decoupled(net_fd, PFOptions(algorithm="fd", tol=1e-9, max_iter=60))
        self.assertTrue(fd.converged, f"{name} FD 未收敛")

        for k in range(net_nr.n):
            self.assertAlmostEqual(fd.vm[k], nr.vm[k], delta=1e-6,
                                   msg=f"{name} 母线 {net_nr.buses[k].i} 电压")
            self.assertAlmostEqual(fd.va[k] * 180 / 3.141592653589793,
                                   nr.va[k] * 180 / 3.141592653589793,
                                   delta=1e-4, msg=f"{name} 母线 {net_nr.buses[k].i} 相角")
        self.assertAlmostEqual(fd.total_loss_mw, nr.total_loss_mw, delta=1e-3)

    def test_case14(self):
        self._compare("case14")

    def test_case39(self):
        self._compare("case39")

    def test_case118(self):
        self._compare("case118")


if __name__ == "__main__":
    unittest.main(verbosity=2)
