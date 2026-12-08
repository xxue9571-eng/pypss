"""全算例交叉验证：case9/14/30/39/57/118 逐个与 PYPOWER 对齐。

这是 P0 最硬的一道关：同一个数据，两套独立实现，结果必须一致。
"""
import contextlib
import io as _io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pypss
from pypss.powerflow import PFOptions, solve

TOL_VM = 1e-6
TOL_VA = 1e-5
TOL_MW = 1e-2


def _pypower_run(name):
    import pypower.api as ppa
    fn = getattr(ppa, name, None)
    if fn is None:
        return None
    sink = _io.StringIO()
    with contextlib.redirect_stdout(sink):
        results, success = ppa.runpf(fn())
    return results, bool(success)


class TestAllCases(unittest.TestCase):
    def _check(self, name):
        try:
            import pypower  # noqa: F401
        except ImportError:
            self.skipTest("未安装 pypower")

        ref = _pypower_run(name)
        if ref is None:
            self.skipTest(f"PYPOWER 里没有 {name}")
        results, success = ref
        self.assertTrue(success)

        net = pypss.load(name)
        res = solve(net, PFOptions(algorithm="nr", tol=1e-10))
        self.assertTrue(res.converged, f"{name} 未收敛")

        bus_ref = {int(r[0]): (r[7], r[8]) for r in results["bus"]}
        for k, bus in enumerate(net.buses):
            vm_ref, va_ref = bus_ref[bus.i]
            self.assertAlmostEqual(res.vm[k], vm_ref, delta=TOL_VM,
                                   msg=f"{name} 母线 {bus.i} 电压")
            self.assertAlmostEqual(res.va[k] * 180 / 3.141592653589793, va_ref,
                                   delta=TOL_VA, msg=f"{name} 母线 {bus.i} 相角")

        loss_ref = float(results["branch"][:, 13].sum() + results["branch"][:, 15].sum())
        self.assertAlmostEqual(res.total_loss_mw, loss_ref, delta=TOL_MW * 10)

    def test_case9(self):
        self._check("case9")

    def test_case14(self):
        self._check("case14")

    def test_case30(self):
        self._check("case30")

    def test_case39(self):
        self._check("case39")

    def test_case57(self):
        self._check("case57")

    def test_case118(self):
        self._check("case118")


if __name__ == "__main__":
    unittest.main(verbosity=2)
