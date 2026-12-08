"""支路级交叉验证：case14 的每条支路两端 P/Q 与 PYPOWER 对齐。

test_all_cases 校验母线电压和损耗；这个文件补上支路潮流的逐条比对，
因为支路潮流错了但母线电压对的情况是存在的（变压器变比、充电电纳都在这层）。
"""
import contextlib
import io as _io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pypss
from pypss.powerflow import PFOptions, solve

TOL_MW = 1e-2


class TestBranchFlows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import pypower.api as ppa
        except ImportError:
            raise unittest.SkipTest("未安装 pypower")
        with contextlib.redirect_stdout(_io.StringIO()):
            results, success = ppa.runpf(ppa.case14())
        if not success:
            raise RuntimeError("PYPOWER 未收敛")
        cls.ref = {(int(r[0]), int(r[1])): (r[13], r[14], r[15], r[16])
                   for r in results["branch"]}
        cls.net = pypss.load("case14")
        cls.res = solve(cls.net, PFOptions(algorithm="nr", tol=1e-10))

    def test_all_branches(self):
        for br, (f, t, pf, qf, pt, qt) in zip(self.net.branches, self.res.branch_flows):
            ref = self.ref.get((f, t))
            if ref is None:
                rev = self.ref[(t, f)]
                rt, rqt, rf, rq = rev
            else:
                rf, rq, rt, rqt = ref
            base = self.net.baseMVA
            self.assertAlmostEqual(pf * base, rf, delta=TOL_MW, msg=f"{f}-{t} P_from")
            self.assertAlmostEqual(qf * base, rq, delta=TOL_MW, msg=f"{f}-{t} Q_from")
            self.assertAlmostEqual(pt * base, rt, delta=TOL_MW, msg=f"{f}-{t} P_to")
            self.assertAlmostEqual(qt * base, rqt, delta=TOL_MW, msg=f"{f}-{t} Q_to")

    def test_loading_percent_sane(self):
        for br, pct in zip(self.net.branches, self.res.loading_percent):
            if br.rate_a > 0:
                self.assertGreaterEqual(pct, 0.0)
                self.assertLess(pct, 500.0, f"支路 {br.f}-{br.t} 负载率异常")


if __name__ == "__main__":
    unittest.main(verbosity=2)
