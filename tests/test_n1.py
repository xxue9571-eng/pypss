"""N-1 扫描的合理性测试。"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pypss
from pypss.analysis import n1_scan
from pypss.powerflow import PFOptions


class TestN1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = pypss.load("case9")
        cls.rows = n1_scan(cls.net, PFOptions(algorithm="nr", tol=1e-10))

    def test_covers_all_branches(self):
        self.assertEqual(len(self.rows), len(self.net.branches))

    def test_sorted_by_severity(self):
        sev = [r.severity for r in self.rows]
        self.assertEqual(sev, sorted(sev, reverse=True))

    def test_original_network_untouched(self):
        """扫描是“克隆-修改-求解”，不能污染原网络。"""
        self.assertTrue(all(b.in_service for b in self.net.branches))
        base = pypss.solve(self.net.clone())
        self.assertTrue(base.converged)
        self.assertAlmostEqual(base.total_loss_mw, 4.9556, delta=0.01)

    def test_serializable(self):
        data = {"count": len(self.rows), "rows": [r.as_dict() for r in self.rows]}
        json.dumps(data)
        for row in data["rows"]:
            self.assertIn("severity", row)
            self.assertIn("solved", row)

    def test_radial_outage_is_islanded_or_solved(self):
        """case9 是环网，断一条不该立刻成孤岛；但任何条目都必须给出结论。"""
        for r in self.rows:
            self.assertTrue(r.solved or r.note, f"支路 {r.f}-{r.t} 没有结论")


if __name__ == "__main__":
    unittest.main(verbosity=2)
