"""新增 CLI 子命令的冒烟测试：cpf / sc / timesim / cct。"""
import contextlib
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pypss.cli import main

MACH = str(ROOT / "data" / "wscc9_fourth.json")


def run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = main(argv)
    return code, buf.getvalue()


class TestCliExtras(unittest.TestCase):
    def test_cpf(self):
        code, out = run(["cpf", "case9", "--max-points", "80"])
        self.assertEqual(code, 0, out)
        self.assertIn("λ_max", out)

    def test_sc_single_bus(self):
        code, out = run(["sc", "case9", "--bus", "5"])
        self.assertEqual(code, 0, out)
        self.assertIn("|I_f|", out)
        self.assertIn("母线 5", out)

    def test_sc_scan(self):
        code, out = run(["sc", "case9", "--top", "3"])
        self.assertEqual(code, 0, out)
        self.assertIn("|I_f| pu", out)

    def test_timesim_fault(self):
        code, out = run([
            "timesim", "wscc9", "--machines", MACH,
            "--fault-bus", "5", "--clear", "0.1",
            "--t-end", "0.2", "--dt", "2e-3",
        ])
        self.assertEqual(code, 0, out)
        self.assertIn("时域", out)
        self.assertIn("收敛=是", out)

    def test_timesim_small_perturbation(self):
        code, out = run([
            "timesim", "wscc9", "--machines", MACH,
            "--t-end", "0.01", "--dt", "2e-3",
        ])
        self.assertEqual(code, 0, out)
        self.assertIn("收敛=是", out)

    def test_timesim_inductive_fault_with_load_switch(self):
        code, out = run([
            "timesim", "wscc9", "--machines", MACH,
            "--fault-bus", "5", "--yfault=-10j",
            "--v-switch", "0.7", "--t-end", "0.02", "--dt", "1e-3",
            "--integrator", "rk4",
        ])
        self.assertIn("时域", out)
        self.assertIn(code, (0, 1), out)

    def test_cct(self):
        code, out = run([
            "cct", "wscc9", "--machines", MACH,
            "--fault-bus", "5", "--yfault", "100",
            "--t-end", "0.8", "--dt", "1e-2",
        ])
        self.assertEqual(code, 0, out)
        self.assertIn("CCT", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
