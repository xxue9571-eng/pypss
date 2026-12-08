"""`python -m pypss ssa` 的控制器接线回归测试。

曾经 `--model sixth --controllers ...` 会被静默忽略：`cli.cmd_ssa` 构造
`SixthOrderSystem` 时没把 avr/tg/pss 传进去，结果仍然是 18 个状态，
而 README 里“六阶 + AVR + 调速 + PSS = 41 状态”只有直接调库才能复现。

同时锁住 `SixthOrderSystem.summary()` 的状态数：它原先硬编码 6*m，
带控制器时会把 41 个状态印成 18 个。
"""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss.cli import main
from pypss.sixth_order import SixthOrderMachine, SixthOrderSystem
from pypss.two_axis import AVR, PSS, TG

CTL = ROOT / "data" / "wscc9_pss.json"
MACH6 = ROOT / "data" / "wscc9_sixth.json"


def _run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = main(argv)
    return code, buf.getvalue()


class TestSsaSixthControllers(unittest.TestCase):
    def test_sixth_cli_uses_controllers(self):
        code, out = _run([
            "ssa", "wscc9", "--model", "sixth",
            "--machines", str(MACH6), "--controllers", str(CTL),
        ])
        self.assertEqual(code, 0, out)
        self.assertIn("41 个状态", out)

    def test_sixth_without_controllers_still_18(self):
        code, out = _run([
            "ssa", "wscc9", "--model", "sixth", "--machines", str(MACH6),
        ])
        # 无控制器时 WSCC9 本身有一个正实部模，退出码 1 是预期行为
        self.assertIn(code, (0, 1))
        self.assertIn("18 个状态", out)

    def test_fourth_cli_uses_controllers(self):
        code, out = _run([
            "ssa", "wscc9", "--model", "fourth",
            "--machines", str(ROOT / "data" / "wscc9_fourth.json"),
            "--controllers", str(CTL),
        ])
        self.assertEqual(code, 0, out)
        self.assertIn("35 个状态", out)


class TestThirdModelFrequency(unittest.TestCase):
    def test_third_uses_machine_file_frequency(self):
        # case9_machines.json 里 freq=60，旧实现把三阶模型写死 50 Hz
        code, out = _run(["ssa", "case9", "--model", "third"])
        self.assertIn("f0=60 Hz", out)


class TestSixthSummary(unittest.TestCase):
    def test_summary_reports_real_state_count(self):
        case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
        raw = json.loads(MACH6.read_text(encoding="utf-8"))
        cfg = json.loads(CTL.read_text(encoding="utf-8"))
        ss = SixthOrderSystem(
            pypss.Network(case),
            [SixthOrderMachine(**m) for m in raw["machines"]],
            freq=50.0,
            avr=[AVR(**a) for a in cfg["avr"]],
            tg=[TG(**g) for g in cfg["tg"]],
            pss=[PSS(**s) for s in cfg["pss"]],
        )
        self.assertEqual(ss.n_states, 41)
        self.assertIn("41 个状态", ss.summary().splitlines()[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
