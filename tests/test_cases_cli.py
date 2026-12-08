"""`pypss cases` / `cases.available()` 的回归测试。

data/ 下除了 6 个标准算例，还放着机组参数和控制器配置 JSON。早期
`available()` 直接把 data/*.json 全部列出来，导致：

    python -m pypss cases
    ...
    [算例错误] 找不到算例 'case9_machines'

而这是 README 快速开始的第一条命令。本文件钉住两件事：
  1. `available()` 只返回真正的算例，每个都能 `load`；
  2. `python -m pypss cases` 返回 0，不再中途报错。
"""
import contextlib
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss import cases
from pypss.cli import main


class TestAvailableCases(unittest.TestCase):
    def test_every_listed_name_loads(self):
        names = cases.available()
        self.assertGreaterEqual(len(names), 6)
        for name in names:
            net = pypss.Network(cases.load(name))
            self.assertGreater(net.n, 0, name)
            self.assertGreater(len(net.branches), 0, name)

    def test_parameter_files_are_not_cases(self):
        names = set(cases.available())
        for junk in ("case9_machines", "wscc9_avr", "wscc9_pss",
                     "wscc9_fourth", "wscc9_sixth", "wscc9_tg"):
            self.assertNotIn(junk, names)

    def test_cli_cases_command_succeeds(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(main(["cases"]), 0)
        self.assertIn("case14", buf.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
