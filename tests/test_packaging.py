"""打包元数据的冒烟测试。"""
import sys
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss import cases


class TestPackaging(unittest.TestCase):
    def test_pyproject_parses_and_version_matches(self):
        meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(meta["project"]["name"], "pypss")
        self.assertEqual(meta["project"]["version"], pypss.__version__)

    def test_data_dir_found(self):
        self.assertTrue(cases.DATA_DIR.is_dir())
        self.assertTrue((cases.DATA_DIR / "case9.json").is_file())

    def test_entry_point(self):
        meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(meta["project"]["scripts"]["pypss"], "pypss.cli:main")

    def test_top_level_exports(self):
        for name in ("TwoAxisSystem", "continuation", "simulate_events",
                     "critical_clearing_time", "fault_current"):
            self.assertTrue(hasattr(pypss, name), f"pypss 缺少 {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
