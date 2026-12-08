"""六阶 / 8 阶的解析状态矩阵：与数值差分逐元素比对。

六阶现在覆盖机组 + 网络 + AVR/调速/PSS（Type 2）；8 阶覆盖完整磁链模型。
数值差分本身受电压求解容差影响（尤其 8 阶的 rad≈314 项），所以：
  - 六阶按绝对误差 1e-5 卡；
  - 8 阶按相对误差 2e-4 卡（实测最大 5e-5）。
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss.eighth_order import EightOrderMachine, EightOrderSystem
from pypss.sixth_order import SixthOrderMachine, SixthOrderSystem
from pypss.two_axis import AVR, PSS, TG

D = ROOT / "data"


def _case():
    return json.loads((D / "wscc9.json").read_text(encoding="utf-8"))


def _sixth(**kw):
    raw = json.loads((D / "wscc9_sixth.json").read_text(encoding="utf-8"))
    return SixthOrderSystem(pypss.Network(_case()),
                            [SixthOrderMachine(**m) for m in raw["machines"]],
                            freq=50.0, **kw)


def _eighth():
    raw = json.loads((D / "wscc9_sixth.json").read_text(encoding="utf-8"))
    return EightOrderSystem(pypss.Network(_case()),
                            [EightOrderMachine(**m) for m in raw["machines"]],
                            freq=50.0)


class TestSixthAnalyticMatrix(unittest.TestCase):
    def _check(self, **kw):
        ss = _sixth(**kw)
        A_ana = ss._state_matrix_analytic(ss.x0)
        A_num = ss._jacobian(ss.x0)
        self.assertLess(float(np.max(np.abs(A_ana - A_num))), 1e-5)

    def test_machine_only(self):
        self._check()

    def test_with_avr(self):
        cfg = json.loads((D / "wscc9_avr.json").read_text(encoding="utf-8"))
        self._check(avr=[AVR(**a) for a in cfg["avr"]])

    def test_with_all_controllers(self):
        cfg = json.loads((D / "wscc9_pss.json").read_text(encoding="utf-8"))
        self._check(avr=[AVR(**a) for a in cfg["avr"]],
                    tg=[TG(**g) for g in cfg["tg"]],
                    pss=[PSS(**s) for s in cfg["pss"]])


class TestEighthAnalyticMatrix(unittest.TestCase):
    def test_matches_numeric(self):
        ss = _eighth()
        A_ana = ss._state_matrix_analytic(ss.x0)
        A_num = ss._jacobian(ss.x0)
        scale = np.maximum(1.0, np.maximum(np.abs(A_ana), np.abs(A_num)))
        rel = float(np.max(np.abs(A_ana - A_num) / scale))
        self.assertLess(rel, 2e-4, f"最大相对误差 {rel:.2e}")

    def test_eigenvalues_consistent(self):
        ss = _eighth()
        ea = np.sort_complex(np.linalg.eigvals(ss._state_matrix_analytic(ss.x0)))
        en = np.sort_complex(np.linalg.eigvals(ss._jacobian(ss.x0)))
        self.assertLess(float(np.max(np.abs(ea - en))), 1e-2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
