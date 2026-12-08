"""解析状态矩阵 vs 数值差分状态矩阵：逐元素比对。

只要有一处推错，这里立刻暴露。比对不通过就说明解析版不能用。
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss.two_axis import TwoAxisMachine, TwoAxisSystem


def build_wscc9(controllers=False):
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
    net = pypss.Network(case)
    machines = [TwoAxisMachine(**m) for m in raw["machines"]]
    if not controllers:
        return TwoAxisSystem(net, machines, freq=50.0)
    from pypss.two_axis import AVR, PSS, TG
    cfg = json.loads((ROOT / "data" / "wscc9_pss.json").read_text(encoding="utf-8"))
    return TwoAxisSystem(net, machines, freq=50.0,
                         avr=[AVR(**a) for a in cfg["avr"]],
                         tg=[TG(**g) for g in cfg["tg"]],
                         pss=[PSS(**s) for s in cfg["pss"]])


class TestAnalyticStateMatrix(unittest.TestCase):
    def test_machine_only_matches_numeric(self):
        ss = build_wscc9(controllers=False)
        A_num = ss._state_matrix()
        A_ana = ss._state_matrix_analytic()
        diff = np.abs(A_num - A_ana)
        self.assertLess(diff.max(), 1e-5,
                        f"解析与差分差异 {diff.max():.2e}，位置 {np.unravel_index(np.argmax(diff), diff.shape)}")

    def test_eigenvalues_identical(self):
        ss = build_wscc9(controllers=False)
        ev_num = [complex(z) for z in np.linalg.eigvals(ss._state_matrix())]
        ev_ana = [complex(z) for z in np.linalg.eigvals(ss._state_matrix_analytic())]
        used = [False] * len(ev_num)
        for a in ev_ana:
            best, bd = -1, 1e9
            for i, b in enumerate(ev_num):
                if used[i]:
                    continue
                d = abs(a - b)
                if d < bd:
                    bd, best = d, i
            used[best] = True
            self.assertLess(bd, 1e-5)

    def test_single_machine(self):
        net = pypss.load("case14")
        macs = [TwoAxisMachine(bus=2, H=5.0, Xd=0.9, Xq=1.2, Xd_prime=0.25,
                               Xq_prime=0.35, Td0=5.0, Tq0=0.5)]
        ss = TwoAxisSystem(net, macs, freq=50.0)
        A_num = ss._state_matrix()
        A_ana = ss._state_matrix_analytic()
        self.assertLess(np.abs(A_num - A_ana).max(), 1e-5)

    def test_with_controllers_matches_numeric(self):
        """带 AVR + 调速器 + PSS 时，解析矩阵也必须与差分一致。"""
        ss = build_wscc9(controllers=True)
        A_num = ss._state_matrix_numeric_safe()
        A_ana = ss._state_matrix_analytic()
        diff = np.abs(A_num - A_ana)
        self.assertLess(diff.max(), 1e-5,
                        f"差异 {diff.max():.2e}，位置 {np.unravel_index(np.argmax(diff), diff.shape)}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
