"""机组 5.1 / 5.2 的**小信号特征值**对标 PSAT。

历史上这两个型号只锁了平衡点（见 test_model_v_equilibrium.py），特征值一直
对不上（5.1 约 2/15，5.2 0/15），README 里甚至怀疑过是 PSAT 的问题。

实际原因在 `TwoAxisSystem._state_matrix()` 的数值回退路径：它把 `_split()`
拿到的 e1q/e1d 直接传给了 `solve_voltages()`，而 5.1/5.2 的定子方程要用
e2q/e2d（`_stator_eq`/`_stator_ed`）。代数解错位 → DAE 雅可比不在 G=0 上
→ Schur 补出来的 A 全错。改用 `_stator_eq/_stator_ed` 后：

    5.1  15/15  最大绝对误差约 5e-5
    5.2  15/15  最大绝对误差约 5e-5

本文件把这两个结果钉住，防止回退。
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pypss
from pypss.two_axis import TwoAxisMachine, TwoAxisSystem

CTL = ROOT / "data" / "ctl"
TOL = 1e-4


def _build(order, machines_file):
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data" / machines_file).read_text(encoding="utf-8"))
    machs = []
    for m in raw["machines"]:
        d = dict(m)
        d["order"] = order
        machs.append(TwoAxisMachine(**d))
    return TwoAxisSystem(pypss.Network(case), machs, freq=50.0)


def _match(mine, ref):
    """一一配对后的最大绝对误差（贪心最近邻，与其它 PSAT 对标测试一致）。"""
    used = [False] * len(ref)
    worst = 0.0
    for a in mine:
        best, bd = -1, 1e9
        for i, b in enumerate(ref):
            if used[i]:
                continue
            dist = abs(a - b)
            if dist < bd:
                bd, best = dist, i
        used[best] = True
        worst = max(worst, bd)
    return worst


class TestModelV1Eigenvalues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = _build(5.1, "wscc9_fourth.json")
        cls.ref = [complex(a, b) for a, b in
                   np.loadtxt(CTL / "wscc9_51_eigs.txt", delimiter=" ")]

    def test_state_count(self):
        self.assertEqual(self.ss.n_states, 15)

    def test_eigenvalues_match_psat(self):
        mine = [complex(z) for z in self.ss.eigenvalues()]
        self.assertEqual(len(mine), len(self.ref))
        worst = _match(mine, self.ref)
        self.assertLess(worst, TOL, f"5.1 最大特征值误差 {worst:.2e}")


class TestModelV2Eigenvalues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = _build(5.2, "wscc9_sixth.json")
        cls.ref = [complex(a, b) for a, b in
                   np.loadtxt(CTL / "wscc9_52_eigs.txt", delimiter=" ")]

    def test_state_count(self):
        self.assertEqual(self.ss.n_states, 15)

    def test_eigenvalues_match_psat(self):
        mine = [complex(z) for z in self.ss.eigenvalues()]
        self.assertEqual(len(mine), len(self.ref))
        worst = _match(mine, self.ref)
        self.assertLess(worst, TOL, f"5.2 最大特征值误差 {worst:.2e}")


class TestBalanceJacobian5x(unittest.TestCase):
    """5.1/5.2 的定子常数与四阶不同，代数平衡雅可比必须按机型取 c1/c2/c3。"""

    def _check(self, order, machines_file):
        ss = _build(order, machines_file)
        x0 = ss.x0
        delta, _o, _eq, _ed, *_ = ss._split(x0)
        eq = ss._stator_eq(x0)
        ed = ss._stator_ed(x0)
        v, th = ss.solve_voltages(delta, eq, ed, ss._v_last, ss._th_last)
        J = ss._balance_jacobian(delta, eq, ed, v, th)

        ang, vol = ss._y_layout()
        na = len(ang)
        y0 = np.concatenate([th[ang], v[vol]])

        def res(y):
            vv, tt = ss._unpack_y(y)
            return ss._alg(x0, vv, tt)

        Jn = np.zeros((2 * na, len(y0)))
        h = 1e-7
        for j in range(len(y0)):
            d = np.zeros(len(y0))
            d[j] = h
            Jn[:, j] = (res(y0 + d) - res(y0 - d)) / (2 * h)
        self.assertLess(float(np.max(np.abs(J - Jn))), 1e-6,
                        f"{order}: 解析/数值雅可比不一致")

    def test_model_5_1(self):
        self._check(5.1, "wscc9_fourth.json")

    def test_model_5_2(self):
        self._check(5.2, "wscc9_sixth.json")


if __name__ == "__main__":
    unittest.main(verbosity=2)
