"""六阶机组 + 控制器：对标 PSAT。

PSAT 基准（data/ctl/wscc9_6_avr.m，R2026b 实跑）：
    30 个状态 = 3 机 × 6（Model VI）+ 3 × 4（AVR Type 2）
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
from pypss.sixth_order import SixthOrderMachine, SixthOrderSystem
from pypss.two_axis import AVR, PSS, TG

CTL = ROOT / "data" / "ctl"


def build(avr=True):
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data" / "wscc9_sixth.json").read_text(encoding="utf-8"))
    net = pypss.Network(case)
    machines = [SixthOrderMachine(**m) for m in raw["machines"]]
    avrs = [AVR(bus=b, Ka=20, Ta=0.2, Kf=0.063, Tf=0.35, Ke=0.01, Te=0.314,
                Tr=0.001, A=0.0039, B=1.555) for b in (1, 2, 3)] if avr else None
    return SixthOrderSystem(net, machines, freq=50.0, avr=avrs)


def _worst_eigenvalue_error(mine, ref):
    """一一配对后的最大误差。

    `machine_at_slack=True` 时全网功角整体平移是解析零模；它的数值大小完全
    由有限差分步长和电压求解容差决定（约 1e-4 量级），不代表模型误差。
    对参考值接近 0 的模态单独放宽到 1e-3，其余模态仍按 1e-4 卡。
    """
    used = [False] * len(ref)
    worst = 0.0
    for a in mine:
        best, bd = -1, 1e9
        for i, b in enumerate(ref):
            if used[i]:
                continue
            d = abs(a - b)
            if d < bd:
                bd, best = d, i
        used[best] = True
        limit = 1e-3 if abs(ref[best]) < 1e-6 else 1e-4
        if bd > limit:
            worst = max(worst, bd)
    return worst


class TestSixthOrderWithAvr(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss = build()

    def test_state_count(self):
        self.assertEqual(self.ss.n_states, 30)

    def test_matches_power_flow(self):
        chk = self.ss.check_against_pf()
        for key, err in chk.items():
            # 平衡母线挂机组时相角有零方向，最小二乘解会留下 ~1e-6 的漂移
            self.assertLess(float(np.max(err)), 1e-5, f"{key} 与潮流不一致")

    def test_all_eigenvalues_match_psat(self):
        mine = [complex(z) for z in self.ss.eigenvalues()]
        ps = [complex(a, b) for a, b in np.loadtxt(
            CTL / "wscc9_6_avr_eigs.txt", delimiter=" ")]
        self.assertEqual(len(mine), len(ps))
        worst = _worst_eigenvalue_error(mine, ps)
        self.assertLess(worst, 1e-4, f"最大误差 {worst:.2e}")


class TestSixthOrderWithAllControllers(unittest.TestCase):
    """六阶 + AVR + 调速器 + PSS：41 个状态 = 18 + 12 + 2 + 9。"""

    @classmethod
    def setUpClass(cls):
        case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
        raw = json.loads((ROOT / "data" / "wscc9_sixth.json").read_text(encoding="utf-8"))
        net = pypss.Network(case)
        machines = [SixthOrderMachine(**m) for m in raw["machines"]]
        cls.ss = SixthOrderSystem(
            net, machines, freq=50.0,
            avr=[AVR(bus=b, Ka=20, Ta=0.2, Kf=0.063, Tf=0.35, Ke=0.01,
                     Te=0.314, Tr=0.001, A=0.0039, B=1.555) for b in (1, 2, 3)],
            tg=[TG(bus=b, R=0.05, tmax=1.0, tmin=0.1, T1=0.3, T2=0.1) for b in (3, 1)],
            pss=[PSS(bus=b, Kw=10, Tw=10, T1=0.1, T2=0.05, T3=0.1, T4=0.05,
                     vsmax=0.2, vsmin=-0.2) for b in (1, 2, 3)])

    def test_state_count(self):
        self.assertEqual(self.ss.n_states, 41)

    def test_all_eigenvalues_match_psat(self):
        mine = [complex(z) for z in self.ss.eigenvalues()]
        ps = [complex(a, b) for a, b in np.loadtxt(
            CTL / "wscc9_6_all_eigs.txt", delimiter=" ")]
        self.assertEqual(len(mine), len(ps))
        worst = _worst_eigenvalue_error(mine, ps)
        self.assertLess(worst, 1e-4, f"最大误差 {worst:.2e}")


class TestSixthOrderWithoutControllers(unittest.TestCase):
    def test_unchanged_without_avr(self):
        ss = build(avr=False)
        self.assertEqual(ss.n_states, 18)


class TestUnsupportedControllerTypes(unittest.TestCase):
    """六阶只实现 Type 2；其它类型必须显式报错，不能静默算错。"""

    def _build(self, **kw):
        case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
        raw = json.loads((ROOT / "data" / "wscc9_sixth.json").read_text(encoding="utf-8"))
        return SixthOrderSystem(
            pypss.Network(case),
            [SixthOrderMachine(**m) for m in raw["machines"]],
            freq=50.0, **kw)

    def test_avr_type1_rejected(self):
        with self.assertRaises(NotImplementedError):
            self._build(avr=[AVR(bus=1, type=1)])

    def test_tg_type3_rejected(self):
        with self.assertRaises(NotImplementedError):
            self._build(tg=[TG(bus=1, type=3)])

    def test_pss_type3_rejected(self):
        with self.assertRaises(NotImplementedError):
            self._build(pss=[PSS(bus=1, type=3)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
