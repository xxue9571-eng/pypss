"""定子电阻 Ra > 0 的回归测试。

所有基准算例（data/wscc9_*.json）都没有写 `Ra`，默认 0，因此历史上
Ra 相关的代码路径从未被测试覆盖，实际是坏的：四阶/六阶/5.3/8 阶在
Ra=0.01 时就无法构造（平衡点不收敛）。

对照 PSAT 源码（@SYclass/setx0.m、fcall.m）修了三处：
  1. 转子角：delta = angle(V + (ra + j*xq)*I)，旧实现解 v*sin(phi)=xq*iq；
  2. 机械功率：pm0 = P + ra*(id^2+iq^2)，旧实现 pm0 = P；
  3. 5.3 磁链方程：dpsid 应乘 Id、dpsiq 应乘 Iq（旧实现写反）。

本文件同时锁住：
  * Ra=0 时结果不变（由其它 PSAT 对标测试负责）；
  * Ra>0 时能构造、潮流校核成立、平衡点残差接近 0。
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
from pypss.flux_model import FluxLinkageSystem, FluxMachine
from pypss.sixth_order import SixthOrderMachine, SixthOrderSystem
from pypss.two_axis import TwoAxisMachine, TwoAxisSystem

RA = 0.01


def _case():
    return json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))


def _raw(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


def build_fourth(ra):
    raw = _raw("wscc9_fourth.json")
    return TwoAxisSystem(pypss.Network(_case()),
                         [TwoAxisMachine(**{**m, "Ra": ra}) for m in raw["machines"]],
                         freq=50.0)


def build_sixth(ra):
    raw = _raw("wscc9_sixth.json")
    return SixthOrderSystem(pypss.Network(_case()),
                            [SixthOrderMachine(**{**m, "Ra": ra}) for m in raw["machines"]],
                            freq=50.0)


def build_flux(ra):
    raw = _raw("wscc9_fourth.json")
    return FluxLinkageSystem(pypss.Network(_case()),
                             [FluxMachine(bus=m["bus"], H=m["H"], Ra=ra,
                                          Xd=m["Xd"], Xq=m["Xq"],
                                          Xd_prime=m["Xd_prime"], Td0=m["Td0"])
                              for m in raw["machines"]],
                             freq=50.0)


def build_eighth(ra):
    raw = _raw("wscc9_sixth.json")
    return EightOrderSystem(pypss.Network(_case()),
                            [EightOrderMachine(**{**m, "Ra": ra}) for m in raw["machines"]],
                            freq=50.0)


MODELS = {
    # name: (builder, Ra>0 潮流校核容差, Ra=0 潮流校核容差)
    # 六阶在 machine_at_slack 时相角有零方向，最小二乘会留下 ~1e-6 漂移
    "fourth": (build_fourth, 1e-8, 1e-9),
    "sixth": (build_sixth, 1e-5, 1e-5),
    "5.3": (build_flux, 1e-8, 1e-9),
    "8th": (build_eighth, 1e-8, 1e-9),
}


class TestArmatureResistanceEquilibrium(unittest.TestCase):
    def test_constructs_with_nonzero_ra(self):
        for name, (build, tol, _tol0) in MODELS.items():
            with self.subTest(model=name):
                ss = build(RA)
                chk = ss.check_against_pf()
                for key, err in chk.items():
                    self.assertLess(float(np.max(err)), tol,
                                    f"{name}: {key} 与潮流不一致")
                self.assertLess(float(np.max(np.abs(ss.rhs(ss.x0)))), 1e-7,
                                f"{name}: 平衡点残差过大")

    def test_zero_ra_still_constructs(self):
        for name, (build, _tol, tol0) in MODELS.items():
            with self.subTest(model=name):
                ss = build(0.0)
                chk = ss.check_against_pf()
                for key, err in chk.items():
                    self.assertLess(float(np.max(err)), tol0, f"{name}: {key}")


class TestFluxEquationCurrents(unittest.TestCase):
    """5.3 的 dpsid 必须用 Id、dpsiq 必须用 Iq（PSAT fcall.m is53）。"""

    def test_flux_derivatives_use_right_currents(self):
        ss = build_flux(RA)
        x = ss.x0.copy()
        delta, _o, e1q, psid, psiq = ss._split(x)
        v, th = ss.solve_voltages(delta, e1q, psid, psiq, ss._v_last, ss._th_last)
        dx = ss._diff(x, v, th)
        _p, _q, i_d, i_q = ss._injections(delta, e1q, psid, psiq, v, th)
        m = ss.m
        for k, mac in enumerate(ss.machines):
            b = ss.net.bus_index(mac.bus)
            ss_ = np.sin(delta[k] - th[b])
            cc_ = np.cos(delta[k] - th[b])
            expect_d = ss.rad * (v[b] * ss_ + mac.Ra * i_d[k] + psiq[k])
            expect_q = ss.rad * (v[b] * cc_ + mac.Ra * i_q[k] - psid[k])
            self.assertAlmostEqual(dx[3 * m + k], expect_d, places=12)
            self.assertAlmostEqual(dx[4 * m + k], expect_q, places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
