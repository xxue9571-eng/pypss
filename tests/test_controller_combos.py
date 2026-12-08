"""控制器组合的 PSAT 对标：avr / tg / avr_tg / avr_pss。

每组状态数：
    avr      12 + 12        = 24
    tg       12 +  2        = 14
    avr_tg   12 + 12 + 2    = 26
    avr_pss  12 + 12 + 9    = 33

这四组把控制器的各条代码路径都覆盖到了：
只有励磁、只有调速、两者叠加、励磁+PSS。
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
from pypss.two_axis import AVR, PSS, TG, TwoAxisMachine, TwoAxisSystem

CTL = ROOT / "data" / "ctl"

AVR1_P = dict(type=1, m0=20, T1=0.2, T2=0.1, T3=0.3, T4=0.1,
              Te=0.314, Tr=0.001, A=0.0039, B=1.555)

COMBOS = {
    "avr": (24, {"avr": [1, 2, 3]}),
    "avr1": (24, {"avr": [1, 2, 3], "_avr_params": AVR1_P}),
    "tg": (14, {"tg": [3, 1]}),
    "avr_tg": (26, {"avr": [1, 2, 3], "tg": [3, 1]}),
    "avr_pss": (33, {"avr": [1, 2, 3], "pss": [1, 2, 3]}),
}

AVR_P = dict(Ka=20, Ta=0.2, Kf=0.063, Tf=0.35, Ke=0.01, Te=0.314,
             Tr=0.001, A=0.0039, B=1.555, vrmax=5.0, vrmin=-5.0)
TG_P = dict(R=0.05, tmax=1.0, tmin=0.1, T1=0.3, T2=0.1, wref=1.0)
PSS_P = dict(Kw=10.0, Tw=10.0, T1=0.1, T2=0.05, T3=0.1, T4=0.05,
             vsmax=0.2, vsmin=-0.2)


def build(spec):
    case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
    net = pypss.Network(case)
    machines = [TwoAxisMachine(**m) for m in raw["machines"]]
    return TwoAxisSystem(
        net, machines, freq=50.0,
        avr=[AVR(bus=b, **(spec.get("_avr_params") or AVR_P))
             for b in spec.get("avr", [])] or None,
        tg=[TG(bus=b, **TG_P) for b in spec.get("tg", [])] or None,
        pss=[PSS(bus=b, **PSS_P) for b in spec.get("pss", [])] or None,
    )


class TestControllerCombos(unittest.TestCase):
    pass


def _make_test(name, n_states, spec):
    def test(self):
        ss = build(spec)
        self.assertEqual(ss.n_states, n_states)
        mine = [complex(z) for z in ss.eigenvalues()]
        psat = np.loadtxt(CTL / f"{name}_eigs.txt", delimiter=" ")
        ps = [complex(a, b) for a, b in psat]
        self.assertEqual(len(mine), len(ps))

        used = [False] * len(ps)
        worst = 0.0
        for a in mine:
            best, bd = -1, 1e9
            for i, b in enumerate(ps):
                if used[i]:
                    continue
                d = abs(a - b)
                if d < bd:
                    bd, best = d, i
            self.assertGreaterEqual(best, 0)
            used[best] = True
            worst = max(worst, bd)
        self.assertLess(worst, 1e-4, f"{name} 最大特征值误差 {worst:.2e}")
    return test


for _name, (_n, _spec) in COMBOS.items():
    setattr(TestControllerCombos, f"test_{_name}", _make_test(_name, _n, _spec))


class TestAvrType3(unittest.TestCase):
    """AVR Type 3：con(8)=vf0、con(9)=v0 必须取机组实际值，否则平衡点不成立。"""

    def test_matches_psat(self):
        case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
        raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
        from pypss.two_axis import TwoAxisMachine
        net = pypss.Network(case)
        machines = [TwoAxisMachine(**m) for m in raw["machines"]]
        base = TwoAxisSystem(net, machines, freq=50.0)
        vf0 = [float(x) for x in base.vf0]
        vm0 = [float(x) for x in base.vm0]
        avrs = [AVR(bus=i + 1, type=3, Kr=20, T2r=0.1, T1r=0.3,
                    vf0=vf0[i], v0=vm0[i], Te=0.314, Tr=0.001,
                    A=0.0039, B=1.555) for i in range(3)]
        ss = TwoAxisSystem(pypss.Network(case), machines, freq=50.0, avr=avrs)
        self.assertEqual(ss.n_states, 21)
        mine = [complex(z) for z in ss.eigenvalues()]
        ps = [complex(a, b) for a, b in np.loadtxt(CTL / "avr3_eigs.txt", delimiter=" ")]
        used = [False] * len(ps)
        worst = 0.0
        for a in mine:
            best, bd = -1, 1e9
            for i, b in enumerate(ps):
                if used[i]:
                    continue
                d = abs(a - b)
                if d < bd:
                    bd, best = d, i
            used[best] = True
            worst = max(worst, bd)
        self.assertLess(worst, 1e-4, f"最大误差 {worst:.2e}")


class TestPssType3(unittest.TestCase):
    """PSS Type 3：v2/v3 的方程与 Type 2 不同（三阶超前-滞后）。"""

    def test_matches_psat(self):
        case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
        raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
        from pypss.two_axis import TwoAxisMachine
        net = pypss.Network(case)
        machines = [TwoAxisMachine(**m) for m in raw["machines"]]
        avrs = [AVR(bus=b, **AVR_P) for b in (1, 2, 3)]
        psss = [PSS(bus=b, type=3, Kw=10, Tw=10, T1=0.1, T2=0.05, T3=0.1,
                    T4=0.05, vsmax=0.2, vsmin=-0.2) for b in (1, 2, 3)]
        ss = TwoAxisSystem(net, machines, freq=50.0, avr=avrs, pss=psss)
        self.assertEqual(ss.n_states, 33)
        mine = [complex(z) for z in ss.eigenvalues()]
        ps = [complex(a, b) for a, b in np.loadtxt(
            CTL / "avr_pss3_eigs.txt", delimiter=" ")]
        used = [False] * len(ps)
        worst = 0.0
        for a in mine:
            best, bd = -1, 1e9
            for i, b in enumerate(ps):
                if used[i]:
                    continue
                d = abs(a - b)
                if d < bd:
                    bd, best = d, i
            used[best] = True
            worst = max(worst, bd)
        self.assertLess(worst, 1e-4, f"最大误差 {worst:.2e}")


class TestPssOtherTypes(unittest.TestCase):
    """PSS Type 1（单状态）与 Type 4/5（多一个限幅状态 va）。

    注意：type 4/5 的 v3max/v3min 不能设成 0——那是退化限幅，
    PSAT 会把 Vs 整个压成 0，结果就没有意义了。
    """

    def _build(self, ty, **extra):
        case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
        raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
        from pypss.two_axis import TwoAxisMachine
        net = pypss.Network(case)
        machines = [TwoAxisMachine(**m) for m in raw["machines"]]
        avrs = [AVR(bus=b, **AVR_P) for b in (1, 2, 3)]
        kw = dict(Kw=10, Tw=10, T1=0.1, T2=0.05, T3=0.1, T4=0.05,
                  Ka=1.0, Ta=0.01, vathr=0.10, v3max=0.20, v3min=-0.20,
                  ETHR=0.0, WTHR=0.0, S2=1.0, vsmax=0.2, vsmin=-0.2)
        kw.update(extra)
        psss = [PSS(bus=b, type=ty, **kw) for b in (1, 2, 3)]
        return TwoAxisSystem(net, machines, freq=50.0, avr=avrs, pss=psss)

    def _check(self, ss, name, n_states):
        self.assertEqual(ss.n_states, n_states)
        mine = [complex(z) for z in ss.eigenvalues()]
        ps = [complex(a, b) for a, b in np.loadtxt(CTL / f"{name}_eigs.txt", delimiter=" ")]
        used = [False] * len(ps)
        worst = 0.0
        for a in mine:
            best, bd = -1, 1e9
            for i, b in enumerate(ps):
                if used[i]:
                    continue
                d = abs(a - b)
                if d < bd:
                    bd, best = d, i
            used[best] = True
            worst = max(worst, bd)
        self.assertLess(worst, 1e-4, f"{name} 最大误差 {worst:.2e}")

    def test_type1(self):
        self._check(self._build(1), "avr_pss1", 27)

    def test_type4(self):
        self._check(self._build(4), "avr_pss4", 36)

    def test_type5(self):
        self._check(self._build(5), "avr_pss5", 36)


TG3_P = dict(type=3, Tg=0.2, Gmax=1.2, Gmin=0.1, vmax=1.5, vmin=-1.5,
            Tp=0.5, Tr=0.3, sigma=0.05, delta=0.3, Tw=1.0,
            a11=1, a13=1, a21=1, a23=1)


class TestTgType3(unittest.TestCase):
    """调速器 Type 3（4 个状态，水轮机模型）。

    踩过的坑：解析雅可比里把多状态调速器当成单状态写，
    导致 Fx[tg, tg] 的 fancy indexing 把 -a2 写到所有对角上，
    特征值全是 -10。现在非 Type 2 一律回退到数值差分。
    """

    def test_wscc9_matches_psat(self):
        case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
        raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
        from pypss.two_axis import TwoAxisMachine
        net = pypss.Network(case)
        machines = [TwoAxisMachine(**m) for m in raw["machines"]]
        avrs = [AVR(bus=b, **AVR_P) for b in (1, 2, 3)]
        tgs = [TG(bus=b, **TG3_P) for b in (3, 1)]
        ss = TwoAxisSystem(net, machines, freq=50.0, avr=avrs, tg=tgs)
        self.assertEqual(ss.n_states, 32)
        self._compare(ss, "avr_tg3_eigs.txt")

    def test_smib_matches_psat(self):
        import test_two_axis as T
        from pypss.two_axis import TwoAxisMachine
        ss0 = T.build()
        mac = TwoAxisMachine(bus=1, H=3.0, D=0.0, Ra=0.0, Xd=0.20, Xq=1.70,
                             Xd_prime=0.20, Xq_prime=0.50, Td0=5.0, Tq0=0.8)
        ss = TwoAxisSystem(ss0.net, [mac], freq=50.0, tg=[TG(bus=1, **TG3_P)])
        self.assertEqual(ss.n_states, 8)
        self._compare(ss, "smib4_tg3_eigs.txt")

    def _compare(self, ss, fname):
        mine = [complex(z) for z in ss.eigenvalues()]
        ps = [complex(a, b) for a, b in np.loadtxt(CTL / fname, delimiter=" ")]
        used = [False] * len(ps)
        worst = 0.0
        for a in mine:
            best, bd = -1, 1e9
            for i, b in enumerate(ps):
                if used[i]:
                    continue
                d = abs(a - b)
                if d < bd:
                    bd, best = d, i
            used[best] = True
            worst = max(worst, bd)
        self.assertLess(worst, 1e-4, f"{fname} 最大误差 {worst:.2e}")


class TestTgOtherTypes(unittest.TestCase):
    """调速器 Type 1（汽轮机三阶）与 Type 4（五阶，带 PI）。"""

    def _smib(self, **kw):
        import test_two_axis as T
        from pypss.two_axis import TwoAxisMachine
        ss0 = T.build()
        mac = TwoAxisMachine(bus=1, H=3.0, D=0.0, Ra=0.0, Xd=0.20, Xq=1.70,
                             Xd_prime=0.20, Xq_prime=0.50, Td0=5.0, Tq0=0.8)
        return TwoAxisSystem(ss0.net, [mac], freq=50.0, tg=[TG(bus=1, **kw)])

    def _compare(self, ss, fname):
        mine = [complex(z) for z in ss.eigenvalues()]
        ps = [complex(a, b) for a, b in np.loadtxt(CTL / fname, delimiter=" ")]
        self.assertEqual(len(mine), len(ps))
        used = [False] * len(ps)
        worst = 0.0
        for a in mine:
            best, bd = -1, 1e9
            for i, b in enumerate(ps):
                if used[i]:
                    continue
                d = abs(a - b)
                if d < bd:
                    bd, best = d, i
            used[best] = True
            worst = max(worst, bd)
        self.assertLess(worst, 1e-4, f"{fname} 最大误差 {worst:.2e}")

    def test_type1(self):
        ss = self._smib(type=1, R=0.05, tmax=1.2, tmin=0.1, Ts=0.3, Tc=0.2,
                        T3c=0.1, T4c=0.1, T5c=0.1)
        self.assertEqual(ss.n_states, 7)
        self._compare(ss, "smib4_tg1_eigs.txt")

    def test_type4(self):
        ss = self._smib(type=4, Tg=0.2, Gmax=1.2, Gmin=0.1, vmax=1.5, vmin=-1.5,
                        Tp=0.5, Tr=0.3, sigma=0.05, delta=0.3, Tw=1.0,
                        a11=1, a13=1, a21=1, a23=1, Kp=0.0, Ki=0.0)
        self.assertEqual(ss.n_states, 9)
        self._compare(ss, "smib4_tg4_eigs.txt")


class TestTgType5(unittest.TestCase):
    """调速器 Type 5（水轮机）。

    注意：PSAT 的 @TGclass/Fxcall.m 原本把 tg4 的「状态索引」当成「状态值」
    代进线性化（-2·aw·index/z² 而非 -2·aw·tg4/z²，实测 Tw=1 给 -25、Tw=0.5 给 -50）。
    已在本地修好该 bug（备份 Fxcall.m.bak_dsh），修正后 PSAT 给出 -2.5，
    与本实现一致。data/ctl/smib4_tg5_eigs.txt 是修正后的结果。
    """

    def _build(self):
        import test_two_axis as T
        from pypss.two_axis import TwoAxisMachine
        ss0 = T.build()
        mac = TwoAxisMachine(bus=1, H=3.0, D=0.0, Ra=0.0, Xd=0.20, Xq=1.70,
                             Xd_prime=0.20, Xq_prime=0.50, Td0=5.0, Tq0=0.8)
        return TwoAxisSystem(ss0.net, [mac], freq=50.0,
                             tg=[TG(bus=1, type=5, Tg=0.2, zmax=1.2, zmin=0.1,
                                    vmax=1.5, vmin=-1.5, Tp=0.5, Tw=1.0,
                                    sigma=0.05)])

    def test_state_count(self):
        self.assertEqual(self._build().n_states, 8)

    def test_matches_psat_after_fix(self):
        """PSAT 修正 Fxcall 后，8 个特征值应全部一致。"""
        ss = self._build()
        mine = [complex(z) for z in ss.eigenvalues()]
        ps = [complex(a, b) for a, b in np.loadtxt(
            CTL / "smib4_tg5_eigs.txt", delimiter=" ")]
        self.assertEqual(len(mine), len(ps))
        used = [False] * len(ps)
        worst = 0.0
        for a in mine:
            best, bd = -1, 1e9
            for i, b in enumerate(ps):
                if used[i]:
                    continue
                d = abs(a - b)
                if d < bd:
                    bd, best = d, i
            used[best] = True
            worst = max(worst, bd)
        self.assertLess(worst, 1e-4, f"最大误差 {worst:.2e}")

    def test_time_domain_consistent(self):
        from pypss.timesim import linear_response, simulate
        ss = self._build()
        dx0 = np.zeros(ss.n_states)
        dx0[ss.i_tg[0][3]] = 1e-7
        t, X = simulate(ss, dx0=dx0, t_end=0.01, dt=2e-4)
        lin = linear_response(ss, dx0, t)
        rel = np.abs((X - ss.x0) - lin).max() / max(np.abs(lin).max(), 1e-15)
        self.assertLess(rel, 1e-3, f"时域与线性化偏差 {rel:.2e}")


class TestPssInputs(unittest.TestCase):
    """PSS 的三种输入信号：转速 / 功率 / 电压。

    PSAT 的 con 第 3 列选输入（1=ω, 2=p, 3=v），setx0 会把第 6 列的增益
    搬到 Kp 或 Kv 并清零 Kw。这里直接按搬完后的增益构造。
    """

    def _build(self, kw):
        case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
        raw = json.loads((ROOT / "data" / "wscc9_fourth.json").read_text(encoding="utf-8"))
        from pypss.two_axis import TwoAxisMachine
        net = pypss.Network(case)
        machines = [TwoAxisMachine(**m) for m in raw["machines"]]
        avrs = [AVR(bus=b, **AVR_P) for b in (1, 2, 3)]
        psss = [PSS(bus=b, Tw=10, T1=0.1, T2=0.05, T3=0.1, T4=0.05,
                    vsmax=0.2, vsmin=-0.2, **kw) for b in (1, 2, 3)]
        return TwoAxisSystem(net, machines, freq=50.0, avr=avrs, pss=psss)

    def _check(self, ss, fname):
        mine = [complex(z) for z in ss.eigenvalues()]
        ps = [complex(a, b) for a, b in np.loadtxt(CTL / fname, delimiter=" ")]
        self.assertEqual(len(mine), len(ps))
        used = [False] * len(ps)
        worst = 0.0
        for a in mine:
            best, bd = -1, 1e9
            for i, b in enumerate(ps):
                if used[i]:
                    continue
                d = abs(a - b)
                if d < bd:
                    bd, best = d, i
            used[best] = True
            worst = max(worst, bd)
        self.assertLess(worst, 1e-4, f"{fname} 最大误差 {worst:.2e}")

    def test_power_input(self):
        ss = self._build(dict(input=2, Kw=0.0, Kp=10.0, Kv=0.0))
        self._check(ss, "avr_pssp_eigs.txt")

    def test_voltage_input(self):
        ss = self._build(dict(input=3, Kw=0.0, Kp=0.0, Kv=10.0))
        self._check(ss, "avr_pssv_eigs.txt")


if __name__ == "__main__":
    unittest.main(verbosity=2)
