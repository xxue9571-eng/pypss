"""多机同母线的行为。

潮流结果 `gen_output()` 以前对同一母线的每台机都返回整条母线的总注入，
求和会翻倍。现在按各机 `Pg`/`Qg` 设定值比例分摊，求和守恒。

动态模型（4/6/5.x/8 阶、三阶、经典二阶）的控制器按母线号挂载、`gen_out`
也按母线汇总，同一母线多机无法区分，因此显式报错而不是静默算错。
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pypss
from pypss.powerflow import PFOptions, solve
from pypss.two_axis import TwoAxisMachine, TwoAxisSystem


def case9_with_second_gen(pg=80.0):
    """在母线 2（PV，原 Pg=163）再挂一台 Pg=80 的机。"""
    case = json.loads((ROOT / "data" / "case9.json").read_text(encoding="utf-8"))
    row = list(case["gen"][1])
    row[0] = 2.0
    row[1] = pg
    case["gen"].append(row)
    return pypss.Network(case)


class TestGenOutputSplit(unittest.TestCase):
    def test_total_generation_conserved(self):
        net = case9_with_second_gen()
        res = solve(net, PFOptions(tol=1e-10))
        out = res.gen_output()
        p_inj, q_inj = res.bus_injections()
        expect_p = sum((p_inj[k] + b.pd) * net.baseMVA
                       for k, b in enumerate(net.buses))
        expect_q = sum((q_inj[k] + b.qd) * net.baseMVA
                       for k, b in enumerate(net.buses))
        self.assertAlmostEqual(sum(p for _b, p, _q in out), expect_p, places=7)
        self.assertAlmostEqual(sum(q for _b, _p, q in out), expect_q, places=7)

    def test_shared_bus_split_proportional(self):
        net = case9_with_second_gen(pg=80.0)
        res = solve(net, PFOptions(tol=1e-10))
        out = res.gen_output()
        at_bus2 = [(p, q) for bus, p, q in out if bus == 2]
        self.assertEqual(len(at_bus2), 2)
        total_p = sum(p for p, _q in at_bus2)
        # 两台机的 Pg 分别是 163 和 80
        ratio = at_bus2[0][0] / at_bus2[1][0]
        self.assertAlmostEqual(ratio, 163.0 / 80.0, places=6)
        self.assertGreater(total_p, 163.0)

    def test_single_gen_unchanged(self):
        net = pypss.load("case9")
        res = solve(net, PFOptions(tol=1e-10))
        out = res.gen_output()
        p_inj, _q = res.bus_injections()
        for bus, p, _qg in out:
            k = net.bus_index(bus)
            self.assertAlmostEqual(p, (p_inj[k] + net.buses[k].pd) * net.baseMVA,
                                   places=9)


class TestDuplicateMachineRejected(unittest.TestCase):
    def test_two_axis_rejects_duplicate_bus(self):
        case = json.loads((ROOT / "data" / "wscc9.json").read_text(encoding="utf-8"))
        macs = [TwoAxisMachine(bus=1, H=5.0), TwoAxisMachine(bus=1, H=6.0)]
        with self.assertRaises(ValueError):
            TwoAxisSystem(pypss.Network(case), macs, freq=50.0)

    def test_classical_rejects_duplicate_bus(self):
        from pypss.dynamics import Machine, SmallSignal
        macs = [Machine(bus=1, H=5.0), Machine(bus=1, H=6.0)]
        with self.assertRaises(ValueError):
            SmallSignal(pypss.load("case9"), macs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
