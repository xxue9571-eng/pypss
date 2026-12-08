"""P0 验收测试：物理不变量 + 雅可比差分校验 + 与算例文件的一致性。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pypss
from pypss.powerflow import PFOptions, calc_pq, jacobian, newton_raphson

# 算例文件里存的 Vm/Va 是历史解，四舍五入过（母线 4 差 0.0013），只能粗对；
# 严格校验见 test_against_pypower.py。
VM_TOL = 3e-3
VA_TOL_DEG = 0.05


class TestNetwork(unittest.TestCase):
    def setUp(self):
        self.net = pypss.load("case14")

    def test_size(self):
        self.assertEqual(self.net.n, 14)
        self.assertEqual(len(self.net.branches), 20)
        self.assertEqual(len(self.net.gens), 5)

    def test_ybus_symmetric(self):
        y = self.net.ybus
        for i in range(self.net.n):
            for j in range(self.net.n):
                self.assertAlmostEqual(abs(y[i][j] - y[j][i]), 0.0, places=12)

    def test_connected(self):
        self.assertEqual(len(self.net.islands()), 1)

    def test_clone_independent(self):
        net2 = self.net.clone()
        net2.branches[0].in_service = False
        net2._build_ybus()
        self.assertTrue(self.net.branches[0].in_service, "clone 未隔离")
        self.assertNotEqual(net2.ybus[0][0], self.net.ybus[0][0])


class TestPowerFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = pypss.load("case14")
        cls.res = newton_raphson(cls.net)

    def test_converged(self):
        self.assertTrue(self.res.converged)
        self.assertLess(self.res.iterations, 10)
        self.assertLess(self.res.history[-1], 1e-10)

    def test_voltage_near_case_file(self):
        for k, bus in enumerate(self.net.buses):
            ref_vm = self.net.case["bus"][k][7]
            ref_va = self.net.case["bus"][k][8]
            self.assertAlmostEqual(self.res.vm[k], ref_vm, delta=VM_TOL,
                                   msg=f"母线 {bus.i} 电压")
            self.assertAlmostEqual(self.res.va[k] * 180 / 3.141592653589793,
                                   ref_va, delta=VA_TOL_DEG, msg=f"母线 {bus.i} 相角")

    def test_slack_generation(self):
        for bus, pg, _qg in self.res.gen_output():
            if bus == 1:
                self.assertAlmostEqual(pg, 232.4, delta=0.5)

    def test_losses(self):
        self.assertAlmostEqual(self.res.total_loss_mw, 13.39, delta=0.1)

    def test_power_balance(self):
        total_pg = sum(g.pg for g in self.net.gens) * 100
        total_pd = sum(b.pd for b in self.net.buses) * 100
        self.assertAlmostEqual(total_pg - total_pd - self.res.total_loss_mw, 0.0, delta=0.05)

    def test_flat_start(self):
        net = pypss.load("case14")
        res = newton_raphson(net, PFOptions(init="flat"))
        self.assertTrue(res.converged)
        self.assertLess(res.iterations, 10)

    def test_result_serializable(self):
        from pypss import io
        d = io.result_to_dict(self.res)
        import json
        json.dumps(d)                      # 不能有 numpy 类型漏出来
        self.assertEqual(len(d["buses"]), 14)
        self.assertEqual(len(d["branches"]), 20)


class TestJacobian(unittest.TestCase):
    def test_matches_finite_difference(self):
        net = pypss.load("case14")
        vm = [b.vm for b in net.buses]
        va = [b.va for b in net.buses]
        p, q = calc_pq(net, vm, va)
        slack = net.slack_index
        angle_idx = [k for k in range(net.n) if k != slack]
        vmag_idx = net.pq
        jac = jacobian(net, vm, va, p, q, angle_idx, vmag_idx)

        h = 1e-6
        na = len(angle_idx)
        for col, bus in enumerate(angle_idx):
            va2 = list(va)
            va2[bus] += h
            p2, q2 = calc_pq(net, vm, va2)
            for row, rb in enumerate(angle_idx):
                self.assertAlmostEqual(jac[row][col], (p2[rb] - p[rb]) / h, delta=1e-4)
        for col, bus in enumerate(vmag_idx):
            vm2 = list(vm)
            vm2[bus] += h
            p2, q2 = calc_pq(net, vm2, va)
            for row, rb in enumerate(angle_idx):
                self.assertAlmostEqual(jac[row][na + col], (p2[rb] - p[rb]) / h, delta=1e-4)
            for row, rb in enumerate(vmag_idx):
                self.assertAlmostEqual(jac[na + row][na + col],
                                       (q2[rb] - q[rb]) / h, delta=1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
