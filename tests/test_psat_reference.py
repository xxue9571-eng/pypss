"""PSAT 对标基准（单机无穷大，经典二阶模型）。

基准来源：PSAT 2.1.10 在 MATLAB R2026b 上实际跑出的结果，
数据文件见 data/psat_smib.m，运行方式见 README「PSAT 对标」一节。

PSAT 输出：
    DAE.x   = [0.320451, 1.000000]      % 转子角(rad), 转速(pu)
    DAE.y   ≈ [0.161001, 0, 1.0, 1.0, 1.007716, ...]
    SSSA.eigs = ±11.273000j

对标后确认了两个容易搞错的约定：
    1. PSAT 的二阶（经典）机组用 **Xd** 作为机内电抗，不是 X'd；
    2. PSAT 的默认系统频率是 **50 Hz**（Settings.freq），与机组数据里的 fn 无关。

只有同时按这两条设置，本库才能复现 PSAT 的特征值。
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pypss
from pypss.dynamics import Machine, SmallSignal

# ---- PSAT 基准值 ----
PSAT_DELTA = 0.320451
PSAT_EPRIME = 1.007716
PSAT_EIG_IMAG = 11.273000
PSAT_VA1 = 0.161001


def build_smib():
    """与 data/psat_smib.m 完全一致的两母线单机无穷大系统。"""
    case = {
        "name": "psat_smib",
        "baseMVA": 100.0,
        "bus": [
            # bus_i, type, Pd, Qd, Gs, Bs, area, Vm, Va, baseKV, zone, Vmax, Vmin
            [1, 2, 0.0, 0.0, 0.0, 0.0, 1, 1.0, 0.0, 230.0, 1, 1.10, 0.90],
            [2, 3, 0.0, 0.0, 0.0, 0.0, 1, 1.0, 0.0, 230.0, 1, 1.10, 0.90],
        ],
        "gen": [
            [1, 80.0, 0.0, 1000.0, -1000.0, 1.0, 100.0, 1, 1000.0, 0.0],
        ],
        "branch": [
            [1, 2, 0.02, 0.20, 0.02, 1000.0, 1000.0, 1000.0, 0.0, 0.0, 1, -360.0, 360.0],
        ],
    }
    net = pypss.Network(case)
    # 关键：机内电抗用 Xd = 0.20（PSAT 二阶模型的做法），频率 50 Hz
    machine = Machine(bus=1, H=3.0, D=0.0, xd_prime=0.20)
    return net, machine


class TestPsatReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        net, machine = build_smib()
        cls.net = net
        cls.ss = SmallSignal(net, [machine], freq=50.0)

    def test_power_flow_angle(self):
        va1 = float(self.ss.pf.va[self.net.bus_index(1)])
        self.assertAlmostEqual(va1, PSAT_VA1, delta=1e-6)

    def test_rotor_angle(self):
        self.assertAlmostEqual(float(self.ss.delta0[0]), PSAT_DELTA, delta=1e-5)

    def test_internal_emf(self):
        self.assertAlmostEqual(float(self.ss.Emag[0]), PSAT_EPRIME, delta=1e-5)

    def test_eigenvalue(self):
        osc = [z for z in self.ss.eigenvalues() if z.imag > 1e-6]
        self.assertEqual(len(osc), 1, "经典模型 SMIB 应只有一个振荡模式")
        self.assertAlmostEqual(osc[0].imag, PSAT_EIG_IMAG, delta=1e-4)
        self.assertAlmostEqual(osc[0].real, 0.0, delta=1e-8, msg="D=0 时实部应为零")


if __name__ == "__main__":
    unittest.main(verbosity=2)
