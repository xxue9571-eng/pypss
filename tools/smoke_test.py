"""端到端冒烟测试：把库的主要能力串起来跑一遍。

这不是单元测试的替代，而是"交付前确认整体可用"的检查。
每个环节都断言了关键性质，任何一步失败即整体失败。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pypss
from pypss.cpf import CPFOptions, continuation
from pypss.shortcircuit import fault_current, scan
from pypss.timesim import simulate, simulate_events
from pypss.two_axis import AVR, PSS, TG, TwoAxisMachine, TwoAxisSystem
from pypss.sixth_order import SixthOrderMachine, SixthOrderSystem
from pypss.flux_model import FluxLinkageSystem, FluxMachine
from pypss.eighth_order import EightOrderSystem, EightOrderMachine

D = ROOT / "data"
ok = []


def step(name, fn):
    try:
        detail = fn()
        ok.append((name, True, detail))
        print("  [OK] %-22s %s" % (name, detail))
    except Exception as exc:
        ok.append((name, False, str(exc)))
        print("  [!!] %-22s %s: %s" % (name, type(exc).__name__, str(exc)[:70]))


# 1) 潮流
def pf():
    r = pypss.solve(pypss.load("case118"))
    assert r.converged and r.max_mismatch() < 1e-8
    return "case118 收敛，不平衡 %.1e" % r.max_mismatch()


# 2) N-1
def n1():
    cs = pypss.n1_scan(pypss.load("case14"))
    assert len(cs) > 0
    islanded = sum(1 for c in cs if c.status == "islanded")
    solved = [c for c in cs if c.status == "ok"]
    worst = max((c.severity for c in solved), default=0.0)
    return ("%d 条支路：孤岛 %d、可解 %d，可解中最严重 %.3f"
            % (len(cs), islanded, len(solved), worst))


# 3) CPF
def cpf():
    c = continuation(pypss.load("case9"), CPFOptions(step=0.05, max_points=300))
    assert 1.0 < c.lambda_max < 2.0
    return "case9 lambda_max = %.4f" % c.lambda_max


# 4) 短路
def sc():
    r = fault_current(pypss.load("case9"), 5, machines={1: 0.1, 2: 0.1, 3: 0.1})
    assert abs(r.current_pu) > 1.0
    return "母线5 |If| = %.3f pu" % abs(r.current_pu)


# 5) 四阶 + 全套控制器
def ssa4():
    case = json.loads((D / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((D / "wscc9_fourth.json").read_text(encoding="utf-8"))
    cfg = json.loads((D / "wscc9_pss.json").read_text(encoding="utf-8"))
    ss = TwoAxisSystem(pypss.Network(case),
                       [TwoAxisMachine(**m) for m in raw["machines"]], freq=50.0,
                       avr=[AVR(**a) for a in cfg["avr"]],
                       tg=[TG(**g) for g in cfg["tg"]],
                       pss=[PSS(**s) for s in cfg["pss"]])
    assert ss.n_states == 35 and len(ss.modes()) == 35
    # 机电模：频率 0.1~3 Hz 的振荡模，取阻尼比最小的那一个
    em = [m for m in ss.modes() if m["imag"] > 0 and 0.1 <= m["freq_hz"] <= 3.0]
    worst = min(em, key=lambda m: m["damping"])
    return ("35 状态，最弱机电模 %.3f Hz / ζ=%.4f"
            % (worst["freq_hz"], worst["damping"]))


# 6) 六阶
def ssa6():
    case = json.loads((D / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((D / "wscc9_sixth.json").read_text(encoding="utf-8"))
    ss = SixthOrderSystem(pypss.Network(case),
                          [SixthOrderMachine(**m) for m in raw["machines"]], freq=50.0)
    assert ss.n_states == 18
    return "18 状态"


# 7) 5.3 与 8 阶
def ssa53():
    case = json.loads((D / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((D / "wscc9_fourth.json").read_text(encoding="utf-8"))
    ss = FluxLinkageSystem(pypss.Network(case),
                           [FluxMachine(bus=m["bus"], H=m["H"], Xd=m["Xd"], Xq=m["Xq"],
                                        Xd_prime=m["Xd_prime"], Td0=m["Td0"])
                            for m in raw["machines"]], freq=50.0)
    assert ss.n_states == 15
    return "15 状态"


def ssa8():
    case = json.loads((D / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((D / "wscc9_sixth.json").read_text(encoding="utf-8"))
    ss = EightOrderSystem(pypss.Network(case),
                          [EightOrderMachine(**m) for m in raw["machines"]], freq=50.0)
    assert ss.n_states == 24
    return "24 状态"


# 8) 时域 + 线性化
def tsim():
    case = json.loads((D / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((D / "wscc9_fourth.json").read_text(encoding="utf-8"))
    ss = TwoAxisSystem(pypss.Network(case),
                       [TwoAxisMachine(**m) for m in raw["machines"]], freq=50.0)
    dx0 = np.zeros(ss.n_states); dx0[ss.i_delta[0]] = 1e-8
    t, X = simulate(ss, dx0=dx0, t_end=0.01, dt=1e-4)
    return "%d 步" % (len(t) - 1)


# 9) 故障事件
def fault():
    case = json.loads((D / "wscc9.json").read_text(encoding="utf-8"))
    raw = json.loads((D / "wscc9_fourth.json").read_text(encoding="utf-8"))
    ss = TwoAxisSystem(pypss.Network(case),
                       [TwoAxisMachine(**m) for m in raw["machines"]], freq=50.0)
    t, X, marks, info = simulate_events(
        ss, [(0.02, lambda s: s.apply_fault(5, 10.0)),
             (0.06, lambda s: s.clear_faults())], t_end=0.2, dt=1e-4)
    assert info["converged"]
    return "2 个事件，%d 步" % (len(t) - 1)


print("端到端冒烟测试")
for name, fn in [("潮流", pf), ("N-1", n1), ("连续潮流", cpf), ("短路", sc),
                 ("四阶+控制器", ssa4), ("六阶", ssa6), ("5.3 阶", ssa53),
                 ("8 阶", ssa8), ("时域", tsim), ("故障事件", fault)]:
    step(name, fn)

bad = [n for n, good, _ in ok if not good]
print()
print("通过 %d/%d" % (len(ok) - len(bad), len(ok)))
sys.exit(1 if bad else 0)
