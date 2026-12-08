"""命令行入口：python -m pypss <子命令>

  pf       算潮流，可导出 JSON/CSV
  n1       N-1 扫描
  cpf      连续潮流（负荷裕度）
  sc       三相短路
  ssa      小信号稳定
  timesim  时域仿真（可带故障事件）
  cct      极限切除时间
  cases    列出可用算例
  compare  同一算例跑两种算法对照
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import cases, io
from .analysis import n1_scan
from .cpf import CPFOptions, continuation
from .network import IslandError, Network
from .powerflow import PFOptions, fast_decoupled, newton_raphson, solve
from .shortcircuit import fault_current, fault_voltages, scan as sc_scan
from .timesim import simulate, simulate_events
from .transient import critical_clearing_time, slip_criterion


def _load(name: str) -> Network:
    return Network(cases.load(name))


def _options(args) -> PFOptions:
    return PFOptions(
        algorithm=getattr(args, "algorithm", "nr"),
        tol=getattr(args, "tol", 1e-10),
        max_iter=getattr(args, "max_iter", 30),
        init=getattr(args, "init", "flat"),
        enforce_q_limits=getattr(args, "q_limits", False),
        verbose=getattr(args, "verbose", False),
    )


def cmd_pf(args) -> int:
    net = _load(args.case)
    print(net.ybus_summary())
    res = solve(net, _options(args))
    print()
    print(res.summary())
    if args.verbose or args.show_buses:
        print()
        print(f"{'母线':>6}{'电压pu':>10}{'相角deg':>10}")
        for bus_id, vm, va in res.voltages():
            print(f"{bus_id:>6}{vm:>10.4f}{va:>10.3f}")
    if args.json:
        path = io.write_json(res, args.json)
        print(f"\n已写出 {path}")
    if args.csv:
        path = io.write_bus_csv(res, args.csv)
        print(f"已写出 {path}")
    return 0 if res.converged else 1


def cmd_n1(args) -> int:
    net = _load(args.case)
    opt = _options(args)
    print(f"N-1 扫描：{net.name}，共 {len(net.branches)} 条支路")
    rows = n1_scan(net, opt)
    print(f"\n{'排名':>4}{'支路':>10}{'状态':>8}{'最小电压':>10}{'最大负载%':>11}"
          f"{'越限数':>8}{'严重度':>9}")
    for rank, c in enumerate(rows[: args.top], 1):
        if not c.solved:
            print(f"{rank:>4}{c.f:>4}-{c.t:<5}{'不可解':>8}{'-':>10}{'-':>11}"
                  f"{'-':>8}{c.severity:>9.1f}  {c.note[:40]}")
            continue
        print(f"{rank:>4}{c.f:>4}-{c.t:<5}{'收敛' if c.converged else '未收敛':>8}"
              f"{c.min_vm:>10.4f}{c.max_loading:>11.2f}"
              f"{c.n_vm_low + c.n_overload:>8}{c.severity:>9.2f}")
    if args.json:
        import json
        from pathlib import Path
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(io.contingencies_to_dict(rows), indent=2,
                                ensure_ascii=False), encoding="utf-8")
        print(f"\n已写出 {p}")
    return 0


def _load_controllers(path):
    import json
    from .two_axis import AVR, PSS, TG
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return ([AVR(**a) for a in raw.get("avr", [])],
            [TG(**g) for g in raw.get("tg", [])],
            [PSS(**s) for s in raw.get("pss", [])])


def _load_machines(path, kind):
    from .sixth_order import SixthOrderMachine
    from .two_axis import TwoAxisMachine
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cls = SixthOrderMachine if kind == "sixth" else TwoAxisMachine
    return [cls(**m) for m in raw["machines"]], float(raw.get("freq", 50.0))


def cmd_ssa(args) -> int:
    model = args.model
    net = _load(args.case)

    if model in ("fourth", "sixth"):
        if not args.machines:
            print("[需要 --machines 参数] 四阶/六阶模型必须提供机组参数 JSON")
            return 2
        machines, freq = _load_machines(args.machines, model)
        freq = args.freq if args.freq else freq
        avrs, tgs, psss = ([], [], [])
        if args.controllers:
            avrs, tgs, psss = _load_controllers(args.controllers)
        if model == "sixth":
            from .sixth_order import SixthOrderSystem
            ss = SixthOrderSystem(net, machines, freq=freq,
                                  avr=avrs or None, tg=tgs or None,
                                  pss=psss or None)
        else:
            from .two_axis import TwoAxisSystem
            ss = TwoAxisSystem(net, machines, freq=freq,
                               avr=avrs or None, tg=tgs or None, pss=psss or None)
        print(net.ybus_summary())
        print()
        print(ss.summary())
        if args.json:
            print(f"\n已写出 {io.write_dict(_ss_dict(ss), args.json)}")
        return 0 if not any(ev.real > 1e-6 for ev in ss.eigenvalues()) else 1

    if model == "third":
        from .third_order import ThirdOrder, load_one_axis, machine_freq
        ss = ThirdOrder(net, load_one_axis(args.case),
                        freq=args.freq or machine_freq(args.case))
        print(net.ybus_summary())
        print()
        print(ss.summary())
        return 0

    from .dynamics import SmallSignal, load_machines
    ss = SmallSignal(net, load_machines(args.case), freq=args.freq or 60.0)
    print(net.ybus_summary())
    print()
    print(ss.summary())
    if args.json:
        print(f"\n已写出 {io.write_dict(ss.to_dict(), args.json)}")
    return 0 if not any(ev.real > 1e-6 for ev in ss.eigenvalues()) else 1


def _ss_dict(ss):
    return {"case": ss.net.name, "states": ss.n_states,
            "eigenvalues": [[float(z.real), float(z.imag)] for z in ss.eigenvalues()]}

def cmd_cases(args) -> int:
    names = cases.available()
    if not names:
        print("没有可用算例，先运行 python tools/export_cases.py")
        return 1
    print(f"{'算例':<12}{'母线':>6}{'机组':>6}{'支路':>6}")
    for name in names:
        net = _load(name)
        print(f"{name:<12}{net.n:>6}{len(net.gens):>6}{len(net.branches):>6}")
    return 0


def cmd_compare(args) -> int:
    net = _load(args.case)
    print(net.ybus_summary())
    results = []
    for algo in ("nr", "fd"):
        try:
            r = solve(net.clone(), PFOptions(algorithm=algo, tol=args.tol,
                                             enforce_q_limits=args.q_limits))
            results.append(r)
        except Exception as exc:
            print(f"{algo.upper()} 失败：{exc}")
    print()
    print(f"{'算法':<6}{'收敛':<6}{'迭代':>5}{'最大不平衡':>14}{'最小电压':>10}{'损耗MW':>9}")
    for r in results:
        print(f"{r.options.algorithm.upper():<6}{'是' if r.converged else '否':<6}"
              f"{r.iterations:>5}{r.history[-1]:>14.2e}{min(r.vm):>10.4f}"
              f"{r.total_loss_mw:>9.4f}")
    return 0


def _load_system(args):
    """构造 TwoAxisSystem（timesim / cct 共用）。"""
    net = _load(args.case)
    machines, freq = _load_machines(args.machines, "fourth")
    freq = args.freq if args.freq else freq
    avrs, tgs, psss = ([], [], [])
    if args.controllers:
        avrs, tgs, psss = _load_controllers(args.controllers)
    load_kwargs = {}
    if getattr(args, "load_model", None):
        load_kwargs["load_model"] = args.load_model
    if getattr(args, "v_switch", None) is not None:
        load_kwargs["v_switch"] = args.v_switch
    zip_arg = getattr(args, "zip", None)
    if zip_arg:
        try:
            load_kwargs["zip_weights"] = tuple(float(x) for x in zip_arg.split(","))
        except ValueError:
            raise ValueError("--zip 格式应为 wz,wi,wp（三个数，和为 1）")
    from .two_axis import TwoAxisSystem
    return TwoAxisSystem(net, machines, freq=freq,
                         avr=avrs or None, tg=tgs or None, pss=psss or None,
                         **load_kwargs)


def cmd_cpf(args) -> int:
    net = _load(args.case)
    curve = continuation(net, CPFOptions(step=args.step,
                                         max_points=args.max_points))
    print(curve.summary())
    if args.json:
        path = io.write_dict({'case': net.name,
                              'lambda_max': curve.lambda_max,
                              'lam': curve.lam,
                              'vm': curve.vm}, args.json)
        print(f"\n已写出 {path}")
    return 0 if curve.lam else 1


def cmd_sc(args) -> int:
    net = _load(args.case)
    counts = {}
    for g in net.gens:
        if g.in_service:
            counts[g.bus] = counts.get(g.bus, 0) + 1
    # 同母线多机按台数并联折算次暂态电抗
    machines = {b: args.xpp / c for b, c in counts.items()}
    zf = 1j * args.xf
    if args.bus is not None:
        r = fault_current(net, args.bus, zf=zf, machines=machines)
        print(r.summary())
        v = fault_voltages(net, args.bus, zf=zf, machines=machines)
        print(f"故障后最低母线电压 {float(np.min(np.abs(v))):.4f} pu")
        return 0
    rows = sc_scan(net, machines=machines, zf=zf)
    print(f"{'母线':>6}{'|I_f| pu':>12}{'|I_f| kA':>11}")
    for r in rows[:args.top]:
        ka = r.current_ka
        ka_txt = f"{ka:>11.3f}" if np.isfinite(ka) else f"{'-':>11}"
        print(f"{r.bus:>6}{abs(r.current_pu):>12.4f}{ka_txt}")
    return 0


def cmd_timesim(args) -> int:
    ss = _load_system(args)
    if args.fault_bus is not None:
        events = [(0.0, lambda s: s.apply_fault(args.fault_bus, args.yfault)),
                  (args.clear, lambda s: s.clear_faults())]
        t, X, _marks, info = simulate_events(
            ss, events, t_end=args.t_end, dt=args.dt,
            integrator=args.integrator)
    else:
        dx0 = np.zeros(ss.n_states)
        dx0[ss.i_delta[0]] = args.perturb
        t, X = simulate(ss, dx0=dx0, t_end=args.t_end, dt=args.dt,
                        integrator=args.integrator)
        info = {"converged": True, "t_diverged": None, "reason": None}

    res = slip_criterion(ss, t, X)
    print(f"[{ss.net.name}] 时域：{len(t) - 1} 步，"
          f"收敛={'是' if info['converged'] else '否'}")
    if not info["converged"]:
        print(f"  在 t={info['t_diverged']:.4f} s 发散：{info.get('reason')}")
    print(f"  最大 |δ−δ_COI| = {res['max_angle_deg']:.2f}°"
          + ("（失步）" if res["unstable"] else "（稳定）"))
    if args.json:
        path = io.write_dict({
            'case': ss.net.name,
            'converged': info['converged'],
            't_diverged': info['t_diverged'],
            'max_angle_deg': res['max_angle_deg'],
            'unstable': res['unstable'],
            't': t.tolist()}, args.json)
        print(f"\n已写出 {path}")
    return 0 if info["converged"] else 1


def cmd_cct(args) -> int:
    def build():
        return _load_system(args)

    res = critical_clearing_time(build, args.fault_bus, yfault=args.yfault,
                                 t_end=args.t_end, dt=args.dt,
                                 integrator=args.integrator, tol=args.tol)
    if res["cct"] is None:
        print(f"[{args.case}] CCT：{res.get('note')}")
    else:
        print(f"[{args.case}] CCT ≈ {res['cct']:.4f} s"
              f"（lower={res['lower']:.4f}, upper={res['upper']:.4f}，"
              f"{res['trials']} 次试探）")
    if args.json:
        path = io.write_dict({'case': args.case, **res}, args.json)
        print(f"\n已写出 {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pypss", description="Python 电力系统仿真内核")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, with_algo=True):
        sp.add_argument("case", nargs="?", default="case14", help="算例名，如 case14")
        if with_algo:
            sp.add_argument("--algorithm", "-a", choices=["nr", "fd"], default="nr",
                            help="nr=牛顿拉夫逊  fd=快速解耦")
        sp.add_argument("--tol", type=float, default=1e-10, help="收敛判据")
        sp.add_argument("--max-iter", type=int, default=30)
        sp.add_argument("--init", choices=["flat", "warm"], default="flat")
        sp.add_argument("--q-limits", action="store_true", help="启用 PV 无功越限转 PQ")
        sp.add_argument("--verbose", "-v", action="store_true")

    pf = sub.add_parser("pf", help="潮流计算")
    common(pf)
    pf.add_argument("--json", help="结果导出到 JSON")
    pf.add_argument("--csv", help="母线结果导出到 CSV")
    pf.add_argument("--show-buses", action="store_true", help="打印全部母线")
    pf.set_defaults(func=cmd_pf)

    n1 = sub.add_parser("n1", help="N-1 扫描")
    common(n1)
    n1.add_argument("--top", type=int, default=10, help="只显示前 N 条")
    n1.add_argument("--json", help="结果导出到 JSON")
    n1.set_defaults(func=cmd_n1)

    cs = sub.add_parser("cases", help="列出算例")
    cs.set_defaults(func=cmd_cases)

    ssa = sub.add_parser("ssa", help="小信号稳定分析（经典模型）")
    ssa.add_argument("case", nargs="?", default="case9", help="算例（需配套 *_machines.json）")
    ssa.add_argument("--model", choices=["classical", "third", "fourth", "sixth"],
                     default="classical",
                     help="classical=二阶 third=三阶 fourth=四阶双轴 sixth=六阶")
    ssa.add_argument("--machines", help="机组参数 JSON（fourth/sixth 必填）")
    ssa.add_argument("--controllers", help="控制器参数 JSON（AVR/调速器/PSS）")
    ssa.add_argument("--freq", type=float, default=None, help="系统频率 Hz（默认取参数文件）")
    ssa.add_argument("--json", help="结果导出到 JSON")
    ssa.set_defaults(func=cmd_ssa)

    cmp_ = sub.add_parser("compare", help="两种算法对照")
    common(cmp_, with_algo=False)
    cmp_.set_defaults(func=cmd_compare)

    cpf = sub.add_parser("cpf", help="连续潮流（负荷裕度）")
    cpf.add_argument("case", nargs="?", default="case39")
    cpf.add_argument("--step", type=float, default=0.02)
    cpf.add_argument("--max-points", type=int, default=400)
    cpf.add_argument("--json")
    cpf.set_defaults(func=cmd_cpf)

    sc = sub.add_parser("sc", help="三相短路")
    sc.add_argument("case", nargs="?", default="case9")
    sc.add_argument("--bus", type=int, default=None)
    sc.add_argument("--xpp", type=float, default=0.1, help="机组次暂态电抗 pu")
    sc.add_argument("--xf", type=float, default=0.0, help="故障电抗 pu")
    sc.add_argument("--top", type=int, default=10)
    sc.set_defaults(func=cmd_sc)

    ts = sub.add_parser("timesim", help="时域仿真（可带故障事件）")
    ts.add_argument("case", nargs="?", default="wscc9")
    ts.add_argument("--machines", required=True, help="机组参数 JSON")
    ts.add_argument("--controllers", help="控制器参数 JSON")
    ts.add_argument("--freq", type=float, default=None)
    ts.add_argument("--fault-bus", type=int, default=None,
                    help="省略时做小扰动仿真")
    ts.add_argument("--yfault", type=complex, default=10.0,
                    help="故障并联导纳 pu；感性请传 -10j（=1/(j0.1)）")
    ts.add_argument("--clear", type=float, default=0.1, help="故障切除时间 s")
    ts.add_argument("--t-end", type=float, default=1.0)
    ts.add_argument("--dt", type=float, default=1e-3)
    ts.add_argument("--integrator", choices=["rk4", "trapz"], default="trapz")
    ts.add_argument("--perturb", type=float, default=1e-6)
    ts.add_argument("--load-model", choices=["constant", "zip"], default=None)
    ts.add_argument("--zip", help="ZIP 权重 wz,wi,wp（和为 1）")
    ts.add_argument("--v-switch", type=float, default=None,
                    help="低压转恒阻抗的阈值 pu，如 0.7")
    ts.add_argument("--json")
    ts.set_defaults(func=cmd_timesim)

    ct = sub.add_parser("cct", help="极限切除时间")
    ct.add_argument("case", nargs="?", default="wscc9")
    ct.add_argument("--machines", required=True)
    ct.add_argument("--controllers")
    ct.add_argument("--freq", type=float, default=None)
    ct.add_argument("--fault-bus", type=int, required=True)
    ct.add_argument("--yfault", type=complex, default=10.0,
                    help="故障并联导纳 pu；感性请传 -10j")
    ct.add_argument("--t-end", type=float, default=1.2)
    ct.add_argument("--dt", type=float, default=5e-3)
    ct.add_argument("--integrator", choices=["rk4", "trapz"], default="trapz")
    ct.add_argument("--tol", type=float, default=0.02)
    ct.add_argument("--load-model", choices=["constant", "zip"], default=None)
    ct.add_argument("--zip", help="ZIP 权重 wz,wi,wp（和为 1）")
    ct.add_argument("--v-switch", type=float, default=None)
    ct.add_argument("--json")
    ct.set_defaults(func=cmd_cct)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"[算例错误] {exc}")
        return 2
    except IslandError as exc:
        print(f"[拓扑错误] {exc}")
        return 2
    except RuntimeError as exc:
        print(f"[求解错误] {exc}")
        return 2
    except KeyboardInterrupt:
        return 130
