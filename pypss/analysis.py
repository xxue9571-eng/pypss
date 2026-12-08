"""分析功能：越限检查、N-1 扫描、结果对比。

N-1 的思路：逐条支路退出运行 → 重新组 Ybus → 重算潮流 → 记录越限严重程度。
这是调度和规划里最常用的一类校核，也是最适合自动化的分析。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .network import IslandError, Network
from .powerflow import PFError, PFOptions, PFResult, solve


@dataclass
class Contingency:
    branch_idx: int
    f: int
    t: int
    solved: bool
    converged: bool = False
    note: str = ""
    min_vm: float = float("nan")
    max_loading: float = float("nan")
    n_vm_low: int = 0
    n_overload: int = 0
    severity: float = 0.0
    # 显式状态，避免让调用方去猜 severity 的哨兵值：
    #   ok / not_converged / islanded / failed
    status: str = "ok"

    def as_dict(self):
        return {
            "branch_idx": self.branch_idx, "from": self.f, "to": self.t,
            "solved": self.solved, "converged": self.converged, "note": self.note,
            "min_vm": round(self.min_vm, 6) if self.solved else None,
            "max_loading": round(self.max_loading, 3) if self.solved else None,
            "n_vm_low": self.n_vm_low, "n_overload": self.n_overload,
            "severity": round(self.severity, 3),
            "status": self.status,
        }


def _severity(res: PFResult) -> float:
    """越限严重度：电压偏差按 pu 累计（只算 PQ 母线），过载按超载百分比累计。"""
    from .network import PQ

    opt = res.options
    score = 0.0
    for k, b in enumerate(res.net.buses):
        if not opt.check_pv_buses and b.type != PQ:
            continue
        lo = opt.vm_min if opt.vm_min is not None else b.vmin
        hi = opt.vm_max if opt.vm_max is not None else b.vmax
        if res.vm[k] < lo:
            score += (lo - res.vm[k]) * 100.0
        elif res.vm[k] > hi:
            score += (res.vm[k] - hi) * 100.0
    for _f, _t, pct in res.violations()["overload"]:
        score += (pct - opt.loading_max) / 100.0
    return score


def n1_scan(net: Network, options: Optional[PFOptions] = None,
            only_inservice: bool = True) -> List[Contingency]:
    """对所有支路做 N-1，返回按严重度降序排列的结果。"""
    opt = options or PFOptions()
    rows: List[Contingency] = []
    for br in net.branches:
        if only_inservice and not br.in_service:
            continue
        c = Contingency(branch_idx=br.idx, f=br.f, t=br.t, solved=False)
        work = net.clone()
        target = work.branches[br.idx]
        if not target.in_service:
            continue
        target.in_service = False
        work._build_ybus()
        try:
            res = solve(work, PFOptions(**{**opt.__dict__, "init": "flat"}))
        except IslandError as exc:
            c.note = f"形成孤岛：{exc.buses[:6]}"
            c.severity = 999.0
            c.status = "islanded"
            rows.append(c)
            continue
        except (PFError, ZeroDivisionError) as exc:
            c.note = f"求解失败：{exc}"
            c.severity = 998.0
            c.status = "failed"
            rows.append(c)
            continue
        c.solved = True
        c.converged = res.converged
        c.min_vm = min(res.vm)
        c.max_loading = max(res.loading_percent) if res.loading_percent else 0.0
        v = res.violations()
        c.n_vm_low = len(v["vm_low"]) + len(v["vm_high"])
        c.n_overload = len(v["overload"])
        c.severity = _severity(res) if res.converged else 997.0
        c.status = "ok" if res.converged else "not_converged"
        rows.append(c)
    rows.sort(key=lambda x: x.severity, reverse=True)
    return rows


def compare(results: List[PFResult]) -> str:
    """并排比较多个潮流结果（用于算法对照）。"""
    lines = [f"{'算例':<10}{'算法':<6}{'收敛':<6}{'迭代':>5}{'最小电压':>10}{'最大负载%':>11}"]
    for r in results:
        lines.append(f"{r.net.name:<10}{r.options.algorithm.upper():<6}"
                     f"{'是' if r.converged else '否':<6}{r.iterations:>5}"
                     f"{min(r.vm):>10.4f}{max(r.loading_percent, default=0):>11.2f}")
    return "\n".join(lines)
