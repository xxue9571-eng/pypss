"""结果导出：JSON / CSV，方便接别的工具或丢进报表。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Optional

from .analysis import Contingency
from .powerflow import PFResult


def result_to_dict(res: PFResult) -> dict:
    net = res.net
    return {
        "case": net.name,
        "algorithm": res.options.algorithm,
        "converged": res.converged,
        "iterations": res.iterations,
        "max_mismatch": res.max_mismatch(),
        "losses": {"p_mw": res.total_loss_mw, "q_mvar": res.total_loss_mvar},
        "buses": [
            {"bus": b.i, "type": b.type, "vm_pu": res.vm[k],
             "va_deg": res.va[k] * 180.0 / 3.141592653589793,
             "pd_mw": b.pd * net.baseMVA, "qd_mvar": b.qd * net.baseMVA}
            for k, b in enumerate(net.buses)
        ],
        "generators": [
            {"bus": bus, "pg_mw": pg, "qg_mvar": qg}
            for bus, pg, qg in res.gen_output()
        ],
        "branches": [
            {"from": f, "to": t, "pf_mw": pf * net.baseMVA, "qf_mvar": qf * net.baseMVA,
             "pt_mw": pt * net.baseMVA, "qt_mvar": qt * net.baseMVA,
             "loading_percent": res.loading_percent[i]}
            for i, (f, t, pf, qf, pt, qt) in enumerate(res.branch_flows)
        ],
        "violations": {
            "vm_low": [{"bus": i, "vm_pu": v} for i, v in res.violations()["vm_low"]],
            "vm_high": [{"bus": i, "vm_pu": v} for i, v in res.violations()["vm_high"]],
            "overload": [{"from": f, "to": t, "loading_percent": p}
                         for f, t, p in res.violations()["overload"]],
        },
    }


def write_dict(data: dict, path) -> Path:
    """任意可序列化结构写到 JSON（小信号分析结果用这个）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def write_json(res: PFResult, path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result_to_dict(res), indent=2, ensure_ascii=False),
                 encoding="utf-8")
    return p


def write_bus_csv(res: PFResult, path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["bus", "type", "vm_pu", "va_deg", "pd_mw", "qd_mvar"])
        for k, b in enumerate(res.net.buses):
            w.writerow([b.i, b.type, f"{res.vm[k]:.6f}",
                        f"{res.va[k] * 180.0 / 3.141592653589793:.6f}",
                        f"{b.pd * res.net.baseMVA:.4f}",
                        f"{b.qd * res.net.baseMVA:.4f}"])
    return p


def contingencies_to_dict(rows) -> dict:
    return {"count": len(rows), "contingencies": [r.as_dict() for r in rows]}
