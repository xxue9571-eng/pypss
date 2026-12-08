"""算例加载：从 data/*.json 读取 MATPOWER 格式的算例数据。

数据格式与 MATPOWER 的 mpc 完全一致（1-based 母线编号）：
  bus    : bus_i, type, Pd, Qd, Gs, Bs, area, Vm, Va, baseKV, zone, Vmax, Vmin
  gen    : bus, Pg, Qg, Qmax, Qmin, Vg, mBase, status, Pmax, Pmin, ...
  branch : fbus, tbus, r, x, b, rateA, rateB, rateC, ratio, angle, status, angmin, angmax

这样以后要支持 .m / .raw 文件，只需要换一个 loader，不动内核。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List


def _find_data_dir() -> Path:
    """数据目录：环境变量 > 仓库内 data/ > 安装后的 share/pypss/data。"""
    env = os.environ.get("PYPSS_DATA_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent
    for cand in (here.parent / "data",
                 Path(sys.prefix) / "share" / "pypss" / "data"):
        if cand.is_dir():
            return cand
    return here.parent / "data"


DATA_DIR = _find_data_dir()

_ALIASES = {
    "5": "case5", "9": "case9", "14": "case14", "30": "case30",
    "39": "case39", "57": "case57", "118": "case118",
}


def _is_case_file(path: Path) -> bool:
    """只把 MATPOWER 格式（bus/gen/branch/baseMVA）的 JSON 当算例。

    data/ 下还放着机组参数（case9_machines.json）和控制器配置
    （wscc9_pss.json 等），它们不是算例，不能出现在 `pypss cases` 里。
    """
    try:
        head = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(head, dict):
        return False
    return all(key in head for key in ("baseMVA", "bus", "branch"))


def available() -> List[str]:
    if not DATA_DIR.is_dir():
        return []
    return sorted(p.stem for p in DATA_DIR.glob("*.json") if _is_case_file(p))


def resolve(name: str) -> str:
    """把 case14 / 14 / ieee14 之类的写法统一成 case14。"""
    raw = str(name or "case14").strip().lower()
    for prefix in ("ieee", "case_", "case-"):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
    raw = raw.replace("_", "").replace("-", "")
    if raw in _ALIASES:
        return _ALIASES[raw]
    if raw.startswith("case") and raw[4:] in _ALIASES:
        return _ALIASES[raw[4:]]
    return raw


# 兼容旧名
_resolve = resolve


def load(name: str = "case14") -> Dict:
    key = _resolve(name)
    path = DATA_DIR / f"{key}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"找不到算例 {name!r}（解析为 {key}）。"
            f"可用：{', '.join(available()) or '（data 目录为空，先跑 tools/export_cases.py）'}"
        )
    case = json.loads(path.read_text(encoding="utf-8"))
    case["name"] = key
    return case
