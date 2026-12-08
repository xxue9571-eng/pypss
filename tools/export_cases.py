"""把 PYPOWER 自带的标准算例导出为项目内的 JSON 数据文件。

只在开发期运行一次；生成的 data/*.json 随项目一起走，运行时不依赖 pypower。

用法：python tools/export_cases.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# 名称 -> pypower.api 里的构造函数名
CASES = {
    "case5": "case5",
    "case9": "case9",
    "case14": "case14",
    "case30": "case30",
    "case39": "case39",
    "case57": "case57",
    "case118": "case118",
}


def export(name: str, fn) -> dict:
    case = fn()
    out = {
        "name": name,
        "baseMVA": float(case["baseMVA"]),
        "bus": [[float(v) for v in row] for row in case["bus"]],
        "gen": [[float(v) for v in row] for row in case["gen"]],
        "branch": [[float(v) for v in row] for row in case["branch"]],
    }
    path = DATA / f"{name}.json"
    path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    return {
        "name": name,
        "buses": len(out["bus"]),
        "gens": len(out["gen"]),
        "branches": len(out["branch"]),
        "kb": round(path.stat().st_size / 1024, 1),
    }


def main() -> int:
    try:
        import pypower.api as ppa
    except ImportError:
        print("需要 pypower：pip install --only-binary=:all: pypower -i https://pypi.org/simple")
        return 1

    DATA.mkdir(exist_ok=True)
    print(f"导出到 {DATA}")
    print(f"{'算例':<10}{'母线':>6}{'机组':>6}{'支路':>6}{'大小KB':>9}")
    for name, attr in CASES.items():
        try:
            info = export(name, getattr(ppa, attr))
        except Exception as exc:                 # 单个算例失败不影响其余
            print(f"{name:<10} 失败: {exc}")
            continue
        print(f"{info['name']:<10}{info['buses']:>6}{info['gens']:>6}"
              f"{info['branches']:>6}{info['kb']:>9}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
