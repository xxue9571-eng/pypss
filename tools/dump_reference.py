"""把 PYPOWER 的参考解打印出来，用于写进 golden 基准（人工核对用）。

用法：python tools/dump_reference.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pypower.api import case14, runpf


def main():
    results, success = runpf(case14())
    if not success:
        raise SystemExit("未收敛")
    b = results["bus"]
    g = results["gen"]
    br = results["branch"]
    out = {
        "vm": [round(float(row[7]), 9) for row in b],
        "va_deg": [round(float(row[8]), 9) for row in b],
        "pg_mw": [round(float(row[1]), 6) for row in g],
        "qg_mvar": [round(float(row[2]), 6) for row in g],
        "branch": [
            {
                "f": int(row[0]),
                "t": int(row[1]),
                "pf_mw": round(float(row[13]), 6),
                "qf_mvar": round(float(row[14]), 6),
                "pt_mw": round(float(row[15]), 6),
                "qt_mvar": round(float(row[16]), 6),
            }
            for row in br
        ],
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
