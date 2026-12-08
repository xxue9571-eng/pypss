"""生成控制器组合的 PSAT 算例，供与 pypss 逐特征值对标。

组合（控制器都挂在母线 1/2/3 上，与 data/wscc9_*.json 一致）：
    avr       三台 AVR
    tg        两台调速器（母线 1、2），无励磁
    avr_tg    三台 AVR + 两台调速器
    avr_pss   三台 AVR + 三台 PSS
    all       三台 AVR + 两台调速器 + 三台 PSS
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "psat_wscc9.m"
OUT = ROOT / "data" / "ctl"
OUT.mkdir(exist_ok=True)

base = BASE.read_text(encoding="utf-8")

AVR = """Exc.con = [ ...
   {syn}  2  5  -5  20  0.2  0.063  0.35  0.01  0.314  0.001  0.0039  1.555;
];
"""
TG = """Tg.con = [ ...
   {syn}  2  1  0.05  1.0  0.1  0.1  0.3;
];
"""
PSS = """Pss.con = [ ...
   {syn}  2  1  0.20  -0.20  10  10  0.10  0.05  0.10  0.05  1  0.01  0  0  0  0  0  0  0  0  0;
];
"""


def block(tpl, syns):
    body = tpl.split("[ ...\n", 1)[1].rsplit("];", 1)[0]
    line_tpl = body.split("\n")[0].strip()
    lines = []
    for s in syns:
        vals = line_tpl.split()
        vals[0] = str(s)
        lines.append("  " + "  ".join(vals) + ";")
    head = tpl.split("[ ...\n", 1)[0]
    return head + "[ ...\n" + "\n".join(lines) + "\n];\n"


combos = {
    "avr": [("avr", [1, 2, 3])],
    "tg": [("tg", [3, 1])],
    "avr_tg": [("avr", [1, 2, 3]), ("tg", [3, 1])],
    "avr_pss": [("avr", [1, 2, 3]), ("pss", [1, 2, 3])],
    "all": [("avr", [1, 2, 3]), ("tg", [3, 1]), ("pss", [1, 2, 3])],
}
TPL = {"avr": AVR, "tg": TG, "pss": PSS}
NAME = {"avr": "Exc", "tg": "Tg", "pss": "Pss"}

for name, parts in combos.items():
    text = base + "\n"
    for kind, syns in parts:
        text += block(TPL[kind], syns) + "\n"
    (OUT / (name + ".m")).write_text(text, encoding="utf-8")
    print("wrote", name + ".m")
