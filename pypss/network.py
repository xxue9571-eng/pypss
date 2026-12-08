"""网络模型：母线 / 支路 / 发电机 / 节点导纳矩阵 Ybus / 孤岛检测。

约定：
  - 内部全部用标幺值（pu）和弧度
  - 母线编号沿用 MATPOWER 的 1-based 编号，内部索引通过 pos 映射
  - Ybus 严格按 MATPOWER 的变压器支路公式构造，便于逐元素对数
"""
from __future__ import annotations

import cmath
from collections import deque
from typing import Dict, List

PQ, PV, SLACK = 1, 2, 3
DEG = 3.141592653589793 / 180.0


class IslandError(RuntimeError):
    def __init__(self, buses):
        self.buses = list(buses)
        super().__init__(
            f"算例不连通：母线 {self.buses} 与平衡节点之间没有通路（孤岛）")


class Bus:
    __slots__ = ("i", "type", "pd", "qd", "gs", "bs", "area", "vm", "va",
                 "base_kv", "zone", "vmax", "vmin")

    def __init__(self, row, base_mva):
        (i, type_, pd, qd, gs, bs, self.area, self.vm, va,
         self.base_kv, self.zone, self.vmax, self.vmin) = row
        self.i = int(i)
        self.type = int(type_)
        self.pd = pd / base_mva
        self.qd = qd / base_mva
        self.gs = gs / base_mva
        self.bs = bs / base_mva
        self.va = va * DEG

    def __repr__(self):
        return f"<Bus {self.i} type={self.type} V={self.vm:.4f}>"


class Branch:
    __slots__ = ("idx", "f", "t", "r", "x", "b", "rate_a", "tap", "shift",
                 "in_service")

    def __init__(self, idx, row):
        # MATPOWER branch 列：fbus, tbus, r, x, b, rateA, rateB, rateC,
        #                     ratio, angle, status, angmin, angmax
        (self.f, self.t, self.r, self.x, self.b, self.rate_a,
         _rate_b, _rate_c, ratio, angle, status) = row[:11]
        self.idx = idx
        self.f = int(self.f)
        self.t = int(self.t)
        self.tap = ratio if ratio else 1.0
        self.shift = angle * DEG
        self.in_service = bool(status)

    def __repr__(self):
        return f"<Branch {self.f}-{self.t}>"


class Gen:
    __slots__ = ("idx", "bus", "pg", "qg", "qmax", "qmin", "vg", "in_service")

    def __init__(self, idx, row, base_mva):
        # MATPOWER gen 列：bus, Pg, Qg, Qmax, Qmin, Vg, mBase, status, Pmax, Pmin, ...
        (self.bus, pg, self.qg, self.qmax, self.qmin, self.vg,
         _mbase, status, _pmax) = row[:9]
        self.idx = idx
        self.bus = int(self.bus)
        self.pg = pg / base_mva
        self.qg = self.qg / base_mva
        self.qmax /= base_mva
        self.qmin /= base_mva
        self.in_service = bool(status)

    def __repr__(self):
        return f"<Gen@{self.bus} P={self.pg:.3f}>"


class Network:
    def __init__(self, case: dict):
        self.case = case
        self.name = case.get("name", "case")
        self.baseMVA = float(case["baseMVA"])
        self.buses: List[Bus] = [Bus(r, self.baseMVA) for r in case["bus"]]
        self.branches: List[Branch] = [Branch(i, r) for i, r in enumerate(case["branch"])]
        self.gens: List[Gen] = [Gen(i, r, self.baseMVA) for i, r in enumerate(case["gen"])]
        self.pos: Dict[int, int] = {b.i: k for k, b in enumerate(self.buses)}
        self.br_adm = []
        self.ybus: List[List[complex]] = []
        self._build_ybus()

    def clone(self) -> "Network":
        """按原始算例重建一份，用于 N-1 之类的“改完再算”。"""
        return Network(self.case)

    # ---------------- 基本属性 ----------------
    @property
    def n(self) -> int:
        return len(self.buses)

    @property
    def slack_index(self) -> int:
        for k, b in enumerate(self.buses):
            if b.type == SLACK:
                return k
        raise RuntimeError("算例里没有平衡节点（type=3）")

    @property
    def pv(self) -> List[int]:
        return [k for k, b in enumerate(self.buses) if b.type == PV]

    @property
    def pq(self) -> List[int]:
        return [k for k, b in enumerate(self.buses) if b.type == PQ]

    def bus_index(self, bus_id) -> int:
        if bus_id in self.pos:
            return self.pos[bus_id]
        raise KeyError(f"母线 {bus_id} 不存在")

    # ---------------- 注入功率 ----------------
    def injections(self):
        """给定注入 (P, Q)，pu，已扣除负荷。只统计在运机组。"""
        p = [0.0] * self.n
        q = [0.0] * self.n
        for g in self.gens:
            if not g.in_service:
                continue
            k = self.pos[g.bus]
            p[k] += g.pg
            q[k] += g.qg
        for k, b in enumerate(self.buses):
            p[k] -= b.pd
            q[k] -= b.qd
        return p, q

    # ---------------- Ybus ----------------
    def _build_ybus(self):
        n = self.n
        y = [[0j] * n for _ in range(n)]
        self.br_adm = []
        for br in self.branches:
            if not br.in_service:
                self.br_adm.append((0j, 0j, 0j, 0j))
                continue
            f = self.pos[br.f]
            t = self.pos[br.t]
            ys = 1.0 / complex(br.r, br.x) if (br.r or br.x) else 0j
            bc = br.b / 2.0
            tap = br.tap * cmath.exp(1j * br.shift)
            yff = (ys + 1j * bc) / (tap * tap.conjugate())
            yft = -ys / tap.conjugate()
            ytf = -ys / tap
            ytt = ys + 1j * bc
            self.br_adm.append((yff, yft, ytf, ytt))
            y[f][f] += yff
            y[f][t] += yft
            y[t][f] += ytf
            y[t][t] += ytt
        for k, b in enumerate(self.buses):
            y[k][k] += complex(b.gs, b.bs)
        self.ybus = y

    # ---------------- 拓扑 ----------------
    def islands(self) -> List[List[int]]:
        """按在运支路做连通分量，返回各分量里的母线编号。"""
        adj: Dict[int, List[int]] = {b.i: [] for b in self.buses}
        for br in self.branches:
            if not br.in_service:
                continue
            adj[br.f].append(br.t)
            adj[br.t].append(br.f)
        seen = set()
        out = []
        for b in self.buses:
            if b.i in seen:
                continue
            comp = []
            dq = deque([b.i])
            seen.add(b.i)
            while dq:
                cur = dq.popleft()
                comp.append(cur)
                for nxt in adj[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        dq.append(nxt)
            out.append(sorted(comp))
        return out

    def check_connected(self):
        comps = self.islands()
        if len(comps) <= 1:
            return
        slacks = {b.i for b in self.buses if b.type == SLACK}
        main = max(comps, key=len)
        orphans = [i for comp in comps if comp is not main for i in comp]
        if slacks - set(main) and not slacks & set(main):
            raise IslandError(orphans)
        if orphans:
            raise IslandError(orphans)

    def ybus_summary(self) -> str:
        nz = sum(1 for i in range(self.n) for j in range(self.n) if self.ybus[i][j] != 0)
        return (f"{self.name}: {self.n} 母线, "
                f"{sum(1 for b in self.branches if b.in_service)} 支路, "
                f"{sum(1 for g in self.gens if g.in_service)} 机组, "
                f"Ybus 非零 {nz} 个（对角 {self.n}）")

    def __repr__(self):
        return f"<Network {self.name} n={self.n}>"
