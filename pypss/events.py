"""事件拓扑：故障 / 断线 / 恢复（供 TwoAxisSystem 之外的动态模型复用）。

`TwoAxisSystem` 自带一套带导纳延拓的版本；六阶 / 5.3 / 8 阶用这里的简化版：
直接改 `Y`、把故障母线负荷置零、重置电压暖启动。足够支撑
`simulate_events` 的常规“故障 → 切除 → 断线”流程。
"""
from __future__ import annotations

import numpy as np


class EventMixin:
    def _init_events(self):
        self.Y_base = np.array(self.Y, dtype=complex)
        self.faulted = set()      # 故障母线（索引）
        self._fault_y = {}        # 故障母线 -> 并联导纳
        self._tripped = set()     # 已断开的支路序号

    def _rebuild_y(self):
        y = np.array(self.Y_base, dtype=complex)
        for index in self._tripped:
            yff, yft, ytf, ytt = self.net.br_adm[index]
            br = self.net.branches[index]
            i = self.net.bus_index(br.f)
            j = self.net.bus_index(br.t)
            y[i, i] -= yff
            y[i, j] -= yft
            y[j, i] -= ytf
            y[j, j] -= ytt
        for fb, yf in self._fault_y.items():
            y[fb, fb] += yf
        self.Y = y

    def _refresh_loads(self):
        self.p_load = np.array([b.pd for b in self.net.buses], dtype=float)
        self.q_load = np.array([b.qd for b in self.net.buses], dtype=float)
        for fb in self._fault_y:
            self.p_load[fb] = 0.0
            self.q_load[fb] = 0.0

    def apply_fault(self, bus: int, yfault: complex = 20.0):
        """在指定母线加短路（并联导纳，单位 pu，可为复数）。

        保留故障前的电压暖启动：故障后的解通常离它不远，比平启动稳。
        """
        fb = self.net.bus_index(bus)
        if fb in self._fault_y:
            return
        self._fault_y[fb] = complex(yfault)
        self.faulted.add(fb)
        self._rebuild_y()
        self._refresh_loads()

    def clear_faults(self):
        """清除所有故障，保留断线。"""
        self._fault_y.clear()
        self.faulted.clear()
        self._rebuild_y()
        self._refresh_loads()
        self._v_last = None
        self._th_last = None

    def trip_branch(self, index: int):
        """断开一条支路；重复调用不会重复扣导纳。"""
        if index in self._tripped or not self.net.branches[index].in_service:
            return
        self._tripped.add(index)
        self._rebuild_y()
        self._v_last = None
        self._th_last = None

    def restore_network(self):
        """恢复到基准网络：清掉所有故障、断线，并恢复负荷。"""
        self._tripped.clear()
        self._fault_y.clear()
        self.faulted.clear()
        self._rebuild_y()
        self._refresh_loads()
        self._v_last = None
        self._th_last = None
