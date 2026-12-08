# pypss

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Version](https://img.shields.io/badge/version-0.3.0-informational)
![Tests](https://img.shields.io/badge/tests-259%20passed-brightgreen)
![Benchmark](https://img.shields.io/badge/PSAT%20R2026b-verified-success)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

**`pypss`** 是一个基于 Python 的电力系统稳态、小信号与暂态稳定仿真内核，覆盖交流潮流、N-1 扫描、连续潮流（CPF）、三相短路、2~8 阶同步机小信号分析以及大扰动时域暂态仿真。动态模型方程与 PSAT（`@SYclass` / `@AVclass` / `@TGclass` / `@PSclass`）严格对齐，并经 259 项自动化测试与 MATLAB PSAT 实跑基准验证。

---

## 目录

- [核心功能与架构](#核心功能与架构)
- [安装与快速开始](#安装与快速开始)
- [数学模型与暂态原理](#数学模型与暂态原理)
  - [1. 符号与坐标约定](#1-符号与坐标约定)
  - [2. 静态网络与稳态分析](#2-静态网络与稳态分析)
  - [3. 电力系统 DAE 与负荷模型](#3-电力系统-dae-与负荷模型)
  - [4. 同步发电机模型（2 阶 ~ 8 阶）](#4-同步发电机模型2-阶--8-阶)
  - [5. 控制系统模型（AVR / 调速器 / PSS）](#5-控制系统模型avr--调速器--pss)
  - [6. 小信号稳定与 Schur 补](#6-小信号稳定与-schur-补)
  - [7. 暂态时域仿真与稳定判据](#7-暂态时域仿真与稳定判据)
- [精度验证与性能基准](#精度验证与性能基准)
- [使用注意事项与 FAQ](#使用注意事项与-faq)
- [目录结构与测试](#目录结构与测试)

---

## 核心功能与架构

| 类别 | 功能说明 |
|---|---|
| **内置算例** | `case9` / `14` / `30` / `39` / `57` / `118` 及 `wscc9`（含机组与控制器参数） |
| **交流潮流** | 极坐标 Newton-Raphson、快速解耦 XB、PV 无功越限转 PQ、孤岛检测 |
| **静态分析** | 电压/支路越限检查、N-1 安全扫描（按严重度排序） |
| **连续潮流** | 弧长法预测-校正，求解电压稳定负荷裕度 $\lambda_{\max}$ 与鼻点，支持自定义母线加权增长 |
| **短路计算** | $Z_{\text{bus}}$ 法三相短路（含次暂态电抗 $X''_d$ 与过渡阻抗 $Z_f$ ），输出短路电流与全网残压 |
| **负荷模型** | 恒功率（默认）、ZIP 多项式、低压连续切换恒阻抗（`v_switch`，支持强短路求解） |
| **同步机模型** | 二阶经典、三阶（ $E'_q$ ）、四阶双轴（Model IV）、五阶（5.1 / 5.2 / 5.3 磁链）、六阶（Model VI）、八阶完整（Model VIII） |
| **控制系统** | AVR（Type 1/2/3，含 Anti-windup 限幅）、PSS（Type 1~5，支持转速/有功/电压输入）、调速器 TG（Type 1~6） |
| **时域仿真** | 显式 RK4 / 隐式梯形法（A-stable + 稀疏 LU）；支持短路/切除/断线事件、导纳延拓及代数轨迹（`vm/va/pe`）记录 |
| **暂态判据** | 惯量中心（COI）功角、失步判据（ $\lvert \delta_i - \delta_{\text{COI}} \rvert > 180^\circ$ ）、极限切除时间（CCT）二分搜索 |
| **接口与输出** | CLI 命令行工具 `pypss`、Python API、终端报表、JSON / CSV 导出 |

```mermaid
flowchart TD
    A["算例 / 机组 / 控制器 JSON"] --> B["Network (network.py)<br/>Ybus 组装与拓扑检查"]
    B --> C["潮流求解 (powerflow.py)<br/>NR / Fast Decoupled XB"]
    C --> D["静态分析<br/>N-1 / CPF / 三相短路"]
    C --> E["动态系统构建<br/>2~8 阶同步机 + AVR/TG/PSS + 负荷模型"]
    E --> F["小信号稳定 (SSA)<br/>解析雅可比 / Schur 补<br/>特征值 / 阻尼 / 参与因子"]
    E --> G["时域暂态仿真 (timesim.py)<br/>RK4 / 隐式梯形 + 稀疏 LU<br/>短路与断线事件"]
    G --> H["暂态稳定评估 (transient.py)<br/>COI 坐标 / 失步判据 / CCT"]
```

---

## 安装与快速开始

### 安装

要求：`Python >= 3.10`、`numpy >= 1.24`、`scipy >= 1.10`。

```bash
pip install -e .               # 可编辑安装
# pip install .                # 常规安装
# pip install -e ".[dev]"      # 可选：安装 pypower 用于潮流对照测试
```

### 命令行（CLI）

```bash
# 算例与静态分析
python -m pypss cases
python -m pypss pf case39 --q-limits
python -m pypss pf case118 -a fd
python -m pypss compare case118
python -m pypss n1 case14 --top 5
python -m pypss cpf case39 --step 0.02
python -m pypss sc case9 --bus 5 --xf 0.05
python -m pypss sc case9 --top 5

# 小信号稳定分析（SSA）
python -m pypss ssa case9
python -m pypss ssa case9 --model third
python -m pypss ssa wscc9 --model fourth \
    --machines data/wscc9_fourth.json --controllers data/wscc9_pss.json
python -m pypss ssa wscc9 --model sixth \
    --machines data/wscc9_sixth.json --controllers data/wscc9_pss.json

# 时域暂态仿真与 CCT 搜索
python -m pypss timesim wscc9 --machines data/wscc9_fourth.json \
    --fault-bus 5 --yfault=-10j --clear 0.15 --v-switch 0.7 \
    --t-end 1.5 --dt 5e-3 --integrator trapz
python -m pypss cct wscc9 --machines data/wscc9_fourth.json \
    --fault-bus 5 --yfault=-20j --v-switch 0.7 --t-end 1.5 --dt 5e-3
```

### Python API 示例

#### 1. 小信号稳定分析（四阶 + AVR + 调速器 + PSS）

```python
import json
from pathlib import Path
import pypss
from pypss.two_axis import TwoAxisSystem, TwoAxisMachine, AVR, TG, PSS

net = pypss.load("wscc9")
m_raw = json.loads(Path("data/wscc9_fourth.json").read_text(encoding="utf-8"))
c_raw = json.loads(Path("data/wscc9_pss.json").read_text(encoding="utf-8"))

ss = TwoAxisSystem(
    net,
    [TwoAxisMachine(**m) for m in m_raw["machines"]],
    freq=50.0,
    avr=[AVR(**a) for a in c_raw["avr"]],
    tg=[TG(**g) for g in c_raw["tg"]],
    pss=[PSS(**s) for s in c_raw["pss"]],
)
print(ss.summary())
for md in ss.modes():
    if md["freq_hz"] > 0.05:
        print(f"f = {md['freq_hz']:.3f} Hz, damping = {md['damping']:.4f}")
```

#### 2. 大扰动暂态仿真（感性短路 + 断线 + 记录电压/功率轨迹）

```python
from pypss.timesim import simulate_events
from pypss.transient import slip_criterion

ss = TwoAxisSystem(
    pypss.load("wscc9"),
    [TwoAxisMachine(**m) for m in m_raw["machines"]],
    freq=50.0,
    avr=[AVR(**a) for a in c_raw["avr"]],
    load_model="zip",
    zip_weights=(0.5, 0.0, 0.5),
    v_switch=0.7,                              # 电压低于 0.7 pu 平滑切为恒阻抗
)

events = [
    (0.10, lambda s: s.apply_fault(5, -20j)),  # t=0.10s 感性短路 (Xf = 0.05 pu)
    (0.22, lambda s: s.clear_faults()),        # t=0.22s 切除故障
    (0.22, lambda s: s.trip_branch(1)),        # 断开故障线路
]

t, X, marks, info, out = simulate_events(
    ss, events, t_end=2.0, dt=5e-3, integrator="trapz", record=True
)
res = slip_criterion(ss, t, X, angle_limit=180.0)
print("收敛:", info["converged"], "最低母线电压:", float(out["vm"].min()))
print(f"失步={res['unstable']}, 最大 |δ-δ_COI|={res['max_angle_deg']:.2f}°")
```

#### 3. 极限切除时间（CCT）自动搜索

```python
from pypss.transient import critical_clearing_time

case = pypss.load_case("wscc9")
def build_fresh():
    return TwoAxisSystem(
        pypss.Network(case),
        [TwoAxisMachine(**m) for m in m_raw["machines"]],
        freq=50.0,
        v_switch=0.7,
    )

cct = critical_clearing_time(build_fresh, fault_bus=5, yfault=-20j, t_end=1.5, dt=5e-3)
print(cct)
```

---

## 数学模型与暂态原理

### 1. 符号与坐标约定

- **标幺制**：内部电压、电流、功率、阻抗均基于系统基准容量 $S_{\text{base}}$ （`net.baseMVA`）。
- **角度与频率**：内部相角 $\theta$ 、功角 $\delta$ 为弧度（rad），同步角速度 $\omega_s = 2\pi f_0$ （rad/s），转速 $\omega$ 为标幺值（同步速 $\omega_0 = 1.0$ ），惯性常数 $M = 2H$ （s）。
- **Park $dq$ 坐标（PSAT 约定）**：令相对功角 $\varphi = \delta - \theta$ ，端电压与输出功率满足：

$$
v_d = V \sin(\delta - \theta), \qquad v_q = V \cos(\delta - \theta)
$$

$$
P_e = v_d I_d + v_q I_q = V (I_d \sin\varphi + I_q \cos\varphi)
$$

$$
Q_e = v_q I_d - v_d I_q = V (I_d \cos\varphi - I_q \sin\varphi)
$$

---

### 2. 静态网络与稳态分析

#### 节点导纳矩阵（`network.py`）

支路串联导纳 $y_s = (r + jx)^{-1}$ ，半线充电电纳 $b_c = b/2$ ，复变比 $\dot{t} = a e^{j\alpha}$ ：

$$
y_{ff} = \frac{y_s + j b_c}{\lvert \dot{t} \rvert^2}, \qquad
y_{ft} = -\frac{y_s}{\dot{t}^*}, \qquad
y_{tf} = -\frac{y_s}{\dot{t}}, \qquad
y_{tt} = y_s + j b_c
$$

#### 交流潮流（`powerflow.py`）

记 $\theta_{ij} = \theta_i - \theta_j$ ， $Y_{ij} = G_{ij} + j B_{ij}$ ，极坐标节点功率方程为：

$$
P_i = V_i \sum_{j=1}^{n} V_j (G_{ij} \cos\theta_{ij} + B_{ij} \sin\theta_{ij}), \qquad
Q_i = V_i \sum_{j=1}^{n} V_j (G_{ij} \sin\theta_{ij} - B_{ij} \cos\theta_{ij})
$$

求解器提供精确 Newton-Raphson 与快速解耦 XB 法：

$$
\frac{\Delta P}{V} = -B' \Delta\theta, \qquad \frac{\Delta Q}{V} = -B'' \Delta V
$$

#### 连续潮流 CPF（`cpf.py`）

引入负荷增长因子 $\lambda$ ，结合弧长约束做切向量预测与牛顿校正，可平滑跨越电压崩溃鼻点求解 $\lambda_{\max}$ ：

$$
\lVert z - z_{\text{prev}} \rVert_2^2 - \sigma^2 = 0
$$

#### 三相短路（`shortcircuit.py`）

在 $Y_{\text{bus}}$ 机组母线对角元叠加 $1 / (j X''_d)$ 求逆得 $Z_{\text{bus}}$ ，母线 $k$ 经故障阻抗 $Z_f$ 三相短路时：

$$
\dot{I}_f = \frac{\dot{V}_k^{(0)}}{Z_{kk} + Z_f}, \qquad
I_{f,\text{kA}} = \lvert \dot{I}_f \rvert \cdot \frac{S_{\text{base}}}{\sqrt{3}\, U_{\text{base,kV}}}, \qquad
\dot{V}_i = \dot{V}_i^{(0)} - \frac{Z_{ik}}{Z_{kk} + Z_f} \dot{V}_k^{(0)}
$$

---

### 3. 电力系统 DAE 与负荷模型

机电暂态过程由耦合微分-代数方程组描述：

$$
\dot{x} = f(x, y), \qquad 0 = g(x, y)
$$

其中 $x \in \mathbb{R}^N$ 为微分状态， $y = [\theta^T,\, V^T]^T \in \mathbb{R}^M$ 为母线电压相角与幅值，代数方程 $g(x, y) = 0$ 表示全网节点功率平衡：

$$
P_{\text{net}, i}(V, \theta) + P_{\text{load}, i}(V_i) - \sum_{k \in \mathcal{G}_i} P_{e,k}(x, V_i, \theta_i) = 0
$$

$$
Q_{\text{net}, i}(V, \theta) + Q_{\text{load}, i}(V_i) - \sum_{k \in \mathcal{G}_i} Q_{e,k}(x, V_i, \theta_i) = 0
$$

**负荷电压静特性（`loads.py`）**：支持恒功率（默认）、ZIP 多项式（ $w_z + w_i + w_p = 1$ ）与低压连续切换恒阻抗（`v_switch`），并提供解析导数并入代数雅可比：

$$
f_{\text{ZIP}}(V) = w_p + w_i \left(\frac{V}{V_0}\right) + w_z \left(\frac{V}{V_0}\right)^2
$$

$$
f(V) =
\begin{cases}
f_{\text{base}}(V), & V \ge V_{\text{sw}} \\[6pt]
f_{\text{base}}(V_{\text{sw}}) \left(\dfrac{V}{V_{\text{sw}}}\right)^2, & V < V_{\text{sw}}
\end{cases}
$$

---

### 4. 同步发电机模型（2 阶 ~ 8 阶）

#### 稳态初始化与转子运动方程

由潮流解 $(V, \theta, P_g, Q_g)$ 得端电流 $\dot{I} = \left(\frac{P_g + j Q_g}{V e^{j\theta}}\right)^*$ ，稳态内功角与机械功率为：

$$
\delta_0 = \angle\bigl(\dot{V} + (R_a + j X_q)\dot{I}\bigr), \qquad
P_{m0} = P_g + R_a (I_d^2 + I_q^2)
$$

4 ~ 8 阶同步机共用转子运动方程：

$$
\dot{\delta} = \omega_s (\omega - 1), \qquad
2 H \dot{\omega} = P_m - P_e - R_a (I_d^2 + I_q^2) - D(\omega - 1)
$$

#### 4.1 经典二阶模型（`dynamics.py`）

负荷折算为恒阻抗并经 Kron 消去得机内约化导纳 $Y_{\text{red}} = G + jB$ ，内电势 $E'$ 恒定：

$$
P_{e,i} = E_i^2 G_{ii} + \sum_{j \neq i} E_i E_j \bigl(G_{ij}\cos(\delta_i - \delta_j) + B_{ij}\sin(\delta_i - \delta_j)\bigr)
$$

#### 4.2 三阶一轴模型（`third_order.py`）

状态 $[\delta, \omega, E'_q]$ （可选一阶励磁/调速），由 $\dot{I} = Y_{\text{red}} \dot{E}'$ 与 $I_d = -Q / E'_q$ 驱动：

$$
T'_{d0} \dot{E}'_q = E_{fd} - E'_q - (X_d - X'_d) I_d
$$

#### 4.3 四阶双轴模型（`two_axis.py`，Model IV）

状态 $[\delta, \omega, E'_q, E'_d]$ ，定子常数与方程：

$$
K = \frac{1}{R_a^2 + X'_d X'_q}, \qquad c_1 = R_a K, \qquad c_2 = X'_d K, \qquad c_3 = X'_q K
$$

$$
I_d = -V(c_1 \sin\varphi + c_3 \cos\varphi) + c_1 E'_d + c_3 E'_q, \qquad
I_q = V(c_2 \sin\varphi - c_1 \cos\varphi) - c_2 E'_d + c_1 E'_q
$$

$$
T'_{d0} \dot{E}'_q = V_f - E'_q - (X_d - X'_d) I_d, \qquad
T'_{q0} \dot{E}'_d = -E'_d + (X_q - X'_q) I_q
$$

#### 4.4 五阶模型（Model V.1 / V.2 / V.3）

- **5.1（`order=5.1`）**：状态 $[\delta, \omega, E'_q, E'_d, E''_d]$ ，含 $q$ 轴双阻尼绕组。
- **5.2（`order=5.2`）**：状态 $[\delta, \omega, E'_q, E''_q, E''_d]$ ，定子采用次暂态电势。
- **5.3 磁链模型（`flux_model.py`）**：状态 $[\delta, \omega, E'_q, \psi_d, \psi_q]$ ：

$$
I_d = \frac{E'_q - \psi_d}{X_d}, \qquad
I_q = -\frac{\psi_q}{X_q}, \qquad
a_{531} = \frac{X_d - X'_d}{X_d}, \qquad
a_{534} = \frac{1}{T'_{d0}}
$$

$$
\dot{\psi}_d = \omega_s (V\sin\varphi + R_a I_d + \omega\psi_q), \qquad
\dot{\psi}_q = \omega_s (V\cos\varphi + R_a I_q - \omega\psi_d)
$$

$$
\dot{E}'_q = \frac{a_{534}(V_f - E'_q) - a_{531}\dot{\psi}_d}{1 - a_{531}}
$$

#### 4.5 六阶次暂态模型（`sixth_order.py`，Model VI）

状态 $[\delta, \omega, E'_q, E'_d, E''_q, E''_d]$ ，定子采用次暂态电抗与次暂态电势 $(X''_d, X''_q, E''_q, E''_d)$ ：

$$
g_d = \frac{X''_d}{X'_d} \frac{T''_{d0}}{T'_{d0}} (X_d - X'_d), \qquad
g_q = \frac{X''_q}{X'_q} \frac{T''_{q0}}{T'_{q0}} (X_q - X'_q)
$$

$$
a_1 = \frac{1}{T''_{d0}}, \quad a_2 = a_1(X'_d - X''_d + g_d), \quad a_3 = \frac{T_{aa}}{T'_{d0} T''_{d0}}, \quad
a_4 = \frac{1}{T'_{d0}}, \quad a_5 = a_4(X_d - X'_d - g_d), \quad a_6 = a_4\left(1 - \frac{T_{aa}}{T'_{d0}}\right)
$$

$$
b_1 = \frac{1}{T''_{q0}}, \quad b_2 = b_1(X'_q - X''_q + g_q), \quad
b_3 = \frac{1}{T'_{q0}}, \quad b_4 = b_3(X_q - X'_q - g_q)
$$

$$
\dot{E}'_q = -a_4 E'_q - a_5 I_d + a_6 V_f, \qquad
\dot{E}'_d = -b_3 E'_d + b_4 I_q
$$

$$
\dot{E}''_q = -a_1 E''_q + a_1 E'_q - a_2 I_d + a_3 V_f, \qquad
\dot{E}''_d = -b_1 E''_d + b_1 E'_d + b_2 I_q
$$

#### 4.6 八阶完整模型（`eighth_order.py`，Model VIII）

状态 $[\delta, \omega, E'_q, E'_d, E''_q, E''_d, \psi_d, \psi_q]$ ，前 6 式同六阶，定子电流与磁链暂态方程为：

$$
I_d = \frac{E''_q - \psi_d}{X''_d}, \qquad I_q = -\frac{E''_d + \psi_q}{X''_q}
$$

$$
\dot{\psi}_d = \omega_s (V\sin\varphi + R_a I_q + \omega\psi_q), \qquad
\dot{\psi}_q = \omega_s (V\cos\varphi + R_a I_d - \omega\psi_d)
$$

---

### 5. 控制系统模型（AVR / 调速器 / PSS）

#### 5.1 励磁系统 AVR（Type 1 / 2 / 3）

公共测量环节、励磁饱和函数与有效电压参考为：

$$
\dot{v}_m = \frac{\lvert V_t \rvert - v_m}{T_r}, \qquad
S_e(V_f) = A e^{B \lvert V_f \rvert}, \qquad
V_{\text{ref,eff}} = V_{\text{ref}} + V_s
$$

以 **Type 2（IEEE DC1A）** 为例，令 $K_5 = K_f / T_f$ ：

$$
\dot{v}_{r1} = \frac{K_a(V_{\text{ref,eff}} - v_m - v_{r2} - K_5 V_f) - v_{r1}}{T_a}, \qquad
\dot{v}_{r2} = -\frac{K_5 V_f + v_{r2}}{T_f}, \qquad
\dot{V}_f = \frac{v_{r1} - (K_e + S_e) V_f}{T_e}
$$

各类型均支持对应的非风阻限幅（Anti-windup）：Type 1 限代数输出 $v_r$ ，Type 2 限状态 $v_{r1}$ ，Type 3 限状态 $V_f$ 。

#### 5.2 调速器 TG（Type 1 ~ 6）

涵盖汽轮机三阶（Type 1）、一阶超前滞后（Type 2）、水轮机线性/PID（Type 3/4）与非线性水轮机（Type 5/6）。以 **Type 2** 为例：

$$
g = \frac{1}{R}, \qquad a_2 = \frac{1}{T_2}, \qquad K_1 = g T_1 a_2, \qquad K_2 = g - K_1
$$

$$
\dot{t}_g = -a_2 \bigl(t_g + K_2(\omega - \omega_{\text{ref}})\bigr), \qquad
P_m = \text{clip}\bigl(t_g - K_1(\omega - \omega_{\text{ref}}) + P_{m0},\, t_{\min},\, t_{\max}\bigr)
$$

#### 5.3 电力系统稳定器 PSS（Type 1 ~ 5）

支持转速、有功与端电压多信号组合输入及隔直环节：

$$
y = K_w \omega + K_p P_e + K_v \lvert V_t \rvert + v_1, \qquad
\dot{v}_1 = -\frac{y}{T_w}
$$

以 **Type 2** 两级超前滞后网络为例：

$$
A = \frac{T_1}{T_2}, \qquad B = 1 - A, \qquad C = \frac{T_3}{T_4}, \qquad D = 1 - C
$$

$$
\dot{v}_2 = \frac{B y - v_2}{T_2}, \qquad
\dot{v}_3 = \frac{D(v_2 + A y) - v_3}{T_4}, \qquad
V_s = \text{clip}\bigl(v_3 + C(v_2 + A y),\, v_{s,\min},\, v_{s,\max}\bigr)
$$

---

### 6. 小信号稳定与 Schur 补

在平衡点 $(x_0, y_0)$ 线性化 DAE 并消去代数变量 $\Delta y = -G_y^{-1} G_x \Delta x$ ，得到降阶状态矩阵：

$$
A = F_x - F_y G_y^{-1} G_x
$$

- 四阶（含 Type 2 控制器）、六阶（含 Type 2 控制器）与八阶均支持手推**解析雅可比**组装；其余控制器变体与 5.x 阶自动回退至 DAE 一次差分 + Schur 补。
- 对特征值 $\lambda_k = \sigma_k \pm j \omega_{d,k}$ 及左右特征向量 $W = V^{-1}$ ，振荡频率、阻尼比与归一化参与因子定义为：

$$
f_k = \frac{\lvert \omega_{d,k} \rvert}{2\pi}, \qquad
\zeta_k = \frac{-\sigma_k}{\sqrt{\sigma_k^2 + \omega_{d,k}^2}}, \qquad
p_{ik} = \frac{\lvert v_{ik} w_{ki} \rvert}{\sum_{j=1}^N \lvert v_{jk} w_{kj} \rvert}
$$

---

### 7. 暂态时域仿真与稳定判据

#### 隐式梯形法（`integrator="trapz"`）

A-stable 二阶隐式积分，适用于含 AVR（ $T_r \approx 10^{-3}$ s ）与次暂态时间常数的刚性系统：

$$
x_{n+1} - x_n - \frac{\Delta t}{2}\bigl(f(x_n) + f(x_{n+1})\bigr) = 0
$$

整段仿真缓存 $M = I - \frac{\Delta t}{2} A$ 的稀疏 LU 分解（`scipy.sparse.linalg.splu`）；每步牛顿迭代带残差二次核验，不收敛显式抛出 `RuntimeError`。同时提供显式 `rk4` 与 `euler`。

#### 故障与拓扑事件（`events.py` & `two_axis.py`）

- 所有拓扑操作（`apply_fault` / `clear_faults` / `trip_branch` / `restore_network`）基于 `Y_base` 重建，与施加顺序无关且断线幂等。
- **故障导纳符号约定**：感性故障阻抗 $Z_f = j X_f$ 对应的并联导纳为 $Y_f = \frac{1}{j X_f} = -j / X_f$ （如 `yfault = -10j`）； `+10j` 表示并联电容。
- 开启 ZIP 或 `v_switch > 0` 后，强短路自动启用导纳同伦延拓寻找故障后电压初值。

#### 代数轨迹与稳定判据（`transient.py`）

`record=True` 同步记录每步的 `vm / va / pe`。惯量中心（COI）功角定义为：

$$
\delta_{\text{COI}}(t) = \frac{\sum_{i=1}^m H_i \delta_i(t)}{\sum_{i=1}^m H_i}
$$

任一机组满足 $\lvert \delta_i(t) - \delta_{\text{COI}}(t) \rvert > 180^\circ$ 即判失步并记录首次越限时刻 `t_critical`；`critical_clearing_time()` 通过指数扩张 + 二分搜索计算极限切除时间 CCT。

---

## 精度验证与性能基准

### 对标验证（MATLAB R2026b PSAT & PYPOWER）

| 验证项 | 规模 / 状态数 | 对标精度 |
|---|---:|---|
| 潮流 vs PYPOWER（`case9/14/30/39/57/118`） | 6 个标准算例 | 逐母线/支路 `< 1e-6` |
| SMIB 经典 / 四阶 / 六阶 | 2 / 4 / 6 | 逐位一致 / `< 1e-5` |
| WSCC9 四阶 / 六阶 | 12 / 18 | 全部一致 `< 1e-4` |
| WSCC9 5.1 / 5.2 / 5.3 阶 | 15 / 15 / 15 | 15/15 一致（`< 5e-5` / `1e-6`） |
| WSCC9 8 阶完整模型 | 24 | 24/24 一致（相对误差 `2e-4`） |
| WSCC9 + AVR Type 1 / 2 / 3 | 24 / 24 / 21 | 全部一致 `< 1e-4` |
| WSCC9 / SMIB + 调速器 Type 1 ~ 5 | 7 ~ 32 | 全部一致 `< 6e-6`（注：Type 6 无外部基准） |
| WSCC9 + AVR + PSS Type 1 ~ 5（含 P/V 输入） | 27 ~ 36 | 全部一致 `< 5e-5` |
| WSCC9 四阶 + AVR + 调速 + PSS | 35 | **35/35 一致 `< 7e-6`** |
| WSCC9 六阶 + AVR + 调速 + PSS | 41 | **41/41 一致 `< 6e-6`** |
| 时域非线性轨迹 vs 线性化响应 $e^{At}\Delta x_0$ | WSCC9 / case118 | 相对误差 `< 1e-5` |

### 性能基准

| 测试项 | 规模 | 耗时 |
|---|---:|---:|
| WSCC9 四阶全控制器解析状态矩阵 | 35 状态 | **0.29 ms** |
| case118 四阶纯机组解析状态矩阵 | 216 状态 | **14 ms**（总构造 0.17 s） |
| case118 四阶全控制器总构造 | 512 状态 | **0.36 s**（解析 vs 差分 `8.8e-9`） |
| case118 六阶 / 八阶总构造（解析） | 324 / 432 状态 | **0.23 s / 0.11 s** |
| case118 六阶单次解析代数平衡雅可比 | 236×236 | **4.4 ms** |
| 隐式梯形法稀疏 LU 求解（200 步） | 512 状态 | **11 ms** |

---

## 使用注意事项与 FAQ

- **单母线单机约束**：动态模型的控制器按母线号挂载，要求每台动态机组独占一条母线（多机同母线会由 `check_unique_machine_buses()` 显式报错，请先等值合并）；静态潮流支持同母线多机。
- **六阶控制器类型**：`SixthOrderSystem` 目前支持 Type 2 系列的 AVR / TG / PSS；全类型控制器请使用 `TwoAxisSystem`。

| 常见问题 | 原因与解决方法 |
|---|---|
| 金属性短路报 `电压求解未收敛` | 默认纯恒功率负荷在电压崩塌时无可行解，请初始化传入 `v_switch=0.7` 或 `load_model="zip"` |
| 短路后母线电压反而升高 | 传入了正虚部导纳（如 `+10j`，表示并联电容）；感性短路请传负虚部如 `-10j` |
| `rk4` 仿真带 AVR 时发散 | AVR 测量时间常数较小导致系统刚性，请改用 `integrator="trapz"` 或减小 `dt` |
| `trapz` 在强扰动下报未收敛 | 适当减小 `dt`，或在故障段切换小步长 `rk4` |
| 同一 `system` 连续跑多次事件仿真结果异常 | 事件会原地修改网络拓扑，重跑前请调用 `system.restore_network()` 或新建实例 |

---

## 目录结构与测试

```text
pypss/
├── pyproject.toml         打包配置与依赖声明
├── data/                  标准算例 JSON 与 PSAT 对标基准数据
├── pypss/
│   ├── cases.py           算例加载
│   ├── network.py         元件模型 / Ybus / 孤岛检测
│   ├── powerflow.py       NR / 快速解耦潮流
│   ├── analysis.py        越限检查与 N-1 扫描
│   ├── cpf.py             连续潮流（弧长法）
│   ├── shortcircuit.py    Zbus 三相短路
│   ├── loads.py           恒功率 / ZIP / 低压恒阻抗负荷模型
│   ├── events.py          事件拓扑 Mixin（故障 / 断线 / 恢复）
│   ├── analytic.py        解析雅可比基础偏导
│   ├── dynamics.py        经典二阶小信号
│   ├── third_order.py     三阶一轴模型
│   ├── two_axis.py        四阶 / 5.1 / 5.2 + AVR / 调速器 / PSS
│   ├── flux_model.py      5.3 阶磁链模型
│   ├── sixth_order.py     六阶次暂态模型
│   ├── eighth_order.py    八阶完整模型
│   ├── timesim.py         时域积分（RK4 / 隐式梯形 + 稀疏 LU）
│   ├── transient.py       COI 坐标 / 失步判据 / CCT 搜索
│   ├── io.py              JSON / CSV 导出
│   └── cli.py             命令行入口
├── tests/                 259 项自动化测试
└── tools/                 算例导出与冒烟测试
```

### 运行测试

```bash
python -m unittest discover -s tests -q    # 259 项测试，约 20 s
python tools/smoke_test.py                 # 端到端冒烟测试
```

许可证：MIT（详见 `LICENSE`）。
