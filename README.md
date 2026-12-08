# pypss —— Python 电力系统仿真工具

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Version](https://img.shields.io/badge/version-0.3.0-informational)
![Tests](https://img.shields.io/badge/tests-259%20passed-brightgreen)
![Benchmark](https://img.shields.io/badge/PSAT%20R2026b-verified-success)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

用 Python 从零重做 PSAT 的核心仿真能力：**交流潮流、N-1 安全扫描、连续潮流（CPF）、三相短路、2~8 阶小信号稳定（特征值 / 阻尼 / 参与因子）与大扰动暂态时域仿真（隐式梯形 / RK4 / 故障事件 / COI / CCT）**。

所有动态模型方程均**逐条转写自 PSAT 源码**（`@SYclass`、`@AVclass`、`@TGclass`、`@PSclass`），并与 MATLAB R2026b PSAT 实跑结果逐位比对。**259 项自动化测试全部通过（~20 s）。**

---

## 目录

- [功能全景与系统架构](#功能全景与系统架构)
- [快速开始（CLI & Python API）](#快速开始cli--python-api)
- [核心数学原理与暂态方程](#核心数学原理与暂态方程)
  - [1. 符号与坐标约定](#1-符号与坐标约定)
  - [2. 静态分析（Ybus / 潮流 / CPF / 短路）](#2-静态分析ybus--潮流--cpf--短路)
  - [3. DAE 框架与负荷静特性模型](#3-dae-框架与负荷静特性模型)
  - [4. 同步发电机模型（2 阶 ~ 8 阶）](#4-同步发电机模型2-阶--8-阶)
  - [5. 控制系统模型（AVR / 调速器 / PSS）](#5-控制系统模型avr--调速器--pss)
  - [6. 小信号稳定与 Schur 补解析雅可比](#6-小信号稳定与-schur-补解析雅可比)
  - [7. 暂态时域积分、故障事件与稳定判据](#7-暂态时域积分故障事件与稳定判据)
- [验证基准（对标 PSAT & PYPOWER）](#验证基准对标-psat--pypower)
- [性能实测与大规模测试](#性能实测与大规模测试)
- [硬核记录：修过 PSAT 的一个源码 Bug](#硬核记录修过-psat-的一个源码-bug)
- [踩过的坑与常见问题（FAQ）](#踩过的坑与常见问题faq)
- [项目结构、测试与路线图](#项目结构测试与路线图)

---

## 功能全景与系统架构

| 类别 | 能力 |
|---|---|
| **标准算例** | 内置 `case9` / `14` / `30` / `39` / `57` / `118` + `wscc9`（含机组与控制器 JSON） |
| **交流潮流** | Newton-Raphson（极坐标）、快速解耦 FD（XB）、PV 无功越限转 PQ、BFS 孤岛检测 |
| **静态分析** | 母线电压 / 支路过载越限检查、N-1 扫描（按严重度降序） |
| **连续潮流** | 弧长法预测-校正，追踪 PV 曲线至鼻点 $\lambda_{\max}$；支持自定义母线加权增长方向 |
| **短路计算** | $Z_{\text{bus}}$ 法三相短路（含发电机次暂态电抗 $X''_d$ 与过渡阻抗 $Z_f$），输出短路电流与全网残压 |
| **负荷模型** | 恒功率（默认，对齐 PSAT）、ZIP 多项式、低压连续切换恒阻抗（`v_switch`，金属性短路可解） |
| **同步机模型** | 经典二阶、三阶（$E'_q$）、四阶双轴（Model IV）、五阶（5.1 / 5.2 / 5.3 磁链）、六阶（Model VI）、八阶完整（Model VIII） |
| **控制系统** | AVR（Type 1/2/3 全，含 Anti-windup 限幅）、PSS（Type 1~5 全，支持 $\omega/P/V_t$ 输入）、调速器 TG（Type 1~5 对标；Type 6 实现） |
| **时域仿真** | 显式 RK4 / 隐式梯形法（A-stable + 稀疏 LU 缓存）；支持短路/切除/断线事件、导纳延拓与代数轨迹（`vm/va/pe`）记录 |
| **暂态判据** | 惯量中心（COI）功角、失步判据（$|\delta_i - \delta_{\text{COI}}| > 180^\circ$）、极限切除时间（CCT）二分搜索 |
| **交互与导出** | 命令行工具 `pypss`、终端报表、JSON / CSV 导出 |

```mermaid
flowchart TD
    A["算例 JSON / 机组与控制器 JSON"] --> B["Network (network.py)<br/>Ybus 组装 / 孤岛检测"]
    B --> C["潮流求解 (powerflow.py)<br/>NR / Fast Decoupled XB"]
    C --> D["静态分析<br/>N-1 (analysis.py)<br/>CPF (cpf.py)<br/>短路 (shortcircuit.py)"]
    C --> E["动态系统初始化<br/>2/3/4/5.x/6/8 阶机组<br/>AVR / TG / PSS / 负荷模型"]
    E --> F["小信号稳定 (SSA)<br/>解析雅可比 / DAE Schur 补<br/>特征值 / 阻尼 / 参与因子"]
    E --> G["时域暂态仿真 (timesim.py)<br/>RK4 / 隐式梯形 + 稀疏 LU<br/>故障延拓 / 断线事件"]
    G --> H["暂态后处理 (transient.py)<br/>COI 坐标 / 失步判据 / CCT 搜索"]
```

---

## 快速开始（CLI & Python API）

### 安装

依赖：`Python >= 3.10`、`numpy >= 1.24`、`scipy >= 1.10`。

```bash
pip install -e .               # 可编辑安装（推荐，直接使用仓库 data/）
# pip install .                # 常规安装（data 自动安装到 share/pypss/data）
# pip install -e ".[dev]"      # 额外安装 pypower 用于潮流交叉对照测试
```

### 命令行（CLI）

安装后可直接执行 `pypss <子命令>`，或无需安装直接运行 `python -m pypss <子命令>`：

```bash
# 算例与静态分析
python -m pypss cases                          # 列出内置算例
python -m pypss pf case39 --q-limits           # 牛顿法潮流（启用 PV 无功越限）
python -m pypss pf case118 -a fd               # 快速解耦潮流
python -m pypss pf case14 --json out/r.json    # 导出 JSON
python -m pypss n1 case14 --top 5              # N-1 扫描
python -m pypss compare case118                # NR vs FD 算法对照
python -m pypss cpf case39 --step 0.02         # 连续潮流 / 负荷裕度
python -m pypss sc case9 --bus 5 --xf 0.05     # 母线 5 三相短路
python -m pypss sc case9 --top 5               # 全网母线短路扫描

# 小信号稳定分析（SSA）
python -m pypss ssa case9                      # 经典二阶
python -m pypss ssa case9 --model third        # 三阶
python -m pypss ssa wscc9 --model fourth --machines data/wscc9_fourth.json
python -m pypss ssa wscc9 --model fourth \
    --machines data/wscc9_fourth.json --controllers data/wscc9_pss.json
python -m pypss ssa wscc9 --model sixth \
    --machines data/wscc9_sixth.json --controllers data/wscc9_pss.json

# 暂态时域仿真与 CCT 搜索
python -m pypss timesim wscc9 --machines data/wscc9_fourth.json \
    --fault-bus 5 --clear 0.1 --t-end 1.0 --integrator trapz
python -m pypss timesim wscc9 --machines data/wscc9_fourth.json \
    --fault-bus 5 --yfault=-10j --v-switch 0.7 --t-end 1.5 --dt 5e-3
python -m pypss cct wscc9 --machines data/wscc9_fourth.json \
    --fault-bus 5 --yfault=-20j --v-switch 0.7 --t-end 1.5 --dt 5e-3
```

### Python API 实战

#### 1. 小信号稳定（四阶 + AVR + 调速器 + PSS，35 状态）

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

#### 2. 大扰动暂态仿真（感性短路 + 断线 + 低压恒阻抗 + 记录电压/功率轨迹）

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
    v_switch=0.7,                              # 电压 < 0.7 pu 平滑转恒阻抗
)

events = [
    (0.10, lambda s: s.apply_fault(5, -20j)),  # t=0.10s 感性短路 (Xf = 0.05 pu)
    (0.22, lambda s: s.clear_faults()),        # t=0.22s 切除故障
    (0.22, lambda s: s.trip_branch(1)),        # 同时断开故障线路
]

t, X, marks, info, out = simulate_events(
    ss, events, t_end=2.0, dt=5e-3, integrator="trapz", record=True
)
res = slip_criterion(ss, t, X, angle_limit=180.0)
print("收敛:", info["converged"], "最低母线电压:", float(out["vm"].min()))
print(f"失步={res['unstable']}, 最大 |δ-δ_COI|={res['max_angle_deg']:.2f}°")
```

#### 3. 极限切除时间（CCT）搜索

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
print(cct)  # {'cct': ..., 'lower': ..., 'upper': ..., 'trials': ...}
```

---

## 核心数学原理与暂态方程

### 1. 符号与坐标约定

- **标幺制**：内部功率、电压、电流、阻抗全部采用系统基准容量 $S_{\text{base}}$（`net.baseMVA`）下的标幺值（p.u.）。
- **角度与频率**：内部相角 $\theta$、功角 $\delta$ 为弧度（rad），同步角速度 $\omega_s = 2\pi f_0$（rad/s），转速状态 $\omega$ 为标幺值（同步速 $\omega_0 = 1.0$），惯性常数 $M = 2H$（单位 s，与 PSAT 一致）。
- **Park $dq$ 坐标约定（PSAT 体系）**：设相对功角 $\varphi = \delta - \theta$，发电机端电压在 $d, q$ 轴上的投影及端功率为：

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

### 2. 静态分析（Ybus / 潮流 / CPF / 短路）

- **节点导纳矩阵（`network.py`）**：支路串联阻抗 $z_s = r + jx$（$y_s = 1/z_s$）、全线充电电纳 $b$（$b_c = b/2$）、复变比 $\dot{t} = a e^{j\alpha}$，支路导纳四元组按 MATPOWER 标准组装：

$$
y_{ff} = \frac{y_s + j b_c}{|\dot{t}|^2}, \quad
y_{ft} = -\frac{y_s}{\dot{t}^*}, \quad
y_{tf} = -\frac{y_s}{\dot{t}}, \quad
y_{tt} = y_s + j b_c
$$

- **交流潮流（`powerflow.py`）**：极坐标功率方程（$\theta_{ij} = \theta_i - \theta_j$，$Y_{ij} = G_{ij} + j B_{ij}$）：

$$
P_i = V_i \sum_{j=1}^{n} V_j (G_{ij} \cos\theta_{ij} + B_{ij} \sin\theta_{ij}), \qquad
Q_i = V_i \sum_{j=1}^{n} V_j (G_{ij} \sin\theta_{ij} - B_{ij} \cos\theta_{ij})
$$

  支持精确极坐标 Newton-Raphson 与快速解耦 XB 法（$\Delta P/V = -B'\Delta\theta$，$\Delta Q/V = -B''\Delta V$）。

- **连续潮流 CPF（`cpf.py`）**：引入负荷增长因子 $\lambda$（默认按 $1+\lambda$ 缩放，支持自定义母线权重），以弧长约束 $\|z - z_{\text{prev}}\|_2^2 - \sigma^2 = 0$ 做切向量预测与牛顿校正，可平滑跨越电压崩溃鼻点求 $\lambda_{\max}$。

- **三相短路（`shortcircuit.py`）**：在 $Y_{\text{bus}}$ 机组母线对角元叠加 $1/(j X''_d)$ 求逆得 $Z_{\text{bus}}$，母线 $k$ 经阻抗 $Z_f$ 三相短路时：

$$
\dot{I}_f = \frac{\dot{V}_k^{(0)}}{Z_{kk} + Z_f}, \qquad
I_{f,\text{kA}} = |\dot{I}_f| \cdot \frac{S_{\text{base}}}{\sqrt{3}\, U_{\text{base,kV}}}, \qquad
\dot{V}_i = \dot{V}_i^{(0)} - \frac{Z_{ik}}{Z_{kk} + Z_f} \dot{V}_k^{(0)}
$$

---

### 3. DAE 框架与负荷静特性模型

机电暂态过程由耦合微分-代数方程组描述：

$$
\dot{x} = f(x, y), \qquad 0 = g(x, y)
$$

其中 $x \in \mathbb{R}^N$ 为微分状态，$y = [\theta^T,\, V^T]^T \in \mathbb{R}^M$ 为母线电压相角与幅值。代数方程 $g(x,y) = 0$ 为全网节点功率平衡（流入线路网络 + 负荷消耗 − 机组注入 = 0）：

$$
P_{\text{net}, i}(V, \theta) + P_{\text{load}, i}(V_i) - \sum_{k \in \mathcal{G}_i} P_{e,k}(x, V_i, \theta_i) = 0
$$

$$
Q_{\text{net}, i}(V, \theta) + Q_{\text{load}, i}(V_i) - \sum_{k \in \mathcal{G}_i} Q_{e,k}(x, V_i, \theta_i) = 0
$$

**负荷电压静特性（`loads.py`）**：支持纯恒功率（默认）、ZIP 多项式（$w_z + w_i + w_p = 1$）以及低压自动切换恒阻抗（`v_switch`），在切换点 $V = V_{\text{sw}}$ 连续且附带解析导数并入代数雅可比：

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

开启 `v_switch > 0` 后，$V \to 0$ 时负荷功率平滑归零，金属性短路（如 `yfault = 1e6`）故障母线电压可稳定收敛至 $\sim 8 \times 10^{-6}$ p.u.。

---

### 4. 同步发电机模型（2 阶 ~ 8 阶）

#### 稳态初始化（含定子电阻 $R_a$）

由潮流解 $(V, \theta, P_g, Q_g)$ 得端电流相量 $\dot{I} = \left(\frac{P_g + j Q_g}{V e^{j\theta}}\right)^*$，按 PSAT `setx0.m` 定位内功角与机械功率：

$$
\delta_0 = \angle\bigl(\dot{V} + (R_a + j X_q)\dot{I}\bigr), \qquad
P_{m0} = P_g + R_a (I_d^2 + I_q^2)
$$

#### 公共转子机械方程（4 ~ 8 阶）

$$
\dot{\delta} = \omega_s (\omega - 1), \qquad
2 H \dot{\omega} = P_m - P_e - R_a (I_d^2 + I_q^2) - D(\omega - 1)
$$

#### 各阶电磁绕组方程

1. **经典二阶（`dynamics.py`）**：负荷折算恒阻抗并 Kron 消去得 $Y_{\text{red}} = G + jB$，内电势 $E'$ 恒定：

$$
P_{e,i} = E_i^2 G_{ii} + \sum_{j \neq i} E_i E_j \bigl(G_{ij}\cos(\delta_i - \delta_j) + B_{ij}\sin(\delta_i - \delta_j)\bigr)
$$

2. **三阶一轴（`third_order.py`）**：状态 $[\delta, \omega, E'_q]$（可选一阶励磁/调速），$\dot{I} = Y_{\text{red}}\dot{E}'$，$I_d = -Q/E'_q$：

$$
T'_{d0} \dot{E}'_q = E_{fd} - E'_q - (X_d - X'_d) I_d
$$

3. **四阶双轴（`two_axis.py`，PSAT Model IV）**：状态 $[\delta, \omega, E'_q, E'_d]$。令 $K = (R_a^2 + X'_d X'_q)^{-1}$，$c_1 = R_a K$，$c_2 = X'_d K$，$c_3 = X'_q K$：

$$
I_d = -V(c_1 \sin\varphi + c_3 \cos\varphi) + c_1 E'_d + c_3 E'_q, \qquad
I_q = V(c_2 \sin\varphi - c_1 \cos\varphi) - c_2 E'_d + c_1 E'_q
$$

$$
T'_{d0} \dot{E}'_q = V_f - E'_q - (X_d - X'_d) I_d, \qquad
T'_{q0} \dot{E}'_d = -E'_d + (X_q - X'_q) I_q
$$

4. **五阶（Model V.1 / V.2 / V.3）**：
   - **5.1（`order=5.1`）**：状态 $[\delta, \omega, E'_q, E'_d, E''_d]$，$q$ 轴双阻尼绕组，定子用 $(E'_q, E''_d)$ 与 $K = (R_a^2 + {X'_d}^2)^{-1}$。
   - **5.2（`order=5.2`）**：状态 $[\delta, \omega, E'_q, E''_q, E''_d]$，无 $E'_d$，定子用 $(E''_q, E''_d)$ 与次暂态电抗。
   - **5.3 磁链模型（`flux_model.py`）**：状态 $[\delta, \omega, E'_q, \psi_d, \psi_q]$，$I_d = (E'_q - \psi_d)/X_d$，$I_q = -\psi_q/X_q$，$a_{531} = (X_d - X'_d)/X_d$，$a_{534} = 1/T'_{d0}$：

$$
\dot{\psi}_d = \omega_s (V\sin\varphi + R_a I_d + \omega\psi_q), \quad
\dot{\psi}_q = \omega_s (V\cos\varphi + R_a I_q - \omega\psi_d), \quad
\dot{E}'_q = \frac{a_{534}(V_f - E'_q) - a_{531}\dot{\psi}_d}{1 - a_{531}}
$$

5. **六阶次暂态（`sixth_order.py`，PSAT Model VI）**：状态 $[\delta, \omega, E'_q, E'_d, E''_q, E''_d]$，定子用 $(X''_d, X''_q, E''_q, E''_d)$，设 $g_d = \frac{X''_d}{X'_d}\frac{T''_{d0}}{T'_{d0}}(X_d - X'_d)$、$g_q = \frac{X''_q}{X'_q}\frac{T''_{q0}}{T'_{q0}}(X_q - X'_q)$：

$$
\dot{E}'_q = -a_4 E'_q - a_5 I_d + a_6 V_f, \qquad
\dot{E}'_d = -b_3 E'_d + b_4 I_q
$$

$$
\dot{E}''_q = -a_1 E''_q + a_1 E'_q - a_2 I_d + a_3 V_f, \qquad
\dot{E}''_d = -b_1 E''_d + b_1 E'_d + b_2 I_q
$$

   其中 $a_1 = 1/T''_{d0}$，$a_2 = a_1(X'_d - X''_d + g_d)$，$a_3 = T_{aa}/(T'_{d0} T''_{d0})$，$a_4 = 1/T'_{d0}$，$a_5 = a_4(X_d - X'_d - g_d)$，$a_6 = a_4(1 - T_{aa}/T'_{d0})$；$q$ 轴 $b_1\text{–}b_4$ 同构。

6. **八阶完整模型（`eighth_order.py`，PSAT Model VIII）**：状态 $[\delta, \omega, E'_q, E'_d, E''_q, E''_d, \psi_d, \psi_q]$，$I_d = (E''_q - \psi_d)/X''_d$，$I_q = -(E''_d + \psi_q)/X''_q$，前 6 式同六阶，另增定子磁链暂态方程 $\dot{\psi}_d, \dot{\psi}_q$。

---

### 5. 控制系统模型（AVR / 调速器 / PSS）

- **AVR（Type 1 / 2 / 3）**：公共测量环节 $\dot{v}_m = (|V_t| - v_m)/T_r$，励磁饱和函数 $S_e(V_f) = A e^{B|V_f|}$，有效参考 $V_{\text{ref,eff}} = V_{\text{ref}} + V_s$。以最常用的 **Type 2（IEEE DC1A）** 为例（$K_5 = K_f/T_f$）：

$$
\dot{v}_{r1} = \frac{K_a(V_{\text{ref,eff}} - v_m - v_{r2} - K_5 V_f) - v_{r1}}{T_a}, \quad
\dot{v}_{r2} = -\frac{K_5 V_f + v_{r2}}{T_f}, \quad
\dot{V}_f = \frac{v_{r1} - (K_e + S_e) V_f}{T_e}
$$

  **Anti-windup 限幅（对齐 PSAT `@AVclass/fcall.m` / `fm_windup.m`）**：Type 1 限幅作用于代数输出 $v_r$；Type 2 限幅作用于 $v_{r1}$（越限且外推时冻结导数，步末投影钳位）；Type 3 限幅作用于 $V_f$。

- **调速器 TG（Type 1 ~ 6）**：覆盖汽轮机三阶（Type 1）、一阶超前滞后（Type 2）、水轮机线性/PID（Type 3/4）及非线性水轮机（Type 5/6）。以 **Type 2** 为例（$g = 1/R$，$a_2 = 1/T_2$，$K_1 = g T_1 a_2$，$K_2 = g - K_1$）：

$$
\dot{t}_g = -a_2 \bigl(t_g + K_2(\omega - \omega_{\text{ref}})\bigr), \qquad
P_m = \text{clip}\bigl(t_g - K_1(\omega - \omega_{\text{ref}}) + P_{m0},\, t_{\min},\, t_{\max}\bigr)
$$

- **PSS（Type 1 ~ 5）**：支持转速/有功/电压组合输入 $y = K_w \omega + K_p P_e + K_v |V_t| + v_1$ 与隔直环节 $\dot{v}_1 = -y/T_w$。以 **Type 2** 两级超前滞后为例（$A=T_1/T_2, B=1-A, C=T_3/T_4, D=1-C$）：

$$
\dot{v}_2 = \frac{B y - v_2}{T_2}, \qquad
\dot{v}_3 = \frac{D(v_2 + A y) - v_3}{T_4}, \qquad
V_s = \text{clip}\bigl(v_3 + C(v_2 + A y),\, v_{s,\min},\, v_{s,\max}\bigr)
$$

---

### 6. 小信号稳定与 Schur 补解析雅可比

在平衡点 $(x_0, y_0)$ 线性化 DAE 并通过 **Schur 补**消去代数变量 $\Delta y = -G_y^{-1} G_x \Delta x$：

$$
A = F_x - F_y G_y^{-1} G_x
$$

- **解析快路径**：四阶（+ Type 2 AVR/TG/PSS）、六阶（+ Type 2 AVR/TG/PSS）与八阶均实现了手推解析 $F_x, F_y, G_x, G_y$；所有模型的代数平衡雅可比均已解析化（网络偏导 + 机组/磁链偏导 + ZIP 负荷偏导）。
- **通用回退路径**：非 Type 2 控制器与 5.x 阶自动回退至 DAE 一次差分 + Schur 补，不解内层网络，同样在毫秒级完成。
- **模态指标**：对特征值 $\lambda_k = \sigma_k \pm j \omega_{d,k}$ 及左右特征向量 $W = V^{-1}$：

$$
f_k = \frac{|\omega_{d,k}|}{2\pi}, \qquad
\zeta_k = \frac{-\sigma_k}{\sqrt{\sigma_k^2 + \omega_{d,k}^2}}, \qquad
p_{ik} = \frac{|v_{ik} w_{ki}|}{\sum_{j=1}^N |v_{jk} w_{kj}|}
$$

---

### 7. 暂态时域积分、故障事件与稳定判据

- **隐式梯形法（`integrator="trapz"`）**：A-stable，专克 AVR（$T_r \approx 10^{-3}$ s）与次暂态（$0.03$ s）导致的刚性问题：

$$
x_{n+1} - x_n - \frac{\Delta t}{2}\bigl(f(x_n) + f(x_{n+1})\bigr) = 0
$$

  整段仿真只对 $M = I - \frac{\Delta t}{2} A$ 做一次稀疏 LU 分解（`scipy.sparse.linalg.splu`）；每步牛顿迭代带残差二次核验，不收敛显式抛出 `RuntimeError`。
- **事件拓扑（`EventMixin` & `TwoAxisSystem`）**：所有事件（`apply_fault` / `clear_faults` / `trip_branch` / `restore_network`）从 `Y_base` 重建导纳矩阵，**与施加顺序无关且断线幂等**。
  - **重要符号约定**：感性故障阻抗 $Z_f = j X_f$ 对应的并联导纳为 $Y_f = \frac{1}{j X_f} = -j/X_f$（请传负虚部如 `-10j`；`+10j` 是并联电容）。
  - 开启 `v_switch > 0` 或 ZIP 负荷后，强短路自动启用**导纳延拓（homotopy）**寻找故障后电压初值。
- **代数轨迹记录（`record=True`）**：积分中同步记录每步的 `vm`、`va`、`pe`（经典/三阶从 Kron 网络回代 $V_d = -Y_{dd}^{-1} Y_{dr} V_r$）。
- **COI / 失步判据 / CCT（`transient.py`）**：

$$
\delta_{\text{COI}}(t) = \frac{\sum_{i=1}^m H_i \delta_i(t)}{\sum_{i=1}^m H_i}
$$

  任一机组 $|\delta_i(t) - \delta_{\text{COI}}(t)| > 180^\circ$ 即判失步并记录首次越限时刻 `t_critical`；`critical_clearing_time()` 通过指数扩张 + 二分搜索自动求极限切除时间 CCT。

---

## 验证基准（对标 PSAT & PYPOWER）

### 对标 PSAT（MATLAB R2026b 实跑）

基准算例与期望特征值全部固化在 `data/` 与 `data/ctl/` 下：

| 算例 | 状态数 | 对标结果 |
|---|---:|---|
| SMIB 经典 / 四阶 / 六阶 | 2 / 4 / 6 | 逐位一致 / `< 1e-5` |
| WSCC9 四阶 / 六阶 | 12 / 18 | 全部一致到 `1e-4` |
| WSCC9 5.1 / 5.2 / 5.3 阶 | 15 / 15 / 15 | **15/15 全部一致**（`< 5e-5` / `1e-6`） |
| WSCC9 8 阶完整模型 | 24 | **24/24 一致**（相对误差 `2e-4`） |
| WSCC9 六阶 + AVR | 30 | 30/30 一致到 `7e-5` |
| **WSCC9 六阶 + AVR + 调速 + PSS** | **41** | **41/41 一致到 `6e-6`** |
| WSCC9 + AVR Type 1 / Type 2 / Type 3 | 24 / 24 / 21 | 全部一致（`< 1e-4`） |
| WSCC9 + 调速（无励磁 / Type 2 / Type 3） | 14 / 26 / 32 | 全部一致（`< 6e-6`） |
| SMIB + 调速 Type 1 / Type 3 / Type 4 / Type 5 | 7 / 8 / 9 / 8 | 全部一致 |
| WSCC9 + AVR + PSS Type 1 ~ Type 5 | 27 ~ 36 | 全部一致（`< 5e-5`） |
| WSCC9 + AVR + PSS 功率输入 / 电压输入 | 33 / 33 | 全部一致到 `5e-5` |
| **WSCC9 四阶 + AVR + 调速 + PSS** | **35** | **35/35 一致到 `7e-6`** |

### 其他交叉验证

- **潮流 vs PYPOWER**：6 个标准算例逐母线/逐支路一致到 `1e-6`。
- **时域 vs 线性化响应**：小扰动非线性轨迹与 $e^{At}\Delta x_0$ 一致到 `1e-6` 量级（同时校验特征值与积分器）。
- **解析雅可比 vs 数值差分**：四阶/六阶/八阶及代数平衡雅可比均由 `tests/test_analytic*.py` 与 `tests/test_balance_jacobian.py` 逐元素回归锁死。
- **CPF 交叉验证**：$0.9 \lambda_{\max}$ 潮流收敛、$1.05 \lambda_{\max}$ 不收敛。
- **定子电阻 $R_a$ 与 AVR 限幅**：`tests/test_armature_resistance.py`（`Ra=0.01`）与 `tests/test_avr_limits.py` 锁死全模型平衡点与限幅行为。

---

## 性能实测与大规模测试

### 解析雅可比与状态矩阵构造

| 场景 | 状态数 | 数值差分（旧） | 解析 / Schur（新） | 加速比 |
|---|---:|---:|---:|---:|
| WSCC9 四阶全控制器 | 35 | 43.3 ms | **0.29 ms** | **~150×** |
| case118 四阶纯机组（状态矩阵） | 216 | 217 s（双层） / 0.65 s（DAE） | **14 ms** | **~46× ~ 15000×** |
| case118 四阶全控制器（总构造） | 512 | — | **0.36 s**（解析 vs 差分 `8.8e-9`） | — |
| case118 六阶（总构造） | 324 | 13.5 s | **0.23 s** | **~58×** |
| case118 八阶（总构造） | 432 | — | **0.11 s** | — |
| case118 六阶单次代数平衡雅可比 | 236×236 | 0.13 s | **4.4 ms** | **~30×** |
| 梯形法 512 状态 × 200 次线性求解 | 512 | 4.3 s（每步密集解） | **11 ms**（一次稀疏 LU） | **~385×** |

> 注：case118（118 母线 / 54 台机）大规模测试使用统一机组参数，仅用于验证大规模数值稳定性与性能。

---

## 硬核记录：修过 PSAT 的一个源码 Bug

在对标调速器 Type 5 时发现 `pypss` 与 PSAT 存在一个快模差异（`-2.5` vs `-25`），排查 PSAT `@TGclass/Fxcall.m` 第 122/123/131 行发现其把 **`tg4` 的状态索引（8）当成了状态值（0.8）**：

```matlab
% PSAT 原版（bug）
sparse(tg4, tg4, 2.*p.dat5(:,8).*p.dat5(:,4)./(z.^2), ...)
% 正确写法
sparse(tg4, tg4, 2.*p.dat5(:,8).*tg4v./(z.^2), ...)
```

修复本地 PSAT 副本后，`Tw = 1.0` 给出 `-2.5`、`Tw = 0.5` 给出 `-5.0`，与 `pypss` **8/8 特征值完全一致**。
调速器 Type 6 在 PSAT 中存在更深矛盾（`fcall.m` 把 $\omega$ 索引当常数冻结，`Fxcall.m` 却按转速反馈求导），因此 `pypss` 取有转速反馈的合理物理实现，并诚实标注 Type 6 未外部对标。

---

## 踩过的坑与常见问题（FAQ）

### 开发中踩过的 10 个坑（均已写入注释与回归测试）

1. **平衡节点相角不能归零**（如 case118 给定 $30^\circ$）。
2. **PV 母线电压设定值取机组 `Vg`**，不是 bus 表的 `Vm`。
3. **部分公开算例文件里的“参考解”精度粗糙**（如 case14 母线 4 写 `1.019`，精确解为 `1.017671`）。
4. **Kron 消去前必须把负荷折算为恒阻抗**（或按恒功率保留在代数方程中）。
5. **摇摆方程惯量是 $2H$（秒）**，不是 $2H/\omega_s$。
6. **小信号负荷默认按恒功率**（PSAT `PQ.con` 语义），若擅自折算成导纳，特征值会偏 1%~5%。
7. **平衡母线上挂动态机组时，母线电压幅值是自由代数变量**，不固定为潮流值。
8. **PSAT 控制器第一列是 `Syn.con` 行号而非母线号**——装错机组时特征值只偏一点点，极难排查。
9. **CPF 校正器收敛判据必须包含弧长约束**，否则会收敛在旧点上、$\lambda$ 停滞为 0。
10. **同母线多机约束**：潮流按机组设定值比例分摊出力；动态模型因控制器按母线号挂载，通过 `check_unique_machine_buses()` 显式要求一机一母线，防止静默覆盖。

### 常见使用问题排查

| 现象 | 原因 | 解决方法 |
|---|---|---|
| 金属性短路报 `电压求解未收敛` | 默认 `load_model="constant"` 且 `v_switch=0`，恒功率负荷在低压下无物理可行解 | 初始化传入 `v_switch=0.7`（或 `load_model="zip"`） |
| 施加短路后母线电压反而升高 | 传入了正虚部导纳（如 `+10j`），物理上是并联电容 | 感性短路导纳虚部为负，请传 `-10j` |
| `rk4` 仿真带 AVR 发散 | AVR $T_r \approx 10^{-3}$ s 导致系统刚性，超出 RK4 稳定域 | 改用 `integrator="trapz"` 或缩小 `dt` |
| `trapz` 在强非线性大扰动下报未收敛 | 冻结雅可比 $I - \frac{\Delta t}{2} A$ 与故障态偏差过大 | 减小 `dt` 或故障段改用小步长 `rk4` |
| 同一 `system` 连续跑两次事件仿真异常 | `simulate_events` 会原地修改网络拓扑与暖启动缓存 | 每次重跑前调用 `system.restore_network()` 或新建实例 |

---

## 项目结构、测试与路线图

```text
pypss/
├── pyproject.toml         打包元数据（data 随包安装到 share/pypss/data）
├── data/                  算例 JSON + PSAT 基准数据与期望特征值（含 ctl/）
├── pypss/
│   ├── cases.py           算例加载与路径解析
│   ├── network.py         元件模型 + Ybus + 孤岛检测
│   ├── powerflow.py       NR / 快速解耦潮流
│   ├── analysis.py        越限检查 + N-1 扫描
│   ├── cpf.py             弧长法连续潮流
│   ├── shortcircuit.py    Zbus 三相短路
│   ├── loads.py           恒功率 / ZIP / 低压连续切换恒阻抗
│   ├── events.py          通用事件拓扑 Mixin（故障 / 断线 / 恢复）
│   ├── analytic.py        网络与同步机解析雅可比偏导
│   ├── dynamics.py        经典二阶小信号
│   ├── third_order.py     三阶一轴模型
│   ├── two_axis.py        四阶 + 5.1/5.2 + AVR / 调速器 / PSS
│   ├── flux_model.py      5.3 阶磁链模型
│   ├── sixth_order.py     六阶次暂态模型（含解析雅可比与 Type 2 控制器）
│   ├── eighth_order.py    八阶完整模型（含解析雅可比）
│   ├── timesim.py         时域积分（RK4 / 隐式梯形 + 稀疏 LU）
│   ├── transient.py       COI 坐标 / 失步判据 / CCT 搜索
│   ├── io.py              JSON / CSV 导出
│   └── cli.py             命令行入口
├── tests/                 259 项自动化测试
└── tools/                 算例导出 / 端到端冒烟测试
```

### 运行测试

```bash
python -m unittest discover -s tests -q    # 259 项测试，约 20 s
python tools/smoke_test.py                 # 端到端冒烟测试
```

### 路线图

- [x] 潮流内核（NR / FD）+ N-1 + CPF + 短路 + CLI
- [x] 2 / 3 / 4 / 5.1 / 5.2 / 5.3 / 6 / 8 阶同步机小信号全谱系对标 PSAT
- [x] AVR（Type 1–3）/ 调速器（Type 1–6）/ PSS（Type 1–5）
- [x] 解析雅可比（四阶 / 六阶 / 八阶 + 代数平衡雅可比）与大规模（512 状态）验证
- [x] 暂态时域仿真（RK4 / 隐式梯形 + 稀疏 LU）、ZIP / 低压恒阻抗负荷、故障延拓与事件
- [x] 代数轨迹输出（`vm / va / pe`）、COI 功角、失步判据与 CCT 自动搜索
- [x] 完整打包配置（`pyproject.toml`）
- [ ] 隐式梯形法大扰动按需雅可比刷新 / 自适应步长
- [ ] 接 LLM：自然语言 → 结构化仿真操作 → 求解 → 物理解释

许可证：MIT（详见 `LICENSE`）。
