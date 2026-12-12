# Panda-BC-Closed-Loop 公开技术报告（v1.0.0）

> **定位声明**：本项目是一个面向 MuJoCo 4.1（Franka Emika Panda）的 **低维状态行为克隆（BC）+ 固定评测闭环** 开源工程基线与评测 Harness（全程**不使用 VLA 口径**，不包含视觉编码器与语言大模型，纯 CPU-only 可复现）。  
> **代码与 CI**：`https://github.com/chaizedong73-arch/panda-bc-closed-loop` ｜ Release：`v1.0.0` ｜ CI：`pytest 8/8 + 跨任务 smoke eval` 全绿（54 s）｜ License：MIT  
> **实测三元组**：**硬件** = WSL2 Ubuntu CPU-only（12 逻辑核 / 9 GB RAM / 无 GPU，PyTorch 2.15.0+cpu）｜**并发** = 采集/训练/评测全流程硬限 **`<= 4` 核**｜**输入分布** = 双任务族各 50 个未见固定 seed（与训练 seed 严格隔离）

---

## 一、方法（Method）

围绕「小模型、强工程、可复现」原则，在不更换大网络的前提下，用同一套低维状态闭环栈贯通两类接触机制不同的桌面任务（Task 1 `pick_place_lowdim` 抓持搬运；Task 2 `push_cube_lowdim` 闭指非抓持平面滑推）：

1. **因果对齐采样**：每步在 `mj_step(DECIMATION=25)`（物理 `dt=0.002 s`，控制频率 `20 Hz`）**之前**同步记录 `(s_k, a_k)`，保证闭环因果性，杜绝一步状态泄露。
2. **相对几何特征 + 动作块预测**：输入为 `38-D` 低维相对状态（7 关节角/速、夹爪开度、手爪-方块与方块-目标相对向量、上一拍动作 `prev_action`）；策略为 **118,208 参数 3 层 MLP**（`hidden=256`，`LayerNorm + SiLU`），输出 `H=8` 步增量关节+夹爪动作块（`delta` 模式）。损失采用 `SmoothL1Loss(beta=0.05)` + 精密接触阶段 `2.5x` 加权 + 夹爪权重 `2.0`。
3. **频率对齐与延迟前瞻补偿**：在线滚动评测以 `exec_1 (20 Hz)` + 指数衰减时序融合（Temporal Ensembling `m=0.05`）+ 平滑夹爪饱和（`>=0.80 -> 1.0`, `<=0.15 -> 0.0`）消除高频抖动；针对 `50 / 100 ms` 控制延迟，按延迟步数 `d` 对齐动作块预测索引 `t + d`，抵消控制相位滞后。
4. **固定评测 Harness + 版本化数据门禁**：统一确定性重置 `control.reset_to_ready`，严格 `2.5 cm` 平面成功阈值；数据侧集成内容寻址清单 `rde.manifest/1`（硬质检 + 7 类故障注入自测 + L1 SHA256 / L2 MinHash LSH 去重 + 跨并发 `workers=4 vs 1` 字节一致性校验）。

---

## 二、数据卡（Data Card）

| 字段 | Task 1：`panda_pick_place_v2_balanced` | Task 2：`panda_push_cube_lowdim` |
|---|---|---|
| **Manifest 版本** | `v1-panda_pick_place_v2_balanced-5d177ce33b-c9746222ca` | `v1-panda_push_cube_lowdim-1b65f46420-4b2b1989b5` |
| **Content Digest (SHA256)** | `4387735485bdccedd3b4df2b09ebfa1f710d23aa89002ef42f79ae6213f71497` | `0ac5a48152652c4049c710c7f660c71dbbfe8c0e9e1e62ab9dd54b7eb59ec6ad` |
| **数据配比与来源** | 50% ID（seed `1000..`）+ 50% 宽域统一速度 DR（seed `4000..`），脚本化 IK 专家 | 50% ID（seed `5000..`）+ 50% 宽域 DR（seed `6000..`），脚本化闭指滑推专家 |
| **质检前 / 留存 / 拦截** | `160 -> 156` 条（拦截 4 条真实 `CUBE_TELEPORT`，留存率 `97.5%`） | `160 -> 160` 条（拦截 0 条，留存率 `100.0%`；采集良率 `72.1%`，222 次尝试） |
| **去重与跨并发校验** | L1+L2 去重移除 `0` 条；`workers=4 vs 1` `identical: true` | L1+L2 去重移除 `0` 条；`workers=4 vs 1` `identical: true` |
| **总步数 / 步长分布** | `38,455` 步（train `34,439` / val `4,016`）；单条 `224–273` 步（均 `246.5`） | `27,822` 步（train `24,989` / val `2,833`）；单条 `144–200` 步（均 `173.9`） |
| **时间与轨迹健康度** | `max|dt_sim - 0.05| = 0.0 s`，终态误差均 `1.44 cm`（max `2.49 cm`） | `max|dt_sim - 0.05| = 0.0 s`，终态误差均 `1.31 cm`（max `2.39 cm`） |
| **评测隔离 Seed 集** | `T1(9000..9019)` + `T2(9100..9114)` + `T3(9200..9214)`（50 未见） | `P1(9500..9519)` + `P2(9600..9614)` + `P3(9700..9714)`（50 未见） |
| **资产锁定与许可** | MuJoCo 4.1.0 + Menagerie Panda commit `526cc497b7`（Apache-2.0），代码 MIT | 同左 |

---

## 三、核心指标（Metrics）

### 3.1 跨任务迁移与控制对齐 / 延迟补偿总表（零架构改动，各 50 未见固定 seed）

| 任务族 | 随机基线 | 裸 `exec_1` (20Hz) | 对齐 `exec_1` (0ms) | `50ms` 未补 -> 补偿 | `100ms` 未补 -> 补偿 | 同 Seed 双跑差值 / 最大坐标差 |
|---|---:|---:|---:|---:|---:|---:|
| **`pick_place_lowdim`** | `0.0%` | `6.0%` | **`72.0%`**（T1 `85%` / T2 `80.0%` / T3 `46.7%`） | `58.0% ->` **`66.0%`** (`+8pt`) | `20.0% ->` **`62.0%`** (**`+42pt`**) | **`0.00%`** / `0.000000 m` (50/50) |
| **`push_cube_lowdim`** | `0.0%` | `4.0%` | **`66.0%`**（P1 `65%` / P2 `73.3%` / P3 `60.0%`） | - | `58.0% ->` **`72.0%`** (**`+14pt`**) | **`0.00%`** / `0.000000 m` (50/50) |

- **Task 1 频率档位对照**：`exec_1(20Hz)` `6.0% -> 72.0%`（`+66.0 pt`）；`exec_4(5Hz)` `60.0% -> 66.0%`（T1 达 `95.0%`）；`exec_8(2.5Hz)` `42.0% -> 48.0%`。
- **Task 1 数据配比消融（同 `aligned_exec_1`）**：`G1`（50 条纯 ID）`62.0%`、`G2`（79 条纯 ID）`56.0%`（T2 缩至 `20.0%`）、`G4`（含 21% 未过滤脏数据）`58.0%`（T3 跌至 `33.3%`）、`V2`（156 条 50/50 ID+DR 干净集）**`72.0%`**（T2 `80.0%`）。
- **端到端可复现性与 CI**：干净目录 `git clone + fresh venv + bash scripts/reproduce_all.sh` 本地实测 **`269 s`**（`setup 211s + env_check 4s + pytest 8/8 25s + 跨任务 smoke eval 29s`）；GitHub Actions `ubuntu-latest`（Python 3.12）CI 全绿 **`54 s`**。

---

## 四、5 类失败归因（Failure Attribution）

| 失败类别 | 受控因果实测 | 真实日志失败用例 | 工程对策与量化收益 |
|---|---|---|---|
| **1. 观测不足** | 23-D 绝对坐标单步 `0.0%` vs 38-D 相对几何+动作历史 `85.0%` (T1) | `bc_abs_step1` `T1 seed=9000` 未抬起、偏置 `7.15 cm`（35 例 `F1`） | 显式相对向量 + `prev_action`，双任务 `F1/P_F1` 清零 |
| **2. 动作频率** | 裸 `exec_1` 分别仅 `6.0%` / `4.0%` | 高频抖动引发 `F3_transport_drop`(19 例) / `P_F2_no_contact`(14 例) | `TE m=0.05` + 平滑夹爪饱和：双任务分别 **`+66.0 / +62.0 pt`** |
| **3. 分布外 (OOD)** | 纯 ID `G2` 在 `T2` 仅 `20.0%`；超重 `0.24 kg` 突破 2N 夹持上限 | `T2 seed=9100` `G2` 偏置 `4.74 cm`；超重 `T3` 连 Oracle 仅 `6.7%` | 50/50 统一速度 DR + Oracle 物理可行域标定：`T2=80.0%`, `P2=73.3%` |
| **4. 数据质量** | 硬质检实测拦下 **4 条 `CUBE_TELEPORT`**（7/7 故障注入自测通过） | 脏集 `G4` `T1 seed=9005` 偏置 `3.06 cm`、`val_loss` 恶化 `24x` | 前置项目 D `rde.manifest/1` 门禁 + 跨并发 `verify` |
| **5. 控制延迟** | `100 ms` 未补偿：`pick_place` 崩至 `20.0%`、`push_cube` 跌至 `58.0%` | 相位滞后导致 `F3/F4/F5` 过冲与漏放 | 动作块 `t + d` 前瞻补偿：`pick_place` **`+42.0 pt`**、`push_cube` **`+14.0 pt`**（且抵消滑动摩擦滞后至 `72.0%`） |

---

## 五、局限与非声明（Limitations）

1. **非 VLA、无视觉感知**：仅消费 MuJoCo 内部低维特权状态（38-D），未接入 RGB 相机编码器或语言指令对齐；本报告严禁被解读为 VLA 结果。
2. **纯仿真、无真机部署**：所有数据与评测均在 CPU-only MuJoCo 4.1 仿真中完成，未覆盖真实传感器噪声、电机齿隙与 Sim2Real 迁移。
3. **执行器物理上限**：Menagerie Panda 默认 `actuator8`（`kp=100 N/m`）对 `4 cm` 方块夹持正压力约 `2.0 N`，`T3` 经 Oracle 标定至 `0.04–0.10 kg / friction 1.10–2.00`（Oracle 上限 `80.0%`）；更高负载场景需更换力控夹爪或更高刚度致动器。
4. **单峰 MLP 表达边界**：3 层 MLP 在多模态示教分布下易产生均值平均（已在统一专家速度曲线中缓解），面对高度多模态人工遥操作数据时应升级为 Diffusion / Flow Matching 或 ACT 策略头。
5. **复现入口**：`git clone https://github.com/chaizedong73-arch/panda-bc-closed-loop.git && cd panda-bc-closed-loop && bash scripts/reproduce_all.sh`
