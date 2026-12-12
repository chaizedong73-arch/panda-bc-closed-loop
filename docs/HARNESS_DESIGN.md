# 固定评测 Harness 规范文档（低维状态 BC 闭环）

> **定位与口径**：本 Harness 服务于 **「低维状态行为克隆（BC）+ 固定评测闭环」**（CPU-only MuJoCo 4.1 仿真，不宣称 VLA）。  
> **源码真相源**：[`vla_loop/scene.py`](../vla_loop/scene.py)、[`vla_loop/control.py`](../vla_loop/control.py)、[`vla_loop/eval_harness.py`](../vla_loop/eval_harness.py)、[`scripts/07_delivery_eval.py`](../scripts/07_delivery_eval.py)。  
> **核心原则**：任何策略（随机基线 / 消融基线 / 候选 BC 模型）均在**同一任务集、同一重置协议、同一成功判据、同一 4 核资源上限**下接受评测，并强制通过「同 seed 两次评测一致性门禁」。

---

## 1. 任务规格（Task Specification）

### 1.1 仿真与控制契约
- **引擎与资产**：MuJoCo `4.1.0`，`google-deepmind/mujoco_menagerie` 的 Franka Emika Panda（锁定 commit `526cc497b73413ecd990200b926be9357c6e6b26`）。
- **时间步长与频率**：物理步长 `PHYSICS_DT = 0.002 s`（`implicitfast`），控制频率 `CONTROL_HZ = 20.0 Hz`（`DECIMATION = 25` 物理步/控制步，期望步长 `0.050 s`），单条评测上限 `MAX_EVAL_STEPS = 300`（`15.0 s` 仿真时长）。
- **坐标系（World Frame）**：右手坐标系，`+z` 朝上，单位米（m），原点位于 Panda 底座中心，桌面顶面 `TABLE_TOP_Z = 0.0 m`。
  - 末端 `ee`：`hand` 刚体坐标系（局部 `+z` 为接近轴、`+y` 为夹爪开合轴）。
  - 抓点 `grasp_point`：`ee_pos + R_ee @ [0, 0, 0.10]`（两指接触中心）。
  - 物体 `cube`：红方块质心，标准边长 `0.04 m`（`CUBE_HALF_SIZE = 0.02 m`），目标圆盘 `target` 半径 `0.045 m`。
- **动作空间（8-D）**：`[q1..q7 绝对关节位置目标 (rad), gripper ∈ [0.0=全开, 1.0=全闭]]`，执行前裁剪至模型 `jnt_range[:7]` 与 `[0, 1]`，并换算为 MuJoCo 夹爪控制量 `ctrl[7] = (1 - gripper) * 255.0`。
- **观测空间（纯低维物理状态，默认关闭逐帧渲染）**：
  - `relative`（默认 38-D）：`qpos_arm(7)`, `qvel_arm(7)`, `gripper_opening(1)`, `grasp_point(3)`, `cube_pos(3)`, `target_xy(2)`, `cube_pos - grasp_point(3)`, `target_xy - cube_pos[:2](2)`, `target_xy - grasp_point[:2](2)`, `prev_action(8)`。
  - `absolute_only`（观测不足消融 23-D）：`qpos_arm(7)`, `qvel_arm(7)`, `gripper_opening(1)`, `ee_pos(3)`, `cube_pos(3)`, `target_xy(2)`。

### 1.2 三大固定评测任务族（共 50 条未见测试样本）

| 任务族 | 样本数 | 方块初始区 `cube_xy` (m) | 目标圆盘区 `target_xy` (m) | 动力学参数（质量 / 滑动摩擦） | 考核维度 |
|---|---:|---|---|---|---|
| `T1_id_standard` | 20 | `x ∈ [0.36, 0.52]`, `y ∈ [-0.14, 0.16]`（且距目标 `0.16–0.36 m`） | `x ∈ [0.46, 0.62]`, `y ∈ [-0.34, -0.12]` | 标准：`mass = 0.08 kg`, `friction = 1.40` | 分布内闭环控制与放置精度 |
| `T2_ood_position` | 15 | 3 路外推（`seed % 3`）：① 方块外推 `y ∈ [0.19, 0.24]`；② 目标外推 `y ∈ [-0.40, -0.36]`；③ 方块外推 `x ∈ [0.55, 0.60]`（超出训练盒 3–8 cm） | 对应互补区间 | 标准：`mass = 0.08 kg`, `friction = 1.40` | 空间外推与几何泛化能力 |
| `T3_dynamics_shift` | 15 | 同 `T1_id_standard` | 同 `T1_id_standard` | 扰动：`mass ∈ [0.04, 0.10] kg`（-50% ~ +25%）、`friction ∈ [1.10, 2.00]`（调用 `mj_setConst` 重算惯量；按 Menagerie Panda `actuator8 kp=100` 2N 夹持力物理可行域经 Oracle 实测标定，Oracle 上限 `12/15 = 80.0%`，替代原不可解 `0.24 kg / 0.35` 区间 `Oracle=6.7%`） | 接触鲁棒性与夹持稳定性 |

---

## 2. 成功判据、里程碑与故障注入开关（Criteria & Probes）

### 2.1 5 级递进里程碑与最终成功判据
每条 rollout 在 `vla_loop/eval_harness.py:rollout_case()` 中逐控制步记录以下布尔里程碑，实现可定位掉点漏斗：

1. **`reached`（接近到位）**：存在步满足 `||grasp_point[:2] - cube_pos[:2]|| <= 0.030 m` 且 `grasp_point[2] <= 0.060 m`。
2. **`grasped`（夹持接触）**：存在步满足 `gripper_opening <= 0.028 m` 且 `||grasp_point - cube_pos|| <= 0.035 m`。
3. **`lifted`（成功抬起）**：存在步满足 `cube_pos[2] >= TABLE_TOP_Z + 0.08 = 0.080 m`。
4. **`placed`（送达目标邻域）**：在 `lifted == True` 之后存在步满足 `||cube_pos[:2] - target_xy|| <= 0.035 m` 且 `cube_pos[2] <= 0.040 m`。
5. **`success`（最终成功）**：在早停或到达 `MAX_EVAL_STEPS = 300` 时**同时满足全部 4 项硬条件**：
   - `lifted == True`（杜绝推滑作弊，必须真正抬起）
   - `||cube_pos_final[:2] - target_xy|| <= 0.025 m`（`SUCCESS_POS_TOL`）
   - `-0.01 m <= cube_pos_final[2] <= 0.032 m`（稳落桌面，未跌落桌外也未悬空）
   - `gripper_opening_final > 0.030 m`（夹爪已明确释放）
- **确定性早停条件**：当 `lifted` 为真且连续 `12` 个控制步（`0.60 s`）满足 `dist_xy <= 0.025 m`、`cube_z <= 0.032 m`、`gripper > 0.030 m` 且 `grasp_point[2] >= 0.08 m` 时提前结束，节省仿真开销且不影响最终判据。

### 2.2 失败自动归因与 5 因子可控探针
Harness 内置自动化失败桶分类器与可控扰动参数，覆盖全部 5 类工程归因维度：

| 归因类别 | Harness 探针开关 / 对照方式 | 对应自动失败桶 |
|---|---|---|
| 1. **观测不足** | 切换 `obs_mode`: `absolute_only` (23-D) vs `relative` (38-D) | `F1_approach_drift` / `F5_release_or_timeout` |
| 2. **动作频率** | 调节 `exec_steps ∈ {1, 4, 8}`（`20 / 5 / 2.5 Hz`）并对比裸执行 vs 滚动融合对齐（`temporal_ensemble_m=0.05` + `crisp_gripper` 平滑饱和） | `F4_placement_offset` / `F3_transport_drop` |
| 3. **分布外 (OOD)** | 对比 `T1_id_standard` vs `T2_ood_position` / `T3_dynamics_shift` | `F2_grasp_miss_or_slip` / `F3_transport_drop` |
| 4. **数据质量** | 对比项目 D 质检 Manifest（干净集）vs 绕过质检的未过滤脏集 | `F2` / `F3` / `F4` 全链路退化 |
| 5. **控制延迟** | 启用 FIFO 动作队列延迟 `action_delay_steps ∈ {0, 1, 2}`（`0 / 50 / 100 ms`）并对比 `delay_compensation=False` vs `True`（动作块时间戳前瞻对齐 `t+d`） | `F2_grasp_miss_or_slip` / `F3_transport_drop` / `F4_placement_offset` |

---

## 3. 确定性重置协议（Deterministic Reset Protocol）

数据采集、开环动作回放与固定评测三处**共享同一函数** `vla_loop/control.py:reset_to_ready(model, data, ids)`，严禁各处自行重置导致初始态漂移：

1. **物理清零**：调用 `mujoco.mj_resetData(model, data)` 清除全部关节位置、速度、接触力与积分缓存。
2. **安全初始位形**：若 `model.nkey > 0`，将 7 轴关节置为 Menagerie Panda `home` keyframe；两指关节 `finger_joint1/2` 置为 `0.04 m`（完全张开）；执行 `mj_forward`。
3. **固定就绪点逆解**：使用 DLS-IK（`iters=200`, 顶视旋转 `yaw=0 deg`）求解固定抓点 `READY_GRASP_POS = [0.36, 0.0, 0.30]`，写入 `data.qpos[:7]` 并将 `data.qvel[:]` 全部归零，再次 `mj_forward`。
4. **静置稳定**：发送保持控制（`ctrl[:7] = q_ready`, `ctrl[7] = 255.0`），执行 `SETTLE_CTRL_STEPS = 20` 个控制步（`500` 物理步 = `1.0 s` 仿真时间），使方块在桌面完成重力静置与接触稳定。
5. **延迟队列与历史动作初始化**：`prev_action` 与 `delay_queue` 统一初始化为 `[q_ready[:7], 0.0]`；若为 `T3` 动力学扰动样本，重置前先更新 `body_mass` / `body_inertia` / `geom_friction` 并调用 `mj_setConst`。

---

## 4. Seed 隔离表与一致性门禁（Seed Governance & Consistency Gate）

### 4.1 全局 Seed 空间硬隔离（严禁交叉复用）

| 用途 | Seed 范围 | 实际消耗 / 说明 | 隔离边界 |
|---|---|---|---|
| ID 示教采集（G1/G2 基础集） | `1000..1999` | `1000..1129`（130 次尝试 -> 80 成功 -> D 质检留 79） | 仅训练/验证 |
| DR-mix 混合采集（G3 增强集） | `2000..2999` | `2000..2167`（168 次尝试 -> 40 成功 -> 与 ID 合并留 119） | 仅训练/验证 |
| BC 训练随机源（shuffle / split / obs noise） | `42` | `torch.manual_seed(42)` + `use_deterministic_algorithms(True)` | 所有消融统一固定 |
| 数据去重与脏集构造随机源 | `20261212` | 项目 D `MinHasher` LSH 与 G4 动作噪声注入 | 固定可复现 |
| 评测 `T1_id_standard` | `9000..9019` | 20 条固定未见分布内用例 | **永久禁止入训练** |
| 评测 `T2_ood_position` | `9100..9114` | 15 条固定位置外推用例 | **永久禁止入训练** |
| 评测 `T3_dynamics_shift` | `9200..9214` | 15 条固定动力学扰动用例 | **永久禁止入训练** |
| 随机策略基线动作流 | `seed * 31 + 7` | 按用例 `seed` 派生独立 `np.random.default_rng` | 与环境采样解耦 |

### 4.2 确定性并发与双一致性门禁
- **4 核资源硬上限**：多进程采集与评测 worker 均在 `initializer` 中强制设置 `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`，进程池上限 `MAX_WORKERS_CAP = 4`；训练强制 `torch.set_num_threads(<= 4)`。
- **门禁 1（数据层重跑一致性）**：项目 D `rde.manifest/1` 要求 `workers=4` 与 `workers=1` 重跑的 `version`、`digests`、`content_digest` 100% 字节一致（`identical == true`）。
- **门禁 2（评测层同 Seed 两次一致性）**：同一 checkpoint + 同一 `exec_steps` 在 50 个固定 seed 上独立连续评测两次，通过 `compare_dual_runs()` 强制校验：
  - Spike 退档红线：`abs(run1_pct - run2_pct) <= 20.0%`
  - 工程严格标准：`per_seed_agreement_rate == 1.0`（50/50 逐条一致）且 `max_final_cube_pos_diff_m <= 1e-6 m`（实测 `0.0 m`）。
- **留档产物**：每次评测均输出 `summary.json`（含 checkpoint SHA-256、绑定的项目 D manifest 版本与 `content_digest`、三元组元数据、分族里程碑与失败桶）及逐 seed 的 `episodes.jsonl`。
