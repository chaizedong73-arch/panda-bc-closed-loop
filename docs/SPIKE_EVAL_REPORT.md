# 低维状态 BC + 固定评测闭环 · 48h Spike 评测与失败归因报告

> **结论（Spike Verdict）**：**`CONTINUE（通过全部 Kill 门禁，可继续推进）`**  
> **口径说明**：本项目全程为 **低维状态行为克隆（BC）+ 固定评测闭环**（不使用「VLA」口径）。  
> **实测三元组（硬件 / 并发 / 输入分布）**：  
> - **硬件**：WSL2 Ubuntu，CPU-only（12 逻辑核 / 9 GB RAM / 无 GPU），Python 3.14.4，MuJoCo 4.1.0，PyTorch 2.15.0+cpu  
> - **并发**：采集、质检、训练、评测均硬上限 **`<= 4` 核**（`--workers 4` / `OMP_NUM_THREADS=1/worker`；训练 `--threads 4`），与项目 B CPU 压测安全错峰  
> - **输入分布**：固定 50 个未见评测 seed（与训练 seed `1000..1129` 严格隔离）：`T1_id_standard`（20 条分布内标准）+ `T2_ood_position`（15 条位置外推 ±4–6 cm）+ `T3_dynamics_shift`（15 条质量 `0.04–0.24 kg` / 摩擦 `0.35–1.80` 扰动）

---

## 1. 48h Spike 核心交付表（两次同 Seed 一致性 + 随机基线 + Kill 判定）

| 策略 / 构型 | 数据来源（项目 D Manifest） | Run 1 ID 成功率 (`T1`, n=20) | Run 2 ID 成功率 (`T1`, n=20) | Run 1 全量成功率 (n=50) | Run 2 全量成功率 (n=50) | 同 Seed 两次差值 | 逐 Seed 一致率 | 最大末态位置差 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `random_baseline` | 无（确定性随机策略） | **0.00%** (0/20) | - | **0.00%** (0/50) | - | - | - | - |
| `bc_spike_n50`（Spike 50 条） | `v1-panda_pick_place_lowdim-94d4b69cbe-c3b1fa74d1` 前 50 条 | **60.00%** (12/20) | **60.00%** (12/20) | **30.00%** (15/50) | **30.00%** (15/50) | **0.00%** | **100.0%** (50/50) | **0.000000 m** |
| `bc_rel_chunk8_n79`（全量 79 条） | `v1-panda_pick_place_lowdim-94d4b69cbe-c3b1fa74d1` 全 79 条 | **60.00%** (12/20) | **60.00%** (12/20) | **32.00%** (16/50) | **32.00%** (16/50) | **0.00%** | **100.0%** (50/50) | **0.000000 m** |
| `bc_abs_step1_n79`（消融对照） | 同上 79 条（23-D 绝对状态 + `chunk=1`） | **0.00%** (0/20) | - | **0.00%** (0/50) | - | - | - | - |

### Kill Criteria 逐条核验

| Kill 规则 | 实测结果 | 判定 |
|---|---|---|
| Kill 1：同 seed 两次差值 `> 20%` -> 先修 harness | `bc_spike_n50` 与 `bc_rel_chunk8_n79` 两次差值均为 **`0.00%`**，逐 seed 100% 一致，末态坐标差 `0.0 m` | **√ PASS** |
| Kill 2：BC 成功率比随机基线高不到 10 个百分点 -> 换更简单任务，不换大网络 | `bc_spike_n50` 领先随机基线 **`+60.0 pt`（T1 ID）/ `+30.0 pt`（全量 50 seeds）**；`bc_rel_chunk8_n79` 领先 **`+60.0 pt` / `+32.0 pt`**（仅 118K 参数 3 层 MLP） | **√ PASS** |

---

## 2. 分任务族与里程碑漏斗（为什么掉点，掉在哪一步）

| 策略 | 任务族 | n | Reached | Grasped | Lifted | Placed | **Success** | 均末距 (m) | 评测耗时 (s, 4核) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_baseline` | T1 / T2 / T3 | 50 | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** | 0.292 | 15.83 |
| `bc_spike_n50` | `T1_id_standard` | 20 | 100.0% | 100.0% | 100.0% | 75.0% | **60.0%** | 0.0368 | 20.54 (全量) |
| `bc_spike_n50` | `T2_ood_position` | 15 | 100.0% | 100.0% | 100.0% | 40.0% | **20.0%** | 0.2311 | - |
| `bc_spike_n50` | `T3_dynamics_shift` | 15 | 100.0% | 100.0% | 46.7% | 13.3% | **0.0%** | 0.1872 | - |
| `bc_rel_chunk8_n79` | `T1_id_standard` | 20 | 100.0% | 100.0% | 100.0% | **90.0%** | **60.0%** | **0.0309** | 11.41 (全量) |
| `bc_rel_chunk8_n79` | `T2_ood_position` | 15 | 100.0% | 100.0% | 100.0% | 26.7% | **13.3%** | **0.0777** | - |
| `bc_rel_chunk8_n79` | `T3_dynamics_shift` | 15 | 100.0% | 100.0% | 33.3% | 26.7% | **13.3%** | **0.1757** | - |
| `bc_abs_step1_n79` | `T1_id_standard` | 20 | 35.0% | 20.0% | 0.0% | 0.0% | **0.0%** | 0.2489 | 8.27 (全量) |

**关键消融发现**：
1. **观测表征 + 动作块消融（`bc_rel_chunk8_n79` vs `bc_abs_step1_n79`）**：使用完全相同的 79 条干净轨迹，去掉相对几何特征（`cube - grasp`、`target - cube`、`prev_action`）与增量动作块（`chunk=8`）后，尽管离线 `val_loss = 0.0012` 看起来很低，但在线闭环 `T1` 成功率从 **`60.0%` 归零至 `0.0%`**（`lifted = 0%`），实证了离线误差与在线闭环复合误差漂移的断层。
2. **数据规模效应（`N=50` -> `N=79`）**：`T1` 放置到位率（`placed`）从 `75%` 提升至 `90%`，`T2` 平均末距从 `0.231 m` 收敛至 `0.078 m`，`T3` 成功率从 `0.0%` 升至 `13.3%`，且「到达目标上方却悬停不松爪」（`F5`）从 **9 例骤降至 1 例**。

---

## 3. 数据层与项目 D Manifest 衔接指标（M1 实测）

- **脚本化低维采数**（`--workers 4`，纯状态不渲染）：`130` 次尝试产出 `80` 条成功轨迹（产率 `61.54%`，总耗时 `129.59 s`）。
- **硬质检实测拦截**：80 条成功轨迹进入 `scripts/03_data_pipeline.py` 后，硬质检自动检出并拦截了 **1 条真实物理弹跳异常**（`CUBE_TELEPORT: 1`，写入 `manifests/.../rejected.jsonl`），最终保留 **`79` 条（`19,211` 步，有效率 `98.75%`）**，`dt_sim` 最大偏差 `0.0 s`。
- **故障注入自测**：7/7 类合成 QC 故障（掉帧、仿真时间漂移、末端跳变、NaN 状态、方块瞬移、关节跳变、SHA-256 篡改）100% 检出；2/2 类去重自测（精确 SHA-256 + 量化动作序列 MinHash LSH）100% 检出。
- **项目 D 内容寻址 Manifest (`rde.manifest/1`) 跨并发重跑校验**：
  - 版本号：`v1-panda_pick_place_lowdim-94d4b69cbe-c3b1fa74d1`
  - `content_digest`：`7fa2fdc007d665e657fcb284b33e2b8be0fcaed88095c0f8e513fa0faa0b5bab`
  - `workers=4` 与 `workers=1` 重跑比对：`version_match=true`、`digests_match=true`、`content_digest_match=true`（`identical: true`）。
- **开环动作回放校验**：前 10 条 manifest 轨迹 `10/10 (100%)` 复现成功，`max_qpos_err = 5.1e-5 rad`、`max_ee_err = 3.5e-5 m`、`max_cube_err = 1.28 mm`。

---

## 4. 失败归因表与 5 类真实失败案例（要求 >= 3 类，实测覆盖 5 类）

### 4.1 失败桶分布汇总（50 seeds/策略）

| 失败桶 | 根因大类 | `bc_rel_chunk8_n79` | `bc_spike_n50` | `bc_abs_step1_n79` |
|---|---|---:|---:|---:|
| `F1_approach_drift` | `model_compounding_error` | 0 | 0 | **35** |
| `F2_grasp_miss_or_slip` | `control_frequency_or_dynamics` | **10** | **8** | **15** |
| `F3_transport_drop` | `control_frequency_or_dynamics` | **9** | **10** | 0 |
| `F4_placement_offset` | `action_adaptation` | **14** | **8** | 0 |
| `F5_release_or_timeout` | `observation_aliasing` | **1** | **9** | 0 |
| **失败合计 / 总评测数** | - | **34 / 50** | **35 / 50** | **50 / 50** |

### 4.2 5 类典型真实失败案例（全部来自 `outputs/eval/spike_eval_report.json` 实跑日志）

1. **案例 1 — `F1_approach_drift`（模型复合误差漂移 / `model_compounding_error`）**
   - **定位**：`bc_abs_step1_n79` @ `T1_id_standard` `seed=9001`（`cube=[0.460, 0.105]`, `target=[0.489, -0.149]`）
   - **实测证据**：`reached=False`，`min_grasp_cube_xy = 0.1005 m`，`max_cube_z = 0.0198 m`（全程未碰方块），`final_gripper = 0.0179 m`（半空提前合爪），300 步超时。
   - **归因与修复方向**：单步预测（`chunk=1`）+ 绝对坐标表征在闭环 rollout 中迅速偏离训练状态分布；引入相对几何向量 + 增量动作块（`chunk=8`）后 `T1` 的 `F1` 直接从 35 例清零至 **0 例**。

2. **案例 2 — `F2_grasp_miss_or_slip`（接触动力学失配滑落 / `control_frequency_or_dynamics`）**
   - **定位**：`bc_rel_chunk8_n79` @ `T3_dynamics_shift` `seed=9200`（`cube_mass = 0.1774 kg` 为标准 2.2 倍，`cube_friction_slide = 0.5088` 为标准 36%）
   - **实测证据**：`reached=True`（对准精度 `min_grasp_cube_xy = 0.0002 m`）、`grasped=True`，但 `lifted=False`（`max_cube_z = 0.0386 m`，仅抬高 1.8 cm 即从低摩擦指间滑落）。
   - **归因与修复方向**：示教数据仅覆盖固定质量 `0.08 kg` / 摩擦 `1.4`，策略未见过低摩擦重物；后续只需在采集端加入轻度域随机化（质量/摩擦扰动）或夹爪闭环力反馈即可验证收益。

3. **案例 3 — `F3_transport_drop`（OOD 搬运中途掉落 / `control_frequency_or_dynamics`）**
   - **定位**：`bc_rel_chunk8_n79` @ `T2_ood_position` `seed=9100`（`target=[0.572, -0.369]`，超出训练目标区 `y=-0.34` 边界 2.9 cm）
   - **实测证据**：`reached/grasped/lifted` 全部通过（`max_cube_z = 0.1750 m`），但搬运向边界外目标时在 `[0.579, -0.283]` 提前释放掉落，`final_dist_xy = 0.0862 m`。
   - **归因与修复方向**：目标坐标外推超出训练集凸包，策略在未见位置提前触发了放爪动作块。

4. **案例 4 — `F4_placement_offset`（放置末端欠行程偏置 / `action_adaptation`）**
   - **定位**：`bc_rel_chunk8_n79` @ `T1_id_standard` `seed=9001`（`target=[0.4893, -0.1485]`）与 `seed=9000`（`target=[0.5625, -0.2056]`）
   - **实测证据**：`seed=9001` 的 `reached/grasped/lifted/placed` 全通过（`max_cube_z=0.1768 m`、`cube_released=True`），但落点 `[0.4635, -0.1490]`、`final_dist_xy = 0.0258 m`，仅比 `0.0250 m` 阈值差 `0.8 mm`；`seed=9000` 落点偏差 `0.0353 m`（同样沿 `-x` 欠行程）。
   - **归因与修复方向**：主模型在 ID 场景抓取与搬运已达 100%，瓶颈集中在最后 2–3 cm 的微调对齐；增加放置阶段采样权重或将重规划步长 `exec_steps` 从 4 降为 1–2（提高末端闭环修正频率）可直接验证精度提升。

5. **案例 5 — `F5_release_or_timeout`（阶段边界状态歧义悬停 / `observation_aliasing`）**
   - **定位**：`bc_spike_n50` @ `T1_id_standard` `seed=9001`（`target=[0.489, -0.149]`）
   - **实测证据**：方块已被精准搬运至目标正上方（`final_dist_xy = 0.0222 m <= 0.025 m`），但机械臂悬停在 `cube_z = 0.0992 m`、夹爪保持 `0.0198 m` 闭合直至 300 步超时。
   - **归因与修复方向**：50 条示教在「下降放置 -> 松爪」边界样本偏稀疏导致策略陷入犹豫；将示教扩至 79 条（`bc_rel_chunk8_n79`）后，全量 `F5` 从 **9 例骤降至 1 例**（`T1` 上 `F5` 清零）。

---

## 5. 下一步建议（仅在继续推进时执行）

Spike 已明确通过双 Kill 门禁（`CONTINUE`），后续迭代方向：
1. **闭环精度消融（低成本高收益）**：在同一 checkpoint 上对比 `exec_steps = 1 / 2 / 4` 与放置阶段加权采样，针对性压低 `F4_placement_offset`（当前占 `T1` 失败的 75%）。
2. **数据质量消融（直连项目 D 叙事）**：在训练集注入 10% 含 `CUBE_TELEPORT`/漂移的脏轨迹，对比「清洗前 vs 项目 D 质检清洗后」的闭环成功率差值。
3. **轻度动力学随机化**：采集端覆盖 `mass ∈ [0.05, 0.18] kg`、`friction ∈ [0.7, 1.6]`，量化 `T3_dynamics_shift` 提升幅度。
