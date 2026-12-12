# Release Notes — `v1.0.0` (2026-12-12)

**Panda-BC-Closed-Loop `v1.0.0`** 是面向 MuJoCo 4.1（Franka Emika Panda）的 **低维状态行为克隆（BC）+ 固定评测闭环** 首个完整公开基线版本，覆盖跨任务迁移、动作频率对齐、控制延迟补偿、内容寻址数据门禁（`rde.manifest/1`）、干净环境一条命令复现与绿灯 GitHub Actions CI。

> **口径说明**：本项目全程为 CPU-only 低维状态 BC + 固定评测闭环，不包含视觉/语言模型，不宣称 VLA。

---

## 核心亮点（Highlights）

- **跨任务族零改动迁移（118K 参数 3 层 MLP / 38-D 相对观测 / 8-D 动作）**：
  - **Task 1 (`pick_place_lowdim`)**：50 未见固定 seed 达 **`72.0%`**（`T1=85.0%`, `T2 OOD=80.0%`, `T3 动力学=46.7%`），随机基线 `0.0%`。
  - **Task 2 (`push_cube_lowdim`)**：零改架构直接迁移至闭指非抓持平面滑推，50 未见固定 seed 达 **`66.0%`** @ `0 ms`（`P1=65.0%`, `P2 OOD=73.3%`, `P3 动力学=60.0%`；50/50 全部完成接近/接触/过半程推运）与 **`72.0%`** @ `100 ms` 前瞻补偿，随机基线 `0.0%`。
- **动作频率对齐 & 控制延迟前瞻补偿**：
  - 滚动时序融合（`TE m=0.05`）+ 平滑夹爪饱和：`pick_place` 裸 `exec_1` `6.0% -> 72.0%`（**`+66.0 pt`**），`push_cube` `4.0% -> 66.0%`（**`+62.0 pt`**）。
  - 动作块 `t + d` 时间戳前瞻补偿：`100 ms` 延迟下 `pick_place` 由 `20.0% -> 62.0%`（**`+42.0 pt`**），`push_cube` 由 `58.0% -> 72.0%`（**`+14.0 pt`**）。
- **确定性与数据版本门禁**：
  - 双任务各 50 seed 双跑一致性 **`0.00%` 差值**（`50/50` 完全一致，最大末态坐标差 **`0.000000 m`**）。
  - 集成 `rde.manifest/1` 版本化清单、7 类故障注入自测（7/7 通过）、L1 SHA256 + L2 MinHash LSH 去重与跨并发 `verify`（`workers=4 vs 1` 字节一致）；实测拦下 4 条真实 `CUBE_TELEPORT` 异常轨迹。
- **一条命令从零复现 + 绿灯 CI**：
  - `git clone https://github.com/chaizedong73-arch/panda-bc-closed-loop.git && cd panda-bc-closed-loop && bash scripts/reproduce_all.sh`
  - 本地 WSL2 干净 `clone + venv` 实测 **`269 s`**；GitHub Actions `ubuntu-latest`（Python 3.12）CI（`pytest 8/8 + 双任务 smoke eval`）**`54 s`** 绿灯通过。

---

## 随版本发布的资产与文档

- 公开技术报告（中文 / English）：[`docs/PUBLIC_REPORT.md`](docs/PUBLIC_REPORT.md) ｜ [`docs/PUBLIC_REPORT_EN.md`](docs/PUBLIC_REPORT_EN.md)
- 一页交付报告与固定 Harness 规范：[`docs/ONE_PAGE_REPORT.md`](docs/ONE_PAGE_REPORT.md) ｜ [`docs/HARNESS_DESIGN.md`](docs/HARNESS_DESIGN.md)
- 预训练轻量 Checkpoint（各 `~467 KB`，118,208 参数）：
  - `outputs/checkpoints/bc_v2_aligned_chunk8/policy.pt`（绑定 Manifest `v1-panda_pick_place_v2_balanced-5d177ce33b-c9746222ca`，digest `43877354...`）
  - `outputs/checkpoints/bc_push_chunk8/policy.pt`（绑定 Manifest `v1-panda_push_cube_lowdim-1b65f46420-4b2b1989b5`，digest `0ac5a481...`）
- 评测与复现 JSON 证据：`outputs/aligned_eval/aligned_eval_report.json`、`outputs/eval_push/push_eval_report.json`、`outputs/repro_check.json`。

---

## 已知局限（Known Limitations）

- 仅支持 CPU-only MuJoCo 4.1 仿真与 38-D 低维状态观测，不含视觉/语言模块或真机接口。
- Menagerie Panda 默认 `actuator8`（`kp=100 N/m`）对 `4 cm` 方块正压力约 `2.0 N`，`T3` 动力学域按 Oracle 实测物理可行域标定（`0.04–0.10 kg / friction 1.10–2.00`，Oracle 上限 `80.0%`）。
- 单峰 MLP 适用于统一速度脚本专家示教，多模态人工遥操作需升级扩散/流匹配或 ACT 策略头。

---

## 里程碑提交记录（M0 – M5）

- `284edc3` M0：WSL2 CPU 环境锁定（MuJoCo 4.1.0 + Menagerie `526cc497b7`）与自检
- `5c41a3f` 场景与 IK 基线（`pos_err < 1 mm`）
- `ef03710` M1：低维因果采集 + 7 故障自测硬质检 + 项目 D `rde.manifest/1` 与跨并发校验
- `1e89985` / `d4cd134` M2–M3：118K 低维 BC 训练与固定 50-seed Harness 48h Spike（同 seed 差异 `0.00%`）
- `6db692c` / `e806e55` 交付冲刺：4 组数据配比消融、5 类失败归因表与 Harness 文档
- `ecf046d` M4：频率对齐（`exec_1/4/8`）+ 延迟前瞻补偿（`50/100 ms`），`pick_place` 达 **`72.0%`**
- `31722cf` / `4891ef5` / `5a17db3` M5：第二任务族 `push_cube`（`66.0%` / `100ms 72.0%`）、`pytest 8/8`、跨任务 `smoke eval`、一键复现脚本（`269 s`）与绿灯 CI（`54 s`）
