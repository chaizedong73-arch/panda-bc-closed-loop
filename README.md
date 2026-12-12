# 低维状态行为克隆（BC）+ 固定评测闭环

[![CI](https://github.com/chaizedong73-arch/panda-bc-closed-loop/actions/workflows/ci.yml/badge.svg)](https://github.com/chaizedong73-arch/panda-bc-closed-loop/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/chaizedong73-arch/panda-bc-closed-loop)](https://github.com/chaizedong73-arch/panda-bc-closed-loop/releases/tag/v1.0.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

可复现的 MuJoCo 桌面操作「低维状态脚本化采集 -> 硬质检/去重/项目 D `rde.manifest/1` 版本化清单 -> 118K 参数低维状态 BC 训练 -> 固定 50-seed 评测 Harness + 动作频率对齐 + 控制延迟补偿 + 双任务族跨任务迁移 + 同 Seed 双跑一致性 + 5 类失败归因 + CI 门禁」工程闭环。

> **项目状态**：**FROZEN @ `v1.0.1`（2026-12-12）** — 全部里程碑（M0–M5 + 路径脱敏/可移植性加固）已收口并冻结，后续仅做必要维护，不再扩展新任务。  
> **口径声明**：本项目全程为 **低维状态行为克隆（BC）+ 固定评测闭环**（不使用「VLA」口径）。全部实验在 **WSL2 Ubuntu CPU-only（12 逻辑核 / 9 GB RAM / 无 GPU）** 实跑，采集、训练与评测全流程硬限 **`<= 4` 核**，与并行压测安全错峰。

---

## 干净环境一条命令从零复现

```bash
git clone https://github.com/chaizedong73-arch/panda-bc-closed-loop.git && cd panda-bc-closed-loop && bash scripts/reproduce_all.sh
```

- 自动创建独立 CPU-only Python `venv`（显式走 PyTorch CPU wheel，不下载多 GB CUDA 包）、稀疏克隆锁定版 MuJoCo Menagerie Panda（`526cc49`）、运行 `scripts/00_env_check.py`、`pytest -v tests/test_closed_loop.py`（8/8 用例）及 `scripts/09_smoke_eval.py`（双任务族确定性 smoke eval）。
- **实测耗时**：本地 WSL2 干净 `clone + venv` 全程 **`269 s`**（`setup 211s + env_check 4s + pytest 25s + smoke_eval 29s`，留档见 [`outputs/repro_check.json`](outputs/repro_check.json)）；GitHub Actions `ubuntu-latest`（Python 3.12）CI 全程 **`54 s`** 绿灯通过。

---

## 一眼看懂：3 个核心实测数字

1. **双任务族跨任务迁移：`72.0%`（`pick_place`）& `66.0%` @ `0 ms` / `72.0%` @ `100 ms` 前瞻补偿（`push_cube`），双任务随机基线均 `0.0%`**：完全复用同一 118K MLP 架构、38-D 相对观测、8-D 动作空间、项目 D Manifest 门禁与严格 `2.5 cm` 容差，跨接触机制从抓取放置迁移至非抓持平面滑推，`push_cube` 在 50 个未见固定 seed 上达 **`66.0%`**（`P1=65.0%`, `P2 OOD=73.3%`, `P3 动力学=60.0%`），`100 ms` 前瞻补偿达 **`72.0%`**。
2. **控制工程增益：频率对齐 `+66.0 / +62.0 pt`，`100 ms` 延迟补偿 `+42.0 / +14.0 pt`**：滚动时序融合（`TE m=0.05`）+ 平滑夹爪饱和将裸 `exec_1(20Hz)` 在 `pick_place` 由 `6.0% -> 72.0%`、在 `push_cube` 由 `4.0% -> 66.0%`；动作块 `t + d` 时间戳前瞻补偿将 `100 ms` 延迟分别由 `20.0% -> 62.0%` 与 `58.0% -> 72.0%`。
3. **双任务 `0.00%` 同 Seed 两次评测差值 & 绿灯 CI**：两个任务族各 50 固定 seed 双跑逐 seed 一致率 **`100.0%`（50/50 & 50/50）**、最大末态坐标差 **`0.000000 m`**；项目 D `rde.manifest/1` 跨并发重跑（`workers=4` vs `1`）`content_digest` 字节一致；GitHub Actions CI（`pytest 8/8` + 双任务 `smoke eval`）`54 s` 全绿。

> **交付物直达**：
> - 公开技术报告（方法 / 数据卡 / 指标 / 失败归因 / 局限）：[`docs/PUBLIC_REPORT.md`](docs/PUBLIC_REPORT.md) ｜ [English Version](docs/PUBLIC_REPORT_EN.md)
> - Release Notes（`v1.0.1`）：[`RELEASE_NOTES.md`](RELEASE_NOTES.md) ｜ [GitHub Release v1.0.1](https://github.com/chaizedong73-arch/panda-bc-closed-loop/releases/tag/v1.0.1)
> - 一页交付报告 & 固定评测 Harness 规范：[`docs/ONE_PAGE_REPORT.md`](docs/ONE_PAGE_REPORT.md) ｜ [`docs/HARNESS_DESIGN.md`](docs/HARNESS_DESIGN.md)
> - 跨任务评测 JSON：[`outputs/aligned_eval/aligned_eval_report.json`](outputs/aligned_eval/aligned_eval_report.json) ｜ [`outputs/eval_push/push_eval_report.json`](outputs/eval_push/push_eval_report.json)
> - 干净环境复现留档：[`outputs/repro_check.json`](outputs/repro_check.json)

---

## 核心实测对比（硬件: WSL2 CPU-only ｜ 并发: <=4 核 ｜ 分布: 双任务各 50 固定未见 seed）

### 1. 跨任务族迁移（`pick_place_lowdim` vs `push_cube_lowdim`，零架构改动）

| 任务族 | D Manifest 留存 | 随机基线 | 裸 `exec_1` | 对齐 `exec_1` (0ms) | `100ms` 未补偿 -> 前瞻补偿 | 同 Seed 差值 |
|---|---:|---:|---:|---:|---:|---:|
| **`pick_place_lowdim`** | 156 条 (`43877354`) | 0.0% | 6.0% | **72.0%**（T1 85% / T2 80% / T3 46.7%） | `20.0% -> 62.0%` (**+42.0 pt**) | **0.00%** (`0.0 m`) |
| **`push_cube_lowdim`** | 160 条 (`0ac5a481`) | 0.0% | 4.0% | **66.0%**（P1 65% / P2 73.3% / P3 60.0%） | `58.0% -> 72.0%` (**+14.0 pt**) | **0.00%** (`0.0 m`) |

### 2. Task 1 动作频率对齐（`exec_1 / exec_4 / exec_8`）与控制延迟补偿（`0 / 50 / 100 ms`）

| 维度 | 档位 | 未对齐 / 未补偿 | 对齐 / 补偿后 | 增益 |
|---|---|---:|---:|---:|
| 频率对齐 | `exec_1` (20 Hz) | 6.0% | **72.0%**（T1 85% / T2 80% / T3 46.7%） | **`+66.0 pt`** |
| 频率对齐 | `exec_4` (5 Hz) | 60.0% | **66.0%**（T1 **95%** / T2 53.3% / T3 40.0%） | **`+6.0 pt`** |
| 频率对齐 | `exec_8` (2.5 Hz) | 42.0% | **48.0%**（T1 50% / T2 46.7% / T3 46.7%） | **`+6.0 pt`** |
| 延迟补偿 | `50 ms` (1 step) | 58.0% | **66.0%**（T1 **90%** / T2 60.0% / T3 40.0%） | **`+8.0 pt`** |
| 延迟补偿 | `100 ms` (2 steps) | 20.0% | **62.0%**（T1 **75%** / T2 66.7% / T3 40.0%） | **`+42.0 pt`** |

### 3. 全量数据采集与重训命令（限 `<= 4` 核）

```bash
PY=.venv/bin/python

# Task 1 (pick_place): 采集 -> D Manifest -> 训练 118K MLP -> 50-seed 频率/延迟评测
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY scripts/02_collect.py --n 80 --seed 1000 --mode id --workers 4 --clean
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY scripts/02_collect.py --n 80 --seed 4000 --mode dr_mix --out data/raw/episodes_dr_v2 --workers 4 --clean
$PY scripts/03c_build_v2_balanced_manifest.py --workers 4
OMP_NUM_THREADS=4 $PY scripts/05_train_bc.py --name bc_v2_aligned_chunk8 --manifest manifests/v1-panda_pick_place_v2_balanced-5d177ce33b-c9746222ca.json --episodes data/raw/episodes_v2_balanced --chunk-len 8 --epochs 200 --seed 42 --threads 4
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY scripts/08_aligned_eval.py --ckpt outputs/checkpoints/bc_v2_aligned_chunk8/policy.pt --out outputs/aligned_eval --workers 4

# Task 2 (push_cube): 一键全链路（160条采集 -> D Manifest+verify -> 118K MLP训练 -> 50-seed评测）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY scripts/08b_push_pipeline.py --workers 4
```

## 局限与诚实声明

- 全流程运行于 **CPU-only MuJoCo 仿真**，无真机部署，且全程不宣称 VLA（仅使用 38-D 低维物理状态观测）。
- `T3_dynamics_shift` 按 Menagerie Panda 默认 `actuator8`（`kp=100 N/m`，约 2N 正压力）物理可行域经 Oracle 实测标定（`mass 0.04–0.10 kg / friction 1.10–2.00`，Oracle 上限 `80.0%`）；超重低摩擦情形在原版 `delivery_eval` 中如实留档。
