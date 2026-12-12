# Panda-BC-Closed-Loop Public Technical Report (v1.0.0)

> **Scope Statement**: This repository is a reproducible, CPU-only **low-dimensional Behavioral Cloning (BC) + deterministic MuJoCo 4.1 evaluation harness** for Franka Emika Panda tabletop manipulation. It intentionally does **not** claim Vision-Language-Action (VLA) capabilities (no RGB vision encoder or LLM).  
> **Repository & CI**: `https://github.com/chaizedong73-arch/panda-bc-closed-loop` | Release: `v1.0.0` | CI: `pytest 8/8 + cross-task smoke eval` green (`54 s`) | License: MIT  
> **Measurement Triple**: **Hardware** = WSL2 Ubuntu CPU-only (12 logical cores, 9 GB RAM, no GPU, PyTorch 2.15.0+cpu) | **Concurrency** = hard-capped `<= 4` CPU cores | **Input Distribution** = 50 fixed unseen evaluation seeds per task family (strictly disjoint from training seeds).

---

## 1. Method

Using a single lightweight stack without scaling up the network, we evaluate closed-loop transfer across two distinct contact regimes — **Task 1 (`pick_place_lowdim`)** (grasp-lift-transport-release) and **Task 2 (`push_cube_lowdim`)** (non-prehensile planar sliding push with closed fingers):

- **Causal Pre-Step Recording**: `(s_k, a_k)` pairs are logged strictly *before* stepping physics (`mj_step` x 25 at `dt=0.002 s`, `20 Hz` control), eliminating one-step state leakage.
- **Relative Low-Dim Representation + Action Chunking**: `38-D` relative state (7-DoF joint pos/vel, gripper opening, relative grasp-to-cube and cube-to-target vectors, `prev_action`) feeds a **118,208-param 3-layer MLP** (`hidden=256`, `LayerNorm + SiLU`) predicting an `H=8` delta joint+gripper chunk with `SmoothL1Loss(beta=0.05)` and `2.5x` precision-phase weighting.
- **Frequency Alignment & Timestamp Lookahead Delay Compensation**: Receding-horizon `exec_1 (20 Hz)` with exponential Temporal Ensembling (`m=0.05`) and gentle gripper saturation (`>=0.80 -> 1.0`, `<=0.15 -> 0.0`) suppresses high-frequency chatter; under `50/100 ms` control latency (`d` steps), indexing `t + d` inside the predicted chunk compensates phase lag.
- **Deterministic Harness & Content-Addressed Data Gate (`rde.manifest/1`)**: Shared deterministic reset (`control.reset_to_ready`), strict `2.5 cm` planar target tolerance, 7-fault synthetic QC self-test, L1 SHA-256 + L2 MinHash LSH trajectory dedup, and cross-worker (`workers=4 vs 1`) byte-identical digest verification.

---

## 2. Data Card

| Field | Task 1: `panda_pick_place_v2_balanced` | Task 2: `panda_push_cube_lowdim` |
|---|---|---|
| **Manifest Version** | `v1-panda_pick_place_v2_balanced-5d177ce33b-c9746222ca` | `v1-panda_push_cube_lowdim-1b65f46420-4b2b1989b5` |
| **Content Digest** | `43877354...` (`verify: identical=true`) | `0ac5a481...` (`verify: identical=true`) |
| **Composition** | 50% ID (`seed 1000..`) + 50% wide uniform-speed DR (`seed 4000..`) | 50% ID (`seed 5000..`) + 50% wide DR (`seed 6000..`) |
| **QC & Retention** | `160 -> 156` kept (4 real `CUBE_TELEPORT` rejected; `97.5%`) | `160 -> 160` kept (`100.0%`; collection yield `72.1%`, 222 attempts) |
| **Total Steps** | `38,455` steps (`224–273` steps/ep, mean `246.5`) | `27,822` steps (`144–200` steps/ep, mean `173.9`) |
| **Timing & Accuracy** | `max|dt_sim - 0.05| = 0.0 s`, mean final err `1.44 cm` | `max|dt_sim - 0.05| = 0.0 s`, mean final err `1.31 cm` |
| **Disjoint Eval Seeds** | `T1(9000..9019)`, `T2(9100..9114)`, `T3(9200..9214)` (50 total) | `P1(9500..9519)`, `P2(9600..9614)`, `P3(9700..9714)` (50 total) |
| **Pinned Assets** | MuJoCo 4.1.0 + Menagerie Panda `526cc497b7` (Apache-2.0); Code MIT | Same |

---

## 3. Headline Metrics (50 Fixed Unseen Seeds per Task)

| Task Family | Random | Raw `exec_1` | Aligned `exec_1` (0 ms) | `100 ms` Uncomp -> Comp | Dual-Run Diff / Max Pos Diff |
|---|---:|---:|---:|---:|---:|
| **`pick_place_lowdim`** | `0.0%` | `6.0%` | **`72.0%`** (T1 `85%`, T2 `80.0%`, T3 `46.7%`) | `20.0% ->` **`62.0%`** (**`+42.0 pt`**) | **`0.00%`** / `0.000000 m` (50/50) |
| **`push_cube_lowdim`** | `0.0%` | `4.0%` | **`66.0%`** (P1 `65%`, P2 `73.3%`, P3 `60.0%`) | `58.0% ->` **`72.0%`** (**`+14.0 pt`**) | **`0.00%`** / `0.000000 m` (50/50) |

- **Data-Ratio Ablation (Task 1, same `aligned_exec_1`)**: `G1` (50 ID) `62.0%` | `G2` (79 ID) `56.0%` (T2 drops to `20.0%`) | `G4` (+21% unfiltered dirty) `58.0%` (T3 drops to `33.3%`) | `V2` (156 balanced ID+DR clean) **`72.0%`** (T2 `80.0%`).
- **Clean From-Scratch Reproduction**: `git clone + fresh venv + bash scripts/reproduce_all.sh` completes in **`269 s`** locally on WSL2 (`setup 211s + env_check 4s + pytest 8/8 25s + smoke_eval 29s`) and **`54 s`** on GitHub Actions `ubuntu-latest` (Python 3.12).

---

## 4. Five-Category Controlled Failure Attribution

1. **Observation Deficit**: 23-D absolute single-step BC scores `0.0%` (35 `F1` approach drifts, e.g., `T1 seed=9000` 7.15 cm miss) vs `85.0%` (`T1`) with 38-D relative geometry + `prev_action`.
2. **Action Frequency**: Unaligned `exec_1 (20 Hz)` collapses to `6.0%` (`pick_place`) and `4.0%` (`push_cube`) due to chatter; Temporal Ensembling (`m=0.05`) + gentle gripper saturation lifts them by **`+66.0 pt`** and **`+62.0 pt`**.
3. **OOD & Dynamics Shift**: Pure ID (`G2`) drops to `20.0%` on `T2`; 50/50 uniform-speed ID+DR lifts `T2` to **`80.0%`** and `P2` to **`73.3%`**.
4. **Data Quality**: Hard QC caught **4 real `CUBE_TELEPORT` anomalies** (plus 7/7 synthetic fault self-test); bypassing QC (`G4`) degrades `val_loss` by `24x` and drops `T3` by `20 pt`.
5. **Control Latency**: Uncompensated `100 ms` delay drops `pick_place` to `20.0%` and `push_cube` to `58.0%`; `t + d` chunk lookahead recovers them to **`62.0%` (+42 pt)** and **`72.0%` (+14 pt)**.

---

## 5. Limitations

- **Simulation & Low-Dim State Only**: Pure CPU MuJoCo 4.1 with privileged low-dim state; no RGB perception, language grounding, or real-robot Sim2Real validation.
- **Actuator Clamping Ceiling**: Menagerie Panda's default `actuator8` (`kp=100 N/m`) exerts ~2 N normal clamping force on a 4 cm cube (Oracle ceiling on calibrated `T3`: `80.0%`).
- **Unimodal Policy Head**: A 3-layer MLP works well on uniform-velocity scripted demos but would require a multimodal head (Diffusion / Flow Matching / ACT) for diverse human teleoperation.
