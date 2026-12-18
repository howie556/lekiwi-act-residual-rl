# ACT + Selective Residual RL for Two-Cube Stacking (LeKiwi / SO-101)

Research code for a Real-to-Sim-to-Real study on a low-cost 5-DoF SO-101 arm on a LeKiwi base:
goal-conditioned **ACT** imitation learning for coarse motion, **damped-least-squares IK skills** with
wrist-camera visual servoing for contact, and a **selective residual PPO** that only acts in the short
hover window before grasp and place.

- **Project site:** https://howie556.github.io/lekiwi-robot-learning/
- **Report (PDF):** https://howie556.github.io/lekiwi-robot-learning/assets/report.pdf
- **Site repository:** https://github.com/howie556/lekiwi-robot-learning
- **Large files (ACT checkpoint):** [GitHub Releases](https://github.com/howie556/lekiwi-act-residual-rl/releases)

## Results at a glance (simulation and real are reported separately)

**Simulation: frozen paired test, 150 held-out scenes, domain randomisation on, CPU**

| Arm | Controller | Success |
|---|---|---|
| A | ACT only | 3 / 150 (2.0%) |
| B | ACT + IK skills | 59 / 150 (39.3%) |
| C | B + selective residual PPO | **91 / 150 (60.7%)** |
| D | Scripted V8 expert (uses the same sensors; reference) | 106 / 150 (70.7%) |

C vs B, paired: 40 wins, 8 losses, 102 ties (exact McNemar p = 3.3e-6). Per-episode records are in
`results/test_episodes.jsonl`. The test scenes were sealed before evaluation and never used for tuning.

**Real robot (counts, not success rates)**

- Dec 16, 16 logged development trials with ACT + IK skills: 2 stacks (trials 14 and 15, one after an automatic regrasp).
- Dec 18, 8 logged validation runs: 4 stacks.
  - One stack ran with a residual PPO policy in the control loop: the IK-target residual `weights/planW_cart/best.zip`.
  - The residual was active only during carry and placement. It shifted the place target by +1.6 mm on average in y (max 2.6 mm) and by up to 1.7° in roll.
  - One stack followed a vision-verified base approach (`mobile/real_mobile_demo.py`).
- The 60.7% residual-C result above is from simulation. On the real robot, C runs only in shadow mode (`STAGE08_C_SHADOW`), which logs its output and never applies it.

## Repository layout

| Path | Contents |
|---|---|
| `stage08/` | MuJoCo stacking environment (`stack_env.py`), policies and gated skills (`policies.py`), residual wrapper (`residual.py`), RL training (`train.py`), evaluation (`evaluate.py`), sim demo generation, real-data replay and calibration fits |
| `evaluation/` | Frozen paired-test harness used for the published numbers (`paired.py`), protocol, analysis scripts |
| `scripts/` | `reproduce_final_test.py` (re-run the test), `train_residual_ppo.py` (re-train the residual) |
| `tools/` | ACT training utilities on top of LeRobot (`train_act_v3_joint.py`, GPU lock, detached runner) |
| `capture/` | Windows teleoperation recording, dataset export, camera tools, calibration routines and the guarded real-robot deployment runner (`win_deploy_policy.py`) |
| `calibration/` | Motor calibration files of the robot used (needed to map encoder units to joint angles) |
| `configs/` | ACT training config, final test spec, residual training record, package versions |
| `data_splits/` | Frozen train/val/test split of the real episodes and an audit of every recorded episode |
| `weights/` | Released residual PPO policies: C (`residual_ppo_C.zip`, simulation test) and the IK-target residual used on the real robot (`planW_cart/`), with checksums |
| `mobile/` | Real-robot helpers: guarded arm return-to-start (`arm_go_start.py`), read-only pose check, vision-verified base approach (`real_mobile_demo.py`), base probes |
| `results/` | Per-episode test records and summary CSVs |
| `third_party/` | LeKiwi course simulator model (GPL-3.0) and SO-101 model (Apache-2.0); see `NOTICE.md` |
| `lekiwi_ws.py` | All machine-specific paths resolve through this module |

## Installation

Tested on Windows 11 with Python 3.12 (training on one RTX 3060; evaluation on CPU).
The evaluation harness uses Windows file locking (`msvcrt`); the environment and training code are
platform-independent.

```powershell
git clone https://github.com/howie556/lekiwi-act-residual-rl.git
cd lekiwi-act-residual-rl
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Paths: data, checkpoints and run folders resolve relative to `LEKIWI_WORKSPACE`
(default: the parent folder of this repository). Expected layout:

```
<LEKIWI_WORKSPACE>/
  lekiwi-act-residual-rl/        this repository
  so101_real_datasets/           recorded episodes (raw/ folders and the LeRobot export)
```

Download `act_gc_r1_4000.zip` from the Releases page and unzip it, e.g. into `checkpoints/act_gc_r1_4000/`
(it contains `checkpoints/004000/model.safetensors`, `config.json` and `joint_train_stats.json`).
Check it against `weights/SHA256SUMS.txt`.

## Simulation configuration

The calibrated simulator is selected with these environment variables (all evaluations used them):

```powershell
$env:STAGE08_ADAPT = "pose,gripper,visual,camera,servo,jaw,recorder,estimator"
$env:STAGE08_LEFT_SOURCE = "1"; $env:STAGE08_ACT_QUERY = "50"
$env:STAGE08_SPEED_SCALE = "0.5"; $env:STAGE08_ACT_LATENCY_STEPS = "13"; $env:STAGE08_WRIST_SENSOR = "1"
```

Calibration covers the camera pose, a 13-step actuation latency, a 0.5 speed scale, the recorder lag,
the gripper jaw friction (fitted to the real drop rate) and the cube-pose estimator noise. Domain
randomisation draws cube mass (15-45 g), friction (0.5-1.4), servo gain (×0.8-1.2), joint offsets (±1°),
vision noise (2-5 mm) and bias (±5 mm), image gain and saturation.

Success requires all of: stack xy error < 12 mm, z error < 4 mm, top cube upright (> 0.97), gripper
retreated > 40 mm, lower cube not tipped or pushed > 40 mm, held for 30 frames, within 900 steps.

## Simulation demo

```powershell
# one dev scene, ACT + IK skills + residual (headless; writes per-episode metrics)
python -m stage08.evaluate --split dev --episodes 1 --residual-mode cart --query-every 50 `
  --base "act_assist:checkpoints/act_gc_r1_4000@4000" --policies weights/residual_ppo_C.zip --out outputs/demo
```

`--base` options: `act_ckpt:<dir>@<step>` (ACT only), `act_assist:<dir>@<step>` (ACT + IK skills),
`demo_expert_v8` (scripted expert).

## Reproduce the published test

```powershell
python scripts/reproduce_final_test.py --act checkpoints/act_gc_r1_4000 --seeds 5      # quick check, first 5 scenes
python scripts/reproduce_final_test.py --act checkpoints/act_gc_r1_4000                # all 150 scenes, 4 arms (many CPU hours)
```

The script copies the code into `outputs/<run>/`, hashes every input, runs the frozen harness and
reports how many episodes differ from `results/test_episodes.jsonl`. Initial-state hashes are stored per
episode, so a mismatch in scene generation is detected immediately.

## Training

**1. Sim demonstrations (scripted expert V8, calibrated sim)**

```powershell
python -m stage08.gen_sim_demos --expert demo_expert_v8 --adapt pose,gripper,visual,camera,servo,jaw,recorder,estimator --target 200 --out <LEKIWI_WORKSPACE>/so101_real_datasets/stacking_sim_stage08_v8/raw
```

**2. Goal-conditioned ACT (LeRobot ACT, chunk 50)**

`stage08/train_act_selective.py` fine-tunes from a previous checkpoint on real teleoperation episodes
plus sim demos. The published checkpoint used `configs/act_gc_r1_train_config.json`: 4000 steps,
batch 8, lr 2e-5, sim fraction 0.45, relative goal, 41 real train episodes + 30 raw real
release/retreat episodes + 198 sim episodes. The frozen val/test split in `data_splits/` must not be changed.

**3. Selective residual PPO**

```powershell
python scripts/train_residual_ppo.py --out outputs/residual_ppo
```

The residual is a 2-D correction of the IK target (≤ 17 mm at grasp, ≤ 20 mm at place), computed once
from the wrist ArUco offset during the hover dwell. It is trained on a one-step surrogate (CPU,
minutes) and checked in full MuJoCo afterwards. The released policy is the step-16,384 checkpoint.
`stage08/train.py` contains the full-environment PPO/SAC residual training used in the ablations
(joint vs. Cartesian residuals, phase gating, carry-start and scene-bank curricula).

## Real-robot data collection and deployment

> **Safety.** Real-robot code is guarded. Without `--allow-motor-write` the runner only reads
> sensors (shadow mode). Run it only with a person at the robot, a clear workspace and an
> e-stop within reach. Check the motor calibration first. Never train online on the robot.

- Teleoperation recording: `capture/win_record_episode.py` (leader-follower, front + wrist camera, 30 Hz)
- Export to LeRobot format: `capture/win_export_dataset.py`, `capture/win_export_stacking_51.py`
- Pre-flight checks: `capture/win_preflight.py`, `capture/win_identify_arms.py`
- Calibration routines: `capture/win_calib_t1_extrinsic.py` (front-camera extrinsics), `capture/win_calib_t3_servo.py` (servo response)
- Deployment: `capture/win_deploy_policy.py <session_dir> --mode act_gc_skills --act-index <ckpt> [--allow-motor-write]`
  - In-loop residual: set `STAGE08_RESIDUAL=weights/planW_cart/best.zip`. This runs on the real robot only with a person on site.
  - Shadow-only port of C: set `STAGE08_C_SHADOW=weights/residual_ppo_C.zip`.
- Start pose: `mobile/arm_go_start.py` ramps the arm to the trained start pose at ≤ 15°/s before each run, and asks for a typed confirmation first. Grasps are sensitive to the start pose.
- Mobile two-cube stacking (simulation): `python -m stage08.mobile_stack`; summary with `python -m stage08.phase4_summary <run_dir>`.

Serial ports, camera indices and calibration files are machine-specific; pass them on the command line.

## Data

The real dataset (leader-follower teleoperation, front and wrist RGB, joint states and actions) contains:
51 stacking episodes (frozen train/val/test split), 30 incremental and release/retreat episodes, and
7 shadow-teleoperation runs. `data_splits/real_episodes_audit.json` lists every recorded episode with its
class and usage. The images have not yet been reviewed for public release, so the dataset is not
included yet. A curated subset is planned for Hugging Face.

## Limitations

- Residual C improves the simulated success rate. On the real robot it has run only in shadow mode. The in-loop real residual is the IK-target variant, with one real stack so far.
- Real results are small counts (2 of 16 development trials, 4 of 8 validation runs), not success rates.
- The scripted expert (70.7%) is still above the learned stack (60.7%) in simulation.
- Evaluation is CPU-bound; the full test takes many hours.

## Attribution

- **LeRobot** (Hugging Face, Apache-2.0): ACT implementation and dataset format.
- **ACT**: Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*, RSS 2023.
- **Stable-Baselines3** (MIT): PPO/SAC. **MuJoCo** (Apache-2.0): physics.
- **LeKiwi course simulator** (GPL-3.0) and **SO-ARM100 model** (Apache-2.0) in `third_party/`.
- Built on the collaborative ROB-GY 6003 project *Learning on the Robot* (S. Katti, H. Zheng, Hongtian):
  https://sudamankatti.github.io/learning-on-the-robot/
- AI coding agents (Claude, Codex, Antigravity) were used for implementation and evaluation under the
  author's direction. The frozen test protocol and the evaluation were run by an agent that was not
  involved in training.

## License

Original code: MIT (see `LICENSE`). Third-party files keep their own licenses (see `NOTICE.md`).

## Citation

```bibtex
@misc{zheng2026lekiwiresidual,
  title  = {ACT with Selective Residual Reinforcement Learning for Low-Cost Two-Cube Stacking},
  author = {Zheng, Haowen},
  year   = {2026},
  note   = {NYU Tandon, ROB-GY 6003 extra-credit project},
  url    = {https://github.com/howie556/lekiwi-act-residual-rl}
}
```
