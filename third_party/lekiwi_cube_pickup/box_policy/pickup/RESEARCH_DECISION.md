# Research decision: RL, ACT and IK for LeKiwi/SO-101

Primary sources checked 2026-12-01:

1. LeRobot HIL-SERL: https://huggingface.co/docs/lerobot/en/hilserl — SAC, demonstration/online replay, human interventions, documented SO-101 URDF and end-effector IK processors. Closest existing implementation to the physical hardware. Local source includes `lerobot/rl/algorithms/sac`, replay buffers, actor/learner and kinematics processors. The published workflow is not a ready-made ACT-residual trainer.
2. ResiP: https://residual-assembly.github.io/ and https://github.com/ankile/robust-rearrangement — frozen chunked imitation prior with per-control-step PPO residual corrections. Uses diffusion-policy priors, not an existing SO-101 ACT checkpoint. Evidence supports the architecture pattern, not a claim that our modified implementation reproduces its results.
3. Q-chunking: https://arxiv.org/abs/2507.07969 and https://github.com/ColinQiyangLi/qc — value learning over action chunks. Decoupled Q-chunking https://github.com/ColinQiyangLi/dqc separates policy chunk length from critic horizon. These are useful for sequence credit assignment, but their benchmark/data pipelines are not drop-in SO-101 trainers.
4. Official action representations: https://huggingface.co/docs/lerobot/en/action_representations — forward/inverse kinematics processors support common end-effector action representations.
5. DeepMind SO101PickCubeVision: https://github.com/google-deepmind/mujoco_playground/blob/main/mujoco_playground/tasks/manipulation/pick_cube/so101/deploy/README.md — same-arm visual RL and sim-to-real reference, RSL-RL, wrist-camera setup and calibration-bias randomization. Our base camera and mobile mounting differ.

## Recommended next architecture (engineering judgment)

Use the installed LeRobot SAC/replay implementation as the RL foundation. Pretrain ACT using diverse demonstrations in a common end-effector action representation. Keep ACT frozen initially. Let ACT propose short sequences; learn bounded state-dependent residuals every control tick, then apply one final joint-limited differential IK conversion. The SO-101 has limited orientation freedom; expose XYZ plus feasible wrist/gripper controls instead of requesting unconstrained arbitrary six-dimensional poses. Reuse offline demonstrations and online failures. Longer-horizon critic targets can assign credit to grasp/lift sequences without holding a single correction constant over an entire second.

Combining SAC + an ACT prior is an adaptation assembled from these references, not a published drop-in recipe for this exact robot. It needs comparison against SAC without ACT and ACT without RL on identical held-out scenes. No source establishes a universally best algorithm or guarantees real transfer.

## Current implementation versus recommendation

The current `parallel_hybrid.py` is PPO with one constant correction per ACT chunk, not SAC/HIL-SERL or canonical ResiP. Two independent workers train across randomized cube sizes/locations. Wider-workspace training remains unreliable. Preserve that as an experimental baseline; do not call it a validated general pickup system.

The calibrated-camera renderer benchmark took ~25.8 seconds for twenty control steps with camera updates, versus ~0.43 seconds without updates. Current fast training initializes the target through ArUco detection and retains the pose. Per-step joint feedback is live. A stronger contact controller needs measured runtime perception performance and visual updates/recovery; retaining the initial target cannot observe subsequent cube displacement.

Physical transfer additionally requires measured mount/camera transforms, joint zeros, jaw opening, contact geometry, actuator tracking and latency. Broader parked-base sampling includes unreachable states; those must be reported, with base repositioning addressed separately rather than described as an RL weight-tuning problem.
