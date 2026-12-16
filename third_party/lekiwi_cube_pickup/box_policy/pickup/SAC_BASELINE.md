# Active cube-pickup controller

The active implementation is `cartesian_act.py` + `cartesian_loop.py` + `train_sac_baseline.py`.

ACT predicts ten future object-relative end-effector positions, wrist-roll angles and gripper openings. Object coordinates come from calibrated-camera ArUco detections. Four past observations condition ACT. The official installed LeRobot SAC implementation adds corrections every 100 ms. Eight frames of observations, proposed targets and executed actions provide finite history (264 scalar features). One final differential IK conversion produces bounded joint commands in the existing nine-value LeKiwi format. The base remains parked during pickup.

There are no fixed pickup coordinates or scripted pickup fallback in autonomous evaluation. The training-only teacher provides demonstrations and corrective labels for off-trajectory states. Its contact-based phase logic is not available to the evaluated controller. Training interventions are logged, actual executed actions are stored in replay, and assisted training success must never be reported as autonomous success.

SAC uses three-step returns, separate actor/critic encoders, replay mixing of successful demonstrations and online experience, and demonstration regularization. Two independent MuJoCo workers vary cube size (25/30/35 mm), local XY location, cube yaw, global approach heading and initial hover offset/height. Gripper-size and reach constraints still apply.

Run from `/home/team8/robotics_ws` with `/home/team8/miniforge3/envs/ros_mujoco/bin/python`. No additional packages or hardware connection are required.

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/team8/miniforge3/envs/ros_mujoco/bin/python -m box_policy.pickup.train_sac_baseline \
  --out box_policy/runs/pickup/sac_cartesian_v2 \
  --resume box_policy/runs/pickup/sac_cartesian_v2/demonstration_refined.pt \
  --steps 6000 --workers 2 --refinement-steps 4000
```

Do not start duplicate jobs. The current progress is in `box_policy/runs/pickup/sac_corrective_training.log` and the run's `status.json`. Replay, correction examples, optimizer states and model weights are checkpointed. `evaluate_cartesian.py` executes only learned actions, without importing the training teacher.

## Limits of current validation

The fast simulation path detects the target through the rendered camera at reset, then retains that target pose; joint feedback remains live. It does not continuously observe a displaced cube. Camera intrinsics/distortion and real action units are matched, but mount/camera extrinsics, joint zeros, jaw mapping, contact geometry and actuator dynamics still need physical measurement. Model collision pads are approximate. Simulated pickup results do not establish reliable physical deployment. No real motor commands are issued by these training/evaluation modules.

Autonomous acceptance uses fresh scene seeds, sizes absent from training, physical bilateral contact and lift >4 cm maintained one second, and tracks disturbed distractors and unreachable resets. A finite passing test set does not establish universal pickup of all cubes.
