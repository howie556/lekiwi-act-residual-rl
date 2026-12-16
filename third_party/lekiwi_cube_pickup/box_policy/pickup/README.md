# SO-101 pickup stage

This is a new pickup curriculum, separate from the successful base-only approach policy. No physical commands are issued. The base is parked during pickup; the arm uses manufacturer SO-101 MJCF attached to the LeKiwi base at its front edge, per the user's assumption. It is not an exact measured digital twin.

## Reproduce

```bash
/home/team8/miniforge3/envs/ros_mujoco/bin/python -m box_policy.pickup.audit_interfaces
/home/team8/miniforge3/envs/ros_mujoco/bin/python -m box_policy.pickup.validate --size .03
/home/team8/miniforge3/envs/ros_mujoco/bin/python -m box_policy.pickup.train --steps 2048 --size .03
# Only after successful contact/lift demonstrations have produced demos.pt:
/home/team8/miniforge3/envs/ros_mujoco/bin/python -m box_policy.pickup.act_train --steps 1000
```

Training success means target ID 1 lifted 4 cm with simultaneous finger contacts maintained for one second. Moving a distractor terminates negatively. No weld, equality, teleport or hidden attachment is used to hold the object. PPO observations contain calibrated-camera target position/memory, visibility, joint encoder state/velocity, and FK; target object ground truth appears only in reward/evaluation and reset reachability checks. On occlusion, the last seen position is retained, which is not a general visual tracking solution.

Actions preserve the exact local LeKiwi feature names/order: arm_shoulder_pan.pos, arm_shoulder_lift.pos, arm_elbow_flex.pos, arm_wrist_flex.pos, arm_wrist_roll.pos, arm_gripper.pos, x.vel, y.vel, theta.vel. Arm is degrees, gripper is percent, base is m/s and deg/s. The pickup policy produces bounded residuals converted to absolute targets (2 deg/control step; 5 gripper percent/control step). Base velocity must be zero and is rejected otherwise. This does not yet constitute a whole-body pickup policy.

## Physical interface findings

- Repo: ~/lerobot, robot ID my_lekiwi, leader my_leader_arm, standalone follower my_follower_arm.
- Stable controller path retained from Assignment 3. No serial bus opened by audits or training.
- Motor IDs 1–6 arm/gripper, 7/8/9 left/back/right wheel, position/velocity modes as installed.
- Current saved calibration restricts pan to approximately ±18.11 deg. Broad approach directions should be supplied by base positioning, not unbounded pan.
- LeRobot's degree normalization uses the midpoint of each recorded encoder range, with 4095 counts per turn. It is not the old simulator's arbitrary signs and offsets.
- Hardware source config uses P=16, I=0, D=32. MuJoCo kp/kv/armature are the manufacturer model's approximations, not identical servo gains.
- Course robot_node: arm_state -> FK, ik_target -> IK -> arm_commands -> bridge; arm degree targets plus gripper percent. Assignment 4 wheel-only bridge adds timeout and wheel radius .0425 m.
- POOL: 20 Hz bridge, degree-target lookahead, 8 deg tracking guard, bounded gravity correction and actual key event feedback. These were essential because open-loop timing caused repeated keys. Pickup uses joint feedback plus bilateral-contact/lift evaluation; the simulator's contacts are not available as sensors on the unmodified real robot.

## Geometry and calibration caveats

Manufacturer model: TheRobotStudio/SO-ARM100, Simulation/SO101/so101_new_calib.xml, revision recorded in runs/pickup/interface_audit.json. The old course SO-100 arm is removed; the actual SO-101 link and gripper meshes are attached to the retained LeKiwi base model. `mount.json` uses x=0.10793516 m, the CAD front edge of the base plate, with nominal z=.022 m above the base frame. This is the user's assumed mount, not a tape survey.

Manufacturer documentation explicitly notes that its hinge model does not implement LeRobot's 0–100 gripper percentage. The adapter currently maps 0..100 to -10..100 degrees, the manufacturer's hinge limits. This rotational mapping, joint-zero alignment, mounting height/orientation, jaw friction/compliance and torque remain physically unverified. The encoder calibration itself is preserved and SHA256 recorded; it is never rewritten.

Target cubes are 30 mm initially (smaller than the previous navigation boxes) with proportional ArUco patterns on faces. Front-camera K/distortion are copied from Assignment 4, and projection is remapped into the calibrated distorted image. Camera mounting remains the existing unverified estimate. The base can be reset to different world headings and targets vary within local calibrated pan reach. Missing target detection prevents demonstration collection; arbitrary-view marker visibility is not guaranteed.

## Training choices and evidence

ACT uses official installed LeRobot ACT, chunk size 10 and receding horizon 1 at 10 Hz. It trains imitation, not rewards. Its trainer refuses unsuccessful demos. PPO uses the same physical action adapter and camera/joint observations, with dense approach/contact/lift rewards. PPO remains unvalidated; ACT has a limited pilot result recorded below. The first contact-validation attempt achieved bilateral contact but lost the cube on lift. This must be resolved before reporting pickup success or transferring anything to hardware.

Official references:
- https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101
- https://huggingface.co/docs/lerobot/main/en/act
- https://huggingface.co/docs/lerobot/main/en/hilserl_sim
- https://huggingface.co/docs/lerobot/main/en/hilserl
- https://huggingface.co/spaces/lerobot/so101-tabletop-mujoco

The official HIL-SERL simulation tutorial primarily supports Franka Panda/gym_hil and requests an NVIDIA GPU. This CPU-only NUC has no validated drop-in official LeKiwi mobile-manipulation task. The manufacturer MJCF is therefore used here without claiming the assembled environment is an official validated LeKiwi simulator.


## Latest validation evidence

Explicit fingertip contact pads now replace the whole-part convex gripper collision hulls, retaining manufacturer visual geometry. This avoids artificial contacts across the gripper's concave opening. Pad dimensions are an unmeasured approximation: fixed pad centre (-.014,0,-.075) m with half-sizes (.006,.009,.025); moving pad centre (0,-.055,.0189) m with half-sizes (.006,.025,.009), in their respective local body frames. Friction 1.2 and contact solver stiffness are simulation assumptions. Gripper torque uses manufacturer nominal 3.35 Nm derated by the recorded 500/1000 torque limit, giving 1.675 Nm; this is not a measured motor torque calibration.

Scripted tests passed with 25, 30 and 35 mm cubes and approach headings approximately +4, -86 and -149 degrees, plus a 30 mm test at +49 degrees. Lift was 54.8–56.7 mm with bilateral contact held for one second, without moving distractors. See direction_size_validation.json and contact_validation.json. This validates a scripted camera-initialized trajectory with frozen object-position memory during contact, not a trained policy or a physically accurate gripper.

Four successful demonstration trajectories are available to ACT and PPO warm-start. Official LeRobot ACT training and a PPO warm-start/update are being tested. Learned evaluation writes separate act_evaluation.json / ppo_evaluation.json; do not substitute scripted success rates for these.


## Learned-policy pilot result

Official LeRobot ACT completed 600 gradient steps on four successful scripted demonstrations. At separate seeds 10,11,12 for 30 mm cubes it succeeded 2/3 times (one failure). At seed 10 with a 25 mm cube it succeeded 1/1 times. Successful lifts were about 79–83 mm with the contact/one-second hold criterion. Evaluation used an initial calibrated-camera detection, retained that object pose during contact, and used joint feedback/FK throughout. This is a small pilot, not evidence of reliable grasping over arbitrary directions, sizes or real hardware. See runs/pickup/summary.json and the size-labelled held-out evaluation files. PPO continues from demonstration warm-start with no successful learned RL rollout claimed.


## Completed expanded training run

27 physically validated successful demonstrations from 36 attempts, alternating 25/30/35 mm cubes. Official LeRobot ACT warm-started from the pilot and trained 2,000 updates; checkpoint 500 selected on separate validation seeds 50–53. Later checkpoints performed worse. Held-out 30 mm trials (seeds 20–25): 4/6 success versus baseline 3/6. Held-out 25 mm trials (20–22): 2/3 success. No distractor moved in these nine tests. This small evaluation does not establish high reliability or real-world transfer. Selected model: `box_policy/runs/pickup/act_selected`. Full results: `training_report.json`.

Replay evaluation using the ros_mujoco environment:
```bash
python -m box_policy.pickup.evaluate --checkpoint box_policy/runs/pickup/act_selected --episodes 6 --seed 20 --size .03 --initial-camera-only --result-name replay_30mm.json
```
