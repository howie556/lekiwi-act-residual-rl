# Pickup training revision

## Primary sources checked 2026-12-01

* Google DeepMind's [SO101PickCubeVision](https://github.com/google-deepmind/mujoco_playground/blob/main/mujoco_playground/tasks/manipulation/pick_cube/so101/deploy/README.md) provides RSL-RL visual pickup training, simulated deployment, real SO-101 deployment, and calibration-bias randomization. It uses a wrist camera; its policy is not directly compatible with our calibrated base camera or mobile mounting. The documented CPU option is 64 worlds. RSL-RL, Warp, JAX and Playground are absent from the existing environment; no replacement packages were installed into the robot environment.
* The [SO-101 ACT project](https://github.com/aviadarn/so101-lerobot) reports 88% on 50 unseen layouts, 90% pooled over 100. Those are the author's simulation results, not ours. Its successful revision used 600 demonstrations, warm starting, a fixed wrist camera and smaller images. Training past the best checkpoint reduced rollout success despite lower training loss.
* [MuJoCo Menagerie SO101](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101) supplies primitive gripper collisions and manipulation solver defaults. This is a stronger future physics reference than the current unmeasured local contact pads; the current comparison keeps physics fixed so a policy improvement cannot be confused with easier contact geometry.

## Implemented here

1. Keep the four-demo baseline checkpoint intact.
2. Collect 36 additional independent scripted attempts, seeds 100–135, alternating 25/30/35 mm cubes and random approach headings. Save only demonstrations with physical bilateral contact and sustained lift; record failures too.
3. Warm start the installed official LeRobot ACT from the baseline and train another 2,000 updates on the expanded successful set, saving every 500 updates.
4. Select a checkpoint by rollout success on validation seeds 50–53, not training loss; retain the baseline on ties or if it performs better. Test once on independent seeds 20–25 and compare against the baseline on exactly those cases. Also test 25 mm cubes on seeds 20–22.

Run collection with `python -m box_policy.pickup.collect_expanded`, then `bash box_policy/pickup/improve.sh` from the workspace using the ros_mujoco environment. Collection refuses duplicate appends. Logs, demonstration manifest, checkpoints and evaluations are under `box_policy/runs/pickup`.

This is demonstration-trained ACT, not RL. Observations use camera-derived ArUco pose plus joint feedback; the fast evaluation holds the initial detected object pose through the grasp rather than continuously processing RGB. Pickup starts from a reachable hover with the base parked. The real nine-value action contract is retained. Neither mobile approach-to-grasp integration nor physical deployment is validated by these tests.
