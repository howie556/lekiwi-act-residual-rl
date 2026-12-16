# Working simulated cube pickup

Use `bash box_policy/run_cube_pickup.sh --size .03 --episodes 6 --seed 64000` from the workspace. This runs simulation only. Target: ArUco DICT_4X4_50 ID 1; distractors use IDs 2 and 3.

The active model predicts ten future cube-center-relative gripper positions, wrist-roll targets and gripper openings. Four past observations condition ACT. A camera detection supplies the target reference; no simulator object pose enters the policy. One bounded differential IK controller converts the positions to coordinated joint targets. The existing real nine-value LeKiwi action units are preserved; pickup keeps the base parked.

The approach axis is currently a soft downward IK constraint. Full approach orientation, jaw-axis vectors and confidence heads are design extensions, not trained outputs of this checkpoint. Cube-center-relative coordinates currently retain the base axes; full tag-yaw-relative coordinates are not implemented. A fixed target marker identity selects the object before policy inference.

Training distills 16 physically verified successful event-driven grasp trajectories, with larger supervised weights for positive executed rewards. This is reward-weighted ACT imitation learning, not a full AWAC implementation. The previous SAC experiments remain available, but the unreliable SAC residual is disabled in the active controller. No motion state machine, trajectory lookup or teacher fallback runs at inference.

Fresh verification: 25/25 attempted pickups succeeded across 25, 27.5, 30, 32.5 and 35 mm cubes and five reachable randomized poses per size. Thirty scenes were sampled; five additional hover initializations were unreachable and remain reported. No distractor moved. The same small test set does not establish universal reliability. Two earlier missed intermediate-size grasps also passed as regression checks. Small-tag upsampling recovered three previously undetected marker cases, which then picked successfully; one additional 35 mm scene still lacked a detection.

Results: `box_policy/runs/pickup/cartesian_act_success/active_task_report.json`. Exact output contract, scope and file hashes: `active_controller.json`. Active checkpoint alias: `box_policy/runs/pickup/cartesian_act_selected`.

The fast path retains the initially detected target pose through grasping. Real calibration alignment, mount/camera extrinsics, gripper mapping, approximate collision pads and motor dynamics still need physical validation. This is not a validated physical deployment or an integrated mobile navigation-and-pickup controller.
