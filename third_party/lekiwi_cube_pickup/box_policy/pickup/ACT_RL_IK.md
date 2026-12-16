# ACT + sequence-level RL + IK

`act_rl_ik.py` freezes the selected ACT policy and trains a separate PPO actor/critic. ACT predicts ten absolute joint actions (one second at 10 Hz). Forward kinematics maps those proposals to gripper positions. PPO observes camera-derived target memory, measured joints/velocities, and the beginning/end of the ACT proposal. It chooses a three-dimensional local Cartesian offset, wrist offset and gripper offset. Differential IK converts each corrected Cartesian target to bounded joint targets in the same nine-value LeKiwi action interface. The pickup stage parks the base.

PPO has five continuous correction actions, bounded at +/-15 mm XYZ, +/-5 degrees wrist and +/-15 gripper percentage points. There is no fixed pickup location, scripted phase machine, or scripted fallback in the controller. A soft downward orientation constraint in IK is a grasping prior. ACT remains frozen during PPO so both policies do not change simultaneously.

The sequence reward is `sum(gamma**i * reward_i)` for executed substeps, with gamma=0.99. The PPO transition discount is `gamma**number_of_executed_steps`; GAE propagates credit across chunks. Per-step rewards come from the existing environment: progress toward the target, bilateral contact and lift; success requires a lift >4 cm with bilateral contact maintained for one second. Moving a distractor terminates the episode. Simulator truth is used for these rewards/termination, never as actor input. Training also records per-step traces under each sequence in `sequence_rewards.json`.

This is residual RL around a learned sequencing prior. The current correction bounds constrain how far RL can override ACT. It is not an end-to-end RL fine-tune of ACT's own weights, and it is not physical-robot validation. The fast training path initializes target pose from the rendered calibrated camera and retains that pose during the grasp. Joint feedback continues throughout.

Compare the zero-correction ACT–IK baseline against learned corrections on identical held-out seeds. A successful RL training episode alone is not evidence of generalization. Joint calibration alignment, mount/camera extrinsics, gripper geometry, contact and dynamics still require physical measurement before deployment.

```bash
python -m box_policy.pickup.act_rl_ik --updates 24
python -m box_policy.pickup.act_rl_ik --evaluate --seed 700 --episodes 4 --result prior_only_validation.json
python -m box_policy.pickup.act_rl_ik --evaluate --checkpoint box_policy/runs/pickup/act_rl_ik/latest.pt --seed 700 --episodes 4 --result rl_validation.json
```
