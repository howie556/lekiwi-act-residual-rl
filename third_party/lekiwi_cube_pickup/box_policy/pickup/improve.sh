#!/usr/bin/env bash
set -euo pipefail
cd /home/team8/robotics_ws
PY=/home/team8/miniforge3/envs/ros_mujoco/bin/python
export MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
"$PY" -u -m box_policy.pickup.act_train --demos box_policy/runs/pickup/expanded_demos.pt --steps 2000 --warm-start box_policy/runs/pickup/act --out box_policy/runs/pickup/act_expanded
"$PY" -u -m box_policy.pickup.evaluate --checkpoint box_policy/runs/pickup/act --episodes 4 --seed 50 --size .03 --initial-camera-only --result-name expanded_validation_baseline.json
for checkpoint in 500 1000 1500 2000; do
    "$PY" -u -m box_policy.pickup.evaluate --checkpoint "box_policy/runs/pickup/act_expanded/checkpoint_$checkpoint" --episodes 4 --seed 50 --size .03 --initial-camera-only --result-name "expanded_validation_$checkpoint.json"
done
"$PY" - <<'PY'
import json
from pathlib import Path
root=Path('box_policy/runs/pickup')
results={s:json.loads((root/f'expanded_validation_{s}.json').read_text()) for s in (500,1000,1500,2000)}
assert all(len(r)==4 for r in results.values())
counts={s:sum(r['success'] for r in results[s]) for s in results}
baseline=json.loads((root/'expanded_validation_baseline.json').read_text());assert len(baseline)==4
counts={'baseline':sum(r['success'] for r in baseline),**counts}
best=max(counts,key=counts.get)
(root/'expanded_selection.json').write_text(json.dumps({'validation_seeds':[50,51,52,53],'successes_out_of_4':counts,'selected_step':best},indent=2))
(root/'selected_checkpoint.txt').write_text(str(root/'act' if best=='baseline' else root/f'act_expanded/checkpoint_{best}'))
PY
CHECKPOINT=$(cat box_policy/runs/pickup/selected_checkpoint.txt)
"$PY" -u -m box_policy.pickup.evaluate --checkpoint "$CHECKPOINT" --episodes 6 --seed 20 --size .03 --initial-camera-only --result-name expanded_30mm_test.json
"$PY" -u -m box_policy.pickup.evaluate --checkpoint "$CHECKPOINT" --episodes 3 --seed 20 --size .025 --initial-camera-only --result-name expanded_25mm_test.json
