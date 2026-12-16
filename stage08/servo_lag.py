"""T-R02: compare simulated command->measured lag with the lag measured in the real teleop logs.

Replays REAL recorded `sent_action` sequences open-loop through the simulated arm (cubes parked away)
and finds, per joint, the frame lag that best aligns simulated measured joints with the command,
for each extra transport delay d. The d whose total lag matches the real median (audit.json) is used.
"""
import json
from pathlib import Path

import numpy as np

from stage08.real_audit import DATA, best_lag, load_episode
from stage08.stack_env import StackEnv, SOURCE, TARGET

RUNS = Path(__file__).resolve().parents[1]/'runs'/'stage08-real2sim'


def main(episodes=6, frames=600):
    audit = json.loads((RUNS/'audit.json').read_text(encoding='utf8'))
    real = audit['timing']['command_to_measured_lag_frames_median']
    eps = [p for p in sorted((DATA/'stacking_20261215_v2'/'raw').iterdir()) if (p/'samples.jsonl').exists()]
    seqs = []
    for ep in eps:
        meta, rows = load_episode(ep)
        if meta.get('outcome') == 'success':
            seqs.append(np.array([r['sent_action'] for r in rows], float)[:frames])
        if len(seqs) >= episodes:
            break
    result = {}
    for d in (0, 1, 2, 3):
        env = StackEnv(randomize=False, action_delay=(d, d))
        lags = {i: [] for i in range(6)}; mae = {i: [] for i in range(6)}
        for cmd in seqs:
            env.reset(seed=0, options={'cube_xy': {SOURCE: (-.5, .5), TARGET: (-.5, -.5)}, 'skip_reach': True})
            # start the arm where the demo starts
            env.data.qpos[env.qadr] = env.to_model(cmd[0], grip_scale=env.params['grip_scale'])
            env.queue = [cmd[0]]*(d + 1)
            meas = []
            for a in cmd:
                obs, *_ = env.step(a)
                meas.append(obs['state'])
            meas = np.array(meas)
            for i in range(6):
                if np.ptp(cmd[:, i]) > (5 if i < 5 else 10):
                    k, errs = best_lag(cmd[:, i], meas[:, i])
                    lags[i].append(k); mae[i].append(errs[k])
        result[d] = dict(lag_frames_median=[float(np.median(v)) if v else None for v in lags.values()],
                         tracking_mae=[round(float(np.median(v)), 2) if v else None for v in mae.values()])
        print(d, result[d], flush=True)
    real_med = np.median([v for v in real.values() if v is not None])
    best = min(result, key=lambda d: abs(np.nanmedian([x for x in result[d]['lag_frames_median'] if x is not None]) - real_med))
    out = dict(real_lag_frames=real, sim=result, chosen_extra_delay=best,
               note='open-loop replay of real sent_action through the simulated position servos (cubes parked)')
    (RUNS/'servo_lag.json').write_text(json.dumps(out, indent=2), encoding='utf8')
    print('chosen extra delay', best)


if __name__ == '__main__':
    main()
