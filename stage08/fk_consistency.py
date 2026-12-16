"""T-R02 check: which real-unit -> model-angle map is physically consistent with the demos?

At the first gripper-close event of a successful demo the cube rests on the floor, so the grasp
centre's FK height should be ~half a cube edge; at the release event it should be ~1.5 edges.
Compares the 'calib_mid' map (LeRobot count 2047 = model zero) with the historical 'zero' map.
Read-only on recorded data; no serial access.
"""
import json
from pathlib import Path

import numpy as np

from stage08.real_audit import DATA, SESSIONS, load_episode
from stage08.stack_env import StackEnv


def events(cmd):
    g = cmd[:, 5]; close = release = None
    for t in range(1, len(g)):
        if close is None and g[t-1] >= 20 > g[t]:
            close = t
        elif close is not None and g[t-1] < 20 <= g[t]:
            release = t; break
    return close, release


def main():
    out = {}
    envs = {m: StackEnv(randomize=False, offset_mode=m) for m in ('calib_mid', 'zero')}
    for e in envs.values():
        e.reset(seed=0)
    rows = {m: dict(grasp_z=[], release_z=[], grasp_x=[], grasp_y=[]) for m in envs}
    n = 0
    for s in SESSIONS:
        raw = DATA/s/'raw'
        if not raw.exists():
            continue
        for ep in sorted(raw.iterdir()):
            try:
                meta, rs = load_episode(ep)
            except Exception:
                continue
            if meta.get('outcome') != 'success' or len(rs) < 60:
                continue
            fol = np.array([r['follower_state'] for r in rs], float)
            cmd = np.array([r['sent_action'] for r in rs], float)
            c, r = events(cmd)
            if c is None or r is None:
                continue
            n += 1
            for m, env in envs.items():
                pg = env.fk(fol[min(c + 3, len(fol)-1)]); pr = env.fk(fol[r])
                rows[m]['grasp_z'].append(pg[2]); rows[m]['release_z'].append(pr[2])
                rows[m]['grasp_x'].append(pg[0]); rows[m]['grasp_y'].append(pg[1])
    for m, d in rows.items():
        out[m] = {k: dict(p10=float(np.percentile(v, 10)), p50=float(np.percentile(v, 50)), p90=float(np.percentile(v, 90)))
                  for k, v in d.items() if v}
        gz, rz = np.array(d['grasp_z']), np.array(d['release_z'])
        out[m]['release_minus_grasp_m_p50'] = float(np.median(rz - gz))
    out['episodes'] = n
    out['expectation'] = 'grasp_z ~ edge/2 (0.014-0.018 m), release_z - grasp_z ~ one edge (0.028-0.036 m), grasp xy inside 0.2-0.35 m forward'
    path = Path(__file__).resolve().parents[1]/'runs'/'stage08-real2sim'/'fk_consistency.json'
    path.write_text(json.dumps(out, indent=2), encoding='utf8')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
