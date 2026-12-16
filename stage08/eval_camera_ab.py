"""Paired A/B: ACT base (zero residual) with the old vs fitted front-camera extrinsic, same dev seeds. Logs stage reach."""
import json, sys, numpy as np, time
from pathlib import Path
from stage08.gpu_access import exclusive_gpu
from stage08.residual import ResidualStackEnv
base = sys.argv[1]; n = int(sys.argv[2]); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
STAGES = ('grasp', 'lifted', 'placed', 'released', 'retreated')
with exclusive_gpu('Claude', f'camera A/B eval {base}'):
    for name, adapt in (('old_cam', ['pose', 'gripper', 'visual']), ('fit_cam', ['pose', 'gripper', 'visual', 'camera'])):
        env = ResidualStackEnv(base=base, alpha=0., env_kwargs=dict(randomize=True, adapt=adapt), base_kwargs=dict(device='cuda'))
        rows = []
        for k in range(n):
            o, _ = env.reset(seed=810000 + k); ever = dict.fromkeys(STAGES, False); dmin = 9.; done = False
            while not done:
                o, r, te, tr, info = env.step(np.zeros(6)); done = te or tr
                for s in STAGES: ever[s] |= bool(info['phase'][s])
                pv = info.get('privileged') or {}
                if 'ee' in pv: dmin = min(dmin, float(np.linalg.norm(pv['ee'] - pv['source'])))
            rows.append(dict(seed=810000 + k, success=bool(info['phase']['success']), knocked=bool(info['phase']['target_knocked']), min_ee_src_mm=round(dmin*1000, 1), **ever))
            print(name, rows[-1], flush=True)
        summ = dict(n=n, success=np.mean([r['success'] for r in rows]), knocked=np.mean([r['knocked'] for r in rows]),
                    median_min_ee_src_mm=float(np.median([r['min_ee_src_mm'] for r in rows])), **{s: np.mean([r[s] for r in rows]) for s in STAGES})
        json.dump(dict(summary=summ, rows=rows), open(out/f'{name}.json', 'w'), indent=1); print('SUMMARY', name, json.dumps(summ), flush=True)
