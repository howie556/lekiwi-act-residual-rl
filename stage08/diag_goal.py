"""Counterfactual goal-conditioning test (diagnosis only; privileged positions used only for scoring).
For each seed run ACT-only twice: aux coords as estimated (normal) and with source/target swapped; report which cube the
gripper approaches first (first time ee is within 25 mm xy and below 60 mm of a cube). usage: diag_goal.py <base> <seed0> <n>"""
import sys, json, numpy as np
from stage08.residual import ResidualStackEnv
base, s0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
w = ResidualStackEnv(base=base, mode='cart', base_kwargs=dict(device='cpu'))
for seed in range(s0, s0 + n):
    out = {}
    for variant in ('normal', 'swapped'):
        w.reset(seed=seed); b = w.base
        if variant == 'swapped':
            b.cubes = np.r_[b.cubes[2:], b.cubes[:2]].astype(np.float32); b.chunk = None; b.a_base = None
            w.a_base = b.act(w.obs, w.env)
        first = None; mind = {'source': 1e9, 'target': 1e9}
        for t in range(450):
            _, _, te, tr, info = w.step(np.zeros(6)); pv = info['privileged']
            for k in ('source', 'target'):
                d = float(np.linalg.norm((pv['ee'] - pv[k])[:2])); mind[k] = min(mind[k], d)
                if first is None and d < .025 and pv['ee'][2] < .06: first = k
            if te or tr or first: break
        out[variant] = dict(first=first, min_src_mm=round(mind['source']*1000), min_tgt_mm=round(mind['target']*1000))
    print(json.dumps(dict(seed=seed, **out)), flush=True)
