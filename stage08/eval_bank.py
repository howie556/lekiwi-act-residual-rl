"""Paired eval on real-demo scenes: scene i = bank scene (seed 840000+i, jitter from the seed), base vs residual model.
usage: eval_bank.py <base> <n> <out.json> [model.zip gate_phases]"""
import json, sys
import numpy as np
from stage08.residual import ResidualStackEnv
from stage08.train import run_episode
base, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
w = ResidualStackEnv(base=base, mode='cart'); w.cart_scale = .33; w.scene_bank_p = 1.; w.alpha = 1.
model = None
if len(sys.argv) > 4:
    from stable_baselines3 import PPO
    model = PPO.load(sys.argv[4], device='cpu'); w.gate_phases = {int(x) for x in sys.argv[5].split(',')}
rows = [run_episode(w, model, 840000 + i, zero=model is None) for i in range(n)]
sm = dict(n=n, success=float(np.mean([r['success'] for r in rows])), drop=float(np.mean([r['drop'] for r in rows])), knock=float(np.mean([r['knocked'] for r in rows])))
json.dump(dict(base=base, model=sys.argv[4] if model else None, summary=sm, rows=rows), open(out, 'w'), indent=1, default=str); print(json.dumps(sm))
