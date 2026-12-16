"""Place/release SKILL eval (lower-noise than full-task dev eval): every episode starts from the carry-end state reached by
DemoExpertV8 (camera estimates only), then ACT(+assist) [+ residual] must lower, release and retreat; success = env success.
usage: eval_place_skill.py <base> <n> <out.json> [model.zip gate_phases]"""
import json, sys, numpy as np
from stage08.residual import ResidualStackEnv
base, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
w = ResidualStackEnv(base=base, mode='cart', base_kwargs=dict(device='cpu')); w.carry_start_p = 1.; w.phase_bounds = True; w.alpha = 1.; w.obs_v2 = __import__('os').environ.get('STAGE08_OBS_V2') == '1'
model = None
if len(sys.argv) > 4:
    from stable_baselines3 import PPO
    model = PPO.load(sys.argv[4], device='cpu'); w.gate_phases = {int(x) for x in sys.argv[5].split(',')}
rows = []
for i in range(n):
    o, _ = w.reset(seed=860000 + i); seen = set()
    for t in range(900):
        a = model.predict(o, deterministic=True)[0] if model else np.zeros(6)
        o, r, te, tr, info = w.step(a); seen |= {k for k, v in info['phase'].items() if v is True}
        if te or tr: break
    rows.append(dict(seed=860000 + i, success=bool(info['success']), drop='drop' in seen, knock='target_knocked' in seen, placed='placed' in seen,
                     xy_err_mm=round(float(info['phase'].get('stack_xy_err_m', np.nan))*1000, 1)))
sm = {k: float(np.mean([r[k] for r in rows])) for k in ('success', 'drop', 'knock', 'placed')}; sm['n'] = n
json.dump(dict(base=base, model=sys.argv[4] if model else None, summary=sm, rows=rows), open(out, 'w'), indent=1); print(json.dumps(sm))
