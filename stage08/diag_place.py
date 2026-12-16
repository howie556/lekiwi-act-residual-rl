"""Place-failure decomposition from the carry-end start (privileged state used only for scoring). Also residual action
statistics (oscillation / saturation) when a model is given. usage: diag_place.py <base> <n> [model.zip gates]"""
import sys, json, numpy as np
from stage08.residual import ResidualStackEnv
base, n = sys.argv[1], int(sys.argv[2])
w = ResidualStackEnv(base=base, mode='cart', base_kwargs=dict(device='cpu')); w.carry_start_p = 1.; w.phase_bounds = True; w.alpha = 1.; w.obs_v2 = __import__('os').environ.get('STAGE08_OBS_V2') == '1'
model = None
if len(sys.argv) > 3:
    from stable_baselines3 import PPO
    model = PPO.load(sys.argv[3], device='cpu'); w.gate_phases = {int(x) for x in sys.argv[4].split(',')}
for i in range(n):
    o, _ = w.reset(seed=860000 + i); rel = None; seen = set(); D = []; g_prev = None
    for t in range(900):
        a = model.predict(o, deterministic=True)[0] if model else np.zeros(6)
        o, r, te, tr, info = w.step(a); pv = info['privileged']; g = float(w.obs['state'][5])
        if w.base.phase in (5, 6): D.append(info['delta'].copy())
        if rel is None and g_prev is not None and g > g_prev + .5 and g > 18:     # gripper starts opening
            d = pv['source'] - pv['target']; rel = dict(t=t, xy_mm=round(float(np.linalg.norm(d[:2]))*1000, 1), above_mm=round(float(d[2] - w.env.params.get('edge', .03))*1000, 1))
        g_prev = g; seen |= {k for k, v in info['phase'].items() if v is True}
        if te or tr: break
    D = np.array(D) if D else np.zeros((1, 6))
    stats = dict(sat=round(float(np.mean(np.abs(D) > .95)), 2), jump=round(float(np.mean(np.abs(np.diff(D, axis=0)))) if len(D) > 1 else 0, 3)) if model else {}
    why = 'success' if info['success'] else ('released_off_xy' if rel and rel['xy_mm'] > 12 else 'released_high' if rel and rel['above_mm'] > 10 else
          'knocked' if 'target_knocked' in seen else 'dropped_in_carry' if 'drop' in seen and not rel else 'no_release' if not rel else 'other')
    print(json.dumps(dict(seed=860000 + i, why=why, release=rel, **stats)), flush=True)
