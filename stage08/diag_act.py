"""Diagnose an ACT base in the calibrated sim (privileged state used ONLY for this diagnosis, never as actor input).
usage: diag_act.py <base> <seed0> <n> [nominal]"""
import sys, json, numpy as np
from stage08.residual import ResidualStackEnv
base, s0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
w = ResidualStackEnv(base=base, mode='cart', base_kwargs=dict(device='cpu'), env_kwargs=dict(randomize=len(sys.argv) < 5)); w.cart_scale = .33
for seed in range(s0, s0 + n):
    w.reset(seed=seed); seen = {}; rec = dict(seed=seed, gmin=1e9, g_at_near=None, z_at_near=None, min_xy_mm=1e9, close_t=None, close_off_mm=None, close_z_mm=None, phases=[])
    for t in range(900):
        _, _, te, tr, info = w.step(np.zeros(6)); pv = info['privileged']; d = (pv['ee'] - pv['source'])
        rec['gmin'] = min(rec['gmin'], round(float(w.a_base[5]), 1))
        if float(np.linalg.norm(d[:2])*1000) < rec['min_xy_mm']:
            rec['g_at_near'] = round(float(w.a_base[5]), 1); rec['z_at_near'] = round(float(d[2]*1000), 1); rec['t_near'] = t
        rec['min_xy_mm'] = min(rec['min_xy_mm'], float(np.linalg.norm(d[:2])*1000))
        if rec['close_t'] is None and w.a_base[5] < 30:
            rec.update(close_t=t, close_off_mm=np.round(d[:2]*1000, 1).tolist(), close_z_mm=round(float(d[2]*1000), 1))
        if not rec['phases'] or rec['phases'][-1][1] != w.base.phase: rec['phases'].append((t, int(w.base.phase)))
        for k, v in info['phase'].items():
            if isinstance(v, (bool, np.bool_)) and v and k not in seen:
                seen[k] = True
                if k in ('target_knocked', 'target_hit', 'drop'):
                    rec[k + '_at'] = dict(t=t, base_phase=int(w.base.phase), assist=getattr(w.base, 'mode', None), ee_tgt_mm=np.round((pv['ee'] - pv['target'])*1000, 1).tolist(),
                                          src_tgt_mm=np.round((pv['source'] - pv['target'])*1000, 1).tolist())
        if te or tr: break
    rec.update(success=bool(info['success']), stages={k: seen.get(k, False) for k in ('grasp','lifted','placed','released','retreated','success','drop','target_knocked','cube_lost','target_hit')}, min_xy_mm=round(rec['min_xy_mm'], 1))
    print(json.dumps(rec), flush=True)
