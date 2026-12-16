"""Information-value probe for the skill-target residual (not a learned policy): a hand-written controller that maps the
simulated wrist-sensor reading to a skill-target offset with the calibrated inverse (place: M^-1 duv; grasp: jaw-axis scales).
Gives the gain available from the sensor alone. Usage: python -m stage08.probe_sensor_oracle N_EPISODES OUT"""
import sys, json, numpy as np
from stage08.residual import ResidualStackEnv
from stage08.train import run_episode, summarize, DEV_SEEDS
Mi = np.linalg.inv(ResidualStackEnv.WR_M)

class Oracle:
    def __init__(self, env): self.env, self.off = env, np.zeros(2)
    def predict(self, o, deterministic=True):
        b = self.env.base; m = getattr(b, 'mode', None); s = o[-3:]
        if m not in ResidualStackEnv.SKILL_MODES: self.off = np.zeros(2)
        elif s[2] > 0 and m in ('align', 'p_align') and getattr(b, 'dw_n', 0) > 0:
            duv = s[:2]/5
            if m in ('p_align', 'p_down'):
                d_mm = Mi @ duv                       # held - target (mm)
            else:
                mx = self.env.env.fk_data.site_xmat[self.env.env.site].reshape(3, 3)[:2, 1]; ax = mx/np.linalg.norm(mx); perp = np.array([-ax[1], ax[0]])
                d_mm = ax*duv[0]*33. - perp*duv[1]*37.5   # ee - source (mm)
            want = self.off - .08*d_mm/1000/self.env.skill_bound   # small per-frame gain (the reading lags the arm: a large gain winds up)
            self.off = np.clip(want, -1, 1)
        return np.r_[self.off, 0, 0, 0, 0].astype(np.float32), None

if __name__ == '__main__':
    n, out = int(sys.argv[1]), sys.argv[2]
    w = ResidualStackEnv(base='act_assist:' + (REPO / 'runs/stage08-act/act_gc_r1').as_posix() + '@4000', mode='cart', base_kwargs=dict(device='cpu')); w.obs_v2 = True
    rows = []
    for sd in DEV_SEEDS[:n]:
        o = Oracle(w); r = run_episode(w, o, seed=sd); rows.append(r); print(sd, r['success'], round(r['stack_xy_err_mm'], 1), flush=True)
    json.dump(dict(summary=summarize(rows), rows=rows), open(out, 'w'), indent=1); print(summarize(rows))
