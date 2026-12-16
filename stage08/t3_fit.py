"""Fit T3 leader-teleop step segments: per joint, transport lag (frames), first-order time constant, steady error,
and current/load during holds. Output runs/stage08-adapt/t3_fit.json."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import json, numpy as np
from pathlib import Path
D = (WS(r"so101_real_datasets/real_calib_20261215/T3_servo_id")); out = {}
for ep in sorted(D.glob('ep_*')):
    e = json.loads((ep/'episode.json').read_text()); j = e['joint']
    R = [json.loads(l) for l in (ep/'samples.jsonl').read_text().splitlines() if l.strip()]
    c = np.array([r['sent_action'] for r in R])[:, j]; f = np.array([r['follower_state'] for r in R])[:, j]
    cur = np.array([r['present_current'] for r in R])[:, j]; load = np.array([r['present_load'] for r in R])[:, j]
    lags = [(L, float(np.mean(np.abs(f[L:] - c[:len(c) - L])))) for L in range(0, 12)]; L = min(lags, key=lambda x: x[1])[0]
    # simulate first-order lag model m[t+1] = m[t] + a*(c[t-L] - m[t]); fit a by grid
    best = None
    for a in np.arange(.05, 1.001, .01):
        m = np.empty_like(f); m[:L + 1] = f[:L + 1]
        for t in range(L, len(f) - 1): m[t + 1] = m[t] + a*(c[t - L] - m[t])
        err = float(np.mean(np.abs(m - f)))
        if best is None or err < best[1]: best = (a, err)
    a = best[0]; tau_ms = -1000/30/np.log(1 - a) if a < 1 else 0.
    still = np.r_[False, np.abs(np.diff(c)) < .05]; hold = np.convolve(still, np.ones(10), 'same') >= 10
    out[ep.name] = dict(joint=e['joint_name'], case=e['case'], frames=len(R), lag_frames=L, lag_ms=round(L*1000/30),
                        first_order_alpha=round(float(a), 2), tau_ms=round(float(tau_ms)), model_mae=round(best[1], 2),
                        raw_mae_at_lag=round(min(x[1] for x in lags), 2), step_range=round(float(np.ptp(c)), 1),
                        steady_err_median=round(float(np.median((f - c)[hold])), 2) if hold.any() else None,
                        hold_current_median=int(np.median(np.abs(cur[hold]))) if hold.any() else None,
                        hold_load_median=int(np.median(np.abs(load[hold]))) if hold.any() else None)
    print(ep.name, out[ep.name])
json.dump(out, open('runs/stage08-adapt/t3_fit.json', 'w'), indent=1)
