"""Servo response from the real demos (sent_action vs follower_state, 30 Hz): per joint, best lag, steady tracking bias
(sag) and first-order tracking gain. Offline only. Output runs/stage08-adapt/servo_fit.json"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import json, numpy as np
from pathlib import Path
DATA = (WS(r"so101_real_datasets")); SESSIONS = ('stacking_20261215_v2', 'stacking_20261215')
J = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
C, F = [], []
for s in SESSIONS:
    for ep in (DATA/s/'raw').iterdir():
        f = ep/'samples.jsonl'
        if not f.exists(): continue
        rows = [json.loads(l) for l in f.read_text(encoding='utf8').splitlines() if l.strip()]
        if len(rows) < 200: continue
        C.append(np.array([r['sent_action'] for r in rows], float)); F.append(np.array([r['follower_state'] for r in rows], float))
out = dict(episodes=len(C), joints={})
for j, name in enumerate(J):
    best = None
    for lag in range(0, 9):
        e = np.concatenate([f[lag:, j] - c[:len(c) - lag, j] for c, f in zip(C, F)])
        m = float(np.mean(np.abs(e)))
        if best is None or m < best[1]: best = (lag, m)
    lag = best[0]
    # static: command nearly constant over the last 10 frames -> steady error (sag / deadband)
    st, ga = [], []
    for c, f in zip(C, F):
        for t in range(10, len(c) - lag):
            if np.ptp(c[t-10:t+1, j]) < .3: st.append(f[t + lag, j] - c[t, j])
        # first-order gain: d(meas)/dt vs (cmd - meas), lag-aligned
        cm, fm = c[:len(c) - lag, j], f[lag:, j]
        de, dv = cm[:-1] - fm[:-1], np.diff(fm); k = np.abs(de) > 1
        if k.sum() > 20: ga.append(float(np.sum(dv[k]*de[k])/np.sum(de[k]**2)))
    st = np.array(st)
    out['joints'][name] = dict(lag_frames=lag, tracking_mae=round(best[1], 2), static_bias_median=round(float(np.median(st)), 2),
                               static_bias_p10_p90=[round(float(np.percentile(st, 10)), 2), round(float(np.percentile(st, 90)), 2)],
                               first_order_gain_per_frame=round(float(np.median(ga)), 3) if ga else None)
print(json.dumps(out, indent=1)); json.dump(out, open('runs/stage08-adapt/servo_fit.json', 'w'), indent=1)
