"""T4 quality check: per success episode, release opening and how far the ee rises before moving sideways."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import json, numpy as np, glob
from stage08.stack_env import StackEnv
env = StackEnv(randomize=False); env.reset(seed=0); good = 0; rows = []
for ep in sorted(glob.glob(str(WS(r"so101_real_datasets/real_calib_20261215/T4_release_retreat/raw/*")))):
    m = json.load(open(ep + '/episode.json'))
    if m['outcome'] != 'success':
        print(f"{m['episode_id'][-8:]} {m['outcome']:8s} {m.get('error') or ''}"); continue
    R = [json.loads(l) for l in open(ep + '/samples.jsonl')]
    c = np.array([r['sent_action'] for r in R]); f = np.array([r['follower_state'] for r in R])
    blk = (c[:, 5] < f[:, 5] - 3) & (f[:, 5] > 10) & (f[:, 5] < 22)
    runs, s = [], None
    for i, b in enumerate(np.r_[blk, False]):
        if b and s is None: s = i
        if not b and s is not None: runs.append((s, i)); s = None
    if not runs: print(m['episode_id'][-8:], 'success   no cube hold found'); continue
    a, b = max(runs, key=lambda r: r[1] - r[0])
    p = np.array([env.fk(q) for q in f[b:b + 300]]); p0 = p[0]; dz = (p[:, 2] - p0[2])*1000; lat = np.linalg.norm(p[:, :2] - p0[:2], axis=1)*1000
    k = int(np.argmax(lat > 15)) if (lat > 15).any() else len(lat) - 1
    op = f[b:b + 90, 5].max(); ok = op >= 35 and dz[k] >= 35; good += ok
    print(f"{m['episode_id'][-8:]} success  open_max={op:5.1f}%  rise_before_15mm_sideways={dz[k]:4.0f}mm  max_rise={dz.max():4.0f}mm  {'STANDARD' if ok else '-'}")
print('standard retreat demos (open>=35% and >=35 mm straight up):', good)
