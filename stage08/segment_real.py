"""Index real demos into phase segments for targeted ACT fine-tuning (no data copied or modified).
Phases from commands + encoder FK: approach / grasp / lift / carry / place / release / retreat.
Retreat quality: straight-up rise before 15 mm sideways motion (T4 criterion).
Writes runs/stage08-adapt/real_segments.json; episodes from the 41-TRAIN split + T4 + inc20 success episodes (val/test never included)."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import json
from pathlib import Path
import numpy as np
from stage08.shadow_analyze import SPLIT, DATA
from stage08.stack_env import StackEnv

T4 = (WS(r"so101_real_datasets/real_calib_20261215/T4_release_retreat/raw"))
INC20 = (WS(r"so101_real_datasets/stacking_20261215_inc20/raw"))
OUT = Path(__file__).resolve().parents[1]/'runs'/'stage08-adapt'/'real_segments.json'


def segment(cmd, fol, env):
    g, n = cmd[:, 5], len(cmd); closed = g < 15
    if not closed.any(): return None
    k = int(np.argmax(closed)); r = k + int(np.argmax(~closed[k:])) if (~closed[k:]).any() else n
    z = np.array([env.fk(q)[2] for q in fol]); xy = np.array([env.fk(q)[:2] for q in fol])
    z0 = z[k]; lift_end = next((i for i in range(k, r) if z[i] > z0 + .03), min(k + 30, r))
    place_start = next((i for i in range(r - 1, lift_end, -1) if z[i] > z[r - 1] + .02), lift_end)
    pz, pxy = z[r:min(r + 300, n)] - z[r - 1] if r < n else np.zeros(1), xy[r:min(r + 300, n)] - xy[r - 1] if r < n else np.zeros((1, 2))
    lat = np.linalg.norm(pxy, axis=1); j = int(np.argmax(lat > .015)) if (lat > .015).any() else len(lat) - 1
    ret_end = min(r + 20 + (int(np.argmax(pz > .04)) if (pz > .04).any() else len(pz)), n)
    return dict(approach=[0, max(k - 10, 0)], grasp=[max(k - 10, 0), k + 15], lift=[k + 15, max(lift_end, k + 16)],
                carry=[max(lift_end, k + 16), place_start], place=[place_start, r], release=[r, min(r + 20, n)],
                retreat=[min(r + 20, n), ret_end], frames=n,
                retreat_rise_before_15mm_side_mm=round(float(pz[j])*1000, 1), retreat_max_rise_mm=round(float(pz.max())*1000, 1),
                release_open_max=round(float(fol[r:r + 90, 5].max()), 1) if r < n else None)


def main():
    env = StackEnv(randomize=False); env.reset(seed=0)
    sp = json.loads(SPLIT.read_text(encoding='utf-8-sig'))
    eps = [('train', DATA/sp['episodes'][i]['source_dataset']/'raw'/sp['episodes'][i]['episode_id']) for i in sp['split_episode_indices']['train']]
    for tag, root in (('t4', T4), ('inc20', INC20)):
        for e in sorted(root.iterdir()):
            m = json.loads((e/'episode.json').read_text(encoding='utf8'))
            if m.get('outcome') == 'success': eps.append((tag, e))
    rows = []
    for src, ep in eps:
        R = [json.loads(l) for l in (ep/'samples.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
        s = segment(np.array([r['sent_action'] for r in R], float), np.array([r['follower_state'] for r in R], float), env)
        if s is None: continue
        s.update(source=src, episode=str(ep)); s['standard_retreat'] = bool((s['release_open_max'] or 0) >= 35 and s['retreat_rise_before_15mm_side_mm'] >= 35)
        rows.append(s)
    std = [r for r in rows if r['standard_retreat']]
    OUT.write_text(json.dumps(dict(n=len(rows), standard_retreat=len(std), weighting_hint='oversample release+retreat of standard_retreat episodes x4, other release/retreat x2',
                                   episodes=rows), indent=1), encoding='utf8')
    print('episodes', len(rows), 'standard retreats', len(std), 'by source', {s: sum(r['source'] == s for r in std) for s in ('train', 't4', 'inc20')})


if __name__ == '__main__':
    main()
