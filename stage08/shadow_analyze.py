"""Shadow / open-loop divergence: run a frozen ACT on logged real frames (front, wrist, follower_state) and compare its
first predicted action with the human command at every frame, per task phase. Works on the 51 demos now and on
T2 shadow logs later (same raw format). Offline, no hardware. Usage:
  python -m stage08.shadow_analyze --policy act_v3 --split val --out runs/stage08-adapt/shadow_v3"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import argparse, json, cv2, numpy as np
from pathlib import Path
from stage08.gpu_access import exclusive_gpu
from stage08.policies import FrozenACTV3, FrozenACTV3Retreat, FrozenACTEE
from stage08.stack_env import StackEnv
SPLIT = (REPO / "data_splits" / "SPLIT_MANIFEST.json")
DATA = (WS(r"so101_real_datasets"))

def phases(cmd, fol):
    """approach (gripper open, before first close) / grasp (closing + first 15 frames held) / carry (held) / release / after."""
    g = cmd[:, 5]; closed = g < 15; n = len(g); ph = np.array(['approach']*n, dtype=object)
    k = int(np.argmax(closed)) if closed.any() else n
    r = k + int(np.argmax(~closed[k:])) if k < n and (~closed[k:]).any() else n
    ph[max(k - 10, 0):k + 15] = 'grasp'; ph[k + 15:r] = 'carry'; ph[r:r + 20] = 'release'; ph[r + 20:] = 'after'
    return ph

def main():
    p = argparse.ArgumentParser(); p.add_argument('--policy', default='act_v3', choices=['act_v3', 'act_ee', 'act_v3_retreat'])
    p.add_argument('--split', default='val'); p.add_argument('--episodes', nargs='*'); p.add_argument('--stride', type=int, default=3)
    p.add_argument('--out', required=True); a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.episodes: eps = [Path(e) for e in a.episodes]
    else:
        sp = json.loads(SPLIT.read_text(encoding='utf-8-sig'))
        eps = [DATA/sp['episodes'][i]['source_dataset']/'raw'/sp['episodes'][i]['episode_id'] for i in sp['split_episode_indices'][a.split]]
    env = StackEnv(randomize=False); env.reset(seed=0)
    with exclusive_gpu('Claude', f'shadow analysis {a.policy}'):
        pol = {'act_v3': FrozenACTV3, 'act_ee': FrozenACTEE, 'act_v3_retreat': FrozenACTV3Retreat}[a.policy](device='cuda')
        allrows = []
        for ep in eps:
            rows = [json.loads(l) for l in (ep/'samples.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
            cmd = np.array([r['sent_action'] for r in rows], float); fol = np.array([r['follower_state'] for r in rows], float)
            ph = phases(cmd, fol)
            for t in range(0, len(rows), a.stride):
                fr = [cv2.imread(str(ep/c/f'{t:06d}.jpg')) for c in ('front', 'wrist')]
                if any(x is None for x in fr): continue
                pred = pol._predict(fr[0][:, :, ::-1], fr[1][:, :, ::-1], fol[t])[0]
                if a.policy in ('act_v3', 'act_v3_retreat'):
                    e_ee = float(np.linalg.norm(env.fk(pred) - env.fk(cmd[t])))*1000; e_j = np.abs(pred - cmd[t])
                    allrows.append(dict(ep=ep.name, t=t, phase=ph[t], ee_err_mm=e_ee, grip_err=float(e_j[5]), joint_mae=float(e_j[:5].mean())))
                else:
                    e_ee = float(np.linalg.norm(pred[:3] - env.fk(cmd[t])))*1000
                    allrows.append(dict(ep=ep.name, t=t, phase=ph[t], ee_err_mm=e_ee, grip_err=float(abs(pred[4] - cmd[t, 5]))))
            print(ep.name, len(rows), flush=True)
    summ = {}
    for phs in ('approach', 'grasp', 'carry', 'release', 'after'):
        r = [x for x in allrows if x['phase'] == phs]
        if r: summ[phs] = dict(n=len(r), ee_err_mm_median=round(float(np.median([x['ee_err_mm'] for x in r])), 1),
                               ee_err_mm_p90=round(float(np.percentile([x['ee_err_mm'] for x in r], 90)), 1),
                               grip_err_median=round(float(np.median([x['grip_err'] for x in r])), 1))
    res = dict(policy=a.policy, split=a.split, episodes=len(eps), stride=a.stride, per_phase=summ)
    json.dump(res, open(out/'summary.json', 'w'), indent=1); json.dump(allrows, open(out/'rows.json', 'w'))
    print(json.dumps(res, indent=1))

if __name__ == '__main__':
    main()
