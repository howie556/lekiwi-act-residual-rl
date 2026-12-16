"""P0 Real-to-Sim: open-loop replay of REAL successful stacking demos (TRAIN split) in MuJoCo, no ACT.

Scene reconstruction (evidence-based, no faked calibration):
  arm start  = recorded follower_state[0];
  source xy/yaw = encoder FK of the grasp centre / gripper yaw a few frames after the first close command;
  target xy/yaw = FK at the release command (the source sits on the target there).
Cube size/mass/friction, front extrinsic, wrist camera pose remain UNKNOWN (nominal values used).
Output runs/stage08-adapt/replay/{replay.json, keyframes_<ep>.png}."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import argparse, json, cv2, numpy as np
from pathlib import Path
from stage08.stack_env import StackEnv, SOURCE, TARGET
from stage08.fk_consistency import events as cmd_events


def events(cmd, fol=None):
    """Longest hold: measured gripper blocked by the cube (measured - commanded > 3 %, >= 30 frames).
    grasp = its start, release = its end. Falls back to command crossings without follower data."""
    if fol is None:
        return cmd_events(cmd)
    h = (fol[:, 5] - cmd[:, 5] > 3) & (fol[:, 5] > 5)
    best, s = (None, None), None
    for t, v in enumerate(np.r_[h, False]):
        if v and s is None: s = t
        if not v and s is not None:
            if t - s >= 30 and (best[0] is None or t - s > best[1] - best[0]): best = (s, t)
            s = None
    return best

SPLIT = (REPO / "data_splits" / "SPLIT_MANIFEST.json")
DATA = (WS(r"so101_real_datasets"))
PARAMS = {}
OUT = Path(__file__).resolve().parents[1]/'runs'/'stage08-adapt'/'replay'


def load(item):
    d = DATA/item['source_dataset']/'raw'/item['episode_id']
    rows = [json.loads(l) for l in open(d/'samples.jsonl', encoding='utf-8-sig')]
    return d, np.array([r['follower_state'] for r in rows], float), np.array([r['sent_action'] for r in rows], float)


def pick(n):
    """n TRAIN episodes spread over grasp position and stacking direction."""
    sp = json.loads(SPLIT.read_text(encoding='utf-8-sig')); env = StackEnv(randomize=False); env.reset(seed=0)
    cand = []
    for idx in sp['split_episode_indices']['train']:
        it = sp['episodes'][idx]; _, fol, cmd = load(it); c, r = events(cmd, fol)
        if c is None or r is None:
            continue
        g, rl = env.fk(fol[min(c + 3, len(fol) - 1)]), env.fk(fol[r])
        cand.append((idx, it, float(g[1]), float(rl[1] - g[1])))
    cand.sort(key=lambda x: x[2])
    return [cand[int(round(i))] for i in np.linspace(0, len(cand) - 1, n)]


def replay(env, item, keyframes=True, mode='sent', target_offset=None):
    d, fol, cmd = load(item); c, r = events(cmd, fol); gi = min(c + 3, len(fol) - 1)
    if mode == 'measured':                                  # drive sim with the real measured joints (lead = real lag)
        drive = np.r_[fol[3:], np.repeat(fol[-1:], 3, 0)]; drive[:, 5] = cmd[:, 5]   # gripper keeps its command (contact)
    else:
        drive = cmd
    g, rl = env.fk(fol[gi]), env.fk(fol[r]); gy, ry = np.radians(env.fk_yaw(fol[gi])), np.radians(env.fk_yaw(fol[r]))
    if target_offset is not None:                           # 2nd pass: target under the SIM in-hand cube (diagnostic)
        rl = rl + np.r_[target_offset[:2], 0]
    env.max_steps = len(cmd) + 10
    obs, info = env.reset(seed=0, options=dict(cube_xy={SOURCE: tuple(g[:2]), TARGET: tuple(rl[:2])}, cube_yaw={SOURCE: gy, TARGET: ry},
                                               start_q=fol[0], skip_reach=True, params=PARAMS))
    sim, flags, first = [], {}, {}
    kf = {'start': 0, 'grasp': gi, 'carry': (gi + r)//2, 'release': r, 'end': len(cmd) - 1}
    tiles = []
    for t, a in enumerate(drive):
        obs, rew, term, trunc, info = env.step(a)
        sim.append(obs['state'])
        if t == r - 5:
            inhand = (info['privileged']['source'] - info['privileged']['ee']).tolist()
        for k, v in info['phase'].items():
            if isinstance(v, (bool, np.bool_)) and v and k not in first:
                first[k] = t
        if keyframes and t in kf.values():
            real = [cv2.imread(str(d/cam/f'{t:06d}.jpg'))[:, :, ::-1] for cam in ('front', 'wrist')]
            simi = [env.render_camera('pickup_front'), env.render_camera(env.wrist_cam)]
            row = np.hstack([cv2.resize(x, (256, 192)) for x in real + simi]).copy()
            cv2.putText(row, f't{t} real | sim', (4, 14), 0, .45, (255, 0, 0), 1); tiles.append(row)
    sim = np.array(sim); n = len(sim)
    lag = 3                                                     # real command->measured lag (audit.json)
    mae = np.abs(sim[lag:] - fol[lag:n]).mean(0)
    ph = info['phase']; pv = info['privileged']
    res = dict(episode_id=item['episode_id'], frames=n, inhand_offset_mm=np.round(np.array(inhand)*1000, 1).tolist(), two_pass=target_offset is not None, grasp_frame=int(gi), release_frame=int(r),
               source_xy=np.round(g[:2], 4).tolist(), target_xy=np.round(rl[:2], 4).tolist(),
               joint_mae_sim_vs_real=np.round(mae, 2).tolist(),
               gripper_at_grasp=dict(real=round(float(fol[min(gi + 10, n - 1), 5]), 1), sim=round(float(sim[min(gi + 10, n - 1), 5]), 1)),
               ee_err_mm_at_grasp=round(float(np.linalg.norm(env.fk(sim[gi]) - env.fk(fol[gi]))*1000), 1),
               first_event_frame=first, final=dict(success=bool(info['success']), placed=bool(ph['placed']),
                                                    source_minus_target_mm=np.round((pv['source'] - pv['target'])*1000, 1).tolist()))
    if tiles:
        cv2.imwrite(str(OUT/f"keyframes_{item['episode_id'][-8:]}_{'-'.join(sorted(env.adapt)) or 'none'}.png"), np.vstack(tiles)[:, :, ::-1])
    return res


def main():
    p = argparse.ArgumentParser(); p.add_argument('--n', type=int, default=4); p.add_argument('--adapt', default='gripper,visual'); p.add_argument('--modes', default='measured,sent'); p.add_argument('--two-pass', action='store_true'); p.add_argument('--params', default='')
    a = p.parse_args(); OUT.mkdir(parents=True, exist_ok=True); PARAMS.update({k: float(v) for k, v in (x.split('=') for x in a.params.split(',') if x)})
    eps = pick(a.n); out = dict(episodes=[], note=__doc__)
    for mode in a.modes.split(','):
      for adapt in a.adapt.split(';'):
        env = StackEnv(randomize=False, render_images=False, adapt=[x for x in adapt.split(',') if x])
        for idx, it, gy, dy in eps:
            r = replay(env, it, keyframes=False, mode=mode)
            if a.two_pass:
                r = replay(env, it, keyframes=True, mode=mode, target_offset=np.array(r['inhand_offset_mm'])/1000)
            r.update(adapt=adapt or 'none', mode=mode, act_index=idx, direction='L->R' if dy < 0 else 'R->L')
            out['episodes'].append(r); print(json.dumps({k: r[k] for k in ('inhand_offset_mm', 'mode', 'adapt', 'act_index', 'source_xy', 'target_xy', 'ee_err_mm_at_grasp', 'joint_mae_sim_vs_real', 'gripper_at_grasp', 'first_event_frame', 'final')}), flush=True)
    (OUT/'replay.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
