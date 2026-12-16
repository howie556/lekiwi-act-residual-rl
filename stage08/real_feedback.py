"""Real-experiment -> MuJoCo feedback interface (offline only; reads recordings, never touches hardware or raw data).

usage:  python -m stage08.real_feedback <session_or_raw_dir_or_episode_dirs...> [--policy demo_expert_v6] [--out DIR]

Per real episode (recorder raw format: episode.json, samples.jsonl with sent_action/follower_state, front/000000.jpg):
  1. identification   : command->encoder lag per joint, static tracking bias (sag), gripper hold % on the cube,
                        release opening, vertical retreat rise (stage08.segment_real.segment)
  2. scene            : both cube poses at t=0 from the front camera (stage08.real_cube_pose)
  3. sim twin         : the same scene in the calibrated sim (start_q = recorded first frame, cube_xy/yaw = camera
                        estimate) -> (a) open-loop replay of the recorded commands, (b) optional closed-loop policy run
  4. comparison       : real outcome (episode.json 'outcome', optional 'failure_reason'/'notes') vs sim outcome and events
Aggregate:  identified parameters vs the sim's current ranges -> flags + sim_params_override.json, opt-in via
            STAGE08_PARAMS_OVERRIDE=<file> (StackEnv applies it after sampling; nothing changes unless that variable is set).
Outputs  :  <out>/episodes.jsonl, <out>/feedback.json, <out>/sim_params_override.json"""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np

from stage08 import stack_env as SE
from stage08.real_cube_pose import detect
from stage08.segment_real import segment

FINAL_ADAPT = ['pose', 'gripper', 'visual', 'camera', 'servo', 'jaw', 'recorder']
JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')


def episodes(paths):
    for p in map(Path, paths):
        if (p/'samples.jsonl').exists(): yield p
        else:
            root = p/'raw' if (p/'raw').is_dir() else p
            yield from sorted(e for e in root.iterdir() if (e/'samples.jsonl').exists())


def identify(cmd, fol):
    out = dict(lag_frames=[], static_bias_deg=[])
    v = np.abs(np.diff(fol, axis=0, prepend=fol[:1]))*30
    for j in range(6):
        if np.ptp(cmd[:, j]) < 3: out['lag_frames'].append(None); out['static_bias_deg'].append(None); continue
        out['lag_frames'].append(int(min(range(9), key=lambda L: np.mean((fol[L:, j] - cmd[:len(cmd) - L, j])**2))))
        still = (v[:, j] < 2) & (np.abs(np.diff(cmd[:, j], prepend=cmd[0, j])) < .05)
        out['static_bias_deg'].append(round(float(np.median(fol[still, j] - cmd[still, j])), 2) if still.sum() > 30 else None)
    hold = (cmd[:, 5] < 15) & (fol[:, 5] - cmd[:, 5] > 3)
    out['grip_hold_pct'] = round(float(np.median(fol[hold, 5])), 1) if hold.sum() > 10 else None
    return out


def scene_from_camera(ep, env, fol):
    f0 = ep/'front'/'000000.jpg'
    dets = detect(cv2.imread(str(f0))) if f0.exists() else []
    if len(dets) < 2: return None
    blk = (fol[:, 5] < 20)
    k = int(np.argmax(blk)) if blk.any() else None
    g = env.fk(fol[k]) if k is not None else None
    src = min(dets, key=lambda d: np.linalg.norm(np.array(d['xyz'][:2]) - g[:2])) if g is not None else dets[0]
    tgt = [d for d in dets if d is not src][0]
    return dict(source=src, target=tgt)


def sim_twin(scene, start_q, cmd=None, policy=None, max_steps=900):
    from stage08.residual import ResidualStackEnv
    opts = dict(cube_xy={SE.SOURCE: tuple(scene['source']['xyz'][:2]), SE.TARGET: tuple(scene['target']['xyz'][:2])},
                cube_yaw={SE.SOURCE: np.radians(scene['source']['yaw_deg']), SE.TARGET: np.radians(scene['target']['yaw_deg'])},
                start_q=start_q, skip_reach=True)
    if policy:
        w = ResidualStackEnv(base=policy, env_kwargs=dict(randomize=False, adapt=FINAL_ADAPT)); w.alpha = 0.
        obs, info = w.reset(seed=0, options=opts); env = w.env
        step = lambda t: w.step(np.zeros(6))
    else:
        env = SE.StackEnv(randomize=False, adapt=FINAL_ADAPT); obs, info = env.reset(seed=0, options=opts)
        step = lambda t: env.step(cmd[min(t, len(cmd) - 1)])
    ev = {}
    for t in range(max_steps if policy else len(cmd)):
        _, _, te, tr, info = step(t)
        for k, v in info['phase'].items():
            if isinstance(v, (bool, np.bool_)) and v and k not in ev: ev[k] = t
        if te or tr: break
    return dict(success=bool(info.get('success')), events=ev, steps=t + 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('paths', nargs='+'); ap.add_argument('--policy', default='')
    ap.add_argument('--out', default=''); ap.add_argument('--no-replay', action='store_true'); a = ap.parse_args()
    out = Path(a.out or Path(__file__).resolve().parents[1]/'runs'/'stage08-feedback'/time.strftime('%Y%m%dT%H%M%S'))
    out.mkdir(parents=True, exist_ok=True)
    fk_env = SE.StackEnv(randomize=False); fk_env.reset(seed=0); rows = []
    with (out/'episodes.jsonl').open('w', encoding='utf8') as f:
        for ep in episodes(a.paths):
            m = json.loads((ep/'episode.json').read_text(encoding='utf8')) if (ep/'episode.json').exists() else {}
            R = [json.loads(l) for l in (ep/'samples.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
            if len(R) < 60: continue
            cmd = np.array([r['sent_action'] for r in R], float); fol = np.array([r['follower_state'] for r in R], float)
            row = dict(episode=str(ep), real_outcome=m.get('outcome'), failure_reason=m.get('failure_reason') or m.get('notes') or m.get('error'),
                       frames=len(R), ident=identify(cmd, fol))
            seg = segment(cmd, fol, fk_env)
            if seg: row['phases'] = {k: seg[k] for k in ('release_open_max', 'retreat_rise_before_15mm_side_mm', 'retreat_max_rise_mm')}
            sc = scene_from_camera(ep, fk_env, fol)
            if sc:
                row['scene'] = {k: dict(xyz=np.round(v['xyz'], 4).tolist(), yaw_deg=round(v['yaw_deg'], 1)) for k, v in sc.items()}
                if not a.no_replay: row['sim_replay'] = sim_twin(sc, fol[0], cmd=cmd)
                if a.policy: row['sim_policy'] = dict(policy=a.policy, **sim_twin(sc, fol[0], policy=a.policy))
            f.write(json.dumps(row) + '\n'); rows.append(row); print(ep.name, row['real_outcome'], row.get('sim_replay', {}).get('success'), row.get('sim_policy', {}).get('success'), flush=True)
    # aggregate vs current sim ranges
    lag = np.array([[r['ident']['lag_frames'][j] if r['ident']['lag_frames'][j] is not None else np.nan for j in range(6)] for r in rows], float)
    bias = np.array([[r['ident']['static_bias_deg'][j] if r['ident']['static_bias_deg'][j] is not None else np.nan for j in range(6)] for r in rows], float)
    hold = np.array([r['ident']['grip_hold_pct'] for r in rows if r['ident']['grip_hold_pct'] is not None], float)
    lo, hi = np.array(SE.SERVO_BIAS['lo']), np.array(SE.SERVO_BIAS['hi'])
    b_med = np.nanmedian(bias, 0) if len(rows) else np.full(6, np.nan); l_med = np.nanmedian(lag, 0) if len(rows) else np.full(6, np.nan)
    flags = []
    for j in range(1, 4):
        if np.isfinite(b_med[j]) and not (lo[j] - .3 <= b_med[j] <= hi[j] + .3): flags.append(f'{JOINTS[j]} static bias {b_med[j]:+.2f} deg outside sim range [{lo[j]}, {hi[j]}]')
    lag_all = np.nanmedian(lag[:, :5]) if len(rows) else np.nan
    if np.isfinite(lag_all) and not (SE.REAL_DELAY[0] - .5 <= lag_all <= SE.REAL_DELAY[1] + .5): flags.append(f'median lag {lag_all:.1f} frames outside sim {SE.REAL_DELAY}')
    pol = [r for r in rows if 'sim_policy' in r and r['real_outcome'] in ('success', 'failure')]
    agree = [r['sim_policy']['success'] == (r['real_outcome'] == 'success') for r in pol]
    fb = dict(created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), n_episodes=len(rows), sources=a.paths,
              real_outcomes={o: sum(r['real_outcome'] == o for r in rows) for o in sorted({str(r['real_outcome']) for r in rows})},
              lag_frames_median=[None if not np.isfinite(x) else float(x) for x in l_med],
              static_bias_deg_median=[None if not np.isfinite(x) else round(float(x), 2) for x in b_med],
              grip_hold_pct_median=round(float(np.median(hold)), 1) if len(hold) else None,
              sim_ranges=dict(servo_bias=SE.SERVO_BIAS, delay=SE.REAL_DELAY, grip_adapt=SE.GRIP_ADAPT, jaw=SE.JAW),
              flags=flags,
              sim_replay_success=sum(r.get('sim_replay', {}).get('success', False) for r in rows),
              policy_twin=dict(n=len(pol), sim_real_agreement=(sum(agree)/len(agree)) if agree else None),
              failures=[dict(episode=Path(r['episode']).name, reason=r['failure_reason'], sim_events=r.get('sim_policy', r.get('sim_replay', {})).get('events'))
                        for r in rows if r['real_outcome'] not in ('success', None)])
    (out/'feedback.json').write_text(json.dumps(fb, indent=1, default=str), encoding='utf8')
    ov = {}
    if np.isfinite(b_med[1:4]).all(): ov['servo_bias'] = np.r_[0, b_med[1:4], 0, 0].round(2).tolist()
    if np.isfinite(lag_all): ov['delay'] = int(round(lag_all))
    (out/'sim_params_override.json').write_text(json.dumps(dict(source=str(out/'feedback.json'), note='identified from real episodes; apply with STAGE08_PARAMS_OVERRIDE', params=ov), indent=1), encoding='utf8')
    print(json.dumps({k: fb[k] for k in ('n_episodes', 'real_outcomes', 'lag_frames_median', 'static_bias_deg_median', 'grip_hold_pct_median', 'flags', 'sim_replay_success', 'policy_twin')}, default=str))


if __name__ == '__main__':
    main()
