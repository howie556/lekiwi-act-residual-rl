"""P2: IK-expert SIMULATED stacking demos in the frozen adapted Stage08 env, written in the REAL raw format
(episode.json + samples.jsonl + front/ wrist/ 640x480 jpg) so the existing ACT data pipeline can read them.
Only episodes with grasp, lift, place, release, retreat AND the env's stable-stack success are kept.
Every file is marked simulated (episode.json: source='mujoco_stage08_sim', phase='sim'); never mix into real metrics.
Usage: python -m stage08.gen_sim_demos --worker 0 --workers 3 --target 15"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import argparse, json, time, cv2, numpy as np
from pathlib import Path
from stage08.stack_env import StackEnv, calibration, CALIBRATION, DPC
from stage08.policies import DemoExpert, make_base

OUT = (WS(r"so101_real_datasets/stacking_sim_stage08/raw"))
SEED0 = 840000                       # disjoint from dev 810000+, test 820000+, nominal 830000+, screens 812xx/813xx
NEED = ('grasp', 'lifted', 'placed', 'released', 'retreated')


def counts(q, cal):
    lo, hi = cal
    c = q[:5]*4095/360 + (lo[:5] + hi[:5])/2
    return [int(round(x)) for x in c] + [int(round(lo[5] + q[5]*(hi[5] - lo[5])/100))]


def main():
    p = argparse.ArgumentParser(); p.add_argument('--worker', type=int, default=0); p.add_argument('--workers', type=int, default=1)
    p.add_argument('--target', type=int, default=15); p.add_argument('--max-attempts', type=int, default=80)
    p.add_argument('--expert', default=''); p.add_argument('--adapt', default='pose,gripper,visual'); p.add_argument('--out', default=str(OUT)); p.add_argument('--seed0', type=int, default=SEED0)
    a = p.parse_args(); out = Path(a.out)
    import torch; torch.set_num_threads(1)
    c = json.loads(CALIBRATION.read_text())
    from box_policy.pickup.build import NAMES
    cal = (np.array([c['arm_' + n]['range_min'] for n in NAMES], float), np.array([c['arm_' + n]['range_max'] for n in NAMES], float))
    env = StackEnv(randomize=True, render_images=True, max_steps=900, adapt=a.adapt.split(','))
    ex = make_base(a.expert) if a.expert else DemoExpert(jaw_bias=.005); out.mkdir(parents=True, exist_ok=True)
    ename = a.expert or 'DemoExpert(jaw_bias=0.005)'
    kept, log = 0, out.parent/f'gen_worker{a.worker}.jsonl'
    for k in range(a.max_attempts):
        if kept >= a.target:
            break
        seed = a.seed0 + a.worker + k*a.workers
        ep = f'sim_episode_{seed}'; d = out/ep
        if (d/'episode.json').exists():
            kept += 1; continue
        ex.reset(); obs, info = env.reset(seed=seed)
        frames, rows, seen, t0 = [], [], dict.fromkeys(NEED, False), time.time()
        for t in range(900):
            act = ex.act(obs, env)
            frames.append((obs['front'], obs['wrist']))
            q = obs['state'].astype(float)
            rows.append(dict(frame_index=t, send_ns=int(t*1e9/30), front_ns=int(t*1e9/30), wrist_ns=int(t*1e9/30), follower_ns=int(t*1e9/30),
                             follower_state=q.tolist(), sent_action=np.asarray(act, float).tolist(), leader_state=np.asarray(act, float).tolist(),
                             follower_encoder_counts=counts(q, cal), action_encoder_counts=counts(np.asarray(act, float), cal),
                             base_velocity_counts=dict(base_left_wheel=0, base_back_wheel=0, base_right_wheel=0)))
            obs, r, term, trunc, info = env.step(act)
            for f in NEED: seen[f] |= bool(info['phase'][f])
            if term or trunc: break
        ok = bool(info['success']) and all(seen.values()) and not info['phase']['target_knocked']
        rec = dict(seed=seed, ok=ok, frames=len(rows), seen=seen, seconds=round(time.time() - t0, 1),
                   source_xy=np.round(info['privileged']['source'][:2], 3).tolist(), params={k: v for k, v in info['params'].items() if not isinstance(v, list)})
        with open(log, 'a') as f: f.write(json.dumps(rec) + '\n')
        print(json.dumps(rec), flush=True)
        if not ok:
            continue
        (d/'front').mkdir(parents=True, exist_ok=True); (d/'wrist').mkdir(parents=True, exist_ok=True)
        for t, (fr, wr) in enumerate(frames):
            cv2.imwrite(str(d/'front'/f'{t:06d}.jpg'), fr[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            cv2.imwrite(str(d/'wrist'/f'{t:06d}.jpg'), wr[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        with open(d/'samples.jsonl', 'w') as f:
            for r_ in rows: f.write(json.dumps(r_) + '\n')
        (d/'episode.json').write_text(json.dumps(dict(
            episode_id=ep, phase='sim', source='mujoco_stage08_sim', simulated=True, outcome='success', frames=len(rows),
            task='Pick up the source cube and stack it on top of the target cube.', fps=30, seed=seed, expert=ename,
            env=dict(adapt=sorted(env.adapt), randomize=True, calibration_sha=env.cal_sha), params=rec['params'],
            success_definition='env success: source flat on target (xy<12mm, z<4mm), gripper open and retreated >4cm, stable 30 steps'), indent=1))
        kept += 1
    print('WORKER DONE', a.worker, 'kept', kept)


if __name__ == '__main__':
    main()
