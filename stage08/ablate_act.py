"""ACT-only sim-adaptation ablation with the predeclared feasibility screen (Codex feasibility.py):
seeds 81201-81203, randomize=False, 900 steps, query every frame, unchanged frozen weights.
pass = any seed with success & lifted & released (criterion unchanged). Each config gets a video.
Output runs/stage08-adapt/ablation/<config>/{result.json,video.mp4}."""
import argparse, json, time, cv2, numpy as np, torch
from pathlib import Path
from stage08.stack_env import StackEnv
from stage08.policies import FrozenACT
from stage08.gpu_access import exclusive_gpu

SEEDS = [81201, 81202, 81203]
OUT = Path(__file__).resolve().parents[1]/'runs'/'stage08-adapt'/'ablation'
CONFIGS = {'none': [], 'pose': ['pose'], 'gripper': ['gripper'], 'visual': ['visual'], 'all': ['pose', 'gripper', 'visual']}
FLAGS = ['grasp', 'lifted', 'placed', 'released', 'retreated', 'drop', 'target_knocked', 'cube_lost']


def screen(name, adapt, agent, device, index):
    d = OUT/name; d.mkdir(parents=True, exist_ok=True)
    env = StackEnv(randomize=False, render_images=True, max_steps=900, adapt=adapt)
    vw = cv2.VideoWriter(str(d/'video.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30, (640, 240))
    rows = []
    for seed in SEEDS:
        agent.reset(); obs, info = env.reset(seed=seed)
        fl = dict.fromkeys(FLAGS, False); t0 = time.time(); peak = 0.; z0 = info['privileged']['source'][2]; gmax = 0.; dmin = 9.; zmin = 9.
        for t in range(900):
            a = agent.act(obs, env); gmax = max(gmax, a[5])
            obs, r, term, trunc, info = env.step(a)
            for k in fl: fl[k] |= bool(info['phase'][k])
            peak = max(peak, info['privileged']['source'][2] - z0)
            pv = info['privileged']; dmin = min(dmin, float(np.linalg.norm(pv['ee'] - pv['source']))); zmin = min(zmin, float(pv['ee'][2]))
            if t % 2 == 0:
                fr = np.hstack([cv2.resize(obs['front'], (320, 240)), cv2.resize(obs['wrist'], (320, 240))]).copy()
                cv2.putText(fr, f'{name} s{seed} t{t}', (4, 16), 0, .45, (255, 0, 0), 1); vw.write(fr[:, :, ::-1])
            if term or trunc: break
        rows.append(dict(seed=seed, steps=t + 1, success=bool(info['success']), peak_lift_mm=round(peak*1000, 1),
                         max_gripper_cmd=round(float(gmax), 1), min_ee_source_mm=round(dmin*1000, 1), min_ee_z_mm=round(zmin*1000, 1), seconds=round(time.time() - t0, 1), **fl))
        print(name, rows[-1], flush=True)
    vw.release(); env.close()
    res = dict(config=name, adapt=adapt, seeds=SEEDS, randomize=False, horizon=900, query_every=1, device=device,
               model_sha256=agent.model_sha256, checkpoint_index=str(index), episodes=rows,
               passed=any(r['success'] and r['lifted'] and r['released'] for r in rows))
    (d/'result.json').write_text(json.dumps(res, indent=1))
    return res


def main():
    p = argparse.ArgumentParser(); p.add_argument('--configs', nargs='+', default=list(CONFIGS)); p.add_argument('--index', default=None)
    p.add_argument('--tag', default=''); p.add_argument('--device', default='cpu'); a = p.parse_args()
    torch.set_num_threads(2)
    from contextlib import nullcontext
    lock = exclusive_gpu('Claude', 'Stage08 ACT-only sim-adaptation ablation') if a.device == 'cuda' else nullcontext()
    with lock:
        agent = FrozenACT(device=a.device, query_every=1, index=a.index)
        summary = {}
        for c in a.configs:
            summary[c] = screen(c + a.tag, CONFIGS[c], agent, a.device, a.index)['passed']
    (OUT/f'summary{a.tag}.json').write_text(json.dumps(dict(model=agent.model_sha256, passed=summary), indent=1))
    print('SUMMARY', summary)


if __name__ == '__main__':
    main()
