"""Record MP4 rollouts (overview + front camera) of a base policy or a base+residual PPO model.
usage: make_video.py --base demo_expert_v5 [--model best.zip --gate-phases 1,4,5 --cart-scale .33] --seeds 810000,810001 --out dir
Uses STAGE08_ADAPT from the environment. Writes <out>/<tag>_<seed>_<result>.mp4 and videos.json."""
import argparse, json, os
from pathlib import Path
import cv2, mujoco, numpy as np
from stage08.residual import ResidualStackEnv


def overview(env, r, cam):
    r.update_scene(env.data, camera=cam); return r.render()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--base', default='demo_expert_v5'); p.add_argument('--model', default='')
    p.add_argument('--gate-phases', default=''); p.add_argument('--cart-scale', type=float, default=.33); p.add_argument('--mode', default='cart')
    p.add_argument('--seeds', required=True); p.add_argument('--out', required=True); p.add_argument('--tag', default='')
    p.add_argument('--randomize', type=int, default=1); p.add_argument('--max-steps', type=int, default=900)
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    env = ResidualStackEnv(base=a.base, mode=a.mode, env_kwargs=dict(randomize=bool(a.randomize)))
    env.cart_scale = a.cart_scale; env.gate_phases = {int(x) for x in a.gate_phases.split(',')} if a.gate_phases else None
    model = None
    if a.model:
        from stable_baselines3 import PPO
        model = PPO.load(a.model, device='cpu')
    env.alpha = 1. if model else 0.
    se = env.env; r = mujoco.Renderer(se.model, 360, 480)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [.22, 0., .03]; cam.distance, cam.azimuth, cam.elevation = .55, 135., -30.
    tag = a.tag or (Path(a.model).parent.name if a.model else a.base); rows = []
    for seed in [int(s) for s in a.seeds.split(',')]:
        obs, info = env.reset(seed=seed); frames = []
        for t in range(a.max_steps):
            act = model.predict(obs, deterministic=True)[0] if model else np.zeros(6)
            obs, rew, te, tr, info = env.step(act)
            if t % 2 == 0:
                r.update_scene(se.data, camera=cam); ov = r.render()
                fr = cv2.resize(se.render_camera('pickup_front'), (480, 360))
                img = np.hstack([ov, fr])[:, :, ::-1].copy()
                ph = info['phase']; txt = f"{tag} seed {seed} t={t/30:.1f}s phase {getattr(env.base, 'phase', '-')}"
                cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
                frames.append(img)
            if te or tr: break
        res = 'success' if info.get('success') else 'fail'
        for _ in range(30): frames.append(frames[-1])
        f = out/f'{tag}_{seed}_{res}.mp4'
        w = cv2.VideoWriter(str(f), cv2.VideoWriter_fourcc(*'mp4v'), 15, (960, 360))
        for im in frames: w.write(im)
        w.release(); rows.append(dict(seed=seed, result=res, file=str(f), steps=t + 1)); print(rows[-1], flush=True)
    json.dump(dict(base=a.base, model=a.model, adapt=os.environ.get('STAGE08_ADAPT', ''), rows=rows), open(out/'videos.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
