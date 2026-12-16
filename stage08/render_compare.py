"""Side-by-side real vs sim camera frames for a training first frame pose and a pre-grasp hover.
Usage: python -m stage08.render_compare --adapt pose,gripper,visual --out runs/stage08-adapt/compare_x.png"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import argparse, json, cv2, numpy as np
from pathlib import Path
from stage08.stack_env import StackEnv, SOURCE

SPLIT = (REPO / "data_splits" / "SPLIT_MANIFEST.json")
DATA = (WS(r"so101_real_datasets"))


def real_frames(k=0, frame=0, grasp=False):
    sp = json.loads(SPLIT.read_text(encoding='utf-8-sig'))
    it = sp['episodes'][sp['split_episode_indices']['train'][k]]
    d = DATA/it['source_dataset']/'raw'/it['episode_id']
    if grasp:                      # first frame where the measured gripper stops on the cube (closing, < 17 %)
        rows = [json.loads(l) for l in open(d/'samples.jsonl', encoding='utf-8-sig')]
        g = np.array([r['follower_state'][5] for r in rows]); frame = int(np.argmax((g < 17) & (np.arange(len(g)) > 60))) - 10
    return [cv2.imread(str(d/c/f'{frame:06d}.jpg'))[:, :, ::-1] for c in ('front', 'wrist')]


def main():
    p = argparse.ArgumentParser(); p.add_argument('--adapt', default=''); p.add_argument('--seed', type=int, default=81201)
    p.add_argument('--out', required=True); a = p.parse_args()
    e = StackEnv(randomize=False, render_images=True, adapt=a.adapt.split(','))
    o, _ = e.reset(seed=a.seed)
    rows = [np.hstack(real_frames()), np.hstack([o['front'], o['wrist']])]
    src = e.data.xpos[e.box_body[SOURCE]].copy(); src[2] += .06
    q, err = e.ik(src, e.measured_joints())
    q[5] = 30
    for _ in range(90):
        o, *_ = e.step(q)
    rows += [np.hstack(real_frames(grasp=True)), np.hstack([o['front'], o['wrist']])]
    img = np.vstack(rows)
    cv2.imwrite(a.out, cv2.resize(img, None, fx=.4, fy=.4)[:, :, ::-1])
    st = lambda x: dict(V=round(float(cv2.cvtColor(x, cv2.COLOR_RGB2HSV)[..., 2].mean()/255), 3), S=round(float(cv2.cvtColor(x, cv2.COLOR_RGB2HSV)[..., 1].mean()/255), 3))
    print(json.dumps(dict(adapt=sorted(e.adapt), ik_err=round(err, 4), front=st(o['front']), wrist=st(o['wrist']))))


if __name__ == '__main__':
    main()
