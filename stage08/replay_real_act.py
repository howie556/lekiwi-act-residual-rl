"""Offline replay of a real ACT trial: feed recorded real images + joints to the ACT checkpoint with (a) the real locked cube
coords, (b) source/target swapped, (c) source moved 5 cm; report where each predicted chunk sends the ee (FK of chunk end).
Shows whether ACT on REAL images follows its goal input. usage: replay_real_act.py <trial_dir> <act_dir> <step>"""
import json, sys, cv2, numpy as np
from pathlib import Path
from stage08.stack_env import StackEnv
from stage08.policies import ACTCheckpoint
d, act, step = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
ep = json.loads((d/'episode.json').read_text()); R = [json.loads(l) for l in open(d/'samples.jsonl')]
src, tgt = np.array(ep['source_t0_mm'][:2])/1000, np.array(ep['target_t0_mm'][:2])/1000
env = StackEnv(randomize=False, render_images=False, adapt=[]); pol = ACTCheckpoint(act, step, device='cpu'); pol.reset()
fr = sorted((d/'front').iterdir()); wr = sorted((d/'wrist').iterdir())
img = lambda p: cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
print('aux relative', pol.aux_relative, 'src', src, 'tgt', tgt, 'frames', len(R), len(fr))
for f in (0, 50, 150, 300, 600, 1000):
    if f >= len(R) or f >= len(fr): break
    q = np.array(R[f]['follower_state'], float); ee = env.fk(q); pol.ee_now = ee[:2].astype(np.float32); out = []
    for name, c in (('real', np.r_[src, tgt]), ('swap', np.r_[tgt, src]), ('src+5cm_y', np.r_[src + [0, .05], tgt])):
        pol.cubes = c.astype(np.float32); ch = pol._predict(img(fr[f]), img(wr[f]), q)
        e_end = env.fk(np.asarray(ch[min(49, len(ch) - 1)], float)); out.append(f"{name}: end ee {np.round(e_end*1000, 0)} grip {ch[-1][5]:.0f}")
    print(f, 'ee now', np.round(ee*1000, 0), ' | '.join(out), flush=True)
