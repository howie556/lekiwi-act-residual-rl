"""Scene bank from real demos (frame-0 front-camera cube poses; source = cube nearest the first-grasp FK).
TRAIN 41 + T4 + inc20 success episodes; val/test never included. -> runs/stage08-adapt/real_scene_bank.json"""
import json
from pathlib import Path
import numpy as np
from stage08.real_feedback import scene_from_camera
from stage08.segment_real import T4, INC20
from stage08.shadow_analyze import SPLIT, DATA
from stage08.stack_env import StackEnv

env = StackEnv(randomize=False); env.reset(seed=0)
sp = json.loads(SPLIT.read_text(encoding='utf-8-sig'))
eps = [DATA/sp['episodes'][i]['source_dataset']/'raw'/sp['episodes'][i]['episode_id'] for i in sp['split_episode_indices']['train']]
eps += [e for r in (T4, INC20) for e in sorted(r.iterdir()) if json.loads((e/'episode.json').read_text(encoding='utf8')).get('outcome') == 'success']
bank = []
for ep in eps:
    R = [json.loads(l) for l in (ep/'samples.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
    sc = scene_from_camera(ep, env, np.array([r['follower_state'] for r in R], float))
    if sc: bank.append(dict(episode=ep.name, source=np.round(sc['source']['xyz'][:2], 4).tolist(), source_yaw=round(sc['source']['yaw_deg'], 1),
                            target=np.round(sc['target']['xyz'][:2], 4).tolist(), target_yaw=round(sc['target']['yaw_deg'], 1)))
out = Path(__file__).resolve().parents[1]/'runs'/'stage08-adapt'/'real_scene_bank.json'
out.write_text(json.dumps(dict(n=len(bank), of=len(eps), scenes=bank), indent=1), encoding='utf8')
s = np.array([b['source'] for b in bank]); t = np.array([b['target'] for b in bank])
print('scenes', len(bank), 'of', len(eps), 'source x range mm', (s[:, 0].min()*1000).round(), (s[:, 0].max()*1000).round(), 'target x', (t[:, 0].min()*1000).round(), (t[:, 0].max()*1000).round())
