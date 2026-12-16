"""T-R06: paired evaluation on identical scenes and seeds.

  python -m stage08.evaluate --split dev  --base mock_act --policies base zero runs/.../best.zip
  python -m stage08.evaluate --split test --base act ... --final   (independent set, after freeze only)
'base' = base policy alone (ACT-only / mock / IK), 'zero' = residual wrapper with delta = 0
(must equal 'base' exactly), paths = trained residual checkpoints.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO, SAC

from stage08.residual import ResidualStackEnv
from stage08.train import DEV_SEEDS, ROOT, run_episode, summarize, write_json

SPLITS = {'dev': DEV_SEEDS, 'test': list(range(820000, 820100)), 'nominal': list(range(830000, 830020)),
          'paired': list(range(81301, 81311))}   # paired set proposed in TONIGHT_ACT_PPO.md, independent of training/screening
INDEPENDENT = ('test', 'paired')
FREEZE = ROOT/'runs'/'stage08-residual'/'FROZEN_CANDIDATES.json'


def load(path):
    p = Path(path)
    return (SAC if 'sac' in p.as_posix().lower() else PPO).load(p, device='cpu')


def bins(rows):
    out = {}
    for r in rows:
        if r['source_xy'] is None:
            continue
        x, y = r['source_xy']; key = f"x{'near' if x < .345 else 'far'}_y{'right' if y < -.02 else 'left'}"
        out.setdefault(key, []).append(r['success'])
    return {k: dict(n=len(v), success_rate=sum(v)/len(v)) for k, v in sorted(out.items())}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=list(SPLITS), default='dev')
    p.add_argument('--base', default='mock_act')
    p.add_argument('--policies', nargs='+', default=['base', 'zero'])
    p.add_argument('--episodes', type=int, default=None)
    p.add_argument('--nominal-physics', action='store_true', help='disable domain randomisation')
    p.add_argument('--device', default='cpu')
    p.add_argument('--final', action='store_true')
    p.add_argument('--query-every', type=int, default=15); p.add_argument('--residual-mode', default='joint', choices=['joint', 'cart']); p.add_argument('--cart-scale', type=float, default=1.); p.add_argument('--phase-bounds', action='store_true'); p.add_argument('--gate-phases', default='', help='comma list of base phases where the residual is active')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if a.split in INDEPENDENT:
        if not a.final or not FREEZE.exists():
            raise SystemExit('independent test set requires --final and a FROZEN_CANDIDATES.json written before opening it')
    seeds = SPLITS[a.split][:a.episodes] if a.episodes else SPLITS[a.split]
    env = ResidualStackEnv(base=a.base, alpha=1., env_kwargs=dict(randomize=not a.nominal_physics),
                           base_kwargs=dict(device=a.device, **({'query_every': a.query_every} if a.base == 'act_v3' else {})) if a.base.startswith('act') else None,
                           mode=a.residual_mode)
    env.cart_scale = a.cart_scale; env.phase_bounds = a.phase_bounds; env.gate_phases = ({int(x) for x in a.gate_phases.split(',')} if a.gate_phases else None)
    report = dict(split=a.split, seeds=[seeds[0], seeds[-1]], n=len(seeds), base=a.base,
                  randomized=not a.nominal_physics, time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), results={})
    out = Path(a.out); out = out if out.is_absolute() else ROOT/out
    out.mkdir(parents=True, exist_ok=True)
    (out/f'episodes_{a.split}.jsonl').unlink(missing_ok=True)   # a rerun replaces, never duplicates, rows
    for name in a.policies:
        model = None if name in ('base', 'zero') else load(name if Path(name).is_absolute() else ROOT/name)
        rows = []
        for s in seeds:
            rows.append(run_episode(env, model, s, zero=(model is None)))
        sm = summarize(rows); sm['by_source_position'] = bins(rows)
        sm['collision_or_knock_rate'] = sum(r['knocked'] for r in rows)/len(rows)
        sm['cube_lost_rate'] = sum(r['lost'] for r in rows)/len(rows)
        label = name if model is None else Path(name).parent.name + '/' + Path(name).stem
        report['results'][label] = sm
        with (out/f'episodes_{a.split}.jsonl').open('a', encoding='utf8') as f:
            for r in rows:
                f.write(json.dumps(dict(policy=label, **r)) + '\n')
        print(label, {k: sm[k] for k in ('success_rate', 'drop_rate', 'knock_rate', 'cube_lost_rate', 'mean_time_success_s', 'smooth_dadt')}, flush=True)
    if 'base' in report['results'] and 'zero' in report['results']:
        report['zero_residual_equals_base'] = report['results']['base']['success_rate'] == report['results']['zero']['success_rate'] \
            and abs(report['results']['base']['mean_return'] - report['results']['zero']['mean_return']) < 1e-6
    write_json(out/f'eval_{a.split}{"_nominal" if a.nominal_physics else ""}.json', report)
    return 0


if __name__ == '__main__':
    main()
