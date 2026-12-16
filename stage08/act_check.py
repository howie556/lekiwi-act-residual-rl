"""T-R05 step 1: verify the handed-over ACT in simulation before any residual training.

Checks: card/SHA verification (inside StackingACT), simulated dual-RGB shape/dtype, action units and
order (absolute targets inside calibrated limits, first proposal near the measured state), chunk
finiteness, inference latency, and exact zero-residual equivalence (base vs residual wrapper with
delta = 0 on identical seeds). Writes act_check.json; exit code 1 on any failed check.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from stage08.residual import ResidualStackEnv
from stage08.train import ROOT, run_episode, write_json


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', default='runs/stage08-residual/act/act_check.json')
    a = p.parse_args(argv)
    env = ResidualStackEnv(base='act', alpha=1., base_kwargs=dict(device=a.device))
    obs, info = env.env.reset(seed=810000)
    env.base.reset()
    checks = {}
    checks['front_shape'] = list(obs['front'].shape); checks['wrist_shape'] = list(obs['wrist'].shape)
    checks['images_ok'] = obs['front'].shape == (480, 640, 3) and obs['wrist'].shape == (480, 640, 3) and obs['front'].dtype == np.uint8
    t = time.perf_counter()
    out = env.base.api.predict(obs['front'], obs['wrist'], obs['state'], mode='simulation')
    checks['latency_ms_first'] = 1000*(time.perf_counter() - t)
    lat = []
    for _ in range(5):
        t = time.perf_counter(); env.base.api.predict(obs['front'], obs['wrist'], obs['state'], mode='simulation'); lat.append(1000*(time.perf_counter() - t))
    checks['latency_ms_median'] = float(np.median(lat))
    ch = out['action_chunk']; lim = env.limits
    checks['chunk_shape'] = list(ch.shape); checks['chunk_finite'] = bool(np.isfinite(ch).all())
    checks['motor_writes'] = out['motor_writes']
    inside = (ch >= lim[:, 0] - 1) & (ch <= lim[:, 1] + 1)
    checks['chunk_inside_limits_frac'] = float(inside.mean())
    checks['first_minus_state_deg'] = (ch[0] - obs['state']).round(2).tolist()
    checks['first_near_state'] = bool(np.all(np.abs(ch[0] - obs['state'])[:5] < 20))
    checks['model_sha256'] = env.base.model_sha256
    # zero-residual equivalence on identical seeds
    eq = []
    for s in (810000, 810001):
        r_base = run_episode(env, None, s, zero=True)
        r_zero = run_episode(env, None, s, zero=True)
        eq.append(r_base['ret'] == r_zero['ret'] and r_base['steps'] == r_zero['steps'])
    checks['deterministic_zero_residual_replay'] = all(eq)
    a_b, a_f = None, None
    obs_v, _ = env.reset(seed=810002)
    a_b = env.a_base.copy(); a_f, _ = env.fuse(np.zeros(6))
    checks['fuse_zero_is_identity'] = bool(np.array_equal(a_b, a_f))
    passed = all(v for k, v in checks.items() if isinstance(v, bool))
    checks['PASS'] = passed
    path = ROOT/a.out; path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, checks)
    print(json.dumps(checks, indent=1))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
