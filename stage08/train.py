"""T-R05: Residual PPO / SAC training with checkpoints, resume and validation-based model selection.

  python -m stage08.train --algo ppo --base mock_act --seed 0 --steps 60000 --out runs/stage08-residual/mock/ppo-s0
Resume is automatic: rerunning the same command continues from <out>/checkpoints/latest.
Selection uses ONLY the development seeds (DEV_SEEDS); the independent test seeds live in evaluate.py
and are never touched here. Training stops at the step budget or after `--patience` evaluations
without a development improvement (no blind step increase).
"""
import argparse
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from stage08.residual import ResidualStackEnv

ROOT = Path(__file__).resolve().parents[1]
DEV_SEEDS = list(range(810000, 810030))            # development / model selection
TRAIN_SEED_BASE = 811000                           # per-env episode seeds come from SB3 seeding


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def write_json(path, obj):
    path = Path(path); tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding='utf8')
    os.replace(tmp, path)


def run_episode(env, policy=None, seed=0, deterministic=True, zero=False):
    """One episode; policy None/zero -> zero residual (exact base). Returns metrics dict."""
    obs, info = env.reset(seed=seed)
    total, acts, deltas, done, act_n = 0., [], [], False, 0
    ever = dict.fromkeys(('grasp', 'lifted', 'placed', 'released', 'retreated'), False)
    while not done:
        if zero or policy is None:
            delta = np.zeros(6, np.float32)
        else:
            delta, _ = policy.predict(obs, deterministic=deterministic)
        obs, r, term, trunc, info = env.step(delta)
        total += r; acts.append(info['a_final']); deltas.append(info['delta']); done = term or trunc; act_n += bool(info.get('rl_active', False))
        for k in ever: ever[k] |= bool(info['phase'][k])
    ph = info['phase']; a = np.array(acts)
    return dict(seed=seed, success=bool(ph['success']), steps=int(info['steps']), time_s=info['steps']/30,
                drop=bool(ph['drop']), knocked=bool(ph['target_knocked']), lost=bool(ph['cube_lost']),
                stack_xy_err_mm=1000*ph['stack_xy_err_m'], yaw_err_deg=ph['yaw_err_deg'], target_shift_mm=1000*ph['target_shift_m'],
                reached=dict(grasp=bool(ph['grasp'] or ph['lifted'] or ph['placed']), placed=bool(ph['placed'])), stages=ever,
                smooth_dadt=float(np.mean(np.abs(np.diff(a, axis=0)))) if len(a) > 1 else 0.,
                smooth_jerk=float(np.mean(np.abs(np.diff(a, 2, axis=0)))) if len(a) > 2 else 0.,
                residual_rms=float(np.sqrt(np.mean(np.array(deltas)**2))), ret=float(total), rl_active_frac=act_n/max(1, len(acts)),
                source_xy=info['privileged']['source'][:2].tolist() if 'privileged' in info else None)


def summarize(rows):
    k = len(rows)
    st = {f'stage_{s}': sum(r['stages'][s] for r in rows)/k for s in ('grasp', 'lifted', 'placed', 'released', 'retreated')} if rows and 'stages' in rows[0] else {}
    return dict(**st, episodes=k, success_rate=sum(r['success'] for r in rows)/k,
                drop_rate=sum(r['drop'] for r in rows)/k, knock_rate=sum(r['knocked'] for r in rows)/k,
                mean_return=float(np.mean([r['ret'] for r in rows])),
                mean_time_success_s=float(np.mean([r['time_s'] for r in rows if r['success']])) if any(r['success'] for r in rows) else None,
                stack_xy_err_mm_success=float(np.median([r['stack_xy_err_mm'] for r in rows if r['success']])) if any(r['success'] for r in rows) else None,
                smooth_dadt=float(np.mean([r['smooth_dadt'] for r in rows])), residual_rms=float(np.mean([r['residual_rms'] for r in rows])),
                rl_active_frac=float(np.mean([r.get('rl_active_frac', 0.) for r in rows])))


class Trainer(BaseCallback):
    """Alpha ramp, periodic checkpoints (model+optimizer, SAC replay, RNG), dev evaluation, early stop."""

    def __init__(self, a, out, eval_env):
        super().__init__()
        self.a, self.out, self.eval_env = a, out, eval_env
        self.ck = out/'checkpoints'; self.ck.mkdir(parents=True, exist_ok=True)
        st = json.loads((out/'progress.json').read_text()) if (out/'progress.json').exists() else {}
        self.best = st.get('best_success', -1.); self.best_ret = st.get('best_return', -1e9)
        self.since = st.get('evals_since_best', 0); self.last_eval = st.get('last_eval_step', 0)
        self.last_ck = st.get('last_checkpoint_step', 0)

    def _alpha(self):
        return min(1., self.num_timesteps/max(1, self.a.alpha_ramp))*self.a.alpha_max

    def _on_step(self):
        al = self._alpha()
        pg = max(.1, self.a.pregrasp_p*(1 - self.num_timesteps/(.6*self.a.steps))) if self.a.pregrasp_p > 0 else 0.
        cfg = dict(alpha=al, pregrasp_p=pg, cart_scale=self.a.cart_scale, gate_phases=({int(x) for x in self.a.gate_phases.split(',')} if self.a.gate_phases else None),
                   scene_bank_p=self.a.scene_bank_p, phase_reward=self.a.phase_reward, phase_bounds=self.a.phase_bounds, place_shaping=self.a.place_shaping, obs_v2=self.a.obs_v2,
                   carry_start_p=max(0., self.a.carry_start_p*(1 - self.num_timesteps/(.8*self.a.steps))))   # decays to 0 by 80 % of training
        if hasattr(self.training_env, 'envs'):
            for e in self.training_env.envs:
                e.unwrapped.configure(**cfg)
        elif self.num_timesteps - getattr(self, '_last_cfg', -10**9) >= 256:   # subprocess envs: push config every 256 steps
            self.training_env.env_method('configure', **cfg); self._last_cfg = self.num_timesteps
        if self.num_timesteps - self.last_ck >= self.a.checkpoint_every:
            self.save_checkpoint()
        if self.num_timesteps - self.last_eval >= self.a.eval_every:
            return self.evaluate()
        return True

    def save_checkpoint(self):
        self.model.save(self.ck/'latest.zip')                         # includes optimizer state
        if isinstance(self.model, SAC):
            self.model.save_replay_buffer(self.ck/'replay.pkl')
        torch.save(dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate()), self.ck/'rng.pt')
        self.last_ck = self.num_timesteps
        self.persist(checkpoint=True)

    def evaluate(self):
        self.last_eval = self.num_timesteps
        env = self.eval_env.unwrapped; env.alpha = self._alpha(); env.cart_scale = self.a.cart_scale; env.phase_bounds = self.a.phase_bounds; env.carry_start_p = 0.; env.obs_v2 = self.a.obs_v2; env.gate_phases = ({int(x) for x in self.a.gate_phases.split(',')} if self.a.gate_phases else None)
        rows = [run_episode(env, self.model, s) for s in DEV_SEEDS[:self.a.eval_episodes]]
        sm = summarize(rows); sm.update(step=self.num_timesteps, alpha=env.alpha, time=now())
        with (self.out/'eval_dev.jsonl').open('a', encoding='utf8') as f:
            f.write(json.dumps(sm) + '\n')
        better = sm['success_rate'] > self.best + 1e-9 or (abs(sm['success_rate'] - self.best) < 1e-9 and sm['mean_return'] > self.best_ret)
        if better:
            self.best, self.best_ret, self.since = sm['success_rate'], sm['mean_return'], 0
            self.model.save(self.out/'best.zip')
            write_json(self.out/'best.json', sm)
        else:
            self.since += 1
        print(now(), 'eval', sm, flush=True)
        self.save_checkpoint()
        if self.since >= self.a.patience and self.num_timesteps >= self.a.min_steps:
            print(now(), f'early stop: {self.since} evaluations without dev improvement', flush=True)
            self.persist(stopped='early_stop')
            return False
        return True

    def persist(self, **extra):
        doc = dict(step=self.num_timesteps, best_success=self.best, best_return=self.best_ret,
                   evals_since_best=self.since, last_eval_step=self.last_eval, last_checkpoint_step=self.last_ck,
                   alpha=self._alpha(), updated=now(), args=vars(self.a))
        doc.update(extra)
        write_json(self.out/'progress.json', doc)


def make_env(a, seed):
    def f():
        import torch as _t; _t.set_num_threads(max(1, a.threads))
        e = ResidualStackEnv(base=a.base, alpha=0., residual_penalty=a.residual_penalty,
                             base_kwargs=dict(device=a.device, **({'query_every': a.query_every} if a.base == 'act_v3' else {})) if a.base.startswith('act') else None,
                             mode=a.residual_mode)
        e = Monitor(e)
        e.reset(seed=seed)
        return e
    return f


def build(a, env):
    if a.algo == 'ppo':
        return PPO('MlpPolicy', env, n_steps=a.n_steps, batch_size=a.batch_size, learning_rate=3e-4, gamma=.99,
                   gae_lambda=.95, ent_coef=0., clip_range=.2, seed=a.seed, device=a.device_rl, verbose=0,
                   policy_kwargs=dict(net_arch=[128, 128], log_std_init=a.log_std_init))
    return SAC('MlpPolicy', env, buffer_size=200_000, learning_starts=a.learning_starts, batch_size=a.batch_size,
               learning_rate=3e-4, gamma=.99, tau=.005, train_freq=1, gradient_steps=1, ent_coef='auto',
               target_entropy=-6., seed=a.seed, device=a.device_rl, verbose=0, policy_kwargs=dict(net_arch=[256, 256]))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--algo', choices=['ppo', 'sac'], required=True)
    p.add_argument('--base', default='mock_act')
    p.add_argument('--residual-mode', default='joint', choices=['joint', 'cart'])
    p.add_argument('--cart-scale', type=float, default=1.); p.add_argument('--gate-phases', default='', help='comma list of base phases where the residual is active'); p.add_argument('--scene-bank-p', type=float, default=0.); p.add_argument('--phase-reward', type=float, default=0.); p.add_argument('--log-std-init', type=float, default=-1.5)
    p.add_argument('--query-every', type=int, default=15, help='ACT V3 re-query stride (n_action_steps=15)')
    p.add_argument('--pregrasp-p', type=float, default=0., help='curriculum start prob, decays to 0.1 by 60%% of steps')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=60_000)
    p.add_argument('--min-steps', type=int, default=20_000)
    p.add_argument('--out', required=True)
    p.add_argument('--n-envs', type=int, default=4); p.add_argument('--subproc', action='store_true'); p.add_argument('--phase-bounds', action='store_true'); p.add_argument('--carry-start-p', type=float, default=0.); p.add_argument('--place-shaping', type=float, default=0.); p.add_argument('--obs-v2', action='store_true')
    p.add_argument('--n-steps', type=int, default=512)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--learning-starts', type=int, default=2_000)
    p.add_argument('--alpha-ramp', type=int, default=15_000)
    p.add_argument('--alpha-max', type=float, default=1.)
    p.add_argument('--residual-penalty', type=float, default=.05)
    p.add_argument('--eval-every', type=int, default=10_000)
    p.add_argument('--eval-episodes', type=int, default=20)
    p.add_argument('--checkpoint-every', type=int, default=5_000)
    p.add_argument('--patience', type=int, default=4)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--device', default='cpu', help='ACT inference device')
    p.add_argument('--device-rl', default='cpu', help='RL MLP device (CPU measured faster for small MLPs)')
    a = p.parse_args(argv)
    out = (ROOT/a.out) if not Path(a.out).is_absolute() else Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'done.json').exists():
        print('already done', out); return 0
    torch.set_num_threads(a.threads)                 # leave CPU for ACT data loading
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    fns = [make_env(a, TRAIN_SEED_BASE + 100*a.seed + i) for i in range(a.n_envs)]
    env = SubprocVecEnv(fns, start_method='spawn') if a.subproc else DummyVecEnv(fns)
    eval_env = ResidualStackEnv(base=a.base, alpha=0., residual_penalty=a.residual_penalty,
                                base_kwargs=dict(device=a.device, **({'query_every': a.query_every} if a.base == 'act_v3' else {})) if a.base.startswith('act') else None,
                             mode=a.residual_mode)
    latest = out/'checkpoints'/'latest.zip'
    if latest.exists():
        Algo = PPO if a.algo == 'ppo' else SAC
        model = Algo.load(latest, env=env, device=a.device_rl)
        if a.algo == 'sac' and (out/'checkpoints'/'replay.pkl').exists():
            model.load_replay_buffer(out/'checkpoints'/'replay.pkl')
        rng = out/'checkpoints'/'rng.pt'
        if rng.exists():
            s = torch.load(rng, weights_only=False)
            torch.set_rng_state(s['torch']); np.random.set_state(s['numpy']); random.setstate(s['python'])
        print(now(), 'resumed at', model.num_timesteps, flush=True)
    else:
        model = build(a, env)
    cb = Trainer(a, out, eval_env)
    remaining = a.steps - model.num_timesteps
    write_json(out/'run.json', dict(args=vars(a), pid=os.getpid(), started=now(), resumed_from=int(model.num_timesteps),
                                    dev_seeds=[DEV_SEEDS[0], DEV_SEEDS[a.eval_episodes-1]], python=sys.version))
    if remaining > 0:
        model.learn(remaining, callback=cb, reset_num_timesteps=False, progress_bar=False)
        if cb.last_eval < model.num_timesteps:
            cb.evaluate()
    cb.save_checkpoint()
    write_json(out/'done.json', dict(time=now(), steps=int(model.num_timesteps), best_success=cb.best, best_return=cb.best_ret))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (Exception, KeyboardInterrupt):
        if len(sys.argv) > 1 and '--out' in sys.argv:
            o = Path(sys.argv[sys.argv.index('--out') + 1]); o = o if o.is_absolute() else ROOT/o
            o.mkdir(parents=True, exist_ok=True)
            write_json(o/'last_error.json', dict(time=now(), error=traceback.format_exc()))
        raise
