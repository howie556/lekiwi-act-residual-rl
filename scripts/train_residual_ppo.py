"""Train the selective wrist residual (the released residual_ppo_C.zip) on its one-step surrogate.

Portable version of the original training script: same environment, hyper-parameters and seed,
but without the workspace-specific resource guards. CPU only, takes a few minutes.

The surrogate: the IK place/grasp target is off by an unknown 2-D error d (uniform +-22 mm).
The policy sees the wrist-camera ArUco offset (a fixed linear map M of d plus pixel noise) and outputs
a bounded correction (<= 20 mm). The IK gain is randomised in 0.68..1.06 and execution noise is added.
No task labels or expert actions are used. Selection uses a fixed synthetic dev set, never the test scenes.

Usage: python scripts/train_residual_ppo.py --out outputs/residual_ppo
"""
import argparse, json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv

M = np.array([[.0068, -.0003], [-.003, -.0094]])  # wrist-camera offset per mm of target error (fitted on real wrist frames)


class Align(gym.Env):
    action_space = gym.spaces.Box(-1., 1., shape=(2,), dtype=np.float32)
    observation_space = gym.spaces.Box(-5., 5., shape=(2,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed); r = self.np_random
        self.d = r.uniform(-22., 22., size=2)
        self.obs = (10 * (M @ self.d + r.normal(0, [.005, .003]))).astype('f')
        return self.obs, {}

    def step(self, a):
        r = self.np_random
        e = self.d + r.uniform(.68, 1.06) * 20 * a + r.normal(0, 1.6, 2)
        reward = (self.d @ self.d - e @ e) / 200. - .10 * (a @ a)
        return self.obs, float(reward), True, False, {}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='outputs/residual_ppo'); ap.add_argument('--seed', type=int, default=161216)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1); set_random_seed(a.seed, using_cuda=False)
    args = dict(seed=a.seed, device='cpu', learning_rate=.002, n_steps=128, batch_size=128, n_epochs=6, gamma=0., ent_coef=.0001,
                policy_kwargs=dict(net_arch=[32, 32], log_std_init=-.6))
    env = DummyVecEnv([Align for _ in range(4)]); model = PPO('MlpPolicy', env, **args)
    rng = np.random.default_rng(a.seed + 1)
    x = rng.uniform(-22, 22, (4096, 2)); x = x[(x[:, 0] < -6) | (abs(x[:, 1]) > 12)]
    y = 10 * (x @ M.T + rng.normal(0, [.005, .003], x.shape)); best, chosen = np.inf, None
    for step in range(8192, 32769, 8192):
        model.learn(8192, reset_num_timesteps=False)
        act = model.predict(y.astype('f'), deterministic=True)[0]
        err = np.linalg.norm(x + .87 * 20 * act, axis=1)
        rep = dict(step=step, before_mm=float(np.linalg.norm(x, axis=1).mean()), after_mm=float(err.mean())); print(rep, flush=True)
        model.save(out / f'policy_{step}.zip')
        if rep['after_mm'] < best: best, chosen = rep['after_mm'], step
    model = PPO.load(out / f'policy_{chosen}.zip'); model.save(out / 'best.zip')
    (out / 'best.json').write_text(json.dumps(dict(step=chosen, mean_mm=best, scope='synthetic wrist residual only'), indent=2))


if __name__ == '__main__':
    main()
