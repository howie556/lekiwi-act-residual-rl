"""T-R03: bounded residual on a frozen base policy, fused in recorder units.

    a_final = clip( a_base + alpha * B * delta_RL , calibrated joint limits )
      a_base  : frozen ACT (or mock/IK) absolute joint targets [deg x5, gripper %]
      delta_RL: actor output in [-1, 1]^6
      B       : per-joint residual bound in the same physical units
      alpha   : authority, ramped from 0 so training starts as the exact base policy
The environment then applies the recorder's slew limits and calibrated range (StackEnv.step).
Actor observation uses only real-obtainable signals (encoders, encoder FK, base action history,
front-camera cube estimates); simulator state is used only inside StackEnv's reward.
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import gymnasium as gym
import numpy as np
import os
from pathlib import Path

from stage08.policies import make_base
from stage08.stack_env import StackEnv, SOURCE, TARGET

BOUND = np.array([4., 4., 4., 4., 6., 15.])          # deg x5, gripper %
STATE_SCALE = np.array([60., 60., 60., 60., 90., 50.])
OBS_DIM = 52
# Cartesian residual (plan B): ee dx,dy,dz [m], wrist_flex, wrist_roll [deg], gripper [%]. Arm joints 0-3 follow the
# position offset through the damped pseudo-inverse of the NOMINAL encoder-FK Jacobian at the ACT target (deployable).
REAL_TRIAL_LOCK = (WS(r"multi_agent_robotics/stacking_20261215/REAL_TRIAL_LOCK.json"))


def wait_real_trial():
    """Shared resource lock with Antigravity: while REAL_TRIAL_LOCK.json exists (a real-robot trial is running) all Claude
    sim training/eval pauses at the next episode boundary, so CPU/GPU load cannot distort real inference timing."""
    import time
    while REAL_TRIAL_LOCK.exists() or real_trial_running():
        time.sleep(10)


_rt_cache = [0., False]


def real_trial_running():
    """Also detect Antigravity's real-robot deploy process directly (in case the lock file is not written). Cached 20 s."""
    import time
    if time.time() - _rt_cache[0] > 20:
        try:
            import psutil
            _rt_cache[1] = any('win_deploy_policy' in ' '.join(p.info['cmdline'] or []) for p in psutil.process_iter(['cmdline']))
        except Exception:
            _rt_cache[1] = False
        _rt_cache[0] = time.time()
    return _rt_cache[1]


HAND_OFF = np.array([-.0015, .0013, -.011])
CART_BOUND = np.array([.03, .03, .03, 8., 15., 25.])
# per-phase absolute cart bounds [dx, dy, dz (m), wrist pitch, roll (deg), grip (%)], used when phase_bounds is enabled.
# Sized from measured ACT(+assist) errors (2026-12-16): lower phase xy 20-40 mm / release height ~30 mm too high; release
# opens too early -> grip range must cover holding closed (ACT opens to ~30 %).
PHASE_BOUNDS = {1: np.array([.01, .01, .015, 4., 10., 15.]), 2: np.array([.01, .01, .01, 4., 10., 30.]),
                5: np.array([.03, .03, .05, 8., 15., 25.]), 6: np.array([.02, .02, .03, 6., 10., 40.])}


class ResidualStackEnv(gym.Env):
    def __init__(self, base='mock_act', alpha=1.0, residual_penalty=.05, env_kwargs=None, base_kwargs=None, mode='joint'):
        self.mode = mode
        kw = dict(env_kwargs or {})
        if base.startswith('act'):
            kw['render_images'] = True
        self.env = StackEnv(**kw)
        self.base_name = base
        self.base = make_base(base, **(base_kwargs or {}))
        self.alpha, self.residual_penalty = alpha, residual_penalty
        self.action_space = gym.spaces.Box(-1, 1, (6,), np.float32)
        self.wrist_sensor = os.environ.get('STAGE08_WRIST_SENSOR') == '1'
        # skill-target residual (Plan S2): the residual action (dx, dy) offsets the TARGET of the gated IK skill instead of the
        # joint command: grasp target in modes align/down, place target in p_align/p_down. Active only in those modes.
        self.skill_res = os.environ.get('STAGE08_SKILL_RES') == '1'
        self.skill_bound = float(os.environ.get('STAGE08_SKILL_BOUND', '0.02'))
        if self.wrist_sensor: self.obs_v2 = True   # sensor slots extend the v2 vector (also before the first configure())
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM + 3*self.wrist_sensor,), np.float32)
        self.limits = self.env.limits

    obs_v2 = False   # v2 residual obs: locked t=0 cube estimates, in-hand cube = ee, ee->locked-target xyz, stack height, phase one-hot

    def _vector_v2(self, obs):
        q, b = obs['state'], self.a_base; ee = np.asarray(obs['ee_fk'], float)
        if getattr(self, 'lock', None) is None:
            self.lock = (np.asarray(obs['source_est'], float).copy(), np.asarray(obs['target_est'], float).copy())
        s0, g0 = self.lock; edge = .03; ph = int(getattr(self.base, 'phase', 0))
        # in-hand cube centre = FK ee + frozen grasp offset (V8 rule: xy offset frozen at grasp, ~0; z = jaw geometry).
        # constant measured in sim over 619 held frames: [-1.5, 1.3, -11.0] mm, std 4-5 mm (no camera estimate of a lifted cube used)
        hand = ee + HAND_OFF if ph >= 3 else ee
        g = float(q[5]); held = float(ph >= 3 and 11. < g < 30.)          # held cube reads 16+-1 %, empty / slipped jaws 0-4 %
        if ph >= 3 and g < 30.:
            self.slip = self.slip or (g < 9. and getattr(self, 'was_held', False))
            self.was_held = self.was_held or held > 0
        held = held - float(self.slip)                                    # -1 = cube slipped out after a good grasp
        stack_top = np.r_[g0[:2], g0[2] + edge]
        oh = np.zeros(8); oh[ph % 8] = 1
        v = np.r_[q/STATE_SCALE, np.clip(obs['qvel']/100, -3, 3), b/STATE_SCALE, (b - q)/10, self.prev_delta,
                  ee*5, (s0[:3] - ee)*10, (stack_top - hand)*10, [(hand[2] - stack_top[2])*20, q[5]/50., float(obs['time_frac']), held], oh,
                  np.zeros(OBS_DIM - 6*5 - 3*3 - 4 - 8)]
        v = v[:OBS_DIM]
        if getattr(self, 'wrist_sensor', False):
            v = np.r_[v, self._wrist_rel(ph, held, ee)]
        return v.astype(np.float32)

    # wrist-camera target marker relative to the aligned-place image position, calibrated on real trial 12 (10 frames, stationary
    # target, ee moving): du = .0068*dx - .0003*dy, dv = -.0030*dx - .0094*dy per mm of (held cube - target); residual std .005/.002.
    # Real: target marker hidden under the held cube when near alignment (visible only when ee >= ~7 mm short toward the base).
    # Deploy equivalent: target marker (size < .17, v < .6) uv - (.527, .334). The simulator state is used only to SYNTHESISE this
    # real-available measurement (same quantity, real-fitted noise / occlusion), never as a direct actor input.
    WR_M = np.array([[.0068, -.0003], [-.0030, -.0094]])
    def _wrist_rel(self, ph, held, ee):
        if ph <= 2 and ee[2] < .10:
            # grasp stage: source marker vs the operator-demo centred reference (u along the jaw axis, ~33 mm per unit;
            # v along the perpendicular, ~37.5 mm per unit - the scales of the real grasp servo). Deploy equivalent:
            # (u - u_ref(z), v - v_ref(z)) of the tracked source marker.
            m = self.env.fk_data.site_xmat[self.env.site].reshape(3, 3)[:2, 1] if hasattr(self.env, 'fk_data') else np.array([0., 1.])
            ax = m/np.linalg.norm(m); perp = np.array([-ax[1], ax[0]])
            d = (ee[:2] - self.env.data.xpos[self.env.box_body[SOURCE]][:2])*1000
            if np.random.random() > .9: return np.zeros(3)
            return np.r_[np.array([ax @ d/33., -(perp @ d)/37.5]) + np.random.normal(0, .01, 2), 1.]
        if ph < 4 or held <= 0 or ee[2] > .09:
            return np.zeros(3)
        d = (self.env.data.xpos[self.env.box_body[SOURCE]][:2] - self.env.data.xpos[self.env.box_body[TARGET]][:2])*1000
        if not (d[0] < -6. or abs(d[1]) > 12.) or np.random.random() > .8:
            return np.zeros(3)
        duv = self.WR_M @ d + np.random.normal(0, [.005, .003])
        return np.r_[duv*5, 1.]

    def _vector(self, obs):
        if self.obs_v2:
            return self._vector_v2(obs)
        q, b = obs['state'], self.a_base
        s, g, ee = obs['source_est'], obs['target_est'], obs['ee_fk']
        v = np.r_[q/STATE_SCALE, np.clip(obs['qvel']/100, -3, 3), b/STATE_SCALE, (b - q)/10,
                  self.prev_delta, ee*5, s[:3]*5, s[3]/45, g[:3]*5, g[3]/45,
                  (s[:3] - ee)*10, (g[:3] - ee)*10, (g[:3] - s[:3])*10, obs['time_frac'],
                  float(self.base.phase)/7 if hasattr(self.base, 'phase') else 0.]
        return v.astype(np.float32)

    def configure(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)

    cart_scale = 1.   # bound multiplier for mode='cart' (train --cart-scale; recorded in run.json)
    pregrasp_p = 0.   # curriculum (training only): probability of starting at a pre-grasp hover; eval keeps 0

    scene_bank_p = 0.   # curriculum (training only): probability of a real-demo scene (runs/stage08-adapt/real_scene_bank.json)
    phase_reward = 0.   # segmented RL shaping weight: grasp-centring bonus at lift start, alignment bonus at release

    def _bank_scene(self, seed):
        import json
        from pathlib import Path
        from stage08.stack_env import SOURCE, TARGET
        if not hasattr(self, '_bank'):
            self._bank = json.loads((Path(__file__).resolve().parents[1]/'runs'/'stage08-adapt'/'real_scene_bank.json').read_text(encoding='utf8'))['scenes']
        r = np.random.default_rng(None if seed is None else seed + 11); b = self._bank[int(r.integers(len(self._bank)))]
        j = lambda xy: tuple(np.asarray(xy) + r.uniform(-.01, .01, 2))
        return dict(cube_xy={SOURCE: j(b['source']), TARGET: j(b['target'])},
                    cube_yaw={SOURCE: np.radians(b['source_yaw'] + r.uniform(-10, 10)), TARGET: np.radians(b['target_yaw'] + r.uniform(-10, 10))})

    def reset(self, seed=None, options=None):
        wait_real_trial()
        options = dict(options or {})
        if self.scene_bank_p > 0 and np.random.default_rng(None if seed is None else seed + 13).random() < self.scene_bank_p:
            options.update(self._bank_scene(seed))
        self.prev_base_phase = 0
        if self.pregrasp_p > 0 and np.random.default_rng(None if seed is None else seed + 7).random() < self.pregrasp_p:
            options['pregrasp'] = True
        if self.base_name.startswith('act'):
            self.env.render_images = True
        obs, info = self.env.reset(seed=seed, options=options)
        self.lock = (np.asarray(obs['source_est'], float).copy(), np.asarray(obs['target_est'], float).copy())   # t=0, both cubes on the table
        self.slip = False; self.was_held = False; self.g_nom = self.t_nom = self.prev_mode = None
        self.base.reset(np.random.default_rng(seed))
        if self.carry_start_p > 0 and self.base_name.startswith('act') and np.random.default_rng(None if seed is None else seed + 17).random() < self.carry_start_p:
            obs = self._carry_start(obs) or obs
        self.prev_delta = np.zeros(6)
        self.obs = obs
        self.a_base = self.base.act(obs, self.env)
        return self._vector(obs), info

    place_shaping = 0.     # dense potential shaping of in-hand cube -> target alignment in gated place/release phases
    phase_bounds = False   # per-phase bounds (PHASE_BOUNDS) instead of cart_scale*CART_BOUND
    carry_start_p = 0.     # curriculum (training only): start with the cube already carried to near the target
    def _carry_start(self, obs0):
        """Drive the scene with DemoExpertV8 (camera estimates only) until it has carried the cube to the target (its phase 5),
        then hand the arm to ACT in the corresponding observable phase. Training only; evaluation always starts normally."""
        from stage08.policies import DemoExpertV8
        ex = DemoExpertV8(); ex.reset(); env = self.env; env.render_images = False; obs = obs0
        cubes = np.r_[np.asarray(obs0['source_est'][:2], float), np.asarray(obs0['target_est'][:2], float)].astype(np.float32)
        yaw0 = float(obs0['source_est'][3]); tgt0 = np.asarray(obs0['target_est'][:2], float)
        for _ in range(700):
            q = ex.act(obs, env); obs, _, te, tr, info = env.step(q)
            if te or tr or info['phase'].get('drop'):
                env.render_images = True; return None
            if ex.phase >= 5:
                break
        else:
            env.render_images = True; return None
        env.render_images = True
        obs = dict(obs); obs['front'] = env.render_camera('pickup_front'); obs['wrist'] = env.render_camera(env.wrist_cam)
        b = self.base; b.cubes = cubes
        if hasattr(b, 'cube_yaw'):
            b.cube_yaw, b.assisted, b.mode = yaw0, 1, None; b.lifted_ok = True   # grasp-skill lift done -> place skill may trigger
        b.ph.phase, b.ph.src0, b.ph.tgt0, b.ph.grasp_z = 4, cubes[:2].astype(float), tgt0, .019; b.phase = 4
        return obs

    gate_phases = None   # staged residual: active only in these base phases (None = always); outside, a_final = a_base exactly

    SKILL_MODES = ('align', 'down', 'p_align', 'p_down')

    def _skill_apply(self, delta):
        b = self.base; m = getattr(b, 'mode', None); pm = getattr(self, 'prev_mode', None)
        if m == 'align' and pm != 'align': self.g_nom = np.asarray(b.gxy, float).copy()
        if m == 'p_align' and pm != 'p_align': self.t_nom = np.asarray(b.txy, float).copy()
        self.prev_mode = m
        hover = os.environ.get('STAGE08_SKILL_HOVER') == '1'   # S3: correct only while hovering; target frozen during the descent
        if int(os.environ.get('STAGE08_SKILL_DWELL', '0')) > 0 and m in ('align', 'p_align') and getattr(b, 'dw_n', 0) == 0:
            return False                                          # arm still travelling: the wrist reading means 'not arrived'
        if m in (('align',) if hover else ('align', 'down')) and getattr(self, 'g_nom', None) is not None:
            b.gxy = self.g_nom + self.skill_bound*delta[:2]; return True
        if m in (('p_align',) if hover else ('p_align', 'p_down')) and getattr(self, 't_nom', None) is not None:
            b.txy = self.t_nom + self.skill_bound*delta[:2]; return True
        return False

    def fuse(self, delta):
        delta = np.clip(np.asarray(delta, float), -1, 1)
        if self.skill_res:
            return np.asarray(self.a_base, float).copy(), delta
        if self.gate_phases is not None and getattr(self.base, 'phase', None) not in self.gate_phases:
            delta = np.zeros(6)
        if self.mode == 'cart':
            bound = PHASE_BOUNDS.get(getattr(self.base, 'phase', None), CART_BOUND) if self.phase_bounds else self.cart_scale*CART_BOUND
            return np.clip(self._cart(self.a_base, self.alpha*bound*delta), self.limits[:, 0], self.limits[:, 1]), delta
        return np.clip(self.a_base + self.alpha*BOUND*delta, self.limits[:, 0], self.limits[:, 1]), delta

    def _cart(self, q, d):
        q = np.asarray(q, float).copy()
        if np.any(d[:3]):
            p0 = self.env.fk(q); J = np.zeros((3, 4)); h = .5
            for i in range(4):
                qq = q.copy(); qq[i] += h; J[:, i] = (self.env.fk(qq) - p0)/h
            q[:4] += J.T @ np.linalg.solve(J @ J.T + 1e-6*np.eye(3), d[:3])
        q[3] += d[3]; q[4] += d[4]; q[5] += d[5]
        return q

    def step(self, delta):
        a_final, delta = self.fuse(delta)
        if self.base_name.startswith('act') and hasattr(self.base, 'query_every'):   # render only on frames where ACT re-queries
            self.env.render_images = self.base.chunk is None or self.base.k >= self.base.query_every
        obs, reward, term, trunc, info = self.env.step(a_final)
        active = True
        if self.skill_res:
            active = self._skill_apply(self.alpha*delta)
            if not active: delta = np.zeros(6)
        info['rl_active'] = bool(active and np.any(delta))
        pen = -self.residual_penalty*self.alpha*float(np.mean(delta[:2]**2 if self.skill_res else delta**2))
        info['reward_terms']['residual'] = pen
        bp = getattr(self.base, 'phase', 0)
        if self.phase_reward and bp != getattr(self, 'prev_base_phase', bp):   # sim-only reward terms (actor obs unchanged)
            pv, ph = info['privileged'], info['phase']
            if bp == 3 and ph.get('grasp'):
                pen += self.phase_reward*2*max(0., 1 - float(np.linalg.norm((pv['ee'] - pv['source'])[:2]))/.015)
            if bp == 6:
                pen += self.phase_reward*3*max(0., 1 - float(ph['stack_xy_err_m'])/.012)
        if self.place_shaping and self.gate_phases and bp in self.gate_phases and bp in (5, 6):   # dense sim-only shaping (actor obs unchanged)
            pv = info['privileged']; d = pv['source'] - pv['target']; err = float(np.linalg.norm(d[:2]))
            above = max(0., float(d[2]) - float(self.env.params.get('edge', .03)))
            pot = -(20.*err + 5.*above*(err < .012))
            if getattr(self, 'prev_pot', None) is not None and bp == self.prev_pot_phase:
                pen += self.place_shaping*(pot - self.prev_pot)
            if float(obs['state'][5]) > 25. and err > .012 and float(obs['state'][5]) > getattr(self, 'prev_grip', 0.) + .3:
                pen -= .05*self.place_shaping   # opening before the cube is over the target
            self.prev_pot, self.prev_pot_phase = pot, bp
        else:
            self.prev_pot = None
        self.prev_grip = float(obs['state'][5])
        self.prev_base_phase = bp
        info.update(a_base=self.a_base.copy(), a_final=a_final, delta=delta, alpha=self.alpha)
        self.prev_delta = delta
        self.obs = obs
        if not (term or trunc):
            self.a_base = self.base.act(obs, self.env)
        return self._vector(obs), reward + pen, term, trunc, info

    def close(self):
        self.env.close()
