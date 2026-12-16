"""Base policies that output absolute 6-D joint targets in recorder units (deg x5, gripper %).

* IKStackExpert  - traditional staged IK stacking baseline (T-R06) using only deployable signals:
                   encoder FK/IK on the nominal model and the front-camera cube estimates.
* MockACT        - IKStackExpert with imitation-style systematic errors; stands in for the frozen
                   ACT before Codex hands over weights (CPU smoke tests and pipeline validation only).
* FrozenACT      - Codex `StackingACT` (runs/act_stacking_20261215) queried on simulated dual RGB.
All share: reset(rng), act(obs, env) -> np.ndarray(6).
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import os, sys
from pathlib import Path

import numpy as np

ACT_DIR = (WS(r"runs/act_stacking_20261215"))
NOMINAL_EDGE = .030


class IKStackExpert:
    name = 'ik_baseline'
    ori_w = .04          # IK orientation weight (old behaviour); DemoExpertV5 uses position priority
    ik_err = 0.

    def __init__(self, speed=.006, hover=.07):
        self.speed, self.hover = speed, hover

    def reset(self, rng=None):
        self.phase, self.t, self.q, self.goal = 0, 0, None, None
        self.hand = np.zeros(2); self.frozen = None

    def _roll_for(self, env, q, cube_yaw):
        err = (cube_yaw - env.fk_yaw(q) + 45) % 90 - 45
        return q[4] + err

    def act(self, obs, env):
        q_meas = obs['state'].astype(float)
        if self.q is None:
            self.q = q_meas.copy(); self.goal = obs['ee_fk'].astype(float).copy()
        s, g = obs['source_est'].astype(float), obs['target_est'].astype(float)
        ee = obs['ee_fk'].astype(float)
        stack_z = g[2] + NOMINAL_EDGE
        P = self.phase
        if P >= 3:   # in-hand offset of the cube, from the latest camera estimate of the grasped cube
            self.hand = .8*getattr(self, 'hand', np.zeros(2)) + .2*np.clip(ee[:2] - s[:2], -.02, .02)
        place = g[:2] + getattr(self, 'hand', np.zeros(2))
        if P == 0:   want, grip, yaw = s[:3] + [0, 0, self.hover], 55., s[3]
        elif P == 1: want, grip, yaw = s[:3] + [0, 0, .002], 55., s[3]
        elif P == 2: want, grip, yaw = self.frozen, 0., None            # hold still while closing
        elif P == 3: want, grip, yaw = np.r_[ee[:2], .11], 0., None
        elif P == 4: want, grip, yaw = np.r_[place, stack_z + .045], 0., g[3]
        elif P == 5: want, grip, yaw = np.r_[place, stack_z + .004], 0., g[3]
        elif P == 6: want, grip, yaw = self.frozen, 45., None           # hold still while releasing
        else:        want, grip, yaw = np.r_[place, stack_z + .09], 45., None
        # Cartesian waypoint interpolation, then warm-started IK on nominal encoder FK
        d = want - self.goal
        speed = self.speed*(.4 if P in (1, 5) else 1.)
        self.goal = self.goal + d*min(1, speed/(np.linalg.norm(d) + 1e-9))
        q, err = env.ik(self.goal, self.q, ori_w=self.ori_w); self.ik_err = err
        if yaw is not None:
            q[4] = self._roll_for(env, q, yaw)
        q[5] = grip
        q = np.clip(q, env.limits[:, 0], env.limits[:, 1])
        self.q = q
        self.t += 1
        at = np.linalg.norm(ee - want) < .008 and np.linalg.norm(self.goal - want) < 1e-4
        still = np.max(np.abs(obs['qvel'][:5])) < 6                     # deg/s, encoder finite difference
        settled = abs(q_meas[5] - grip) < 3 or self.t > 30
        precise = P in (1, 5)
        done_move = (at and (still or not precise)) or self.t > 150
        if (P in (0, 1, 3, 4, 5) and done_move) or (P in (2, 6) and settled and self.t > 12):
            self.phase = min(P + 1, 7); self.t = 0
            self.frozen = self.goal.copy()
        return q


class MockACT(IKStackExpert):
    """Systematically imperfect base: per-episode joint bias, late gripper timing, action smoothing."""
    name = 'mock_act'

    def __init__(self, bias_deg=(2.5, 2.5, 2.0, 2.5, 4.0), smooth=.35, **kw):
        super().__init__(**kw)
        self.bias_scale, self.smooth = np.array(bias_deg), smooth

    def reset(self, rng=None):
        super().reset(rng)
        rng = rng or np.random.default_rng()
        self.bias = np.r_[rng.uniform(-1, 1, 5)*self.bias_scale, 0.]
        self.last = None

    def act(self, obs, env):
        q = super().act(obs, env) + self.bias
        self.last = q if self.last is None else self.smooth*self.last + (1 - self.smooth)*q
        return np.clip(self.last, env.limits[:, 0], env.limits[:, 1])


class FrozenACT:
    """Frozen Codex ACT. Receding horizon: chunk[0] at 30 Hz (schema.json), optional re-query stride."""
    name = 'act'

    def __init__(self, device='cpu', query_every=1, index=None):
        sys.path.insert(0, str(ACT_DIR))
        from ACT_INFERENCE_API import StackingACT   # verifies VERIFIED card + SHA256 of every file
        self.api = StackingACT(device, index or ready_index() or ACT_DIR/'ACT_BEST_CHECKPOINT.json')
        self.model_sha256 = self.api.id
        self.query_every = query_every

    def reset(self, rng=None):
        self.chunk, self.k, self.frame = None, 0, 0

    def act(self, obs, env):
        if self.chunk is None or self.k >= self.query_every:
            out = self.api.predict(obs['front'], obs['wrist'], obs['state'], mode='simulation', frame_index=self.frame)
            self.chunk, self.k = out['action_chunk'], 0
        a = np.asarray(self.chunk[self.k], float)
        self.k += 1; self.frame += 1
        return np.clip(a, env.limits[:, 0], env.limits[:, 1])


SHARED = (WS(r"multi_agent_robotics/stacking_20261215"))


def ready_index():
    """ACT_READY.index (Codex v2+) overrides the v1 entry point once ACT_READY.ready is true."""
    import json
    f = SHARED/'ACT_READY.json'
    r = json.loads(f.read_text(encoding='utf-8-sig')) if f.exists() else {}
    return r.get('index') if r.get('ready') is True and r.get('index') else None


def act_handover_status():
    """Codex handover contract (TONIGHT_ACT_PPO.md / PARALLEL_PLAN.md): ACT_FEASIBILITY.passed,
    ACT_READY.ready, complete.json, VERIFIED ACT_BEST_CHECKPOINT.json with SHA256 index.
    failed=True means Codex's own screening rejected the model: RL must not start."""
    import json
    rd = lambda p: json.loads(p.read_text(encoding='utf-8-sig')) if p.exists() else None
    feas = rd(SHARED/'ACT_FEASIBILITY.json')
    if feas is not None and feas.get('passed') is False and 'episodes' in feas:
        return dict(ready=False, failed=True, reason='ACT_FEASIBILITY.passed=false', next=feas.get('next'))
    ready = rd(SHARED/'ACT_READY.json') or {}
    if feas and feas.get('passed') is True and ready_index():
        return dict(ready=True, checkpoint=ready_index(), sha256=str(ready.get('sha256') or ready.get('model_sha256')),
                    feasibility=str(SHARED/'ACT_FEASIBILITY.json'), index=ready_index())
    card = rd(ACT_DIR/'ACT_BEST_CHECKPOINT.json')
    if card is None:
        return dict(ready=False, reason='ACT_BEST_CHECKPOINT.json missing')
    if card.get('status') != 'VERIFIED':
        return dict(ready=False, reason=f"checkpoint status={card.get('status')}")
    ready = rd(SHARED/'ACT_READY.json') or {}
    if not (feas and feas.get('passed') is True):
        return dict(ready=False, reason='ACT_FEASIBILITY.passed not true yet')
    if not (ready.get('ready') is True or str(ready.get('status', '')).upper() == 'READY'):
        return dict(ready=False, reason='ACT_READY.ready not true yet')
    if not (ACT_DIR/'complete.json').exists():
        return dict(ready=False, reason='complete.json missing')
    return dict(ready=True, checkpoint=card.get('checkpoint'), sha256=card['sha256'].get(card['checkpoint'] + '/model.safetensors'),
                feasibility=str(SHARED/'ACT_FEASIBILITY.json'))


V3_DIR = (WS(r"runs/act_stacking_v3_joint"))
V3_FROZEN = Path(__file__).resolve().parents[1]/'runs'/'stage08-residual'/'act_v3'/'FROZEN_ACT_V3.json'


class FrozenACTV3:
    """Antigravity ACT V3 (real 41 + sim 37 demos), checkpoint 003000, frozen by SHA256 (FROZEN_ACT_V3.json).
    Preprocessing copied from its own evaluator (tools/v3_auto_pipeline.py): RGB 480x640 /255, ImageNet mean/std,
    state/action MEAN_STD with joint_train_stats.json; chunk of 50, executes n_action_steps=15 per query."""
    name = 'act_v3'

    def __init__(self, device='cuda', query_every=15):
        import json, hashlib, torch
        from lerobot.policies.act.modeling_act import ACTPolicy
        card = json.loads(V3_FROZEN.read_text(encoding='utf-8-sig'))
        for rel, h in card['sha256'].items():
            assert hashlib.sha256((V3_DIR/rel).read_bytes()).hexdigest() == h, 'V3 hash mismatch: ' + rel
        self.model_sha256 = card['sha256']['checkpoints/003000/model.safetensors']
        self.policy = ACTPolicy.from_pretrained(V3_DIR/'checkpoints'/'003000').to(device).eval()
        st = json.loads((V3_DIR/'joint_train_stats.json').read_text(encoding='utf-8'))
        t = lambda v: torch.tensor(v, device=device, dtype=torch.float32)
        self.sm, self.ss = t(st['observation.state']['mean']), t(st['observation.state']['std'])
        self.am, self.ast = t(st['action']['mean']), t(st['action']['std'])
        self.im, self.isd = t([0.485, 0.456, 0.406]).view(1, 3, 1, 1), t([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.device, self.query_every, self.torch = device, query_every, torch

    def reset(self, rng=None):
        self.chunk, self.k, self.hold = None, 0, 0

    def _predict(self, front, wrist, state):
        torch = self.torch
        with torch.inference_mode():
            img = lambda x: (torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1), np.float32)/255.).unsqueeze(0).to(self.device) - self.im)/self.isd
            s = (torch.as_tensor(state, device=self.device, dtype=torch.float32).unsqueeze(0) - self.sm)/self.ss
            c = self.policy.predict_action_chunk({'observation.state': s, 'observation.images.front': img(front),
                                                  'observation.images.wrist': img(wrist)})[0]
            return (c*self.ast + self.am).cpu().numpy()

    def act(self, obs, env):
        L = int(os.environ.get('STAGE08_ACT_LATENCY_STEPS', '0'))   # real CPU inference ~395 ms = 12 frames at 30 Hz
        if getattr(self, 'hold', 0) > 0:      # synchronous real loop: the arm keeps the last command while ACT computes
            self.hold -= 1; return self.last_a.copy()
        if self.chunk is None or self.k >= self.query_every:
            new = self._predict(obs['front'], obs['wrist'], obs['state'])
            if L and self.chunk is not None:
                self.chunk, self.k, self.hold = new, 0, L - 1; return self.last_a.copy()
            self.chunk, self.k = new, 0
        a = np.asarray(self.chunk[min(self.k, len(self.chunk) - 1)], float); self.k += 1
        self.last_a = np.clip(a, env.limits[:, 0], env.limits[:, 1]); return self.last_a.copy()


def make_base(name, **kw):
    return {'ik_baseline': IKStackExpert, 'mock_act': MockACT, 'act': FrozenACT, 'act_v3': FrozenACTV3, 'demo_expert': DemoExpert, 'demo_expert_v2': DemoExpertV2, 'act_ee': FrozenACTEE, 'demo_expert_v3': DemoExpertV3, 'demo_expert_v4': DemoExpertV4, 'demo_expert_v5': DemoExpertV5, 'demo_expert_v6': DemoExpertV6, 'demo_expert_v7': DemoExpertV7, 'demo_expert_v8': DemoExpertV8}[name](**kw)


class DemoExpert(IKStackExpert):
    """Sim-demo generator only (P2), NOT the frozen IK baseline: aims the grasp centre `jaw_bias` m toward the
    moving jaw, because the fixed-jaw pad's inner face sits only ~15 mm (= half a cube) from the grasp centre and
    a 1-2 mm estimate error makes the descending fixed jaw push the cube away (runs/stage08-adapt trace)."""
    name = 'demo_expert'

    def __init__(self, jaw_bias=.005, **kw):
        super().__init__(**kw); self.jaw_bias = jaw_bias

    def act(self, obs, env):
        if self.phase in (0, 1):
            env.fk(obs['state'].astype(float))
            x = env.fk_data.xmat[env.model.body('so101/gripper').id].reshape(3, 3)[:, 0]
            obs = dict(obs); s = obs['source_est'].astype(float).copy(); s[:2] -= self.jaw_bias*x[:2]/(np.linalg.norm(x[:2]) + 1e-9)
            obs['source_est'] = s
        return super().act(obs, env)


class DemoExpertV2(DemoExpert):
    """DemoExpert + release fix (replay/stage evidence: the released cube is dragged on retreat):
    open to `release_open` % and retreat straight up from the current ee xy before any lateral move."""
    name = 'demo_expert_v2'

    def __init__(self, release_open=60., **kw):
        super().__init__(**kw); self.release_open = release_open; self.up_xy = None

    def act(self, obs, env):
        q = super().act(obs, env)
        if self.phase == 6:
            q[5] = self.release_open
        if self.phase == 7:
            if self.up_xy is None:
                self.up_xy = obs['ee_fk'][:2].astype(float).copy()
            want = np.r_[self.up_xy, obs['ee_fk'][2] + .03]
            q2, _ = env.ik(want, obs['state'].astype(float)); q2[4] = obs['state'][4]; q2[5] = self.release_open
            q = np.clip(q2, env.limits[:, 0], env.limits[:, 1])
        else:
            self.up_xy = None
        return q


EE_DIR = (WS(r"runs/act_stacking_ee"))
EE_SHA = {'checkpoints/003000/model.safetensors': '5a06583e62b8daff33a6ef73f3a1860040c506c2a256e8989d2ee4cd1c9c861a',
          'checkpoints/003000/config.json': '78feb190cb306cdf9e2a91ef6914696b2cf7e1aaf661bafda55c4ae33b788d18',
          'ee_train_stats.json': '268dee30a7f2f0a93bbb094aeb0198f6c82c90093754596ed5f10b70be069d3d'}


class FrozenACTEE(FrozenACTV3):
    """Antigravity ACT-EE (plan C): same inputs as V3, outputs [x, y, z (sim world, nominal encoder FK), yaw_deg, grip %].
    Executed through nominal-FK IK (gripper down) + wrist roll from yaw (mod 90), so the joint command is deployable."""
    name = 'act_ee'

    def __init__(self, device='cuda', query_every=15):
        import json, hashlib, torch
        from lerobot.policies.act.modeling_act import ACTPolicy
        for rel, h in EE_SHA.items():
            assert hashlib.sha256((EE_DIR/rel).read_bytes()).hexdigest() == h, 'ACT-EE hash mismatch: ' + rel
        self.model_sha256 = EE_SHA['checkpoints/003000/model.safetensors']
        self.policy = ACTPolicy.from_pretrained(EE_DIR/'checkpoints'/'003000').to(device).eval()
        st = json.loads((EE_DIR/'ee_train_stats.json').read_text(encoding='utf-8'))
        t = lambda v: torch.tensor(v, device=device, dtype=torch.float32)
        self.sm, self.ss = t(st['observation.state']['mean']), t(st['observation.state']['std'])
        self.am, self.ast = t(st['action']['mean']), t(st['action']['std'])
        self.im, self.isd = t([0.485, 0.456, 0.406]).view(1, 3, 1, 1), t([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.device, self.query_every, self.torch = device, query_every, torch

    def act(self, obs, env):
        if self.chunk is None or self.k >= self.query_every:
            self.chunk, self.k = self._predict(obs['front'], obs['wrist'], obs['state']), 0
        x, y, z, yaw, grip = np.asarray(self.chunk[self.k], float); self.k += 1
        cur = obs['state'].astype(float)
        q, _ = env.ik(np.array([x, y, z]), cur)
        q[4] = q[4] + (yaw - env.fk_yaw(q) + 45) % 90 - 45
        q[5] = grip
        return np.clip(q, env.limits[:, 0], env.limits[:, 1])


class DemoExpertV3(DemoExpert):
    """DemoExpert with an orientation-preserving retreat (trace: the IK retreat re-orients the gripper to point
    straight down, swinging the jaw ~23 mm sideways in 5 steps and sweeping the released cube off the target).
    Phase 7 lifts the ee vertically via the position Jacobian of shoulder_lift/elbow/wrist_flex with the tool
    pitch (sum of the three flex angles) held constant; pan, roll and gripper opening are frozen."""
    name = 'demo_expert_v3'

    def __init__(self, rise=.004, **kw):
        super().__init__(**kw); self.rise = rise; self.hold = None

    def act(self, obs, env):
        q = super().act(obs, env)
        if self.phase != 7:
            self.hold = None
            return q
        cur = obs['state'].astype(float)
        if self.hold is None:
            self.hold = cur.copy(); self.hold[5] = max(cur[5], 40.); self.cmd = self.hold.copy()
        qc = self.cmd.copy(); p0 = env.fk(qc); J = np.zeros((3, 3)); h = .5
        for i, k in enumerate((1, 2, 3)):
            qq = qc.copy(); qq[k] += h; J[:2, i] = (env.fk(qq) - p0)[[0, 2]]/h
        J[2] = [1, 1, 1]                                   # tool pitch rate (deg/deg)
        dq = np.linalg.solve(J + 1e-6*np.eye(3), np.array([0., self.rise, 0.]))
        self.cmd[1:4] += dq; self.cmd[0], self.cmd[4], self.cmd[5] = self.hold[0], self.hold[4], self.hold[5]
        return np.clip(self.cmd, env.limits[:, 0], env.limits[:, 1])


class DemoExpertV4(DemoExpertV3):
    """Release/retreat variants for the realistic jaw ('jaw' factor): open to `open_pct`, wait `settle` steps with the
    arm still, then lift vertically (orientation held) at `rise` m/step."""
    name = 'demo_expert_v4'

    def __init__(self, open_pct=60., settle=15, rise=.002, **kw):   # T4 sim study: slow rise -> 0/8 drags (vs 2/8)
        super().__init__(rise=rise, **kw); self.open_pct, self.settle = open_pct, settle; self.wait = 0

    def act(self, obs, env):
        q = super().act(obs, env)
        if self.phase == 6:
            q[5] = self.open_pct
        if self.phase == 7:
            if self.wait < self.settle:
                self.wait += 1; self.cmd = self.hold.copy()
            self.cmd[5] = self.open_pct; q = np.clip(self.cmd, env.limits[:, 0], env.limits[:, 1])
        else:
            self.wait = 0
        return q


class DemoExpertV5(DemoExpertV4):
    """V4 + servo-sag compensation (full-sim diagnosis: servo bias + hard jaw -> 11/20 drops, either alone <=4).
    Integral feedback on measured encoders only (deployable): the shoulder_lift/elbow/wrist_flex command is offset
    by a slowly learned bias b so that the *measured* joints reach the intended pose, as the teleoperator does."""
    name = 'demo_expert_v5'

    def __init__(self, ki=.08, lag=4, bmax=3., grasp_dz=.006, open_grasp=55., speed=.002, settle_n=0, still_deg_s=10., tol=.003, wait_cap=60, ori_w=.04, ik_ok=1., **kw):
        super().__init__(speed=speed, **kw); self.ki, self.lag, self.bmax, self.grasp_dz, self.open_grasp = ki, lag, bmax, grasp_dz, open_grasp
        self.settle_n, self.still_deg_s, self.tol, self.wait_cap = settle_n, still_deg_s, tol, wait_cap
        self.ori_w, self.ik_ok = ori_w, ik_ok   # latency tolerance: be still settle_n frames before grip/release

    def reset(self, rng=None):
        super().reset(rng); self.b = np.zeros(6); self.hist = []; self.still_n = 0; self.wait_n = 0

    def act(self, obs, env):
        self.still_n = self.still_n + 1 if np.max(np.abs(obs['qvel'][:5])) < self.still_deg_s else 0
        p0 = self.phase
        if self.phase == 1 and self.grasp_dz:
            obs = dict(obs); s = obs['source_est'].astype(float).copy(); s[2] -= self.grasp_dz; obs['source_est'] = s
        qd = super().act(obs, env)
        if self.settle_n and p0 in (1, 5) and self.phase == p0 + 1 and self.t == 0:
            err = np.linalg.norm(obs['ee_fk'].astype(float) - self.goal)      # measured (lagging) ee vs commanded waypoint
            if (self.still_n < self.settle_n or err > self.tol) and self.wait_n < self.wait_cap:
                self.phase = p0; self.wait_n += 1                             # not converged yet: keep holding the waypoint
            else:
                self.wait_n = 0
        if self.phase in (0, 1): qd[5] = self.open_grasp
        self.hist.append(qd.copy())
        if len(self.hist) > self.lag:
            ref = self.hist[-1 - self.lag]; qm = obs['state'].astype(float)
            if np.max(np.abs(obs['qvel'][1:4])) < 15 and self.ik_err < self.ik_ok:     # no wind-up at the reach limit
                self.b[1:4] = np.clip(self.b[1:4] + self.ki*(ref[1:4] - qm[1:4]), -self.bmax, self.bmax)
            self.hist = self.hist[-self.lag - 1:]
        return np.clip(qd + self.b, env.limits[:, 0], env.limits[:, 1])


class DemoExpertV6(DemoExpertV5):
    """V5 + position-priority IK (ori_w .005: the tool may tilt at the reach limit instead of stalling 3 cm short and
    pushing far cubes away) + integrator anti-windup while the IK cannot reach (ik_err > 4 mm)."""
    name = 'demo_expert_v6'

    def __init__(self, ori_w=.005, ik_ok=.004, **kw):
        super().__init__(ori_w=ori_w, ik_ok=ik_ok, **kw)


V3R_DIR = (WS(r"runs/act_stacking_v3_retreat"))
V3R_SHA = {'checkpoints/001500/model.safetensors': '9f7e1d1f8eb92f108042d91e84438d5b91f55ee6be3d3bac304171fbc66c375f',
           'checkpoints/001500/config.json': 'ca422b86418d89fdbf7849c5d9cdcca6e9b7d80dc0bde7ff2564e73831762607',
           'joint_train_stats.json': '64608d70030e2708d7f1c0c4b212e6ac0c98a0eab3a1a8c155d250b121cd99fd'}


class FrozenACTV3Retreat(FrozenACTV3):
    """Antigravity V3-Retreat-001500 (warm start V3-003000; 41 real TRAIN + 19 T4 + 37 sim, release/retreat oversampled)."""
    name = 'act_v3_retreat'

    def __init__(self, device='cuda', query_every=15):
        import json, hashlib, torch
        from lerobot.policies.act.modeling_act import ACTPolicy
        for rel, h in V3R_SHA.items():
            assert hashlib.sha256((V3R_DIR/rel).read_bytes()).hexdigest() == h, 'V3-Retreat hash mismatch: ' + rel
        self.model_sha256 = V3R_SHA['checkpoints/001500/model.safetensors']
        self.policy = ACTPolicy.from_pretrained(V3R_DIR/'checkpoints'/'001500').to(device).eval()
        st = json.loads((V3R_DIR/'joint_train_stats.json').read_text(encoding='utf-8'))
        t = lambda v: torch.tensor(v, device=device, dtype=torch.float32)
        self.sm, self.ss = t(st['observation.state']['mean']), t(st['observation.state']['std'])
        self.am, self.ast = t(st['action']['mean']), t(st['action']['std'])
        self.im, self.isd = t([0.485, 0.456, 0.406]).view(1, 3, 1, 1), t([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.device, self.query_every, self.torch = device, query_every, torch


class DemoExpertV7(DemoExpertV6):
    """V6 + grip-closure completion (real trial 1, 2026-12-16: at 50 % speed the gripper was still at 16 % when the fixed
    30-frame timeout started the lift -> empty grasp). Phase 2 (and 6) now end only when the gripper command has reached
    its target AND the measured gripper has stopped moving (< .5 %/frame for `grip_still` frames), timeout `grip_cap`."""
    name = 'demo_expert_v7'

    def __init__(self, grip_still=6, grip_cap=120, **kw):
        super().__init__(**kw); self.grip_still, self.grip_cap = grip_still, grip_cap

    def reset(self, rng=None):
        super().reset(rng); self.g_hist = []; self.g_wait = 0

    def act(self, obs, env):
        p0 = self.phase; g = float(obs['state'][5]); self.g_hist = (self.g_hist + [g])[-self.grip_still - 1:]
        q = super().act(obs, env)
        if p0 in (2, 6) and self.phase == p0 + 1:
            stalled = len(self.g_hist) > self.grip_still and np.max(np.abs(np.diff(self.g_hist))) < .5
            reached = abs(self.prev_cmd_grip - (0. if p0 == 2 else self.open_pct)) < 1. if hasattr(self, 'prev_cmd_grip') else False
            if not (stalled and reached) and self.g_wait < self.grip_cap:
                self.phase = p0; self.g_wait += 1; q = self.prev_q.copy()
            else:
                self.g_wait = 0
        self.prev_cmd_grip = float(q[5]); self.prev_q = q.copy()
        return q


class DemoExpertV8(DemoExpertV7):
    """V7 + carried-cube fixes from real trial 2 (2026-12-16):
    - in-hand offset frozen when the grasp closes (estimate taken while the cube is still on the table); afterwards the
      camera estimate of the lifted cube is biased along the camera ray (real estimator assumes table height) and is ignored;
    - lift (phase 3) goes straight up from the grasp xy instead of following the lagging measured ee (real: drifted 12 cm)."""
    name = 'demo_expert_v8'

    def reset(self, rng=None):
        super().reset(rng); self.hand_frozen = None; self.grasp_xy = None

    def act(self, obs, env):
        ee = obs['ee_fk'].astype(float)
        if self.phase == 2:   # closing jaws centre the cube (sim true offset 1-5 mm): assume zero in-hand offset
            self.hand_frozen = np.zeros(2); self.grasp_xy = ee[:2].copy()
        if self.phase >= 3 and self.hand_frozen is not None:
            obs = dict(obs); s = obs['source_est'].astype(float).copy(); s[:2] = ee[:2] - self.hand_frozen; obs['source_est'] = s
            self.hand = self.hand_frozen.copy()
            if self.phase == 3:
                e2 = ee.copy(); e2[:2] = self.grasp_xy; obs['ee_fk'] = e2
        return super().act(obs, env)


class ObservablePhase:
    """Phase estimate for an ACT base from real-obtainable signals only (encoder FK ee, measured + commanded gripper,
    front-camera cube estimates taken while the cube is on the table). Same numbering as the experts:
    0 approach, 1 descend, 2 close, 3 lift, 4 travel, 5 lower, 6 open, 7 retreat."""

    def reset(self):
        self.phase, self.grasp_z, self.open_z, self.src0, self.tgt0, self.t = 0, None, None, None, None, 0

    def update(self, obs, cmd):
        ee = np.asarray(obs['ee_fk'], float); g_cmd = float(cmd[5]); self.t += 1
        if self.src0 is None or self.phase < 2:
            self.src0 = np.asarray(obs['source_est'][:2], float)
        if self.tgt0 is None or self.phase < 3:
            self.tgt0 = np.asarray(obs['target_est'][:2], float)
        p = self.phase
        if p == 0 and np.linalg.norm(ee[:2] - self.src0) < .03 and ee[2] < .07:
            p = 1
        if p <= 1 and g_cmd < 30:
            p, self.grasp_z = 2, ee[2]
        if p == 2 and ee[2] > self.grasp_z + .015:
            p = 3
        if p == 3 and ee[2] > self.grasp_z + .05:
            p = 4
        if p == 4 and np.linalg.norm(ee[:2] - self.tgt0) < .03:
            p = 5
        if p in (3, 4, 5) and g_cmd > 30:
            p, self.open_z = 6, ee[2]
        if p == 6 and ee[2] > self.open_z + .015:
            p = 7
        self.phase = p
        return p


class ACTCheckpoint(FrozenACTV3):
    """Any ACT checkpoint trained with stage08/train_act_selective.py (dir with checkpoints/<step>/ and joint_train_stats.json).
    Exposes `.phase` from ObservablePhase so the selective residual can gate on it."""
    name = 'act_ckpt'

    def __init__(self, path, step=None, device='cuda', query_every=None):
        import json, hashlib, os, torch
        from lerobot.policies.act.modeling_act import ACTPolicy
        query_every = query_every or int(os.environ.get('STAGE08_ACT_QUERY', '15'))
        path = Path(path); ck = path/'checkpoints'/(f'{step:06d}' if step else sorted(p.name for p in (path/'checkpoints').iterdir())[-1])
        self.ckpt = ck; self.model_sha256 = hashlib.sha256((ck/'model.safetensors').read_bytes()).hexdigest()
        from lerobot.policies.act.configuration_act import ACTConfig
        cfg = ACTConfig.from_pretrained(ck); cfg.device = device   # never touch CUDA from CPU workers
        self.policy = ACTPolicy.from_pretrained(ck, config=cfg).to(device).eval()
        st = json.loads((path/'joint_train_stats.json').read_text(encoding='utf-8'))
        t = lambda v: torch.tensor(v, device=device, dtype=torch.float32)
        self.sm, self.ss = t(st['observation.state']['mean']), t(st['observation.state']['std'])
        self.am, self.ast = t(st['action']['mean']), t(st['action']['std'])
        self.im, self.isd = t([0.485, 0.456, 0.406]).view(1, 3, 1, 1), t([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.device, self.query_every, self.torch = device, query_every, torch; self.q_carry = query_every
        self.ph = ObservablePhase(); self.phase = 0
        es = st.get('observation.environment_state')
        self.aux = (t(es['mean']), t(es['std'])) if es and 'observation.environment_state' in self.policy.config.input_features else None
        self.aux_relative = bool(es and es.get('relative'))
        self.cubes = None

    def reset(self, rng=None):
        super().reset(rng); self.ph.reset(); self.phase = 0; self.cubes = None

    def _predict(self, front, wrist, state):
        if self.aux is None:
            return super()._predict(front, wrist, state)
        torch = self.torch
        with torch.inference_mode():
            img = lambda x: (torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1), np.float32)/255.).unsqueeze(0).to(self.device) - self.im)/self.isd
            s = (torch.as_tensor(state, device=self.device, dtype=torch.float32).unsqueeze(0) - self.sm)/self.ss
            g = self.cubes - np.tile(self.ee_now, 2) if self.aux_relative else self.cubes   # goal locked at t=0; ee from encoder FK
            e = (torch.as_tensor(g, device=self.device, dtype=torch.float32).unsqueeze(0) - self.aux[0])/self.aux[1]
            c = self.policy.predict_action_chunk({'observation.state': s, 'observation.images.front': img(front), 'observation.images.wrist': img(wrist),
                                                  'observation.environment_state': e})[0]
            return (c*self.ast + self.am).cpu().numpy()

    def act(self, obs, env):
        self.ee_now = np.asarray(obs['ee_fk'][:2], np.float32)
        if self.cubes is None:   # front-camera cube xy, taken once at t=0 while both cubes are on the table (real: stage08/real_cube_pose.py)
            self.cubes = np.r_[np.asarray(obs['source_est'][:2], float), np.asarray(obs['target_est'][:2], float)].astype(np.float32)
        qp = int(os.environ.get('STAGE08_ACT_QUERY_PLACE', '0'))
        if qp:   # shorter closed-loop window while lowering/releasing
            want = qp if self.ph.phase in (5, 6) else self.q_carry
            if want != self.query_every:
                self.query_every = want; self.k = min(self.k, want)
        a = super().act(obs, env); self.phase = self.ph.update(obs, a); return a


def _act_v3r_phase(**kw):
    b = FrozenACTV3Retreat(**kw); b.ph = ObservablePhase(); b.phase = 0
    r0, a0 = b.reset, b.act
    def reset(rng=None):
        r0(rng); b.ph.reset(); b.phase = 0
    def act(obs, env):
        a = a0(obs, env); b.phase = b.ph.update(obs, a); return a
    b.reset, b.act = reset, act
    return b


_make_base0 = make_base


def make_base(name, **kw):
    if name.startswith('act_ckpt:'):
        path, _, step = name[9:].partition('@'); return ACTCheckpoint(path, int(step) if step else None, **kw)
    if name == 'act_v3_retreat':
        return _act_v3r_phase(**kw)
    return _make_base0(name, **kw)


PLACE_HAND_OFF = np.array([-.0015, .0013, -.011])   # in-hand cube centre - FK ee (sim-measured, std 4-5 mm)


class ACTGraspAssist(ACTCheckpoint):
    """ACT + gated IK grasp skill (all inputs real-obtainable). ACT drives everything; when ACT has centred the gripper over
    the camera's t=0 source estimate (< assist_r) but stalls (no closing, ee nearly still for `stall_n` frames) the skill
    takes over: descend to grasp height -> close until the gripper stalls (V7 rule) -> lift 5 cm -> hand back to ACT.
    Carry safety: until ACT reaches the target (phase 5) a re-opening gripper command is clamped closed."""
    name = 'act_grasp_assist'

    def __init__(self, path, step=None, assist_r=.012, stall_n=15, grasp_z=.019, **kw):
        super().__init__(path, step, **kw); self.assist_r, self.stall_n = assist_r, stall_n
        self.grasp_z = float(os.environ.get('STAGE08_GRASP_Z', grasp_z))   # real FK: 0.006 (operator shadow demos, median grasp FK z)

    def reset(self, rng=None):
        super().reset(rng); self.mode, self.n_stall, self.qa, self.goal, self.t_mode, self.g_hist, self.assisted, self.ee_hist = None, 0, None, None, 0, [], 0, []
        self.cube_yaw = None; self.roll_off = 0.; self.retries = 0; self.lifted_ok = False; self.dw_n = 0
        for k in ("w_last", "gxy0", "w_buf", "w_wait", "w_stage", "w_cycles", "txy0", "ps", "w_log", "p_log"): self.__dict__.pop(k, None)

    def _wrist_servo(self, obs, env, ee):
        """Real-only grasp wrist servo, MEASURE -> CORRECT -> SETTLE (trial 11: continuous roll servo overshot through the
        +-45 deg wrap because the image lags the command). Every cycle: average 5 marker detections, then one correction,
        then wait 20 frames. Roll first (marker angle -> 0, 80 % of the error, deadband 5 deg), then xy (u along the jaw axis,
        v perpendicular, 70 % of the estimated offset). References = operator shadow demos centred over the cube:
        u 0.637 @ FK 30-50 / v 0.374 @ 80-150, 0.437 @ 50-80, 0.525 @ 30-50 mm. Marker tracked; xy cap 40 mm, roll cap 60."""
        import cv2
        if not hasattr(self, '_det'):
            self._det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
        if self.mode != 'w_servo':
            return                                   # no correction during the descent (trial 9 swing)
        if not hasattr(self, 'gxy0'):
            self.gxy0 = self.gxy.copy(); self.w_buf, self.w_wait, self.w_stage, self.w_cycles = [], 0, 'roll', 0
        if self.w_wait > 0:
            self.w_wait -= 1; return
        img = np.asarray(obs['wrist']); c, ids, _ = self._det.detectMarkers(img)
        if ids is None:
            return
        h, w = img.shape[:2]; C = [cc.reshape(4, 2) for cc in c]
        ref = getattr(self, 'w_last', np.array([.62, .5]))
        k = min(C, key=lambda cc: np.linalg.norm(cc.mean(0)/np.array([w, h]) - ref)); uv = k.mean(0)/np.array([w, h])
        if hasattr(self, 'w_last') and np.linalg.norm(uv - ref) > .2:
            return                                   # jumped to the other cube
        self.w_last = uv; e_ = k[1] - k[0]; ang = (np.degrees(np.arctan2(e_[1], e_[0])) + 45) % 90 - 45
        self.w_buf.append((uv[0], uv[1], ang))
        if len(self.w_buf) < 5:
            return
        u, v = np.median([b[0] for b in self.w_buf]), np.median([b[1] for b in self.w_buf]); ang = float(np.median([b[2] for b in self.w_buf]))
        self.w_buf = []; self.w_cycles += 1
        u_ref = float(np.interp(ee[2], [.022, .04], [.658, .637])); v_ref = float(np.interp(ee[2], [.022, .04, .065, .10], [.67, .525, .437, .374]))
        eu, ev = u_ref - u, v - v_ref
        if self.w_stage == 'roll':
            if abs(ang) > 5 and self.w_cycles <= 4:
                self.roll_off = float(np.clip(getattr(self, 'roll_off', 0.) - .8*ang, -60, 60)); self.w_wait = 20
            else:
                self.w_stage, self.w_cycles = 'xy', 0
        else:
            if (abs(eu) < .012 and abs(ev) < .04) or self.w_cycles > 4:
                self.w_ok = 99                                   # done -> 'down'
            else:
                env.fk(np.asarray(obs['state'], float)); ax = env.fk_data.site_xmat[env.site].reshape(3, 3)[:2, 1]; ax = ax/np.linalg.norm(ax)
                perp = np.array([-ax[1], ax[0]])
                self.gxy = self.gxy + .7*(ax*eu/4.5 + perp*ev/3.2)
                d = self.gxy - self.gxy0; n = np.linalg.norm(d)
                if n > .04: self.gxy = self.gxy0 + d*.04/n
                self.w_wait = 20
        self.w_log = (round(float(u), 3), round(float(v), 3), round(ang, 1), np.round((self.gxy - self.gxy0)*1000, 1).tolist(), round(getattr(self, 'roll_off', 0.), 1), self.w_stage)

    def _target_angle(self, obs):
        import cv2
        if not hasattr(self, '_det'):
            self._det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
        img = np.asarray(obs['wrist']); h, w = img.shape[:2]
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        T = []
        for im in (g, cv2.createCLAHE(3., (8, 8)).apply(g)):     # CLAHE retry: trial 14 target marker washed out by glare
            c, ids, _ = self._det.detectMarkers(im)
            T = [] if ids is None else [cc.reshape(4, 2) for cc in c if .07 < np.linalg.norm(cc.reshape(4, 2)[1] - cc.reshape(4, 2)[0])/w < .17 and cc.reshape(4, 2).mean(0)[1]/h < .6]
            if T: break
        if not T:
            return None
        k = min(T, key=lambda cc: cc.mean(0)[1]); e_ = k[1] - k[0]
        return float((np.degrees(np.arctan2(e_[1], e_[0])) + 45) % 90 - 45)

    def _place_servo(self, obs, env):
        """Real-only place servo, CALIBRATED on real trial 12 (10 frames, stationary target, ee moving; fit residual std .005/.002):
        target-marker uv = M @ ee_xy_mm + b with M = [[.0068, -.0003], [-.0030, -.0094]]  (u ~ world x, v ~ world y: the old servo
        had the axes swapped -> trials 8 and 12 moved away from the target). Aligned image position from the operator demos
        (target - held marker at release, held marker at (.578, .551)): (.527, .334). Correction = 60 % of M^-1 (uv - ref) every
        15 frames (image lag). Target hidden: no blind motion; hidden after being within 8 mm = aligned (it disappears under the
        held cube). Total capped at 25 mm."""
        import cv2
        if not hasattr(self, '_det'):
            self._det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
        if not hasattr(self, 'p_wait'):
            self.p_wait, self.p_hidden, self.p_near, self.p_buf = 0, 0, False, []
        img = np.asarray(obs['wrist']); h, w = img.shape[:2]; c, ids, _ = self._det.detectMarkers(img)
        M = [] if ids is None else [(cc.reshape(4, 2).mean(0)/np.array([w, h]), np.linalg.norm(cc.reshape(4, 2)[1] - cc.reshape(4, 2)[0])/w) for cc in c]
        T = [m for m in M if m[1] < .17 and m[0][1] < .6]
        rel = None
        if not T:
            self.p_hidden += 1
            if self.p_near and self.p_hidden > 10: self.p_ok = 99
        else:
            self.p_hidden = 0; uv = min(T, key=lambda m: m[0][1])[0]; self.p_buf.append(uv)
            rel = (np.median(self.p_buf[-5:], 0) - np.array([.527, .334]))
            d_mm = np.linalg.solve(np.array([[.0068, -.0003], [-.0030, -.0094]]), rel)
            self.p_near = np.linalg.norm(d_mm) < 8.
            if self.p_near and len(self.p_buf) >= 5: self.p_ok = 99
            elif self.p_wait <= 0 and len(self.p_buf) >= 5:
                self.txy = self.txy - .6*d_mm/1000; self.p_wait, self.p_buf = 15, []
        self.p_wait -= 1
        d = self.txy - self.txy0; n = np.linalg.norm(d)
        if n > .025: self.txy = self.txy0 + d*.025/n
        self.p_log = (None if rel is None else np.round(rel, 3).tolist(), np.round((self.txy - self.txy0)*1000, 1).tolist())

    def act(self, obs, env):
        q_meas = np.asarray(obs['state'], float); ee = np.asarray(obs['ee_fk'], float)
        if self.mode is None:
            p_before = self.ph.phase
            a = super().act(obs, env)
            src = self.cubes[:2] if self.cubes is not None else np.asarray(obs['source_est'][:2], float)
            if self.cube_yaw is None:
                self.cube_yaw = float(obs['source_est'][3])   # front-camera yaw estimate at t=0 (marker orientation)
            self.ee_hist = (getattr(self, 'ee_hist', []) + [ee.copy()])[-15:]
            near = np.linalg.norm(ee[:2] - src) < self.assist_r and self.ph.phase <= 1 and not self.assisted and a[5] > 30
            near = near or (np.linalg.norm(ee[:2] - src) < .02 and self.ph.phase <= 1 and not self.assisted and a[5] > 30)
            low = ee[2] < .09   # take over at hover height, before ACT's own descent can push the cube
            still = True
            self.n_stall = self.n_stall + 1 if (near and low) else 0
            if os.environ.get('STAGE08_APPROACH_GUARD', '1') == '1' and p_before <= 1 and not self.assisted:
                # approach guard (real trial 2: ACT ignores its goal input on real images and went to the wrong cube): keep ACT's
                # height/gripper, steer xy to the t=0 locked source estimate, no descent below 60 mm until within 20 mm of it
                pa = env.fk(np.asarray(a, float)); far = np.linalg.norm(ee[:2] - src) > .02
                want = np.r_[src, max(pa[2], .06) if far else max(pa[2], .05)]
                qg, _ = env.ik(want, np.asarray(a, float), ori_w=.005); qg[5] = a[5]; qg[4] = a[4]
                a = np.clip(qg, env.limits[:, 0], env.limits[:, 1]); self.guarded = getattr(self, 'guarded', 0) + 1
            if self.ph.phase in (3, 4) and a[5] > 30:      # carry safety: no release before the target is reached
                a = a.copy(); a[5] = min(a[5], 10.)
            if p_before <= 1 and a[5] < 30 and not (np.linalg.norm(ee[:2] - src) < .015 and ee[2] < .03):
                # close gate (real ACT-GC hover trial: premature close far from the cube): keep the jaws open, keep the observable
                # phase where it was (no progression to lift/carry) and make ACT re-plan from the current state
                a = a.copy(); a[5] = max(a[5], float(q_meas[5]), 45.)
                self.ph.phase = p_before; self.phase = p_before; self.gate_blocks = getattr(self, 'gate_blocks', 0) + 1
                if self.k < self.query_every - 5:
                    self.k = self.query_every - 5
            tgt = self.cubes[2:4] if self.cubes is not None and len(self.cubes) >= 4 else np.asarray(obs['target_est'][:2], float)
            hand = ee + PLACE_HAND_OFF
            if (os.environ.get('STAGE08_PLACE_ASSIST', '1') == '1' and self.assisted != 2 and (getattr(self, 'lifted_ok', False) if self.assisted == 1 else self.ph.phase in (3, 4, 5)) and ee[2] > .03
                    and np.linalg.norm(hand[:2] - tgt) < float(os.environ.get('STAGE08_PLACE_R', '.12')) and 11. < float(q_meas[5]) < 30.):
                # (real trial 5: ACT carried to ~50 mm from the target and jittered there; trigger widened from 5 to 12 cm, phase 3 allowed)
                # gated IK place skill (real-obtainable: FK + frozen grasp offset, t=0 locked target estimate, gripper encoder)
                self.mode = 'p_align'; self.t_mode, self.qa = 0, q_meas.copy(); self.goal = ee.copy(); self.assisted = 2
                self.txy = tgt - PLACE_HAND_OFF[:2]; self.txy = self.txy + float(os.environ.get('STAGE08_PLACE_RAD', '0'))*self.txy/np.linalg.norm(self.txy); self.tz = float(obs['target_est'][2]) + .03 - PLACE_HAND_OFF[2] + .003 + float(os.environ.get('STAGE08_PLACE_DZ', '0'))   # real: -0.015
                return self.act(obs, env)
            if self.n_stall < 5:
                return a
            self.mode = 'align'; self.t_mode, self.qa = 0, q_meas.copy(); self.goal = ee.copy(); self.gxy = src.copy(); self.assisted = 1; self.lifted_ok = False
            self.w_ok = 0; [self.__dict__.pop(k, None) for k in ('gxy0', 'w_sign', 'w_e0', 'w_n', 'w_last')]
            self.roll = env.fk_yaw(q_meas) if self.cube_yaw is None else None
        self.t_mode += 1; g = float(q_meas[5]); self.g_hist = (self.g_hist + [g])[-7:]
        if self.mode in ('w_servo', 'down') and os.environ.get('STAGE08_WRIST_SERVO') == '1' and obs.get('wrist') is not None:
            self._wrist_servo(obs, env, ee)
        if self.mode == 'p_align':
            want, grip = np.r_[self.txy, max(self.goal[2], self.tz + .025)], 0.
            dw = int(os.environ.get('STAGE08_SKILL_DWELL', '0'))
            if np.linalg.norm(ee[:2] - self.txy) < .003 or self.t_mode > 120 or getattr(self, 'dw_n', 0) > 0:
                self.dw_n = getattr(self, 'dw_n', 0) + 1
            if getattr(self, 'dw_n', 0) > dw:
                self.dw_n = 0
                roll = os.environ.get('STAGE08_PLACE_ROLL') == '1' and obs.get('wrist') is not None
                self.mode, self.t_mode = ('p_roll' if roll else 'p_down'), 0
                self.pr_buf, self.pr_wait, self.pr_n = [], 0, 0
        elif self.mode == 'p_roll':
            # real-only (trial 14: stacked with ~30 deg yaw error). Hover over the target, read the target marker angle in the wrist
            # image (mod 90; the held cube was grasped at marker angle ~0 after the grasp roll servo), rotate the wrist by 80 % of it,
            # wait 20 frames for the image to catch up; deadband 4 deg, at most 3 corrections.
            want, grip = self.goal, 0.
            if self.pr_wait > 0:
                self.pr_wait -= 1
            else:
                ang = self._target_angle(obs)
                if ang is not None: self.pr_buf.append(ang)
                if len(self.pr_buf) >= 3:
                    a_ = float(np.median(self.pr_buf)); self.pr_buf = []; self.pr_n += 1
                    if abs(a_) < 4 or self.pr_n > 3:
                        self.mode, self.t_mode = 'p_down', 0
                    else:
                        self.roll_off = float(np.clip(getattr(self, 'roll_off', 0.) - .8*a_, -90, 90)); self.pr_wait = 20
                    self.pr_log = (round(a_, 1), round(self.roll_off, 1), self.pr_n)
            if self.t_mode > 200 or (self.t_mode > 60 and self.pr_n == 0 and not self.pr_buf):   # trial 15b: target never seen
                self.mode, self.t_mode = 'p_down', 0
        elif self.mode == 'p_down':
            servo = os.environ.get('STAGE08_PLACE_SERVO') == '1' and obs.get('wrist') is not None
            zt = self.tz + (.005 if servo else 0.)
            want, grip = np.r_[self.txy, zt], 0.
            if (ee[2] < zt + .003 and np.max(np.abs(np.asarray(obs['qvel'][:4], float))) < 10) or self.t_mode > 150:
                self.mode, self.t_mode = ('p_servo' if servo else 'p_open'), 0
                self.txy0, self.p_ok = self.txy.copy(), 0; [self.__dict__.pop(k, None) for k in ('ps', 'p_wait', 'p_hidden', 'p_near', 'p_buf')]
        elif self.mode == 'p_servo':
            want, grip = np.r_[self.txy, self.tz + .005], 0.
            self._place_servo(obs, env)
            if self.p_ok >= 5 or self.t_mode > 180:
                self.mode, self.t_mode = 'p_final', 0
        elif self.mode == 'p_final':
            want, grip = np.r_[self.txy, self.tz], 0.
            if ee[2] < self.tz + .003 or self.t_mode > 40:
                self.mode, self.t_mode = 'p_open', 0
        elif self.mode == 'p_open':
            want, grip = self.goal, 60.
            if self.t_mode > 25:
                self.mode, self.t_mode = 'p_up', 0; self.goal = ee.copy(); self.up_stall = 0   # trial 14: goal was pressed below the
                # stack top (arm blocked by the cube) -> |ee-goal| > 3 mm forever -> the rise never started
        elif self.mode == 'p_up':
            want, grip = np.r_[self.txy + .005*self.txy/np.linalg.norm(self.txy), self.tz + .07], 60.   # 5 mm away from the base (lagging joints pull toward it)
            if ee[2] > self.tz + .06 or self.t_mode > 300:
                self.mode = 'done'                           # real trial 6: ACT dove to z -11 mm after the place; now hold still
        elif self.mode == 'done':
            want, grip = self.goal, 60.
        elif self.mode == 'align':
            want, grip = np.r_[self.gxy, max(self.goal[2], .05)], 55.
            # STAGE08_SKILL_DWELL (default 0 = unchanged): hover N frames after arriving, the window in which the skill-target
            # residual may correct the target from the wrist reading (it reflects 'not arrived yet' while the arm travels)
            dw = int(os.environ.get('STAGE08_SKILL_DWELL', '0'))
            if np.linalg.norm(ee[:2] - self.gxy) < .003 or self.t_mode > 120 or getattr(self, 'dw_n', 0) > 0:
                self.dw_n = getattr(self, 'dw_n', 0) + 1
                if self.dw_n > dw:
                    self.dw_n = 0; self.mode, self.t_mode = ('w_servo' if os.environ.get('STAGE08_WRIST_SERVO') == '1' else 'down'), 0
        elif self.mode == 'w_servo':   # real only: hold hover height while the wrist camera centres the marker between the jaws
            want, grip = np.r_[self.gxy, max(self.goal[2], .05)], 55.
            if getattr(self, 'w_ok', 0) >= 5 or self.t_mode > 260:
                self.mode, self.t_mode = 'down', 0
        elif self.mode == 'down':
            want, grip = np.r_[self.gxy, self.grasp_z], 55.
            if (ee[2] < self.grasp_z + .004 and np.max(np.abs(np.asarray(obs['qvel'][:4], float))) < 10) or self.t_mode > 150:
                self.mode, self.t_mode = 'close', 0
        elif self.mode == 'close':
            want, grip = self.goal, 0.
            if (self.t_mode > 12 and len(self.g_hist) == 7 and np.max(np.abs(np.diff(self.g_hist))) < .5) or self.t_mode > 120:
                if g < 5. and getattr(self, 'retries', 0) < 2 and os.environ.get('STAGE08_WRIST_SERVO') == '1':
                    self.mode, self.t_mode = 'regrasp', 0; self.retries = getattr(self, 'retries', 0) + 1   # empty jaws (real trial 9)
                    self.ph.phase, self.ph.grasp_z, self.ph.open_z = 1, None, None   # trial 10: the opening was read as a release (phase 7)
                else:
                    self.mode, self.t_mode = 'lift', 0
        elif self.mode == 'regrasp':     # open, rise back to hover, re-run the wrist servo
            want, grip = np.r_[self.gxy, .08], 55.
            if ee[2] > .07 or self.t_mode > 150:
                self.mode, self.t_mode, self.w_ok = 'w_servo', 0, 0; [self.__dict__.pop(k, None) for k in ('w_last', 'gxy0')]
            self.ph.phase = 1
        else:
            # lift while pulling 3 cm toward the base (real trial 5: shoulder stalled under load at far reach with a 3-deg window)
            want, grip = np.r_[self.gxy - .03*self.gxy/np.linalg.norm(self.gxy), self.grasp_z + .06], 0.
            if ee[2] > self.grasp_z + .05 or self.t_mode > 150:
                self.lifted_ok = 11. < g < 30.
                self.mode = None; self.chunk = None          # hand back: ACT re-queries from the new state
        rmax = float(os.environ.get('STAGE08_RMAX', '9'))     # real: 0.36 m (trial 7: ee at x 370 mm shifted the base -> wheel stop)
        if np.linalg.norm(want[:2]) > rmax:
            want = np.r_[want[:2]*rmax/np.linalg.norm(want[:2]), want[2]]
        step = .002
        if self.mode == 'p_up' and ee[2] < self.tz + .03:
            # real trial 13: cube stacked & stable after release, then the 2 mm/frame rise lagged per joint and swept the ee 8 mm
            # toward the base at cube height -> the jaw dragged the top cube off. Rise 0.5 mm/frame, wait for the arm to follow.
            step = .001   # trial 15b: a 3 mm follow-gate never opened (servo deadband ~3 deg) -> no rise; now open-loop 1 mm/frame
        d = want - self.goal; self.goal = self.goal + d*min(1, step/(np.linalg.norm(d) + 1e-9))
        q, _ = env.ik(self.goal, self.qa, ori_w=.005); q[5] = grip
        q[4] = IKStackExpert._roll_for(None, env, q, self.cube_yaw) if self.cube_yaw is not None else self.qa[4]
        q[4] = q[4] + getattr(self, 'roll_off', 0.)   # wrist-camera roll correction (real only; 0 in sim)
        lo, hi = env.limits[4, 0] + 5., env.limits[4, 1] - 5.   # the cube is 90-deg symmetric: wrap into the joint range
        while q[4] < lo: q[4] += 90.                            # (trial 12: roll target -191 deg clipped at the -131 limit)
        while q[4] > hi: q[4] -= 90.
        q = np.clip(q, env.limits[:, 0], env.limits[:, 1]); self.qa = q
        self.phase = self.ph.update(obs, q)
        return q


_make_base1 = make_base


def make_base(name, **kw):
    if name.startswith('act_assist:'):
        path, _, step = name[11:].partition('@'); return ACTGraspAssist(path, int(step) if step else None, **kw)
    return _make_base1(name, **kw)
