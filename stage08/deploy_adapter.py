"""Real-robot adapter for ACT + gated IK grasp/place skills (+ optional selective residual): one call per 30 Hz control frame.
Only real-obtainable inputs: two camera images, follower joint state, and the front-camera cube estimates LOCKED AT t=0
(source = robot-left cube = larger y). The MuJoCo model is used only for FK/IK/joint limits (no simulated physics state).
Safety limits (60 deg/s, 75 %/s, workspace, E-stop) stay in win_deploy_policy.py; this adapter never talks to a serial port.

    pol = RealPolicy(r'...\\runs\\stage08-act\\act_gc_r1', 4000)
    pol.reset(source_est_t0=[x, y, z, yaw], target_est_t0=[x, y, z, yaw])     # metres / rad, robot base frame
    q_cmd = pol.step(front_rgb, wrist_rgb, q_meas)    # 480x640x3 uint8 RGB, 6 joints deg + gripper %  -> 6-vector command
    pol.phase, pol.mode                               # observable phase 0..7, active skill (None / align/down/close/lift / p_*)
"""
import os
import numpy as np

os.environ.setdefault('STAGE08_ACT_QUERY', '50')
os.environ.setdefault('STAGE08_PLACE_ASSIST', '1')
# real-vs-sim FK height bias (operator shadow demos 2026-12-16, 6 grasps): real grasp FK z median 5.9 mm (sim skill 19 mm),
# real release FK z median 42.5 mm (sim skill 59 mm). Real trial 3 closed at FK 18.5 mm -> jaws hit the cube top, empty grasp.
os.environ.setdefault('STAGE08_GRASP_Z', '0.004')   # trial 10 operator: grasp 'a bit high' at FK 5.2 mm
os.environ.setdefault('STAGE08_PLACE_DZ', '-0.015')
# real trial 4: cube sat toward the fixed jaw (wrist ArUco column u 0.59 vs demo-centred 0.64-0.67) -> lateral wrist servo
os.environ.setdefault('STAGE08_WRIST_SERVO', '1')
# real trial 6: released cube missed the target (held cube beyond it, target hidden in the wrist view) -> place wrist servo
os.environ.setdefault('STAGE08_PLACE_RAD', '0.005')   # trial 13: stacked ~4.6 mm short toward the base (wrist calibration + operator: 'a bit forward')
os.environ.setdefault('STAGE08_PLACE_SERVO', '0')
os.environ.setdefault('STAGE08_PLACE_ROLL', '1')   # trial 14: ~30 deg yaw error between the stacked cubes   # trials 8+12: servo moved AWAY from the target; t=0 estimate was within ~3 mm in y
# real trial 7: ee at x ~370 mm (source 356 + servo +16 mm) moved the base -> check_wheels stop. Skill targets capped at 0.36 m.
os.environ.setdefault('STAGE08_RMAX', '0.36')


class RealPolicy:
    def __init__(self, act_dir, step, device='cuda'):
        from stage08.stack_env import StackEnv
        from stage08.policies import ACTGraspAssist
        self.kin = StackEnv(randomize=False, render_images=False, adapt=[])   # kinematics only
        self.pol = ACTGraspAssist(act_dir, step, device=device)
        self.sha256 = self.pol.model_sha256
        self._load_residual()
        # 2026-12-18: shadow-only port of the final sim residual C (STAGE08_C_SHADOW=<C.zip>): logged, never applied
        cpath = os.environ.get('STAGE08_C_SHADOW')
        self.cs = None
        if cpath:
            from stage08.c_shadow import CShadow
            self.cs = CShadow(cpath)

    def reset(self, source_est_t0, target_est_t0):
        self.src = np.asarray(source_est_t0, np.float32); self.tgt = np.asarray(target_est_t0, np.float32)
        if self.src[1] < self.tgt[1]:
            raise ValueError('task rule: source must be the robot-left cube (larger y)')
        if np.linalg.norm(self.src[:2]) > .355:
            raise ValueError('source farther than 355 mm from the base: move the cube closer (place it at 320-340 mm; trials 5/6 at 351/354 mm worked, trial 7 at 357 mm shifted the base)')
        self.pol.reset(np.random.default_rng(0)); self.prev_q = None; self.t = 0
        self.prev_delta, self.slip, self.was_held, self.res_log = np.zeros(6), False, False, None
        if self.cs is not None:
            self.cs.reset()

    def step(self, front_rgb, wrist_rgb, q_meas, max_steps=900):
        q = np.asarray(q_meas, np.float32)
        qvel = np.zeros(6, np.float32) if self.prev_q is None else (q - self.prev_q)*30.
        obs = dict(state=q, qvel=qvel, ee_fk=self.kin.fk(q).astype(np.float32), source_est=self.src, target_est=self.tgt,
                   front=front_rgb, wrist=wrist_rgb, time_frac=np.float32(self.t/max_steps))
        a = self.pol.act(obs, self.kin); self.prev_q = q; self.t += 1
        a = np.clip(np.asarray(a, float), self.kin.limits[:, 0], self.kin.limits[:, 1])
        if self.res is not None:
            a = self._residual(obs, a)
        if self.cs is not None:   # observe only: `a` is not touched
            self.cs.update(self.pol.mode, int(self.pol.phase), q, obs['ee_fk'], wrist_rgb, self.kin)
        return a

    @property
    def c_shadow_log(self):
        return None if self.cs is None else self.cs.log

    # ---------------- Selective Residual RL (optional: STAGE08_RESIDUAL=<path to SB3 PPO zip>) ----------------
    # Mirrors ResidualStackEnv (obs v2 + wrist sensor, cart mode, phase bounds, gate phases). The wrist sensor is the REAL
    # measurement the simulator synthesises: target marker uv - (.527, .334) (place, phase >= 4, held, ee z <= 90 mm).
    # Real-only safety: residual is zero during p_roll / p_open / p_up / done (release and retreat are never perturbed).
    def _load_residual(self):
        path = os.environ.get('STAGE08_RESIDUAL')
        self.res = None; self.res_log = None
        if path:
            import json
            from stable_baselines3 import PPO
            self.res = PPO.load(path, device='cpu')
            run = json.load(open(os.path.join(os.path.dirname(path), 'run.json')))['args']
            self.res_gate = {int(x) for x in run['gate_phases'].split(',')}
            import hashlib; self.res_sha = hashlib.sha256(open(path, 'rb').read()).hexdigest()

    def _wrist_target(self, img):
        import cv2
        if not hasattr(self, '_det'):
            self._det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
        img = np.asarray(img); h, w = img.shape[:2]; c, ids, _ = self._det.detectMarkers(img)
        T = [] if ids is None else [k.reshape(4, 2) for k in c if np.linalg.norm(k.reshape(4, 2)[1] - k.reshape(4, 2)[0])/w < .17 and k.reshape(4, 2).mean(0)[1]/h < .6]
        if not T: return None
        return min(T, key=lambda k: k.mean(0)[1]).mean(0)/np.array([w, h])

    def _residual(self, obs, a_base):
        from stage08.residual import STATE_SCALE, OBS_DIM, HAND_OFF, CART_BOUND, PHASE_BOUNDS
        q = np.asarray(obs['state'], float); ee = np.asarray(obs['ee_fk'], float); ph = int(self.pol.phase)
        s0, g0 = self.src.astype(float), self.tgt.astype(float); edge = .03
        hand = ee + HAND_OFF if ph >= 3 else ee
        g = float(q[5]); held = float(ph >= 3 and 11. < g < 30.)
        if ph >= 3 and g < 30.:
            self.slip = self.slip or (g < 9. and self.was_held); self.was_held = self.was_held or held > 0
        held = held - float(self.slip)
        stack_top = np.r_[g0[:2], g0[2] + edge]; oh = np.zeros(8); oh[ph % 8] = 1
        v = np.r_[q/STATE_SCALE, np.clip(obs['qvel']/100, -3, 3), a_base/STATE_SCALE, (a_base - q)/10, self.prev_delta,
                  ee*5, (s0[:3] - ee)*10, (stack_top - hand)*10, [(hand[2] - stack_top[2])*20, q[5]/50., float(obs['time_frac']), held], oh,
                  np.zeros(OBS_DIM - 6*5 - 3*3 - 4 - 8)][:OBS_DIM]
        sens = np.zeros(3)
        if ph >= 4 and held > 0 and ee[2] <= .09:
            uv = self._wrist_target(obs['wrist'])
            if uv is not None: sens = np.r_[(uv - np.array([.527, .334]))*5, 1.]
        v = np.r_[v, sens].astype(np.float32)
        d, _ = self.res.predict(v, deterministic=True); d = np.clip(np.asarray(d, float), -1, 1)
        if ph not in self.res_gate or self.pol.mode in ('p_roll', 'p_open', 'p_up', 'done', 'regrasp'):
            d = np.zeros(6)
        self.prev_delta = d
        bound = PHASE_BOUNDS.get(ph, CART_BOUND); dc = bound*d
        out = np.asarray(a_base, float).copy()
        if np.any(dc[:3]):
            p0 = self.kin.fk(out); J = np.zeros((3, 4))
            for i in range(4):
                qq = out.copy(); qq[i] += .5; J[:, i] = (self.kin.fk(qq) - p0)/.5
            out[:4] += J.T @ np.linalg.solve(J @ J.T + 1e-6*np.eye(3), dc[:3])
        out[3] += dc[3]; out[4] += dc[4]; out[5] += dc[5]
        self.res_log = (ph, np.round(dc[:3]*1000, 1).tolist(), np.round(dc[3:], 1).tolist(), sens[2] > 0)
        return np.clip(out, self.kin.limits[:, 0], self.kin.limits[:, 1])

    @property
    def residual_log(self):
        return getattr(self, 'res_log', None)   # (phase, residual xyz mm, [pitch deg, roll deg, grip %], wrist target seen)

    @property
    def phase(self):
        return int(self.pol.phase)

    @property
    def wrist_log(self):
        return getattr(self.pol, 'w_log', None)   # (u, u_ref, correction mm) - please log every frame

    @property
    def place_log(self):
        return getattr(self.pol, 'p_log', None) or getattr(self.pol, 'pr_log', None)   # p_roll: (target angle deg, roll offset deg, cycle)

    @property
    def mode(self):
        return self.pol.mode
