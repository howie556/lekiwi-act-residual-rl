"""Phase 4: mobile two-cube stacking with LeKiwi (2026-12-18).

Task: detect two cubes with the front camera, drive to the LEFT cube A, grasp it, carry it to the RIGHT cube B, and stack A on B.

FRAMES (checked against real data, not assumed)
  robot/base frame R : origin at the arm base, +x forward (towards the arm and front camera), +y = robot LEFT, +z up.
                       Real evidence: in the front image the left cube (pixel x 304) maps to y = -0.002 m and the right cube
                       (pixel x 501) to y = -0.071 m (stage08.real_cube_pose.ray_to_world, trial P1-1 frame 0), so
                       image-left = larger y = robot-left.
  world frame W      : R at t=0 (floor-fixed). Robot pose in W = (x, y, yaw) integrated from base motion.
  camera frame       : OpenCV pixels (u right, v down). Image-left = robot +y, image-up = farther / higher.
  lerobot LeKiwi base: commands are (x.vel, y.vel, theta.vel). Whether lerobot +x equals R +x on THIS robot is NOT verified
                       (the chassis has never been driven in this project from Windows) -> real chassis motion is disabled.

IDENTITY: A = the cube with the larger y at DETECT_BOTH (robot-left), B = the other. Both carry ArUco ID 1, so identity is kept by
  track continuity only: each track is predicted through the odometry of every base move and re-associated by nearest neighbour
  within a gate. Tracks never swap: an association that would need a swap, or a lost B, ends in SAFE_STOP.

RESIDUAL C modes: BASELINE_ONLY (C not evaluated), RESIDUAL_SHADOW (default: C evaluated and logged, zero applied),
  RESIDUAL_ENABLED (C applied as in the frozen sim test). In this module ENABLED is only possible in simulation; the real
  backend refuses it.

The arm phases reuse the frozen sim stack exactly: ResidualStackEnv + ACTGraspAssist (ACT + IK skills) + the paired.py event
logic for C (when 16, window 10, grasp gain .85, gain 1, 20 mm bound). The simulated base is an ideal holonomic base modelled
by moving the floor-fixed objects by the inverse base motion (the MuJoCo robot base stays at the origin), with odometry error
and the inertial force of base acceleration on the held cube.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ACT_DIR = ROOT / 'runs' / 'stage08-act' / 'act_gc_r1'
C_ZIP = Path(os.environ.get('STAGE08_C_ZIP', 'weights/residual_ppo_C.zip'))   # residual C (see weights/)
SIM_ENV = {   # configs/final_test_spec.json "environment" (the frozen 150-scene test)
    'STAGE08_ADAPT': 'pose,gripper,visual,camera,servo,jaw,recorder,estimator', 'STAGE08_ACT_QUERY': '50',
    'STAGE08_SPEED_SCALE': '0.5', 'STAGE08_ACT_LATENCY_STEPS': '13', 'STAGE08_WRIST_SENSOR': '1',
    'STAGE08_SKILL_RES': '1', 'STAGE08_SKILL_HOVER': '1', 'STAGE08_SKILL_DWELL': '40', 'STAGE08_SKILL_BOUND': '0.02',
    'STAGE08_GRASP_Z': '0.022'}
EVENT = dict(when=16, window=10, gain=1., grasp_gain=.85)
# Real-deploy skill switches (deploy_adapter defaults) that the frozen sim test did not use. --wrist-servo adds them so the
# sim baseline is ACT + IK + wrist visual servo (+ place roll), as on the real robot. Sim cubes carry detectable ArUco
# markers (ids 1/2), so the servo runs on rendered wrist images. GRASP_Z stays the sim value (0.022).
REAL_SKILLS_ENV = {'STAGE08_WRIST_SERVO': '1', 'STAGE08_PLACE_ROLL': '1', 'STAGE08_PLACE_SERVO': '0'}
EXTRA_ENV = {}
WRIST_IMAGE_MODES = ('align', 'w_servo', 'down', 'p_align', 'p_roll', 'p_down', 'p_servo')

# Parking poses: where the base puts a cube in R before the arm works (inside the fixed-base skill envelope:
# source spread x .30-.39, y -.085-.05; the fixed-base sim/real trials used these regions).
GRASP_PARK = np.array([.335, .000])
PLACE_PARK = np.array([.330, -.020])
CARRY_EE = np.array([float(v) for v in os.environ.get('PHASE4_CARRY_EE', '.22,.10,.12').split(',')])   # carry pose (ee, R): held A off to the robot-left so it does not hide B
PRE_PLACE_Z = .085   # hover above B before the frozen place skill. Round 1 used .11: C's place sensor (residual._wrist_rel) only exists at ee z <= .09, so it never fired (0 place decisions in 60 episodes); A bottom stays ~25 mm above B
RETREAT_EE = np.array([.20, .12, .14])     # gripper parked aside after release
KEEP_OUT = dict(x=.21, y=.20)               # chassis footprint in R a free cube must never enter (base radius .125 + wheels)
SEG_MAX_M, SEG_MAX_DEG = .10, 15.           # one base move: small step, then stop and re-observe
V_MAX, A_MAX, W_MAX = .08, .15, 30.         # SIM ASSUMPTIONS (m/s, m/s^2, deg/s); the real values are not measured
PARK_TOL_M, PARK_TOL_DEG, MAX_SEGMENTS = .008, 2.5, 20
GATE_M = .06                                # track association gate (after odometry prediction)
VISION_RANGE_M = .95
FOV_HALF_DEG = 20.        # conservative half-angle in which a floor cube is expected to be detected by the front camera
ROT_BLIND_MAX = 8


def in_view(xy):
    return abs(np.degrees(np.arctan2(xy[1], xy[0]))) < FOV_HALF_DEG and .22 < np.linalg.norm(xy) < VISION_RANGE_M - .05
MODES = ('BASELINE_ONLY', 'RESIDUAL_SHADOW', 'RESIDUAL_ENABLED')


_W = None


class SafeStop(Exception):
    pass


class CommLoss(Exception):
    pass


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def wrap_deg(a):
    return (a + 180.) % 360. - 180.


# --------------------------------------------------------------------------------------------------------------------
class Track:
    """One cube identity. Position in the CURRENT robot frame; predicted through odometry, corrected by detections."""
    def __init__(self, name, est):
        self.name, self.xy, self.yaw, self.z = name, np.asarray(est[:2], float), float(est[3]), float(est[2])
        self.misses, self.history = 0, []

    def predict(self, dx, dy, dth_rad):   # base moved by (dx, dy, dth) in the old robot frame
        self.xy = rot(-dth_rad) @ (self.xy - np.array([dx, dy]))
        self.yaw = float(wrap_deg(self.yaw - np.degrees(dth_rad)))


class Tracker:
    def __init__(self):
        self.A = self.B = None

    def init_both(self, frames):
        """frames: list of detection lists (unlabelled). Needs both cubes in >= 60 % of frames, |dy| >= 20 mm."""
        pairs = [sorted(d, key=lambda e: -e[1]) for d in frames if len(d) == 2]
        if len(pairs) < .6*len(frames):
            raise SafeStop(f'DETECT_BOTH: two cubes in only {len(pairs)}/{len(frames)} frames')
        a = np.median([p[0] for p in pairs], 0); b = np.median([p[1] for p in pairs], 0)
        if a[1] - b[1] < .02:
            raise SafeStop(f'DETECT_BOTH: left/right undecidable (dy {1000*(a[1]-b[1]):.0f} mm)')
        spread = float(np.max(np.ptp(np.array([p[0][:2] for p in pairs]), 0)))
        self.A, self.B = Track('A', a), Track('B', b)
        return dict(A=np.round(a, 4).tolist(), B=np.round(b, 4).tolist(), frames_with_both=len(pairs), of=len(frames),
                    confidence=round(len(pairs)/len(frames), 2), spread_mm=round(1000*spread, 1))

    def predict(self, dx, dy, dth):
        for t in (self.A, self.B):
            t.predict(dx, dy, dth)

    def update(self, frames, which, exclude_xy=None):
        """Median of the detections associated to track `which` over frames. Never re-labels; returns None if lost."""
        t = getattr(self, which); other = self.B if which == 'A' else self.A
        hits = []
        for dets in frames:
            for e in dets:
                if exclude_xy is not None and np.linalg.norm(np.asarray(e[:2]) - exclude_xy) < .05:
                    continue   # the held cube: its front estimate is biased along the ray, never used as A or B
                d_self, d_other = np.linalg.norm(np.asarray(e[:2]) - t.xy), np.linalg.norm(np.asarray(e[:2]) - other.xy)
                if d_self < GATE_M and d_self < d_other:
                    hits.append(e)
        if len(hits) < .5*len(frames):
            t.misses += 1
            return None
        m = np.median(hits, 0); t.history.append(np.round(m, 4).tolist())
        t.xy, t.z, t.yaw, t.misses = m[:2].copy(), float(m[2]), float(m[3]), 0
        return m


# --------------------------------------------------------------------------------------------------------------------
class SimBackend:
    """MuJoCo backend on the frozen ResidualStackEnv. Real-obtainable signals only reach the state machine; privileged state
    is used to SYNTHESISE measurements (camera detections, odometry error) and to score, never as an input to decisions."""

    def __init__(self, seed, fault='none', log=None):
        for k in list(os.environ):
            if k.startswith('STAGE08_'):
                os.environ.pop(k)
        os.environ.update(SIM_ENV); os.environ.update(EXTRA_ENV)
        sys.path.insert(0, str(ROOT))
        import mujoco
        from stage08.residual import ResidualStackEnv
        from stage08 import stack_env as se
        self.mj, self.se = mujoco, se
        global _W
        if _W is None:   # one env + one ACT for all episodes (as paired.py); a new one per episode leaked ~0.3 GB each
            _W = ResidualStackEnv(base=f'act_assist:{ACT_DIR}@4000', mode='cart', base_kwargs={'device': 'cpu'},
                                  env_kwargs=dict(randomize=True, max_steps=4000))
            _W.obs_v2, _W.phase_bounds, _W.alpha = True, True, 1.
            _W.env._vision_orig = _W.env._vision
        self.w = _W; self.w.g_nom = self.w.t_nom = self.w.prev_mode = None
        self.env = self.w.env
        # The frozen harness (residual.py step) renders images only on ACT re-query frames, so the wrist servo / place
        # roll would never see a wrist image during the skills. With --wrist-servo the wrist image is added to every
        # observation while a wrist-image skill runs (instance patch; residual.py and stack_env.py are not modified).
        env, base = self.env, self.w.base
        if not hasattr(env, '_observe_frozen'):
            env._observe_frozen = env._observe
        def _observe(env=env, base=base):
            obs = env._observe_frozen()
            if os.environ.get('STAGE08_WRIST_SERVO') == '1' and 'wrist' not in obs and getattr(base, 'mode', None) in WRIST_IMAGE_MODES:
                obs['wrist'] = env.render_camera(env.wrist_cam)
            return obs
        env._observe = _observe
        self.rng = np.random.default_rng(seed + 991)
        self.seed, self.fault, self.log = seed, fault, log
        self.pose = np.zeros(3)                       # true robot pose in W (x, y, yaw rad) - scoring only
        self.odom = np.zeros(3)                       # integrated odometry estimate
        self.frame = 0
        self._vision_orig = self.env._vision_orig
        self.env.xfrc_reset = True
        self.env._vision = lambda k, force=False: self._vision_orig(k, True) if force else None   # labelled per-step estimates off; reset-time lock is overwritten by the tracker before any arm step
        self.hide_B = False

    # ---- scene ----
    def reset(self):
        r = self.rng
        # A front-left, B front-right, 0.30-0.55 m apart, both in the initial camera view (checked below)
        ax, ay = r.uniform(.50, .68), r.uniform(.12, .26)
        bx, by = r.uniform(.50, .68), r.uniform(-.26, -.12)
        yaw = {1: r.uniform(-np.pi/6, np.pi/6), 2: r.uniform(-np.pi/6, np.pi/6)}
        se = self.se
        vec, info = self.w.reset(seed=self.seed, options=dict(cube_xy={se.SOURCE: (ax, ay), se.TARGET: (bx, by)}, cube_yaw=yaw,
                                                             skip_reach=True))
        self.vec = vec
        self.scene = dict(A=[ax, ay], B=[bx, by], yaw_deg=[float(np.degrees(yaw[1])), float(np.degrees(yaw[2]))])
        return self.scene

    # ---- measurements ----
    def _project(self, p):
        m, d = self.env.model, self.env.data
        cid = m.camera('pickup_front').id
        R = d.cam_xmat[cid].reshape(3, 3); c = d.cam_xpos[cid]
        pc = R.T @ (np.asarray(p) - c)                  # MuJoCo camera: looks along -z, y up
        if pc[2] > -1e-3:
            return None
        f = 240./np.tan(np.radians(m.cam_fovy[cid])/2)
        return np.array([320 + f*pc[0]/-pc[2], 240 - f*pc[1]/-pc[2]])

    def detect(self):
        """Front-camera ArUco detections, UNLABELLED: each visible cube -> [x, y, z, yaw_deg] in R, estimator model of
        StackEnv._vision (per-episode bias, pixel noise, projection onto the table) with noise growing with range, field of
        view, gripper occlusion, held-cube occlusion and 5 % dropout."""
        if self.fault == 'comm_loss' and getattr(self, 'comm_dead', False):
            raise CommLoss('camera/serial heartbeat lost')
        se, env = self.se, self.env
        out = []
        held = self.held()
        for k in (se.SOURCE, se.TARGET):
            if k == se.TARGET and self.hide_B:
                continue
            p = env.data.xpos[env.box_body[k]].copy(); uv = self._project(p)
            if uv is None or not (20 < uv[0] < 620 and 20 < uv[1] < 470) or np.linalg.norm(p[:2]) > VISION_RANGE_M:
                continue
            if not self._line_of_sight(k):  # ray from the front camera to the marker face: gripper / held cube / other cube occlude
                continue
            if self.rng.random() < .05:
                continue
            est = self._vision_orig(k, force=True)
            if est is None:
                continue
            r = float(np.linalg.norm(p[:2])); extra = self.env.params['vision_sigma']*max(0., (r/.34)**1.5 - 1)
            est = est.copy(); est[:2] += self.rng.normal(0, extra, 2)   # yaw already in degrees (StackEnv._vision)
            out.append(est)
        self.rng.shuffle(out)
        return [np.asarray(e, float) for e in out]

    def _line_of_sight(self, k):
        m, d, mj = self.env.model, self.env.data, self.mj
        cid = m.camera('pickup_front').id; c = d.cam_xpos[cid].copy()
        body = self.env.box_body[k]; top = d.xpos[body] + np.r_[0, 0, self.env.params['edge']/2 - .002]
        hits = 0
        for off in ((0, 0), (.006, 0), (-.006, 0), (0, .006), (0, -.006)):   # 5 points on the marker face, need >= 4 visible
            p = top + np.r_[off, 0]; v = p - c; L = np.linalg.norm(v); gid = np.array([-1], np.int32)
            dist = mj.mj_ray(m, d, c, v/L, None, 1, -1, gid)
            if gid[0] >= 0 and m.geom_bodyid[gid[0]] == body or dist < 0 or dist > L - .001:
                hits += 1
        return hits >= 4

    def start_video(self, path, every=2):
        """Demo video: robot-frame third-person view | front camera, with the state name. Off by default."""
        import mujoco
        self.vid_path, self.vid_every, self.vid_frames = Path(path), every, []
        self._rnd = mujoco.Renderer(self.env.model, 360, 480)
        self._cam = mujoco.MjvCamera(); self._cam.lookat[:] = [.22, 0, .06]; self._cam.distance = .75
        self._cam.azimuth, self._cam.elevation = 235., -28.
        self.state_name = ''

    def capture(self):
        if getattr(self, 'vid_path', None) is None or self.frame % self.vid_every:
            return
        import cv2
        self._rnd.update_scene(self.env.data, self._cam); a = self._rnd.render()
        self._rnd.update_scene(self.env.data, 'pickup_front'); b = self._rnd.render()
        img = np.concatenate([a, b], 1)[:, :, ::-1].copy()
        cv2.putText(img, f'MuJoCo SIM  frame {self.frame}  {self.state_name}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        cv2.putText(img, 'robot-frame view (world moves)', (8, 350), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
        cv2.putText(img, 'front camera', (488, 350), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
        self.vid_frames.append(img)

    def finish_video(self):
        if getattr(self, 'vid_path', None) is None or not self.vid_frames:
            return None
        import cv2, subprocess
        raw = self.vid_path.with_suffix('.raw.avi'); h, w = self.vid_frames[0].shape[:2]
        vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'MJPG'), 15, (w, h))
        for f in self.vid_frames:
            vw.write(f)
        vw.release()
        ff = os.environ.get('FFMPEG', 'ffmpeg')
        subprocess.run([ff, '-y', '-loglevel', 'error', '-i', str(raw), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '28', str(self.vid_path)], check=True)
        raw.unlink(); self.vid_frames = []
        return str(self.vid_path)

    def camera_position(self):   # front-camera extrinsic (real: the calibrated extrinsic used by real_cube_pose)
        return self.env.data.cam_xpos[self.env.model.camera('pickup_front').id].copy()

    def edge(self):
        return float(self.env.params['edge'])

    def carry_physics(self, on):
        """SIM-ONLY: MuJoCo soft contacts let a cube held at the static carry pose creep down the jaws (~0.1 mm/frame,
        drops after ~150 frames; measured 2026-12-18, seeds 1000-1002). The frozen fixed-base test never held a cube that
        long. While the cube is held (carry, base moves, pre-place hover, place alignment and descent) noslip iterations
        are enabled; they are reset when the jaw opens (p_open), so grasp and release physics stay those of the frozen
        test. Not a robot parameter."""
        self.env.model.opt.noslip_iterations = int(os.environ.get('PHASE4_NOSLIP', '10')) if on else 0

    def gripper(self):
        return float(self.env.measured_joints()[5])

    def held(self):
        return bool(self.env._contacts()[0]) and float(self.env.data.xpos[self.env.box_body[self.se.SOURCE]][2]) > self.env.z0[self.se.SOURCE] + .01

    def ee(self):
        return self.env.fk(self.env.measured_joints())

    # ---- base ----
    def move_base(self, dx, dy, dth_deg):
        """Execute one small base segment (R frame of the segment start). Arm holds its last command. Returns odometry."""
        mj, env, se = self.mj, self.env, self.se
        cmd = np.array([dx, dy, np.radians(dth_deg)])
        actual = cmd*(1 + self.rng.normal(0, [.04, .04, .03])) + self.rng.normal(0, [.003, .003, np.radians(.8)])
        odo = cmd*(1 + self.rng.normal(0, [.01, .01, .01]))
        lin = float(np.linalg.norm(cmd[:2])); ang = float(abs(np.degrees(cmd[2])))
        T = max(lin/V_MAX + V_MAX/A_MAX, ang/W_MAX + .2, .3)
        n = int(np.ceil(T*se.CONTROL_HZ)); dt = 1./se.CONTROL_HZ
        prof = np.array([min(1, (i + .5)/(n*.25), (n - i - .5)/(n*.25)) for i in range(n)]); prof /= prof.sum()
        held = self.held(); m_src = float(env.model.body_mass[env.box_body[se.SOURCE]])
        hit = []
        for i in range(n):
            if self.fault == 'comm_loss' and getattr(self, 'kill_at', None) is not None and self.frame >= self.kill_at:
                self.comm_dead = True
                raise CommLoss('heartbeat lost during base motion')
            inc = actual*prof[i]
            acc = 0. if i in (0, n - 1) else (prof[i] - prof[i - 1])*actual[:2]/dt/dt
            self._shift_world(inc, skip_source=held)
            if held:
                env.data.xfrc_applied[env.box_body[se.SOURCE], :2] = -m_src*np.asarray(acc)   # inertial load of base acceleration
            for _ in range(se.SUBSTEPS):
                mj.mj_step(env.model, env.data)
            env.data.xfrc_applied[:] = 0
            self.frame += 1; self.capture()
            if self.contact_bad():
                hit.append(self.frame)
        self.pose[:2] += rot(self.pose[2]) @ actual[:2]; self.pose[2] += actual[2]
        self.odom[:2] += rot(self.odom[2]) @ odo[:2]; self.odom[2] += odo[2]
        settle = 0
        for _ in range(15):                     # stop and settle
            for _ in range(se.SUBSTEPS):
                mj.mj_step(env.model, env.data)
            self.frame += 1; settle += 1
        return dict(cmd=np.round(cmd, 4).tolist(), odom=np.round(odo, 4).tolist(), frames=n + settle, contact_frames=hit)

    def _shift_world(self, inc, skip_source):
        env, se, mj = self.env, self.se, self.mj
        R = rot(-inc[2]); d = inc[:2]
        for k in (se.SOURCE, se.TARGET):
            if k == se.SOURCE and skip_source:
                continue
            a = env.box_qadr[k]; p = env.data.qpos[a:a+2].copy()
            env.data.qpos[a:a+2] = R @ (p - d)
            q = env.data.qpos[a+3:a+7].copy(); h = -inc[2]/2          # rotate the quaternion about z by -dth
            dq = np.array([np.cos(h), 0, 0, np.sin(h)])
            w1, x1, y1, z1 = dq; w2, x2, y2, z2 = q
            env.data.qpos[a+3:a+7] = [w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                                       w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2]
            env.data.qvel[env.model.jnt_dofadr[env.model.body_jntadr[env.box_body[k]]]:][:6] = 0
        env.target_xy0 = R @ (env.target_xy0 - d)       # keep the 'target knocked' check in the moving frame
        mj.mj_forward(env.model, env.data)

    def contact_bad(self):
        _, collision, target_hit = self.env._contacts()
        return bool(collision) or bool(target_hit)

    # ---- arm (frozen policy / direct IK) ----
    def arm_policy_step(self, delta):
        vec, r, te, tr, info = self.w.step(delta)
        self.vec = vec; self.frame += 1; self.capture()
        return vec, te, tr, info

    def arm_ik_step(self, ee_goal, grip, q_start=None):
        q0 = self.env.prev_sent.copy() if q_start is None else q_start
        q, err = self.env.ik(np.asarray(ee_goal, float), q0, ori_w=.04); q[5] = grip; q[4] = q0[4]
        q = np.clip(q, self.env.limits[:, 0], self.env.limits[:, 1])
        obs, r, te, tr, info = self.env.step(q); self.frame += 1; self.capture()
        return info

    def refresh_policy(self, A_xy=None, B_est=None, A_yaw=None):
        """Hand the relocalised cube estimates to the frozen policy (its t=0 lock), then re-plan from the current state."""
        b = self.w.base; se = self.se
        if A_xy is not None:
            b.cubes[0:2] = np.asarray(A_xy, np.float32); self.env.estimate[se.SOURCE] = np.r_[A_xy, self.env.params['edge']/2, A_yaw or 0.]
            b.cube_yaw = None
        if B_est is not None:
            b.cubes[2:4] = np.asarray(B_est[:2], np.float32); self.env.estimate[se.TARGET] = np.r_[B_est[:2], B_est[2], B_est[3]]
        b.chunk = None; self.env.render_images = True
        self.w.obs = self.env._observe(); self.vec = self.w._vector(self.w.obs); self.w.a_base = b.act(self.w.obs, self.env)

    def privileged_result(self):
        ph = self.env._phase()
        return dict(success=ph['success'], placed=ph['placed'], xy_err_mm=round(1000*ph['stack_xy_err_m'], 1),
                    z_err_mm=round(1000*ph['stack_z_err_m'], 1), yaw_err_deg=round(ph['yaw_err_deg'], 1),
                    target_knocked=ph['target_knocked'], drop=ph['drop'], robot_pose_W=np.round(self.pose, 4).tolist(),
                    odom_W=np.round(self.odom, 4).tolist())


# --------------------------------------------------------------------------------------------------------------------
class ResidualC:
    """paired.py arm C event logic, unchanged. mode decides whether the result reaches the arm."""
    def __init__(self, mode):
        assert mode in MODES
        self.mode = mode; self.model = None
        if mode != 'BASELINE_ONLY':
            from stable_baselines3 import PPO
            import hashlib
            self.model = PPO.load(str(C_ZIP), device='cpu'); self.sha256 = hashlib.sha256(C_ZIP.read_bytes()).hexdigest()
        self.uv, self.u, self.decisions, self.suppressed = [], np.zeros(6), [], 0

    def act(self, w, obs, mode):
        if self.model is None:
            return np.zeros(6)
        wait = getattr(w.base, 'dw_n', 0); u, uv = self.u, self.uv
        if mode == 'align':
            if wait <= 0: uv.clear(); u[:] = 0
            if obs[-1] > 0 and 7 <= wait <= 16:
                ax = w.env.fk_data.site_xmat[w.env.site].reshape(3, 3)[:2, 1].copy(); ax = ax/max(np.linalg.norm(ax), 1e-8)
                dmm = ax*obs[-3]*33. - np.array([-ax[1], ax[0]])*obs[-2]*37.5
                uv.append(5*w.WR_M @ dmm)
            if wait == 16 and len(uv) >= 2:
                s = (2*np.median(uv, axis=0)).astype('f'); u[:2] = EVENT['grasp_gain']*self.model.predict(s, deterministic=True)[0]
                self.decisions.append(dict(kind='grasp', sensor=np.round(s, 3).tolist(), offset_mm=np.round(20*u[:2], 1).tolist()))
        elif mode != 'p_align':
            uv.clear(); u[:] = 0
        elif wait > 0:
            if obs[-1] > 0 and EVENT['when'] - EVENT['window'] < wait <= EVENT['when']:
                uv.append(obs[-3:-1].copy())
            if wait == EVENT['when'] and len(uv) >= 2:
                s = (2*np.median(uv, axis=0)).astype('f'); u[:2] = np.clip(EVENT['gain']*self.model.predict(s, deterministic=True)[0], -1, 1)
                self.decisions.append(dict(kind='place', sensor=np.round(s, 3).tolist(), offset_mm=np.round(20*u[:2], 1).tolist()))
        if self.mode != 'RESIDUAL_ENABLED':
            return np.zeros(6)
        out = u.copy()
        # Double-correction guard: C's grasp sensor IS the wrist-marker offset that the wrist visual servo already corrects
        # (real deploy: STAGE08_WRIST_SERVO=1). Both acting would correct the same error twice -> the grasp component is
        # suppressed whenever the wrist servo is on; likewise the place component when the place servo is on.
        if mode == 'align' and os.environ.get('STAGE08_WRIST_SERVO') == '1':
            out[:2] = 0; self.suppressed += 1
        if mode == 'p_align' and os.environ.get('STAGE08_PLACE_SERVO') == '1':
            out[:2] = 0; self.suppressed += 1
        return out


# --------------------------------------------------------------------------------------------------------------------
class MobileStackSM:
    STATES = ('INIT', 'DETECT_BOTH', 'MOVE_TO_SOURCE', 'STOP_AND_LOCALIZE_A', 'GRASP_A', 'VERIFY_GRASP', 'CARRY_SAFE',
              'MOVE_TO_TARGET', 'STOP_AND_LOCALIZE_B', 'ALIGN_PLACE', 'STACK_A_ON_B', 'RELEASE', 'VERIFY_STACK', 'RETREAT',
              'DONE', 'SAFE_STOP')

    def __init__(self, be, residual_mode='RESIDUAL_SHADOW', frame_budget=3600):
        self.be, self.res = be, ResidualC(residual_mode)
        self.trk, self.budget = Tracker(), frame_budget
        self.state, self.events = 'INIT', []

    def ev(self, state, **kw):
        self.state = state; rec = dict(state=state, frame=self.be.frame, **kw); self.events.append(rec); self.be.state_name = state
        if self.be.log: print(json.dumps(rec, default=str), flush=True)

    def check_budget(self):
        if self.be.frame > self.budget:
            raise SafeStop(f'timeout: {self.be.frame} frames > budget {self.budget}')

    def observe(self, n=8):
        return [self.be.detect() for _ in range(n)]

    def drive_to(self, which, park, exclude_held=False):
        """Closed loop: small segment -> stop -> re-observe, until the cube `which` sits at `park` in R.
        Rules: a TRANSLATION segment is only planned from a fresh sighting of `which` (the observation right after the last
        stop). If the cube is predicted (odometry) to be outside the front camera's view, only ROTATION segments toward
        the prediction are allowed (at most ROT_BLIND_MAX of them). A cube predicted in view but not seen 3 times -> SAFE_STOP."""
        segs, fresh, misses, blind = [], False, 0, 0
        t = getattr(self.trk, which)
        m = self.trk.update(self.observe(), which, exclude_xy=self.be.ee()[:2] if exclude_held else None)
        fresh = m is not None
        for i in range(MAX_SEGMENTS):
            self.check_budget()
            bearing = np.degrees(np.arctan2(t.xy[1], t.xy[0]) - np.arctan2(park[1], park[0]))
            p_rot = rot(-np.radians(bearing)) @ t.xy; d = p_rot - park
            if fresh and abs(bearing) < PARK_TOL_DEG and np.linalg.norm(d) < PARK_TOL_M:
                return segs
            if abs(bearing) >= PARK_TOL_DEG or not fresh:
                if not fresh and in_view(t.xy):
                    raise SafeStop(f'{which} predicted in view but not detected: no blind translation')
                if not fresh:
                    blind += 1
                    if blind > ROT_BLIND_MAX:
                        raise SafeStop(f'{which} not re-acquired after {ROT_BLIND_MAX} blind rotation segments')
                dth = float(np.clip(bearing, -SEG_MAX_DEG, SEG_MAX_DEG)); dxy = np.zeros(2)
            else:
                dth = 0.; dxy = d*min(1., SEG_MAX_M/max(np.linalg.norm(d), 1e-9))
            self._check_keepout(dxy, dth, exclude_held)
            r = self.be.move_base(dxy[0], dxy[1], dth)
            if r['contact_frames']:
                raise SafeStop(f'contact during base motion at frames {r["contact_frames"][:3]}')
            o = r['odom']; self.trk.predict(o[0], o[1], o[2])
            if exclude_held and not self.be.held():
                raise SafeStop('held cube lost during base motion (gripper encoder / contact)')
            held_xy = self.be.ee()[:2] if exclude_held else None
            m = None
            for k in range(3):     # up to 3 re-observations after a stop
                m = self.trk.update(self.observe(), which, exclude_xy=held_xy)
                if m is not None or not in_view(t.xy):
                    break
            fresh = m is not None
            other = 'B' if which == 'A' else 'A'
            if not exclude_held:
                self.trk.update(self.observe(4), other)   # keep the other identity alive when visible (never re-labelled)
            segs.append(dict(cmd=r['cmd'], seen=fresh, xy=np.round(t.xy, 4).tolist(), in_view_pred=bool(in_view(t.xy))))
        raise SafeStop(f'{which} not parked after {MAX_SEGMENTS} segments')

    def _check_keepout(self, dxy, dth, held):
        for t in ([self.trk.B] if held else [self.trk.A, self.trk.B]):
            p = rot(-np.radians(dth)) @ (t.xy - dxy)
            if p[0] < KEEP_OUT['x'] and abs(p[1]) < KEEP_OUT['y']:
                raise SafeStop(f'planned move would bring {t.name} into the chassis keep-out zone ({np.round(p, 3)})')

    def run(self):
        be = self.be
        try:
            self.ev('INIT', scene=be.reset(), residual=self.res.mode, gripper=round(be.gripper(), 1))
            info = self.trk.init_both(self.observe(15)); self.ev('DETECT_BOTH', **info)
            self.ev('MOVE_TO_SOURCE', segments=self.drive_to('A', GRASP_PARK))
            m = self.trk.update(self.observe(12), 'A')
            if m is None:
                raise SafeStop('A not relocalised after parking')
            self.ev('STOP_AND_LOCALIZE_A', A=np.round(m, 4).tolist())
            if be.fault == 'grasp_fail':     # disturbance: A pushed 25 mm right after localisation (stale estimate)
                a = be.env.box_qadr[be.se.SOURCE]; be.env.data.qpos[a+1] -= .025; be.mj.mj_forward(be.env.model, be.env.data)
            be.refresh_policy(A_xy=self.trk.A.xy, B_est=np.r_[self.trk.B.xy, self.trk.B.z, self.trk.B.yaw], A_yaw=self.trk.A.yaw)
            # GRASP_A: frozen ACT + IK skills (+ C) until the lift skill hands back
            seen = set(); delta = np.zeros(6)
            while True:
                self.check_budget()
                mode = be.w.base.mode
                delta = self.res.act(be.w, be.vec, mode)
                vec, te, tr, info = be.arm_policy_step(delta); seen.add(str(be.w.base.mode))
                b = be.w.base
                if te or tr:
                    raise SafeStop(f'episode ended during GRASP_A: {json.dumps({k: info["phase"][k] for k in ("drop", "target_knocked", "cube_lost")})}')
                if b.mode is None and getattr(b, 'assisted', 0) == 1 and 'lift' in seen:
                    break
                if b.mode is None and getattr(b, 'assisted', 0) == 2:
                    raise SafeStop('policy started placing without a base move (unexpected)')
            self.ev('GRASP_A', modes=sorted(seen))
            g = [be.gripper() for _ in range(1)]; z = float(be.ee()[2])
            ok = bool(getattr(be.w.base, 'lifted_ok', False)) and 11. < g[0] < 30. and z > .04
            self.ev('VERIFY_GRASP', gripper_pct=round(g[0], 1), ee_z_mm=round(1000*z, 1), lifted_ok=bool(getattr(be.w.base, 'lifted_ok', False)), ok=ok)
            if not ok:
                raise SafeStop('grasp not confirmed (gripper encoder / lift): no carry move')
            be.carry_physics(True)
            grip_cmd = float(be.env.prev_sent[5]) if os.environ.get('PHASE4_CARRY_GRIP') is None else max(0., be.gripper() - float(os.environ['PHASE4_CARRY_GRIP'])); g0 = be.ee().copy(); n = int(np.ceil(np.linalg.norm(CARRY_EE - g0)/.002))
            for i in range(n + 60):       # 2 mm/frame straight line, then settle
                be.arm_ik_step(g0 + (CARRY_EE - g0)*min(1., (i + 1)/n), grip_cmd)
                if i > n + 10 and np.linalg.norm(be.ee() - CARRY_EE) < .008:
                    break
            e = be.ee()
            if np.linalg.norm(e - CARRY_EE) > .02 or not be.held():
                raise SafeStop(f'carry pose not reached or cube lost (ee {np.round(e, 3)}, held {be.held()})')
            self.ev('CARRY_SAFE', ee=np.round(e, 4).tolist(), gripper_pct=round(be.gripper(), 1))
            if be.fault == 'lose_B':
                be.hide_B = True
            if be.fault == 'comm_loss':
                be.kill_at = be.frame + 20
            self.ev('MOVE_TO_TARGET', segments=self.drive_to('B', PLACE_PARK, exclude_held=True))
            m = self.trk.update(self.observe(12), 'B', exclude_xy=be.ee()[:2])
            if m is None:
                raise SafeStop('B not relocalised after parking: no blind stacking')
            self.ev('STOP_AND_LOCALIZE_B', B=np.round(m, 4).tolist(), held=be.held())
            # ALIGN_PLACE entry: bring the held A from the carry pose to a hover above B's fresh estimate (IK, 2 mm/frame),
            # then hand over to the frozen place skill (its trigger: hand within 12 cm of the target, lifted, grip 11-30 %)
            from stage08.policies import PLACE_HAND_OFF
            hover = np.r_[m[:2] - PLACE_HAND_OFF[:2], PRE_PLACE_Z]; s0 = be.ee().copy(); grip_cmd = float(be.env.prev_sent[5])
            n = int(np.ceil(np.linalg.norm(hover - s0)/.002))
            for k in range(n + 15):
                be.arm_ik_step(s0 + (hover - s0)*min(1., (k + 1)/n), grip_cmd)
            if not be.held() or not 11. < be.gripper() < 30.:
                raise SafeStop(f'cube not held at the pre-place hover (gripper {be.gripper():.1f} %)')
            self.ev('ALIGN_PLACE', pre_place_ee=np.round(be.ee(), 4).tolist(), gripper_pct=round(be.gripper(), 1))
            be.refresh_policy(B_est=m)
            if be.w.base.mode != 'p_align':
                raise SafeStop(f'place skill did not engage (mode {be.w.base.mode})')
            seen, last = set(), None
            while True:
                self.check_budget()
                mode = be.w.base.mode
                if mode != last:
                    self.ev({'p_align': 'ALIGN_PLACE', 'p_roll': 'ALIGN_PLACE', 'p_down': 'STACK_A_ON_B', 'p_servo': 'STACK_A_ON_B',
                             'p_final': 'STACK_A_ON_B', 'p_open': 'RELEASE', 'p_up': 'RETREAT'}.get(str(mode), self.state), skill=str(mode))
                    last = mode
                if mode == 'p_open':
                    be.carry_physics(False)     # release / retreat with the frozen-test physics
                delta = self.res.act(be.w, be.vec, mode)
                vec, te, tr, info = be.arm_policy_step(delta); seen.add(str(be.w.base.mode))
                ph = info['phase']
                if ph['drop'] or ph['target_knocked'] or ph['cube_lost']:
                    raise SafeStop(f'place failure: drop={ph["drop"]} knocked={ph["target_knocked"]}')
                if te or tr or be.w.base.mode == 'done':
                    break
            # RETREAT: rise 4 cm, then move the open gripper aside so the front camera sees the place spot
            g0 = be.ee().copy(); via = g0 + np.r_[0, 0, .04]
            for goal, n in ((via, 25), (RETREAT_EE, int(np.ceil(np.linalg.norm(RETREAT_EE - via)/.002)))):
                s0 = be.ee().copy() if goal is RETREAT_EE else g0
                for k in range(n + 10):
                    be.arm_ik_step(s0 + (goal - s0)*min(1., (k + 1)/n), 60.)
            self.ev('RETREAT', ee=np.round(be.ee(), 4).tolist())
            # VERIFY_STACK (real-obtainable, front camera + its extrinsic only): the table-plane estimator puts a marker that
            # sits one cube higher FARTHER along the same camera ray (low camera: ~0.3-0.4 m farther, noisy in range but not
            # in bearing). Stack verified if, in >= 60 % of 10 frames, a marker lies on B's camera bearing (< 4 deg) and
            # >= 0.12 m beyond B's tracked range.
            c = be.camera_position()[:2]; vb = self.trk.B.xy - c; rb = np.linalg.norm(vb)
            def raised(e):
                ve = np.asarray(e[:2]) - c
                ang = np.degrees(np.arccos(np.clip(ve @ vb/(np.linalg.norm(ve)*rb + 1e-9), -1, 1)))
                return ang < 4. and np.linalg.norm(ve) > rb + .12
            frames = self.observe(10); hit = [any(raised(e) for e in f) for f in frames]
            ok = np.mean(hit) >= .6
            self.ev('VERIFY_STACK', raised_marker_on_B_ray=[int(h) for h in hit], markers_total=[len(f) for f in frames],
                    vision_ok=bool(ok))
            if not ok:
                raise SafeStop('stack not confirmed by the front camera')
            self.ev('DONE')
        except (SafeStop, CommLoss) as exc:
            self.safe_stop(exc)
        return self.summary()

    def safe_stop(self, exc):
        be = self.be
        # base: zero velocity (sim: no further base motion). arm: hold the measured pose, gripper keeps its last command
        # (STS3215 holds its goal while torque is on; on serial loss the real servos keep the last goal).
        held = be.held(); q = be.env.measured_joints(); q[5] = float(be.env.prev_sent[5])
        for _ in range(10):
            be.env.step(q); be.frame += 1
        self.ev('SAFE_STOP', reason=f'{type(exc).__name__}: {exc}', held_cube=held, gripper_cmd=round(float(q[5]), 1))

    def summary(self):
        r = self.be.privileged_result()
        return dict(seed=self.be.seed, fault=self.be.fault, residual=self.res.mode, final_state=self.state, frames=self.be.frame,
                    states=[e['state'] for e in self.events], residual_decisions=self.res.decisions, scene=self.be.scene,
                    events=self.events, **r)


# --------------------------------------------------------------------------------------------------------------------
def merge_close(dets, r=.025):
    """The real detector can report one physical cube more than once (2026-12-18 dry run: 3-4 markers for 2 cubes,
    e.g. (0.332,-0.077) and (0.344,-0.060)). Detections closer than r are merged (median)."""
    out = []
    for e in sorted(dets, key=lambda e: e[0]):
        for g in out:
            if np.linalg.norm(np.median(g, 0)[:2] - e[:2]) < r:
                g.append(e); break
        else:
            out.append([e])
    return [np.median(g, 0) for g in out]


def real_dryrun(front='8&37e57649&0&0000', frames=20):
    """READ-ONLY on the real robot: front camera only, no serial port. DETECT_BOTH + identity + the first planned base
    segment, printed, never executed. Real chassis motion is not implemented (direction/odometry unverified)."""
    sys.path[:0] = [str(ROOT / 'capture'), str(ROOT)]
    import win_runtime  # noqa: F401
    from win_cameras import open_camera
    from stage08.real_cube_pose import detect
    cam = open_camera(front); dets = []
    try:
        for i in range(frames + 10):
            r = cam.read(); fr = r[1] if isinstance(r, tuple) else r
            if i >= 10 and fr is not None:
                dets.append(merge_close([np.r_[d['xyz'], d['yaw_deg']] for d in detect(fr) if np.linalg.norm(d['xyz'][:2]) < VISION_RANGE_M]))
    finally:
        cam.release() if hasattr(cam, 'release') else cam.close()
    trk = Tracker()
    try:
        info = trk.init_both(dets)
    except SafeStop as exc:
        return dict(state='SAFE_STOP', reason=str(exc), detections_per_frame=[len(d) for d in dets],
                    first_frame=[np.round(e, 3).tolist() for e in (dets[0] if dets else [])], motor_writes=0, serial_opened=False)
    t = trk.A; bearing = np.degrees(np.arctan2(t.xy[1], t.xy[0]) - np.arctan2(GRASP_PARK[1], GRASP_PARK[0]))
    p_rot = rot(-np.radians(bearing)) @ t.xy; d = p_rot - GRASP_PARK
    plan = dict(rotate_deg=round(float(np.clip(bearing, -SEG_MAX_DEG, SEG_MAX_DEG)), 1) if abs(bearing) >= PARK_TOL_DEG else 0.,
                then_translate_m=np.round(d*min(1., SEG_MAX_M/max(np.linalg.norm(d), 1e-9)), 3).tolist(),
                remaining_to_park_m=np.round(d, 3).tolist(), executed=False)
    return dict(detect_both=info, first_segment_plan=plan, motor_writes=0, serial_opened=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sim'); s.add_argument('--seeds', type=int, nargs='+', required=True)
    s.add_argument('--residual', choices=MODES, default='RESIDUAL_SHADOW')
    s.add_argument('--fault', choices=('none', 'lose_B', 'grasp_fail', 'comm_loss', 'timeout'), default='none')
    s.add_argument('--out', type=Path, required=True); s.add_argument('--verbose', action='store_true')
    s.add_argument('--wrist-servo', action='store_true', help='add the real-deploy wrist servo + place roll (REAL_SKILLS_ENV)')
    s.add_argument('--video', action='store_true', help='write <out>/demo_<seed>_<residual>.mp4 (off by default: disk)')
    r = sub.add_parser('real-dryrun')
    r.add_argument('--residual', choices=MODES, default='RESIDUAL_SHADOW')
    a = ap.parse_args(argv)
    if a.cmd == 'real-dryrun':
        if a.residual == 'RESIDUAL_ENABLED':
            raise SystemExit('RESIDUAL_ENABLED is refused on the real robot without separate on-site authorisation')
        print(json.dumps(real_dryrun(), indent=1)); return 0
    import torch
    torch.set_num_threads(2)
    a.out.mkdir(parents=True, exist_ok=True)
    if getattr(a, 'wrist_servo', False):
        EXTRA_ENV.update(REAL_SKILLS_ENV)
    for seed in a.seeds:
        t0 = time.time()
        be = SimBackend(seed, fault=a.fault, log=a.verbose)
        sm = MobileStackSM(be, a.residual, frame_budget=300 if a.fault == 'timeout' else 3600)
        if a.video:
            be.start_video(a.out/f'demo_{seed}_{a.residual}_{a.fault}.mp4')
        res = sm.run(); res['seconds'] = round(time.time() - t0, 1); res['extra_env'] = dict(EXTRA_ENV)
        if a.video:
            res['video'] = be.finish_video(); be.vid_path = None
        with (a.out/'episodes.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(res, default=str) + '\n')
        print(seed, a.residual, a.fault, res['final_state'], 'success' if res['success'] else '-', res['xy_err_mm'], res['yaw_err_deg'],
              res['seconds'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
