"""T-R01/T-R04: two-cube stacking environment built on the historical LeKiwi + SO-101 MuJoCo model.

Reuses `box_policy.pickup.build.make_model` (manufacturer SO-101 on the course LeKiwi, free cubes,
calibrated front camera) and the PickupEnv conventions. Additions for the stacking task:
  * second cube as the stacking target, stack success / release / stability state machine;
  * current register-verified calibration (my_lekiwi_ext_20261215) for joint limits and the
    real-unit <-> model-angle map (deg about calibrated range mid; gripper % open);
  * 30 Hz control in the same units as the real recorder / ACT (`sent_action`);
  * documented domain randomisation for every UNKNOWN physical parameter (see real_audit.UNKNOWN);
  * a wrist camera (UNVERIFIED mount) so a dual-RGB ACT can be queried in simulation.
Privileged simulator state is returned only in `info['privileged']` for reward / scoring /
an explicitly asymmetric critic; the actor observation contains only real-obtainable signals.
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import json
import os
from contextlib import contextmanager
from pathlib import Path

if os.name != 'nt':
    os.environ.setdefault('MUJOCO_GL', 'egl')   # Windows uses the default WGL context
setup_sys_path()  # adds third_party/lekiwi_cube_pickup (box_policy) to sys.path
import cv2
import gymnasium as gym
import mujoco
import numpy as np
import yaml
from box_policy.pickup.build import NAMES, ROOT as BOX_ROOT, make_model

CALIBRATION = (REPO / r"calibration/robots/lekiwi/my_lekiwi_ext_20261215.json")
DPC = 360 / 4095
CONTROL_HZ = 30
SUBSTEPS = 17                      # 17 x 2 ms = 34 ms ~ measured 32 ms real period
REST_POSE = np.array([2.4, -98.5, 97.2, 72.7, 67.2, 1.4])   # median start of real stacking demos
RATE_LIMIT = np.array([4, 4, 4, 4, 4, 5.])                 # deg|% per step = recorder 120 deg/s, 150 %/s @30 Hz
SOURCE, TARGET, SPARE = 1, 2, 3
# ---- Stage08 sim adaptation (diagnosis after the failed ACT-only screen, runs/stage08-adapt/) ----
# Opt-in per factor so each one's contribution can be measured; '' reproduces the frozen Stage08 env.
ADAPT_FACTORS = ('pose', 'gripper', 'visual', 'contact', 'camera', 'servo', 'jaw', 'recorder', 'estimator')
# 'estimator': the cube estimate follows the real estimator (stage08/real_cube_pose.py): front-camera ray through the noisy
# marker position intersected with the table plane z = edge/2 -> a lifted/stacked cube is biased along the ray (real V6
# trial 2026-12-16: carried-cube estimate ~20 mm off -> released 26 mm from the target).
# 'recorder': exact real recorder limiter (win_record_episode.targets_with_diag): step limit vs the PREVIOUS sent target
# (+-4 deg, +-5 %/frame) intersected with a +-6 deg / +-20 % window around the measured encoders; and the measured
# command->encoder lag of T3 (3-4 frames, runs/stage08-adapt/t3_fit.json). Off = old env (limit vs measured, delay 1-3).
LOOKAHEAD = np.array([6, 6, 6, 6, 6, 20.])
REAL_DELAY = (3, 4)
# Real jaws (T5 photos, geometry.json): bare 3D-printed PLA/PETG, serrated inner faces, stepped distal tip, no rubber pads.
# 'jaw': pad friction = hard plastic (priority over the cube's), plus an inward step at each pad's distal end.
# Hook protrusion/height are ESTIMATED from photos (not caliper-measured) and randomised.
JAW = dict(mu=(1.1, 1.4, 1.2), hook_mm=(0.1, 3., 2.), hook_h=.006)   # mu NOT measured: effective serrated-jaw friction calibrated so expert carry drops match real (~0 in 70 demos); smooth-PLA .5-.9 gave 5-11/20 drops
# Real static tracking bias measured - commanded (deg), 75 real episodes, runs/stage08-adapt/servo_fit.json:
# shoulder_lift median +0.62 (p10 .26, p90 2.9), elbow_flex +1.49 (p10 .18, p90 2.55): load-dependent sag.
SERVO_BIAS = dict(lo=[0, .2, .3, -.3, 0, 0], hi=[0, 1.6, 2.6, .6, 0, 0])
# Front camera extrinsic fitted against the arm (54 real episodes: frame-0 source-cube pixel vs follower-FK grasp centre),
# runs/stage08-adapt/front_extrinsic_fk.json: median 12.8 mm vs 78 mm for the CAD/visual mount. World frame, base at origin.
FRONT_CAM_FIT = dict(pitch_deg=6.5, yaw_deg=-6.5, pos=(.22, 0., .059))
TRAIN_FIRST_FRAMES = np.array(json.loads((Path(__file__).with_name('train_first_frames.json')).read_text(encoding='utf-8-sig'))['first_frames'])
# Gripper % -> hinge: slope = calibration travel 1455 counts / 100 % = 1.28 deg/%; offset anchors the real
# contact evidence (cube 30 mm held at measured 15.2 %, audit.json) to the sim pad gap of 30 mm (hinge 14.66 deg).
GRIP_ADAPT = dict(scale=1.28, off=14.66 - 1.28*15.2)   # v1 (pad-gap geometry) - REJECTED by real replay: sim hold 10.3 % vs real 15.1 %
# v2: fitted on real-trajectory replay (runs/stage08-adapt/replay): old map read the cube hold at +1.4 % vs real -> off +1.5 deg
GRIP_ADAPT = dict(scale=1.1, off=-8.5)


def calibration(path=CALIBRATION):
    c = json.loads(Path(path).read_text())
    lo = np.array([c['arm_' + n]['range_min'] for n in NAMES], float)
    hi = np.array([c['arm_' + n]['range_max'] for n in NAMES], float)
    half = (hi - lo) * DPC / 2
    limits = np.c_[-half, half]; limits[5] = [0, 100]
    # LeRobot "new calibration": count 2047 is the model zero; recorder degrees are about mid(range).
    mid_offset = ((lo + hi) / 2 - 2047.5) * DPC
    mid_offset[5] = 0
    return dict(limits=limits, mid_offset=mid_offset, sha=__import__('hashlib').sha256(Path(path).read_bytes()).hexdigest())


@contextmanager
def _extended_spec(edit):
    """Run `edit(spec)` right before make_model compiles, without duplicating make_model."""
    original = mujoco.MjSpec.compile
    def compile_with_edit(self, *a, **k):
        if self.body('base_plate_layer1-v5-1') is not None:
            edit(self)
        return original(self, *a, **k)
    mujoco.MjSpec.compile = compile_with_edit
    try:
        yield
    finally:
        mujoco.MjSpec.compile = original


def _visual_spec(spec):
    """Appearance only (no collisions): neutral room walls/ceiling, speckled grey carpet floor,
    real-like wrist camera mount (centred between the jaws, jaws at the image bottom, as in real frames)."""
    w = spec.worldbody
    for name, pos, size in [('wall_n', [3, 0, 1.5], [.02, 3, 1.5]), ('wall_s', [-3, 0, 1.5], [.02, 3, 1.5]),
                            ('wall_e', [0, 3, 1.5], [3, .02, 1.5]), ('wall_w', [0, -3, 1.5], [3, .02, 1.5]),
                            ('ceiling', [0, 0, 3], [3, 3, .02])]:
        g = w.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=[.78, .78, .76, 1])
        g.contype = 0; g.conaffinity = 0
    t = spec.add_texture(name='carpet', type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                         width=512, height=512, rgb1=[.42, .42, .42], rgb2=[.42, .42, .42],
                         mark=mujoco.mjtMark.mjMARK_RANDOM, markrgb=[.62, .62, .60], random=.35)
    m = spec.add_material(name='carpet_mat', reflectance=0., specular=.05, shininess=.1, texrepeat=[30, 30])
    m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'carpet'
    for g in w.geoms:
        if g.name == 'floor':
            g.material = 'carpet_mat'
    grip = spec.body('so101/gripper')
    c, tgt = np.array([.018, .065, .02]), np.array([.018, 0., -.25])   # chosen by jaw-layout match, runs/stage08-adapt/wrist_grid.png
    f = (tgt - c)/np.linalg.norm(tgt - c); up = np.array([0, 1., 0]); up = up - up @ f*f; up /= np.linalg.norm(up)
    x = np.cross(up, -f)
    cam = grip.add_camera(name='wrist_rgb_v2', pos=c, fovy=80.)
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES; cam.alt.xyaxes = [*x, *up]


def _jaw_spec(spec):
    P, h = JAW['hook_mm'][1]/1000, JAW['hook_h']
    for body, pos, size in (('so101/gripper', [-.008 + P/2, 0, -.100 + h/2], [P/2, .009, h/2]),                 # inward +x, distal -z
                            ('so101/moving_jaw_so101_v1', [-.006 - P/2, -.080 + h/2, .0189], [P/2, h/2, .009])):  # inward -x, distal -y
        g = spec.body(body).add_geom(name=body + '_contact_pad_hook', type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size,
                                     rgba=[.06, .06, .06, 1])
        g.contype, g.conaffinity, g.condim, g.priority = 4, 1, 4, 1


def _add_wrist_camera(spec):
    grip = spec.body('so101/gripper')
    # Mount position follows the vendor wrist_camera_mount body; orientation targets a point ahead of
    # the jaws. Physical wrist camera intrinsics/extrinsics are UNKNOWN for the current lens.
    grip.add_body(name='wrist_cam_target', pos=[.0071, 0, -.13])
    cam = grip.add_camera(name='wrist_rgb', pos=[-.035, .0, -.03], fovy=70.)
    cam.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
    cam.targetbody = 'wrist_cam_target'


class StackEnv(gym.Env):
    metadata = {'render_fps': CONTROL_HZ}

    def __init__(self, randomize=True, render_images=False, max_steps=900, offset_mode='calib_mid',
                 action_delay=(1, 3), cube_edge=.030, adapt=None):
        # extra transport delay: 2 steps reproduces the real 3-frame command->measured lag
        # (runs/stage08-real2sim/servo_lag.json); randomised 1-3 around it.
        self.base_edge = cube_edge
        self.adapt = set(os.environ.get('STAGE08_ADAPT', '').split(',') if adapt is None else adapt) - {''}
        assert self.adapt <= set(ADAPT_FACTORS), self.adapt
        edits = [_add_wrist_camera] + ([_visual_spec] if 'visual' in self.adapt else []) + ([_jaw_spec] if 'jaw' in self.adapt else [])
        edit = lambda s: [f(s) for f in edits]
        with _extended_spec(edit):
            self.model = make_model(cube_edge)
        self.data = mujoco.MjData(self.model)
        self.fk_data = mujoco.MjData(self.model)        # nominal encoder-FK, never sees true offsets
        cal = calibration()
        self.cal_sha = cal['sha']
        self.limits = cal['limits']
        self.nominal_offset = cal['mid_offset'] if offset_mode == 'calib_mid' else np.zeros(6)
        self.randomize, self.render_images, self.max_steps = randomize, render_images, max_steps
        self.action_delay = REAL_DELAY if ('recorder' in self.adapt and action_delay == (1, 3)) else action_delay
        j = lambda n: self.model.joint('so101/' + n)
        self.qadr = np.array([j(n).qposadr[0] for n in NAMES])
        self.dadr = np.array([j(n).dofadr[0] for n in NAMES])
        self.act = np.array([self.model.actuator('so101/' + n).id for n in NAMES])
        self.site = self.model.site('so101/grasp_center').id
        self.box_body = {k: self.model.body(f'pickup_box_{k}').id for k in (1, 2, 3)}
        self.box_qadr = {k: self.model.joint(f'pickup_box_{k}_free').qposadr[0] for k in (1, 2, 3)}
        self.box_geoms = {k: [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == self.box_body[k]] for k in (1, 2, 3)}
        self.fingers = {self.model.body('so101/gripper').id, self.model.body('so101/moving_jaw_so101_v1').id}
        names = [self.model.body(i).name for i in range(self.model.nbody)]
        self.robot = {i for i, n in enumerate(names) if i and not n.startswith('pickup_box') and n != 'target_block'}
        self.arm_links = {i for i, n in enumerate(names) if n.startswith('so101/') and n != 'so101/base'}
        self.nominal = dict(geom_size=self.model.geom_size.copy(), geom_pos=self.model.geom_pos.copy(),
                            geom_rbound=self.model.geom_rbound.copy(), geom_aabb=self.model.geom_aabb.copy(), mass=self.model.body_mass.copy(),
                            inertia=self.model.body_inertia.copy(), friction=self.model.geom_friction.copy(),
                            gain=self.model.actuator_gainprm.copy(), bias=self.model.actuator_biasprm.copy())
        # joint ranges from the CURRENT calibration (historical model used an archived short-range file)
        for i, n in enumerate(NAMES[:5]):
            lo, hi = np.radians(self.limits[i] + self.nominal_offset[i])
            jid = j(n).id
            self.model.jnt_range[jid] = [max(lo, -np.pi), min(hi, np.pi)]
            self.model.actuator_ctrlrange[self.act[i]] = self.model.jnt_range[jid]
        self.model.jnt_range[j('gripper').id] = np.radians([-10, 100])
        # cameras
        self.renderer = None
        intr = yaml.safe_load((BOX_ROOT/'assignment4/config/camera_intrinsics.yaml').read_text())
        K = np.array(intr['camera_matrix']['data']).reshape(3, 3); D = np.array(intr['distortion_coefficients']['data'])
        yy, xx = np.indices((480, 640), dtype=np.float32)
        norm = cv2.undistortPoints(np.stack([xx, yy], -1).reshape(-1, 1, 2), K, D).reshape(480, 640, 2)
        self.mapx = (norm[..., 0]*K[1, 1] + 320).astype(np.float32); self.mapy = (norm[..., 1]*K[1, 1] + 240).astype(np.float32)
        self.wrist_cam = 'wrist_rgb'
        if 'visual' in self.adapt:
            self._visual_model()
        if 'camera' in self.adapt:
            self._front_camera(**FRONT_CAM_FIT)
        self.action_space = gym.spaces.Box(self.limits[:, 0].astype(np.float32), self.limits[:, 1].astype(np.float32))
        self.observation_space = gym.spaces.Dict({})  # dict of real-obtainable signals, see _observe()
        self.params = {}

    # ---------- unit conversion (real recorder units <-> model radians) ----------
    def _visual_model(self):
        """Matte-black arm, no floor reflection, brighter neutral light (DOMAIN_GAP_SUMMARY: sim V 0.20 vs real 0.51,
        S 0.35 vs 0.12; real links are black). Spare parked cube and helper pads hidden from cameras."""
        m = self.model
        for i in range(m.nmat):
            n = m.material(i).name
            if n.startswith('so101/') or 'lekiwi' in n.lower() or 'base' in n.lower():
                m.mat_rgba[i] = [.06, .06, .06, 1]; m.mat_specular[i] = .15; m.mat_shininess[i] = .2
            m.mat_reflectance[i] = 0.
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if b in self.robot and m.geom_matid[g] < 0 and m.geom_rgba[g, 3] > .5:
                m.geom_rgba[g, :3] = .06
            if 'contact_pad' in m.geom(g).name or b == self.box_body[SPARE]:
                m.geom_rgba[g, 3] = 0.
        m.vis.headlight.ambient[:] = .45; m.vis.headlight.diffuse[:] = .45; m.vis.headlight.specular[:] = .05
        m.light_diffuse[:] = .45; m.light_specular[:] = .05; m.light_castshadow[:] = 0   # real scene: diffuse office light
        m.site_rgba[:, 3] = 0.
        # near clip in metres per camera: front 12 cm hides base structure that real front frames never show
        # (front extrinsic relative to the base is UNVERIFIED; v1 render with 12.7 cm matched the real layout);
        # wrist needs 4 mm, otherwise the jaws (within ~5 cm) are clipped away.
        self.znear_m = {'pickup_front': .12, 'wrist_rgb_v2': .004}
        self.wrist_cam = 'wrist_rgb_v2'

    def _front_camera(self, pitch_deg, yaw_deg, pos):
        m, d = self.model, mujoco.MjData(self.model); mujoco.mj_forward(m, d)
        cid = m.camera('pickup_front').id; b = m.cam_bodyid[cid]
        p, y = np.radians(pitch_deg), np.radians(yaw_deg)
        Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
        opt, right, up = Rz @ [np.cos(p), 0, np.sin(p)], Rz @ [0, -1., 0], Rz @ [-np.sin(p), 0, np.cos(p)]
        Rw = np.c_[right, up, -opt]; Rb = d.xmat[b].reshape(3, 3)
        q = np.zeros(4); mujoco.mju_mat2Quat(q, (Rb.T @ Rw).ravel())
        m.cam_pos[cid] = Rb.T @ (np.asarray(pos) - d.xpos[b]); m.cam_quat[cid] = q
        m.cam_mode[cid] = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
        if hasattr(self, 'znear_m'):
            self.znear_m['pickup_front'] = .02

    def to_model(self, q, offset=None, grip_scale=1.1):
        off = self.true_offset if offset is None else offset
        return np.r_[np.radians(q[:5] + off[:5]), np.radians(self.params.get('grip_off', -10.) + grip_scale*q[5])]

    def from_model(self, qm, offset=None, grip_scale=1.1):
        off = self.true_offset if offset is None else offset
        return np.r_[np.degrees(qm[:5]) - off[:5], (np.degrees(qm[5]) - self.params.get('grip_off', -10.))/grip_scale]

    def measured_joints(self):
        """What the servo encoders report, in recorder units."""
        return self.from_model(self.data.qpos[self.qadr], grip_scale=self.params.get('grip_scale', 1.1))

    def fk(self, q_real):
        """Encoder-driven forward kinematics with NOMINAL calibration (deployable)."""
        self.fk_data.qpos[:] = self.data.qpos
        self.fk_data.qpos[self.qadr] = self.to_model(q_real, offset=self.nominal_offset)
        mujoco.mj_kinematics(self.model, self.fk_data)
        return self.fk_data.site_xpos[self.site].copy()

    def fk_yaw(self, q_real):
        """World yaw (deg, mod 90) of the gripper finger axis from nominal encoder FK."""
        self.fk(q_real)
        R = self.fk_data.site_xmat[self.site].reshape(3, 3)
        return (np.degrees(np.arctan2(R[1, 1], R[0, 1])) + 45) % 90 - 45

    def ik(self, position, start, yaw=None, ori_w=.04):
        """Damped least squares on nominal FK, gripper pointing down (reuses PickupEnv.ik scheme).
        ori_w: orientation lever arm (m); smaller = position priority (lets the tool tilt at the reach limit)."""
        q = np.array(start, float).copy()
        def task(q):
            self.fk_data.qpos[self.qadr] = self.to_model(q, offset=self.nominal_offset)
            mujoco.mj_kinematics(self.model, self.fk_data)
            rot = self.fk_data.site_xmat[self.site].reshape(3, 3)
            return np.r_[self.fk_data.site_xpos[self.site], ori_w*rot[:, 0]]
        self.fk_data.qpos[:] = self.data.qpos
        goal = np.r_[position, ori_w*np.array([0, 0, -1.])]
        for _ in range(120):
            cur = task(q); err = goal - cur
            if np.linalg.norm(err) < 1e-5:
                break
            J = np.zeros((6, 4))
            for k in range(4):
                o = q.copy(); o[k] += .01; J[:, k] = (task(o) - cur)/np.radians(.01)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4*np.eye(6), err)
            q[:4] = np.clip(q[:4] + np.clip(np.degrees(dq), -5, 5), self.limits[:4, 0], self.limits[:4, 1])
        return q, float(np.linalg.norm(task(q)[:3] - position))

    # ---------- randomisation ----------
    def _sample_params(self, rng, options):
        r = self.randomize
        u = lambda lo, hi, nom: float(rng.uniform(lo, hi)) if r else nom
        p = dict(edge=u(.028, .036, self.base_edge), mass=u(.015, .045, .025), friction=u(.5, 1.4, 1.2),
                 kp_scale=u(.8, 1.2, 1.), grip_scale=u(1.0, 1.2, 1.1),
                 # FK-consistency check bounds the systematic map error to a few mm -> about +-1 deg
                 offset_noise=(rng.uniform(-1, 1, 6)*np.r_[1, 1, 1, 1, 1, 0]) if r else np.zeros(6),
                 delay=int(rng.integers(self.action_delay[0], self.action_delay[1] + 1)) if r else int(round(np.mean(self.action_delay))),
                 vision_sigma=u(.002, .005, .003), vision_bias=(rng.uniform(-.005, .005, 3)*[1, 1, .3]*float(os.environ.get('STAGE08_VISION_SCALE', '1'))) if r else np.zeros(3))   # STAGE08_VISION_SCALE: robustness stress test only
        if 'gripper' in self.adapt:
            p.update(grip_scale=u(GRIP_ADAPT['scale']*.95, GRIP_ADAPT['scale']*1.05, GRIP_ADAPT['scale']), grip_off=u(GRIP_ADAPT['off'] - 1.5, GRIP_ADAPT['off'] + 1.5, GRIP_ADAPT['off']))
        if 'pose' in self.adapt:
            p['start_index'] = int(rng.integers(len(TRAIN_FIRST_FRAMES)))
        if 'visual' in self.adapt and r:
            p['img_gain'] = float(rng.uniform(.85, 1.15)); p['img_sat'] = float(rng.uniform(.7, 1.1))
        if 'jaw' in self.adapt:
            p['jaw_mu'] = u(JAW['mu'][0], JAW['mu'][1], JAW['mu'][2]); p['hook_mm'] = u(JAW['hook_mm'][0], JAW['hook_mm'][1], JAW['hook_mm'][2])
        if 'servo' in self.adapt:
            lo, hi = np.array(SERVO_BIAS['lo']), np.array(SERVO_BIAS['hi'])
            p['servo_bias'] = rng.uniform(lo, hi) if r else (lo + hi)/2
        p.update(options.get('params', {}))
        if os.environ.get('STAGE08_PARAMS_OVERRIDE'):   # opt-in: real-feedback parameters (stage08/real_feedback.py)
            import json as _json
            ov = _json.loads(open(os.environ['STAGE08_PARAMS_OVERRIDE'], encoding='utf-8').read()).get('params', {})
            p.update({k: (np.asarray(v, float) if isinstance(v, list) else v) for k, v in ov.items()})
        return p

    def _apply_params(self, p):
        m, n = self.model, self.nominal
        m.geom_size[:] = n['geom_size']; m.geom_pos[:] = n['geom_pos']; m.geom_rbound[:] = n['geom_rbound']
        m.geom_aabb[:] = n['geom_aabb']
        m.body_mass[:] = n['mass']; m.body_inertia[:] = n['inertia']; m.geom_friction[:] = n['friction']
        m.actuator_gainprm[:] = n['gain']; m.actuator_biasprm[:] = n['bias']
        s = p['edge']/self.base_edge
        for k in (SOURCE, TARGET, SPARE):
            for g in self.box_geoms[k]:
                m.geom_size[g] = n['geom_size'][g]*s; m.geom_pos[g] = n['geom_pos'][g]*s; m.geom_rbound[g] = n['geom_rbound'][g]*s
                m.geom_aabb[g] = n['geom_aabb'][g]*s                     # broadphase box must follow the size
                if m.geom_contype[g] or m.geom_conaffinity[g]:
                    m.geom_friction[g, 0] = p['friction']
            b = self.box_body[k]
            m.body_mass[b] = p['mass']; m.body_inertia[b] = p['mass']*p['edge']**2/6
        if 'jaw_mu' in p:
            for name in ('so101/gripper_contact_pad', 'so101/moving_jaw_so101_v1_contact_pad'):
                g = m.geom(name).id; m.geom_friction[g, 0] = p['jaw_mu']; m.geom_priority[g] = 1
                hk = m.geom(name + '_hook').id; m.geom_friction[hk, 0] = p['jaw_mu']
                f = max(p['hook_mm'], 1e-3)/JAW['hook_mm'][1]; ax = 0                      # protrusion is along local x for both hooks
                sign = 1. if name.startswith('so101/gripper') else -1.
                face = -.008 if sign > 0 else -.006
                m.geom_size[hk, ax] = n['geom_size'][hk, ax]*f; m.geom_pos[hk, ax] = face + sign*m.geom_size[hk, ax]
                m.geom_rbound[hk] = float(np.linalg.norm(m.geom_size[hk])); m.geom_aabb[hk, 3:] = m.geom_size[hk]
        m.actuator_gainprm[self.act, 0] = n['gain'][self.act, 0]*p['kp_scale']
        m.actuator_biasprm[self.act, 1] = n['bias'][self.act, 1]*p['kp_scale']
        self.true_offset = self.nominal_offset + p['offset_noise']
        mujoco.mj_setConst(m, self.data)          # recompute invweight etc. after mass/inertia edits

    # ---------- episode ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        self.params = p = self._sample_params(rng, options)
        self._apply_params(p)
        for attempt in range(50):
            mujoco.mj_resetData(self.model, self.data)
            edge = p['edge']
            # Source spread = FK of real grasp events (runs/stage08-real2sim/fk_consistency.json, p10-p90).
            sx, sy = rng.uniform(.30, .39), rng.uniform(-.085, .05)
            ang = rng.uniform(0, 2*np.pi); dist = rng.uniform(.07, .13)
            tx, ty = sx + dist*np.cos(ang), sy + dist*np.sin(ang)
            if not (.27 <= tx <= .40 and -.10 <= ty <= .07):
                continue
            pos = options.get('cube_xy', {SOURCE: (sx, sy), TARGET: (tx, ty)})
            if os.environ.get('STAGE08_LEFT_SOURCE') == '1' and 'cube_xy' not in options and pos[SOURCE][1] < pos[TARGET][1]:
                pos = {SOURCE: pos[TARGET], TARGET: pos[SOURCE]}   # task rule: always pick the robot-left cube (larger y), stack on the other
            for k in (SOURCE, TARGET):
                yaw = options.get('cube_yaw', {}).get(k, rng.uniform(-np.pi/6, np.pi/6))   # rng draw kept identical
                a = self.box_qadr[k]
                self.data.qpos[a:a+7] = [*pos[k], edge/2, np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
            a = self.box_qadr[SPARE]; self.data.qpos[a:a+7] = [-.8, .8, edge/2, 1, 0, 0, 0]   # unused third cube
            rest = TRAIN_FIRST_FRAMES[p['start_index']] if 'pose' in self.adapt else REST_POSE
            rest = np.asarray(options.get('start_q', rest), float)   # real-trajectory replay: exact recorded first frame
            start = rest + (rng.uniform(-2, 2, 6)*np.r_[1, 1, 1, 1, 1, 0] if self.randomize else 0)
            start = np.clip(start, self.limits[:, 0], self.limits[:, 1])
            self.data.qpos[self.qadr] = self.to_model(start, grip_scale=p['grip_scale'])
            self.data.ctrl[self.act] = self.data.qpos[self.qadr]
            mujoco.mj_forward(self.model, self.data)
            for _ in range(40):
                mujoco.mj_step(self.model, self.data)
            if options.get('skip_reach') or self._reachable():
                break
        else:
            raise RuntimeError('no reachable stacking scene in 50 attempts')
        if options.get('pregrasp'):     # curriculum start: hover 6 cm above the source estimate, gripper 30 % open
            q0 = self.measured_joints(); src = self._vision(SOURCE, force=True)
            q, _ = self.ik(np.r_[src[:2], src[2] + .06], q0); q[5] = 30.
            q = np.clip(q, self.limits[:, 0], self.limits[:, 1])
            self.data.qpos[self.qadr] = self.to_model(q, grip_scale=p['grip_scale']); self.data.qvel[:] = 0
            self.data.ctrl[self.act] = self.data.qpos[self.qadr]; mujoco.mj_forward(self.model, self.data)
            for _ in range(40):
                mujoco.mj_step(self.model, self.data)
        self.steps, self.stable, self.best_phi = 0, 0, 0.
        self.queue = [self.measured_joints()]*(p['delay'] + 1)
        self.prev_action = self.measured_joints(); self.prev_sent = self.prev_action.copy()
        self.prev_q = self.measured_joints()
        self.z0 = {k: float(self.data.xpos[self.box_body[k]][2]) for k in (SOURCE, TARGET)}
        self.target_xy0 = self.data.xpos[self.box_body[TARGET]][:2].copy()
        self.was_lifted = False
        self.max_shift = 0.
        self.estimate = {k: self._vision(k, force=True) for k in (SOURCE, TARGET)}
        self.phi = self._phase()['phi']
        return self._observe(), self._info(self._phase())

    def _reachable(self):
        for k, h in ((SOURCE, .0), (TARGET, self.params['edge'] + .03)):
            goal = self.data.xpos[self.box_body[k]].copy(); goal[2] += h
            _, err = self.ik(goal, [0, 0, 30, 60, 0, 50])
            if err > .006:
                return False
        return True

    def _vision(self, k, force=False):
        """Front-camera ArUco cube estimate model: noise, per-episode bias (extrinsic uncertainty),
        occlusion by the gripper. Both real cubes carry ID 1, so identity = track continuity."""
        true = self.data.xpos[self.box_body[k]].copy()
        ee = self.data.site_xpos[self.site]
        occluded = np.linalg.norm(ee[:2] - true[:2]) < .045 and ee[2] > true[2]
        if not force and (occluded and self.np_random.random() < .7 or self.np_random.random() < .05):
            return None
        yaw = self.box_yaw(k) + self.np_random.normal(0, 2)          # ArUco in-plane angle (mod 90)
        pos = true + self.params['vision_bias'] + self.np_random.normal(0, self.params['vision_sigma'], 3)
        if 'estimator' in self.adapt:   # pixel-space noise: perturb in the horizontal plane only (z noise would be amplified ~4x along the low camera's ray)
            pos = true + np.r_[self.params['vision_bias'][:2] + self.np_random.normal(0, self.params['vision_sigma'], 2), 0.]
            c = self.data.cam_xpos[self.model.camera('pickup_front').id]; d = pos - c; h = self.params.get('edge', self.base_edge)/2
            if abs(d[2]) > 1e-6:
                pos = c + d*(h - c[2])/d[2]
        return np.r_[pos, yaw]

    def step(self, action):
        a = np.asarray(action, float)
        if a.shape != (6,) or not np.isfinite(a).all():
            raise ValueError('expected 6 finite joint targets in recorder units')
        q = self.measured_joints()
        a = np.clip(a, self.limits[:, 0], self.limits[:, 1])
        if 'recorder' in self.adapt:
            rl = RATE_LIMIT*float(os.environ.get('STAGE08_SPEED_SCALE', '1'))   # e.g. 0.5 = real '50 % speed' trials
            lo = np.maximum(self.prev_sent - rl, q - LOOKAHEAD); hi = np.minimum(self.prev_sent + rl, q + LOOKAHEAD)
            executed = np.clip(a, np.minimum(lo, hi), hi); self.prev_sent = executed
        else:
            executed = q + np.clip(a - q, -RATE_LIMIT, RATE_LIMIT)      # old env: recorder slew limits vs measured
        self.queue.append(executed)
        applied = self.queue.pop(0)                                     # transport + servo delay
        self.data.ctrl[self.act] = self.to_model(np.asarray(applied, float) + self.params.get('servo_bias', 0.), grip_scale=self.params['grip_scale'])
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        for k in (SOURCE, TARGET):
            est = self._vision(k)
            if est is not None:
                self.estimate[k] = est
        ph = self._phase()
        reward, terms = self._reward(ph, a)
        terminated = ph['success'] or ph['drop'] or ph['target_knocked'] or ph['cube_lost']
        truncated = self.steps >= self.max_steps
        self.prev_action, self.prev_q = a, q
        info = self._info(ph); info['reward_terms'] = terms; info['executed_action'] = applied
        return self._observe(), reward, bool(terminated), bool(truncated and not terminated), info

    # ---------- task state & reward (privileged state only here) ----------
    def _contacts(self):
        grip = {b: False for b in self.fingers}; collision = 0; target_hit = False
        for c in self.data.contact[:self.data.ncon]:
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            for x, y in ((b1, b2), (b2, b1)):
                if x == self.box_body[SOURCE] and y in self.fingers:
                    grip[y] = True
                elif x in (self.box_body[SOURCE], self.box_body[TARGET]) and y in self.robot and y not in self.fingers:
                    collision += 1
                elif x == self.box_body[TARGET] and y in self.fingers:
                    target_hit = True
                elif x == 0 and y in self.arm_links:
                    collision += 1
        return all(grip.values()), collision, target_hit

    def box_flat(self, k):
        """A cube rests flat when ANY body axis is vertical (it may have tipped onto another face)."""
        return float(np.max(np.abs(self.data.xmat[self.box_body[k]].reshape(3, 3)[2])))

    def box_yaw(self, k):
        R = self.data.xmat[self.box_body[k]].reshape(3, 3)
        col = R[:, int(np.argmin(np.abs(R[2])))]                       # a horizontal face normal
        return (np.degrees(np.arctan2(col[1], col[0])) + 45) % 90 - 45

    def _phase(self):
        e = self.data.site_xpos[self.site]
        s = self.data.xpos[self.box_body[SOURCE]]; g = self.data.xpos[self.box_body[TARGET]]
        edge = self.params['edge']
        grasp, collision, target_hit = self._contacts()
        yaw_err = abs((self.box_yaw(SOURCE) - self.box_yaw(TARGET) + 45) % 90 - 45)
        up_s, up_g = self.box_flat(SOURCE), self.box_flat(TARGET)
        lift = float(s[2] - self.z0[SOURCE])
        d_es = float(np.linalg.norm(e - s)); d_xy = float(np.linalg.norm(s[:2] - g[:2]))
        lifted = grasp and lift > .015
        self.was_lifted |= lifted
        placed = d_xy < .012 and abs(s[2] - (g[2] + edge)) < .004 and up_s > .97
        released = placed and not grasp and self.measured_joints()[5] > 20
        retreated = released and d_es > .04
        target_shift = float(np.linalg.norm(g[:2] - self.target_xy0))
        target_knocked = target_shift > .04 or up_g < .97                # toppled or shoved away: unrecoverable
        on_floor = s[2] < edge/2 + .004
        drop = self.was_lifted and on_floor and not grasp and d_xy > .02
        cube_lost = s[2] < -.05 or np.linalg.norm(s[:2]) > 1.
        self.stable = self.stable + 1 if (retreated and not target_knocked) else 0
        success = self.stable >= CONTROL_HZ                            # stack holds 1 s after retreat
        approach = 1 - np.tanh(10*d_es)
        carry = (1 - np.tanh(10*d_xy)) if (lifted or placed) else 0.
        hover = (1 - np.tanh(20*abs(s[2] - (g[2] + edge + .015)))) if (lifted and d_xy > .012) else 0.
        align = (1 - min(yaw_err, 30)/30) if (d_xy < .02 and (lifted or placed)) else 0.
        phi = (approach + 2*grasp + 2*min(max(lift, 0)/.04, 1)*grasp + 3*carry + .5*hover + align
               + 3*placed + 2*released + 2*retreated)
        return dict(phi=float(phi), grasp=bool(grasp), lifted=bool(lifted), placed=bool(placed), released=bool(released),
                    retreated=bool(retreated), success=bool(success), drop=bool(drop), target_knocked=bool(target_knocked),
                    cube_lost=bool(cube_lost), collision=int(collision), target_hit=bool(target_hit),
                    target_shift_m=target_shift, stack_xy_err_m=d_xy, stack_z_err_m=float(s[2] - (g[2] + edge)), yaw_err_deg=float(yaw_err), lift_m=lift)

    def _reward(self, ph, a):
        progress = 10*(ph['phi'] - self.phi)                            # potential difference: no farming
        self.phi = ph['phi']
        shift_pen = -100*max(0., ph['target_shift_m'] - self.max_shift)  # pay once per extra metre of target shove
        self.max_shift = max(self.max_shift, ph['target_shift_m'])
        near = np.minimum(a - self.limits[:, 0], self.limits[:, 1] - a)[:5]
        scale = np.r_[[10]*5, 20.]
        terms = dict(progress=progress, time=-.01, target_shift=shift_pen,
                     collision=-.2*min(ph['collision'], 5) - (.5 if ph['target_hit'] and not ph['grasp'] else 0),
                     joint_limit=-.05*float(np.sum(near < 3)),
                     action_rate=-.02*float(np.sum(((a - self.prev_action)/scale)**2)),
                     drop=-10. if ph['drop'] else 0., knocked=-10. if ph['target_knocked'] else 0.,
                     success=20. if ph['success'] else 0.)
        return float(sum(terms.values())), terms

    # ---------- observation (real-obtainable only) ----------
    def render_camera(self, name):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, 480, 640)
        if hasattr(self, 'znear_m'):
            self.model.vis.map.znear = self.znear_m[name]/self.model.stat.extent
        self.renderer.update_scene(self.data, camera=name)
        rgb = self.renderer.render()
        if name == 'pickup_front':
            rgb = cv2.remap(rgb, self.mapx, self.mapy, cv2.INTER_LINEAR, borderValue=(100, 100, 100))
        if 'img_gain' in self.params:                      # visual randomisation (randomize=True only)
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[..., 1] *= self.params['img_sat']; hsv[..., 2] *= self.params['img_gain']
            rgb = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
        return rgb

    def _observe(self):
        q = self.measured_joints()
        obs = dict(state=q.astype(np.float32), qvel=((q - self.prev_q)*CONTROL_HZ).astype(np.float32),
                   ee_fk=self.fk(q).astype(np.float32), prev_action=np.asarray(self.prev_action, np.float32),
                   source_est=np.asarray(self.estimate[SOURCE], np.float32), target_est=np.asarray(self.estimate[TARGET], np.float32),
                   time_frac=np.float32(self.steps/self.max_steps))
        if self.render_images:
            obs['front'] = self.render_camera('pickup_front'); obs['wrist'] = self.render_camera(self.wrist_cam)
        return obs

    def _info(self, ph):
        p = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.params.items()}
        return dict(phase=ph, success=ph['success'], steps=self.steps, params=p,
                    privileged=dict(source=self.data.xpos[self.box_body[SOURCE]].copy(),
                                    target=self.data.xpos[self.box_body[TARGET]].copy(),
                                    ee=self.data.site_xpos[self.site].copy()))

    def close(self):
        if self.renderer:
            self.renderer.close(); self.renderer = None
