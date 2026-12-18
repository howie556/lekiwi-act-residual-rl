"""Shadow-only port of the final selective residual PPO C (sim test: 59/150 -> 91/150) to the real robot (2026-12-18).

NEVER changes the command. It reproduces the event logic of evaluation/paired.py (arm C, event when=16, window=10,
grasp_gain=.85, gain=1, skill bound 20 mm) from real wrist-camera measurements and logs what C WOULD have done.

Sim -> real sensor mapping (only real-obtainable inputs; no simulator state):
  grasp  sim: obs = (ax.d/33, -(perp.d)/37.5), d = ee - source (mm); paired.py rebuilds d and feeds sensor = 2*median(5*WR_M@d).
         real: d = -(ax*eu*222.2 + perp*ev*312.5) mm from the wrist servo's own calibration (gxy += ax*eu/4.5 + perp*ev/3.2 m),
               eu = u_ref(z) - u, ev = v - v_ref(z) of the tracked source marker. Window: w_servo frames 7..16 (arm hovering).
  place  sim: obs = 5*(target marker uv - (.527, .334)) when visible; sensor = 2*median over dwell frames 7..16.
         real: the same detector as deploy_adapter._wrist_target. Real p_align has no dwell (it ends on arrival or the 120-frame
               timeout), so the window is the LAST 10 p_align frames, decided at the p_align -> p_roll/p_down transition.
Decisions need >= 2 visible samples in the window (as in sim); otherwise C does nothing (no invented values).
Offset applied in sim: skill target += 20 mm * u, u = gain * PPO(sensor) (place clipped to [-1, 1]).
"""
import numpy as np

WR_M = np.array([[.0068, -.0003], [-.0030, -.0094]])
BOUND_MM = 20.
WHEN, WINDOW, GRASP_GAIN, GAIN = 16, 10, .85, 1.


class CShadow:
    def __init__(self, path):
        import hashlib
        from stable_baselines3 import PPO
        self.model = PPO.load(path, device='cpu')
        assert self.model.observation_space.shape == (2,), self.model.observation_space.shape
        self.sha256 = hashlib.sha256(open(path, 'rb').read()).hexdigest()
        import cv2
        self._det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
        self.reset()

    def reset(self):
        self.prev_mode, self.n_mode = None, 0
        self.g_samples, self.p_hist, self.w_last = [], [], None
        self.decisions, self.log = [], None

    # ---- measurements (same conventions as policies._wrist_servo / deploy_adapter._wrist_target) ----
    def _markers(self, img):
        c, ids, _ = self._det.detectMarkers(np.asarray(img))
        return [] if ids is None else [k.reshape(4, 2) for k in c]

    def _source_d_mm(self, img, ee, ax):
        h, w = np.asarray(img).shape[:2]; C = self._markers(img)
        if not C:
            return None
        ref = self.w_last if self.w_last is not None else np.array([.62, .5])
        k = min(C, key=lambda cc: np.linalg.norm(cc.mean(0)/np.array([w, h]) - ref)); uv = k.mean(0)/np.array([w, h])
        if self.w_last is not None and np.linalg.norm(uv - ref) > .2:
            return None
        self.w_last = uv
        u_ref = float(np.interp(ee[2], [.022, .04], [.658, .637])); v_ref = float(np.interp(ee[2], [.022, .04, .065, .10], [.67, .525, .437, .374]))
        eu, ev = u_ref - uv[0], uv[1] - v_ref
        perp = np.array([-ax[1], ax[0]])
        return -(ax*eu*222.2 + perp*ev*312.5)

    def _target_uv(self, img):
        h, w = np.asarray(img).shape[:2]
        T = [k for k in self._markers(img) if np.linalg.norm(k[1] - k[0])/w < .17 and k.mean(0)[1]/h < .6]
        if not T:
            return None
        return min(T, key=lambda k: k.mean(0)[1]).mean(0)/np.array([w, h]) - np.array([.527, .334])

    # ---- one control frame ----
    def update(self, mode, phase, q, ee, wrist_rgb, kin):
        mode = str(mode); self.n_mode = self.n_mode + 1 if mode == self.prev_mode else 1
        self.log = None
        if mode == 'w_servo':
            if self.n_mode == 1:
                self.g_samples, self.w_last = [], None
            if 7 <= self.n_mode <= WHEN:
                kin.fk(np.asarray(q, float)); ax = kin.fk_data.site_xmat[kin.site].reshape(3, 3)[:2, 1].copy(); ax /= max(np.linalg.norm(ax), 1e-8)
                d = self._source_d_mm(wrist_rgb, ee, ax)
                if d is not None:
                    self.g_samples.append(5*WR_M @ d)
            if self.n_mode == WHEN:
                self._decide('grasp', self.g_samples, GRASP_GAIN, clip=False)
        held = phase >= 4 and 11. < float(q[5]) < 30. and ee[2] <= .09
        if mode == 'p_align':
            if self.n_mode == 1:
                self.p_hist = []
            uv = self._target_uv(wrist_rgb) if held else None
            self.p_hist.append(None if uv is None else 5*uv)
        elif self.prev_mode == 'p_align':
            self._decide('place', [s for s in self.p_hist[-WINDOW:] if s is not None], GAIN, clip=True, n_frames=len(self.p_hist))
        self.prev_mode = mode
        return self.log

    def _decide(self, kind, samples, gain, clip, n_frames=None):
        rec = dict(kind=kind, visible=len(samples), window=WINDOW, p_align_frames=n_frames)
        if len(samples) >= 2:
            sensor = (2*np.median(samples, axis=0)).astype(np.float32)
            u = gain*self.model.predict(sensor, deterministic=True)[0]
            if clip:
                u = np.clip(u, -1., 1.)
            rec.update(sensor=np.round(sensor, 3).tolist(), offset_mm=np.round(BOUND_MM*np.asarray(u, float), 1).tolist(), applied=False)
        else:
            rec.update(sensor=None, offset_mm=None, applied=False)
        self.decisions.append(rec); self.log = rec
