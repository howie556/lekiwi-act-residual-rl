"""Deployable cube-pose estimator (real front camera -> sim/world frame), the observation the V5 base + residual needs.
Front image (BGR, 640x480) -> ArUco DICT_4X4_50 (both cubes carry ID 1) -> marker centre ray (intrinsics + T1 fitted
extrinsic) -> intersect the plane at half cube height -> push half an edge along the viewing direction = cube centre.
Yaw = marker in-plane angle (mod 90). Identity (source vs target) is NOT visible (same ID): deployment assigns it once
at t=0 (config rule) and keeps it by nearest-neighbour tracking.  Offline validation:  python -m stage08.real_cube_pose
compares frame-0 estimates with encoder FK at the first grasp (source) and at release (target) on real episodes."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import json
from pathlib import Path
import cv2
import numpy as np

K = np.array([[324.61426450008554, 0, 337.2628800816288], [0, 323.2917837919526, 246.69256919886703], [0, 0, 1]])
DIST = np.array([0.036199197633843536, -0.08640467532057138, 0.0016890592397982552, -0.0014701850247254844, 0.02539450399802834])
EXTRINSIC = dict(pitch_deg=6.5, yaw_deg=-6.5, pos=(.22, 0., .059))   # runs/stage08-adapt/front_extrinsic_fk.json (T1)
EDGE = .030                                                          # cube edge, operator-confirmed (T5)
_DET = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())


def ray_to_world(px, extr=EXTRINSIC, edge=EDGE):
    u = cv2.undistortPoints(np.array([[px]], float), K, DIST).ravel()
    pr, yr = np.radians(extr['pitch_deg']), np.radians(extr['yaw_deg'])
    opt = np.array([np.cos(pr), 0, np.sin(pr)]); right = np.array([0, -1., 0]); down = np.array([np.sin(pr), 0, -np.cos(pr)])
    Rz = np.array([[np.cos(yr), -np.sin(yr), 0], [np.sin(yr), np.cos(yr), 0], [0, 0, 1]])
    d = (u[0]*right + u[1]*down + opt) @ Rz.T; c = np.array(extr['pos'], float)
    t = (edge/2 - c[2])/d[2]; hit = c + t*d
    h = d[:2]/np.linalg.norm(d[:2]); xy = hit[:2] + h*edge/2
    return np.array([xy[0], xy[1], edge/2])


def detect(front_bgr):
    """-> list of dict(center_px, xyz (m, sim world), yaw_deg (mod 90, -45..45), side_px)"""
    gray = cv2.cvtColor(front_bgr, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = _DET.detectMarkers(gray)
    out = []
    for c in (corners or []):
        c = c.reshape(4, 2); ctr = c.mean(0); e = c[1] - c[0]
        yaw = (np.degrees(np.arctan2(e[1], e[0])) + 45) % 90 - 45
        out.append(dict(center_px=ctr.tolist(), xyz=ray_to_world(ctr).tolist(), yaw_deg=float(yaw), side_px=float(np.linalg.norm(e))))
    return out


class CubeTracker:
    """Keeps source/target identity: assigned at the first frame with two detections by `rule`, then nearest neighbour.
    Holds the last estimate through occlusion (as the sim's vision model does)."""
    def __init__(self, rule='source_is_left'):
        self.rule, self.est = rule, None

    def update(self, dets):
        P = [np.r_[d['xyz'], d['yaw_deg']] for d in dets]
        if self.est is None:
            if len(P) < 2: return None
            a, b = sorted(P[:2], key=lambda p: -p[1])           # larger y = robot's left
            self.est = dict(source=a, target=b) if self.rule == 'source_is_left' else dict(source=b, target=a)
            return self.est
        for p in P:
            k = min(self.est, key=lambda n: np.linalg.norm(self.est[n][:2] - p[:2]))
            if np.linalg.norm(self.est[k][:2] - p[:2]) < .04: self.est[k] = p
        return self.est


def _validate(sessions=('stacking_20261215_v2', 'stacking_20261215'), tag=''):
    from stage08.stack_env import StackEnv
    data = (WS(r"so101_real_datasets")); env = StackEnv(randomize=False); env.reset(seed=0)
    rows = []
    for s in sessions:
        for ep in sorted((data/s/'raw').iterdir()):
            f0 = ep/'front'/'000000.jpg'
            if not f0.exists() or not (ep/'samples.jsonl').exists(): continue
            R = [json.loads(l) for l in (ep/'samples.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
            cmd = np.array([r['sent_action'] for r in R], float); fol = np.array([r['follower_state'] for r in R], float)
            blk = (cmd[:, 5] < 15) & (fol[:, 5] - cmd[:, 5] > 3)
            k = next((i for i in range(len(blk) - 10) if blk[i:i + 10].all()), None)
            if k is None: continue
            rel = k + int(np.argmax(cmd[k:, 5] >= 15)) if (cmd[k:, 5] >= 15).any() else None
            g = env.fk(fol[k + 5]); dets = detect(cv2.imread(str(f0)))
            if len(dets) < 2 or g[2] > .05: continue
            src = min(dets, key=lambda d: np.linalg.norm(np.array(d['xyz'][:2]) - g[:2])); tgt = [d for d in dets if d is not src][0]
            row = dict(ep=ep.name, n_det=len(dets), src_err_mm=float(np.linalg.norm(np.array(src['xyz'][:2]) - g[:2]))*1000)
            if rel is not None:
                pr = env.fk(fol[rel - 1]); row['tgt_err_mm'] = float(np.linalg.norm(np.array(tgt['xyz'][:2]) - pr[:2]))*1000
                row['rule_left_ok'] = bool((src['xyz'][1] > tgt['xyz'][1]))
            rows.append(row)
    se = np.array([r['src_err_mm'] for r in rows]); te = np.array([r['tgt_err_mm'] for r in rows if 'tgt_err_mm' in r])
    summ = dict(episodes=len(rows), source_err_mm=dict(median=round(float(np.median(se)), 1), p75=round(float(np.percentile(se, 75)), 1), p90=round(float(np.percentile(se, 90)), 1)),
                target_err_mm=dict(median=round(float(np.median(te)), 1), p75=round(float(np.percentile(te, 75)), 1), p90=round(float(np.percentile(te, 90)), 1)),
                source_is_left_fraction=round(float(np.mean([r['rule_left_ok'] for r in rows if 'rule_left_ok' in r])), 2),
                note='ground truth = encoder FK at first grasp (source) / at release (target): includes the human grasp/placement offset, so this is an upper bound on vision error')
    out = Path(__file__).resolve().parents[1]/'runs'/'stage08-adapt'/f'real_cube_pose_validation{tag}.json'
    out.write_text(json.dumps(dict(summary=summ, rows=rows), indent=1), encoding='utf8'); print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    import sys
    _validate(*( (tuple(sys.argv[1].split(',')), '_' + sys.argv[1].replace(',', '_')) if len(sys.argv) > 1 else ()))
