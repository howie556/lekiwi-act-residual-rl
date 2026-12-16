"""Fit a wrist-camera cube locator from the operator's real shadow demos (no sim, no extrinsics):
cube_xy - ee_xy (in the gripper yaw frame) = h * A @ [u, v, 1],  h = ee FK z - z_cube_top_ref, (u, v) = ArUco centre / image size.
Ground truth cube xy = FK ee xy at the demo grasp frame. Leave-one-episode-out error reported. Saves runs/stage08-act/wrist_locator.json"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import json, cv2, numpy as np
from pathlib import Path
from stage08.stack_env import StackEnv
DET = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
ROOT = (WS(r"so101_real_datasets/shadow_teleop_20261216"))


def marker_uv(img):
    c, ids, _ = DET.detectMarkers(img)
    if ids is None: return None
    h, w = img.shape[:2]; P = [cc.reshape(4, 2).mean(0) for cc in c]
    p = min(P, key=lambda p: (p[0]/w - .5)**2 + (p[1]/h - .7)**2)   # marker nearest the jaw region
    return np.array([p[0]/w, p[1]/h])


def rot(yaw, v):   # world xy -> gripper frame
    c, s = np.cos(yaw), np.sin(yaw); return np.array([c*v[0] + s*v[1], -s*v[0] + c*v[1]])


def main():
    env = StackEnv(randomize=False, render_images=False, adapt=[]); rows = []
    for s in json.load(open(ROOT/'shadow_teleop_summary.json')):
        if s['grasp_frame'] is None: continue
        d = ROOT/'raw'/s['episode_id']; R = [json.loads(l) for l in open(d/'samples.jsonl')]; g = s['grasp_frame']
        cube = env.fk(np.array(R[g]['follower_state']))[:2]
        for t in range(max(0, g - 150), g - 3, 3):
            q = np.array(R[t]['follower_state']); ee = env.fk(q)
            if not (.015 < ee[2] < .14): continue
            uv = marker_uv(cv2.imread(str(d/'wrist'/f'{t:06d}.jpg')))
            if uv is None: continue
            rows.append((s['episode_id'][-8:], ee[2], uv, rot(env.fk_yaw(q), cube - ee[:2])))
    eps = sorted({r[0] for r in rows}); print('frames', len(rows), 'episodes', eps)
    X = lambda rr: np.array([np.r_[r[1]*r[2], r[1], 1.] for r in rr]); Y = lambda rr: np.array([r[3] for r in rr])
    errs, allerr = [], []
    for e in eps:
        tr = [r for r in rows if r[0] != e]; te = [r for r in rows if r[0] == e]
        W = np.linalg.lstsq(X(tr), Y(tr), rcond=None)[0]; err = np.linalg.norm(X(te) @ W - Y(te), axis=1)*1000
        for r, e_ in zip(te, err): allerr.append((r[1], e_))
        errs.append(np.median(err)); print(e, 'LOO median err %.1f mm (n %d)' % (np.median(err), len(te)))
    A = np.array(allerr)
    for lo, hi in ((.015, .04), (.04, .07), (.07, .14)):
        m = (A[:, 0] >= lo) & (A[:, 0] < hi); print('z %.0f-%.0f mm: LOO median %.1f mm, p80 %.1f (n %d)' % (lo*1000, hi*1000, np.median(A[m, 1]), np.percentile(A[m, 1], 80), m.sum()))
    W = np.linalg.lstsq(X(rows), Y(rows), rcond=None)[0]
    raw = np.median([np.linalg.norm(r[3])*1000 for r in rows])
    print('LOO median of medians %.1f mm | no-camera baseline (assume cube under ee) %.1f mm' % (np.median(errs), raw))
    json.dump(dict(W=W.tolist(), features='[z*u, z*v, z, 1] -> gripper-frame (cube - ee) xy, m', loo_mm=float(np.median(errs))),
              open('runs/stage08-act/wrist_locator.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
