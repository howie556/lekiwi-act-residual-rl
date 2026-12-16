"""Calibrate the front-camera extrinsic against the arm: source-cube pixel (front, frame 0, Antigravity metadata)
vs follower-FK grasp-centre at the first stable grasp of the same real episode. Offline only (no hardware)."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import json, numpy as np, cv2
from pathlib import Path
from stage08.stack_env import StackEnv
DATA = (WS(r"so101_real_datasets")); SESSIONS = ('stacking_20261215_v2', 'stacking_20261215')
K = np.array([[324.61426450008554, 0, 337.2628800816288], [0, 323.2917837919526, 246.69256919886703], [0, 0, 1]])
Dd = np.array([0.036199197633843536, -0.08640467532057138, 0.0016890592397982552, -0.0014701850247254844, 0.02539450399802834])
env = StackEnv(randomize=False); env.reset(seed=0)
rays, fk, ids = [], [], []
for s in SESSIONS:
    for mf in (DATA/s/'metadata').glob('*.json'):
        m = json.loads(mf.read_text(encoding='utf8'))
        if not isinstance(m, dict): continue
        g = m.get('grasp_source_cube')
        ep = DATA/s/'raw'/m['episode_id']
        if not g or g.get('view') != 'front' or g.get('frame_index') != 0 or not (ep/'samples.jsonl').exists(): continue
        rows = [json.loads(l) for l in (ep/'samples.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
        cmd = np.array([r['sent_action'] for r in rows], float); fol = np.array([r['follower_state'] for r in rows], float)
        blk = (cmd[:, 5] < 15) & (fol[:, 5] - cmd[:, 5] > 3)
        k = next((i for i in range(len(blk) - 10) if blk[i:i+10].all()), None)
        if k is None: continue
        p = env.fk(fol[k + 5])
        if p[2] > .05: continue                                   # grasp must be near the floor (first pick, not a re-grasp on top)
        u = cv2.undistortPoints(np.array([[g['center_px']]], float), K, Dd).ravel()
        rays.append(u); fk.append(p); ids.append(m['episode_id'])
rays, fk = np.array(rays), np.array(fk); print('pairs', len(rays))
EDGE = .026
def predict(prm, rays):
    pitch, cx, cy, cz, yaw = prm; pr, yr = np.radians(pitch), np.radians(yaw)
    opt = np.array([np.cos(pr), 0, np.sin(pr)]); right = np.array([0, -1., 0]); down = np.array([np.sin(pr), 0, -np.cos(pr)])
    Rz = np.array([[np.cos(yr), -np.sin(yr), 0], [np.sin(yr), np.cos(yr), 0], [0, 0, 1]])
    d = (rays[:, :1]*right + rays[:, 1:2]*down + opt) @ Rz.T
    t = (EDGE/2 - cz)/d[:, 2]; hit = np.array([cx, cy, cz]) + t[:, None]*d          # marker centre at half cube height
    h = d[:, :2]/np.linalg.norm(d[:, :2], axis=1, keepdims=True); return hit[:, :2] + h*EDGE/2   # face -> cube centre
def err(prm): return np.linalg.norm(predict(prm, rays) - fk[:, :2], axis=1)
sim = (10.92, .1058, 0., .059, 0.); e0 = err(sim)
best = (1e9, None)
for pitch in np.arange(4, 20.01, .5):
    for cx in np.arange(.08, .24, .005):
        for yaw in np.arange(-10, 10.01, .5):
            for cz in (.055, .059):
                prm = (pitch, cx, 0., cz, yaw); m_ = np.median(err(prm))
                if m_ < best[0]: best = (m_, prm)
pb = best[1]
# lateral offset: mean residual in y
cy = float(np.median(fk[:, 1] - predict(pb, rays)[:, 1])); pb = (pb[0], pb[1], cy, pb[3], pb[4]); e1 = err(pb)
out = dict(pairs=len(rays), sim_extrinsic=dict(pitch_deg=sim[0], cam_x=sim[1], cam_z=sim[3], yaw_deg=0, median_err_mm=round(float(np.median(e0))*1000, 1), p90_err_mm=round(float(np.percentile(e0, 90))*1000, 1)),
           fitted=dict(pitch_deg=pb[0], cam_x=round(pb[1], 4), cam_y=round(pb[2], 4), cam_z=pb[3], yaw_deg=pb[4], median_err_mm=round(float(np.median(e1))*1000, 1), p90_err_mm=round(float(np.percentile(e1, 90))*1000, 1)),
           note='world frame of sim; shoulder_pan axis at x=0.1468. Fit on TRAIN+VAL first-frame pixels; FK grasp centre as ground truth (gripper grasp error included).')
print(json.dumps(out, indent=1))
Path('runs/stage08-adapt').mkdir(parents=True, exist_ok=True); json.dump(out, open('runs/stage08-adapt/front_extrinsic_fk.json', 'w'), indent=1)
inl = e1 < .03
print('inliers(<30mm):', int(inl.sum()), '/', len(e1), ' inlier median mm', round(float(np.median(e1[inl]))*1000, 1))
res = predict(pb, rays) - fk[:, :2]; print('residual median dx,dy mm', (np.median(res, 0)*1000).round(1).tolist())
# independent depth check: marker apparent size (area_px, 22 mm black square) vs camera->cube distance implied by each extrinsic
area = []
for s in SESSIONS:
    for mf in (DATA/s/'metadata').glob('*.json'):
        m = json.loads(mf.read_text(encoding='utf8'))
        if isinstance(m, dict) and m.get('episode_id') in ids: area.append((ids.index(m['episode_id']), m['grasp_source_cube']['area_px']))
area = sorted(area); a = np.array([x[1] for x in area]); rng_size = 323.*.022/np.sqrt(a)
for name, prm in (('sim', sim), ('fitted', pb)):
    cam = np.array(prm[1:4]); c = predict(prm, rays); r = np.hypot(np.linalg.norm(c - cam[:2], axis=1) - .013, cam[2] - .013)
    print(name, 'median range by geometry mm', round(float(np.median(r))*1000), ' by marker size mm', round(float(np.median(rng_size))*1000),
          ' FK grasp x median', round(float(np.median(fk[:, 0])), 3))
