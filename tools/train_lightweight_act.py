"""Lightweight ArUco-Pose + State ACT (41 real train + 37 Stage08 sim demos, zero privileged info)."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

CAPTURE_DIR = (REPO / "capture")
RL_ROOT = (REPO)
GROUP_DIR = (WS(r"multi_agent_robotics/stacking_20261215"))
TOOLS_DIR = GROUP_DIR / "tools"
sys.path.insert(0, str(CAPTURE_DIR))
sys.path.insert(0, str(RL_ROOT))
sys.path.insert(0, str(TOOLS_DIR))

import win_runtime  # noqa: F401
from gpu_lock import acquire_gpu_lock
from lightweight_act_policy import LightweightPoseACT
from sim_visual_adapter import apply_visual_domain_adaptation
from stage08.stack_env import StackEnv


REAL_RAW = (WS(r"so101_real_datasets/stacking_20261215_v2/raw"))
REAL_META = (WS(r"so101_real_datasets/stacking_20261215_v2/metadata"))
SIM_RAW = (WS(r"so101_real_datasets/stacking_sim_stage08/raw"))
SPLIT_MANIFEST = GROUP_DIR / "SPLIT_MANIFEST.json"
OUT_DIR = (WS(r"runs/act_lightweight_pose_v1"))

ADICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
DETECTOR = cv2.aruco.ArucoDetector(ADICT, cv2.aruco.DetectorParameters())


def detect_two_cubes_xy(rgb_or_bgr: np.ndarray, *, is_rgb: bool = True) -> list[list[float]]:
    bgr = cv2.cvtColor(rgb_or_bgr, cv2.COLOR_RGB2BGR) if is_rgb else rgb_or_bgr
    corners, ids, _ = DETECTOR.detectMarkers(bgr)
    if ids is None:
        return []
    pts = []
    for c in corners:
        p = c.reshape(4, 2).mean(axis=0)
        pts.append([float(p[0]) / 640.0, float(p[1]) / 480.0])
    pts.sort(key=lambda xy: (xy[0], xy[1]))
    return pts


def build_episode_samples(ep_dir: Path, src_xy: list[float], dst_xy: list[float], chunk_size: int = 20):
    rows = [json.loads(l) for l in (ep_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    states = np.asarray([r["follower_state"] for r in rows], dtype=np.float32)
    actions = np.asarray([r["sent_action"] for r in rows], dtype=np.float32)
    cube_vec = np.asarray(src_xy + dst_xy, dtype=np.float32)
    obs_list, act_list = [], []
    n = len(rows)
    for t in range(n):
        end = min(n, t + chunk_size)
        sl = actions[t:end]
        if len(sl) < chunk_size:
            sl = np.concatenate([sl, np.repeat(actions[n - 1 : n], chunk_size - len(sl), axis=0)], axis=0)
        obs_list.append(np.concatenate([states[t], cube_vec]))
        act_list.append(sl)
    return np.asarray(obs_list, dtype=np.float32), np.asarray(act_list, dtype=np.float32)


def main() -> int:
    split = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    train_ids = [r["episode_id"] for r in split["episodes"] if r["split"] == "train" and r["source_dataset"] == "stacking_20261215_v2"]

    real_obs, real_act = [], []
    for eid in train_ids:
        mpath = REAL_META / f"{eid}.json"
        if not mpath.exists():
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        s, t = m.get("grasp_source_cube"), m.get("stack_target_cube")
        if not s or not t:
            continue
        sxy = [s["center_px"][0] / 640.0, s["center_px"][1] / 480.0]
        txy = [t["center_px"][0] / 640.0, t["center_px"][1] / 480.0]
        o, a = build_episode_samples(REAL_RAW / eid, sxy, txy)
        real_obs.append(o); real_act.append(a)

    sim_obs, sim_act = [], []
    for ep_dir in sorted(SIM_RAW.glob("sim_episode_*")):
        if not (ep_dir / "episode.json").exists():
            continue
        img0 = cv2.imread(str(ep_dir / "front" / "000000.jpg"))
        pts = detect_two_cubes_xy(img0, is_rgb=False)
        if len(pts) < 2:
            continue
        # Compare start vs end to identify moving source vs stationary target
        rows = [json.loads(l) for l in (ep_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        img_end = cv2.imread(str(ep_dir / "front" / f"{len(rows)-1:06d}.jpg"))
        pts_end = detect_two_cubes_xy(img_end, is_rgb=False)
        if pts_end:
            dists = [(min(np.linalg.norm(np.array(p) - np.array(pe)) for pe in pts_end), p) for p in pts]
            dists.sort(key=lambda x: x[0])
            dst_xy, src_xy = dists[0][1], dists[-1][1]
        else:
            src_xy, dst_xy = pts[0], pts[1]
        o, a = build_episode_samples(ep_dir, src_xy, dst_xy)
        sim_obs.append(o); sim_act.append(a)

    ro = np.concatenate(real_obs); ra = np.concatenate(real_act)
    so = np.concatenate(sim_obs); sa = np.concatenate(sim_act)
    print(f"[LW-ACT] real_frames={len(ro)}, sim_frames={len(so)}", flush=True)

    # Train-only balanced normalization
    m_o = 0.5 * ro.mean(0) + 0.5 * so.mean(0)
    s_o = np.maximum(np.sqrt(0.5 * (ro.var(0) + (ro.mean(0) - m_o) ** 2) + 0.5 * (so.var(0) + (so.mean(0) - m_o) ** 2)), 1e-6)
    m_a = 0.5 * ra.mean(0) + 0.5 * sa.mean(0)
    s_a = np.maximum(np.sqrt(0.5 * (ra.var(0) + (ra.mean(0) - m_a) ** 2) + 0.5 * (sa.var(0) + (sa.mean(0) - m_a) ** 2)), 1e-6)

    all_o = torch.from_numpy((np.concatenate([ro, so]) - m_o) / s_o)
    all_a = torch.from_numpy((np.concatenate([ra, sa]) - m_a) / s_a)
    weights = torch.cat([torch.full((len(ro),), 0.5 / len(ro)), torch.full((len(so),), 0.5 / len(so))]).double()
    loader = DataLoader(TensorDataset(all_o, all_a), batch_size=256, sampler=WeightedRandomSampler(weights, len(all_o), replacement=True))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = LightweightPoseACT(obs_dim=10, chunk_size=20, act_dim=6, hidden=256).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    with acquire_gpu_lock("antigravity", "LIGHTWEIGHT-POSE-ACT", lock_dir=GROUP_DIR):
        it = iter(loader)
        for step in range(1, 4001):
            try:
                bx, by = next(it)
            except StopIteration:
                it = iter(loader); bx, by = next(it)
            bx, by = bx.to("cuda"), by.to("cuda")
            pred = model(bx)
            loss = torch.nn.functional.l1_loss(pred, by)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step % 1000 == 0:
                print(f"[LW-ACT step {step}/4000] l1={loss.item():.4f}", flush=True)
        torch.save({"model": model.state_dict(), "m_o": m_o, "s_o": s_o, "m_a": m_a, "s_a": s_a}, OUT_DIR / "lw_act.pt")

    # Closed-loop StackEnv evaluation using ONLY obs['state'] + ArUco front detections
    model.eval()
    env = StackEnv(randomize=False, render_images=True, max_steps=900, adapt=["pose", "gripper", "visual"])
    apply_visual_domain_adaptation(env)
    mo_t = torch.tensor(m_o, device="cuda"); so_t = torch.tensor(s_o, device="cuda")
    ma_t = torch.tensor(m_a, device="cuda"); sa_t = torch.tensor(s_a, device="cuda")
    for seed in (81201, 81202, 81203):
        obs, info = env.reset(seed=seed)
        pts = detect_two_cubes_xy(obs["front"], is_rgb=True)
        src_xy = pts[0] if len(pts) >= 2 else [0.35, 0.7]
        dst_xy = pts[1] if len(pts) >= 2 else [0.65, 0.7]
        cube_vec = np.asarray(src_xy + dst_xy, dtype=np.float32)
        chunk, idx = None, 0
        min_d, peak_lift = 999.0, 0.0
        for step in range(900):
            if chunk is None or idx >= 8:
                o_vec = torch.from_numpy(np.concatenate([obs["state"], cube_vec])).to("cuda")
                with torch.inference_mode():
                    chunk = (model(((o_vec - mo_t) / so_t).unsqueeze(0))[0] * sa_t + ma_t).cpu().numpy()
                idx = 0
            obs, _, term, trunc, info = env.step(chunk[idx]); idx += 1
            min_d = min(min_d, float(np.linalg.norm(info["privileged"]["ee"] - info["privileged"]["source"])) * 1000)
            peak_lift = max(peak_lift, float(info["privileged"]["source"][2] - 0.015) * 1000)
            if term or trunc:
                break
        print(f"[LW-ACT Sim] seed={seed}: success={info.get('success')} grasp={info['phase']['grasp']} lifted={info['phase']['lifted']} placed={info['phase']['placed']} min_d={min_d:.1f}mm peak_lift={peak_lift:.1f}mm")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
