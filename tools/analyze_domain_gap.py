"""T-A05: Lightweight CPU visual & kinematic Domain Gap analysis (Real vs Claude's StackEnv MuJoCo)."""
from __future__ import annotations
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402


import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RL_ROOT = (REPO)
sys.path.insert(0, str(RL_ROOT))

from stage08.stack_env import StackEnv


GROUP_DIR = (WS(r"multi_agent_robotics/stacking_20261215"))
SPLIT_MANIFEST = GROUP_DIR / "SPLIT_MANIFEST.json"
STATS_JSON = (WS(r"so101_real_datasets/stacking_20261215_v2_lerobot/TRAIN_ONLY_STATS.json"))
RAW_V2 = (WS(r"so101_real_datasets/stacking_20261215_v2/raw"))
RAW_REC = (WS(r"so101_real_datasets/stacking_recovered_candidates/raw"))


def _img_metrics(bgr: np.ndarray) -> dict:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32) / 255.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    adict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    det = cv2.aruco.ArucoDetector(adict, cv2.aruco.DetectorParameters())
    _, ids, _ = det.detectMarkers(bgr)
    return {
        "shape": list(bgr.shape),
        "rgb_mean": np.round(rgb.mean(axis=(0, 1)), 4).tolist(),
        "rgb_std": np.round(rgb.std(axis=(0, 1)), 4).tolist(),
        "brightness_v": round(float(hsv[:, :, 2].mean()), 4),
        "saturation_s": round(float(hsv[:, :, 1].mean()), 4),
        "sharpness_lap_var": round(lap_var, 1),
        "aruco_detected": 0 if ids is None else int(len(ids)),
    }


def _find_sim_cam_keys(obs: dict) -> tuple[str, str]:
    keys = [k for k in obs if "image" in k or "rgb" in k or "front" in k or "wrist" in k]
    front_k = next((k for k in keys if "front" in k), keys[0])
    wrist_k = next((k for k in keys if "wrist" in k), keys[-1])
    return front_k, wrist_k


def main() -> int:
    # 1. Render MuJoCo StackEnv front & wrist images on CPU
    env = StackEnv(randomize=False, render_images=True)
    obs, _ = env.reset(seed=42)
    fk, wk = _find_sim_cam_keys(obs)
    sim_front_rgb = obs[fk]
    sim_wrist_rgb = obs[wk]
    if sim_front_rgb.dtype != np.uint8:
        sim_front_rgb = (np.clip(sim_front_rgb, 0, 1) * 255).astype(np.uint8)
    if sim_wrist_rgb.dtype != np.uint8:
        sim_wrist_rgb = (np.clip(sim_wrist_rgb, 0, 1) * 255).astype(np.uint8)
    if sim_front_rgb.ndim == 3 and sim_front_rgb.shape[0] == 3:
        sim_front_rgb = np.transpose(sim_front_rgb, (1, 2, 0))
        sim_wrist_rgb = np.transpose(sim_wrist_rgb, (1, 2, 0))
    sim_front_bgr = cv2.cvtColor(sim_front_rgb, cv2.COLOR_RGB2BGR)
    sim_wrist_bgr = cv2.cvtColor(sim_wrist_rgb, cv2.COLOR_RGB2BGR)
    env.close()

    # 2. Sample 5 real episodes from SPLIT_MANIFEST
    manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    ep_records = manifest["episodes"]
    sample_eps = [ep_records[i] for i in (1, 10, 20, 35, 49)]
    real_front_metrics, real_wrist_metrics = [], []
    rep_front_bgr, rep_wrist_bgr = None, None
    for idx, rec in enumerate(sample_eps):
        root = RAW_REC if rec["source_dataset"] == "stacking_recovered_candidates" else RAW_V2
        ep_dir = root / rec["episode_id"]
        f_bgr = cv2.imread(str(ep_dir / "front" / "000000.jpg"))
        w_bgr = cv2.imread(str(ep_dir / "wrist" / "000000.jpg"))
        if idx == 2:
            rep_front_bgr, rep_wrist_bgr = f_bgr, w_bgr
        real_front_metrics.append(_img_metrics(f_bgr))
        real_wrist_metrics.append(_img_metrics(w_bgr))

    sim_f_m = _img_metrics(sim_front_bgr)
    sim_w_m = _img_metrics(sim_wrist_bgr)

    # 3. Generate side-by-side comparison figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [
        (axes[0, 0], cv2.cvtColor(rep_front_bgr, cv2.COLOR_BGR2RGB), f"Real Front ({rep_front_bgr.shape[1]}x{rep_front_bgr.shape[0]})"),
        (axes[0, 1], cv2.cvtColor(rep_wrist_bgr, cv2.COLOR_BGR2RGB), f"Real Wrist ({rep_wrist_bgr.shape[1]}x{rep_wrist_bgr.shape[0]})"),
        (axes[1, 0], sim_front_rgb, f"MuJoCo Sim Front ({sim_front_rgb.shape[1]}x{sim_front_rgb.shape[0]})"),
        (axes[1, 1], sim_wrist_rgb, f"MuJoCo Sim Wrist ({sim_wrist_rgb.shape[1]}x{sim_wrist_rgb.shape[0]})"),
    ]
    for ax, img, title in panels:
        ax.imshow(img)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle("T-A05 Visual Domain Gap: Real SO-101 Dual Cameras vs MuJoCo StackEnv", fontsize=13)
    fig.tight_layout()
    out_png = GROUP_DIR / "DOMAIN_GAP_COMPARISON.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)

    # 4. Summarize 51-episode action & spatial diversity
    stats = json.loads(STATS_JSON.read_text(encoding="utf-8"))
    summary = {
        "real_front_avg": {
            "rgb_mean": np.round(np.mean([m["rgb_mean"] for m in real_front_metrics], axis=0), 4).tolist(),
            "brightness_v": round(float(np.mean([m["brightness_v"] for m in real_front_metrics])), 4),
            "saturation_s": round(float(np.mean([m["saturation_s"] for m in real_front_metrics])), 4),
            "sharpness_lap_var": round(float(np.mean([m["sharpness_lap_var"] for m in real_front_metrics])), 1),
            "aruco_avg_detected": round(float(np.mean([m["aruco_detected"] for m in real_front_metrics])), 2),
        },
        "real_wrist_avg": {
            "rgb_mean": np.round(np.mean([m["rgb_mean"] for m in real_wrist_metrics], axis=0), 4).tolist(),
            "brightness_v": round(float(np.mean([m["brightness_v"] for m in real_wrist_metrics])), 4),
            "saturation_s": round(float(np.mean([m["saturation_s"] for m in real_wrist_metrics])), 4),
            "sharpness_lap_var": round(float(np.mean([m["sharpness_lap_var"] for m in real_wrist_metrics])), 1),
            "aruco_avg_detected": round(float(np.mean([m["aruco_detected"] for m in real_wrist_metrics])), 2),
        },
        "sim_front": sim_f_m,
        "sim_wrist": sim_w_m,
        "spatial_distribution": manifest["spatial_distribution"],
        "train_action_range": {
            "min": [round(x, 2) for x in stats["action"]["min"]],
            "max": [round(x, 2) for x in stats["action"]["max"]],
            "std": [round(x, 2) for x in stats["action"]["std"]],
        },
    }
    (GROUP_DIR / "DOMAIN_GAP_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
