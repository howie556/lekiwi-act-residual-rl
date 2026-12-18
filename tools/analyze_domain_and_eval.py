"""Antigravity CPU-only visual domain gap analyzer & offline ACT val/test evaluator."""
from __future__ import annotations
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402


import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

CAPTURE_DIR = (REPO / "capture")
sys.path.insert(0, str(CAPTURE_DIR))
import win_runtime  # noqa: F401
from lerobot.datasets.lerobot_dataset import LeRobotDataset


GROUP_DIR = (WS(r"multi_agent_robotics/stacking_20261215"))
OUT_LEROBOT = (WS(r"so101_real_datasets/stacking_20261215_v2_lerobot"))


def analyze_visual_and_kinematic_domain(split_manifest_path: Path, out_json: Path) -> dict:
    manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    ds = LeRobotDataset("local/so101_stacking_success", root=manifest["lerobot_root"], video_backend="pyav")
    # Sample up to 200 evenly spaced frames across dataset for lightweight CPU domain stats
    indices = np.linspace(0, len(ds) - 1, min(200, len(ds)), dtype=int).tolist()
    rgb_stats = {v: {"mean": [], "std": []} for v in ("front", "wrist")}
    states = []
    actions = []
    for idx in indices:
        item = ds[int(idx)]
        states.append(item["observation.state"].numpy())
        actions.append(item["action"].numpy())
        for v in ("front", "wrist"):
            arr = item[f"observation.images.{v}"].numpy()
            rgb_stats[v]["mean"].append(arr.mean(axis=(1, 2)))
            rgb_stats[v]["std"].append(arr.std(axis=(1, 2)))
    st = np.asarray(states)
    act = np.asarray(actions)
    report = {
        "sampled_frames": len(indices),
        "total_frames": len(ds),
        "visual_rgb_stats": {
            v: {
                "channel_mean": np.mean(rgb_stats[v]["mean"], axis=0).round(4).tolist(),
                "channel_std": np.mean(rgb_stats[v]["std"], axis=0).round(4).tolist(),
            }
            for v in ("front", "wrist")
        },
        "state_p05_p50_p95": {
            "p05": np.percentile(st, 5, axis=0).round(2).tolist(),
            "p50": np.percentile(st, 50, axis=0).round(2).tolist(),
            "p95": np.percentile(st, 95, axis=0).round(2).tolist(),
        },
        "action_p05_p50_p95": {
            "p05": np.percentile(act, 5, axis=0).round(2).tolist(),
            "p50": np.percentile(act, 50, axis=0).round(2).tolist(),
            "p95": np.percentile(act, 95, axis=0).round(2).tolist(),
        },
    }
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path, default=GROUP_DIR / "SPLIT_MANIFEST.json")
    parser.add_argument("--out", type=Path, default=GROUP_DIR / "DOMAIN_ANALYSIS.json")
    args = parser.parse_args()
    rep = analyze_visual_and_kinematic_domain(args.split_manifest, args.out)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
