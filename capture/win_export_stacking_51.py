"""T-A01/A02/A03: Clean, enrich, split (41/5/5), compute train-only stats, and export 51-episode LeRobot v3 stacking dataset."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

import win_runtime  # noqa: F401
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from win_enrich_stacking_metadata import enrich_session
from win_export_dataset import JOINTS, VIEWS, read_episode


V2_ROOT = (WS(r"so101_real_datasets/stacking_20261215_v2"))
REC_ROOT = (WS(r"so101_real_datasets/stacking_recovered_candidates"))
OUT_ROOT = (WS(r"so101_real_datasets/stacking_20261215_v2_lerobot"))
SHAPE = (480, 640, 3)
FPS = 30


def _fast_load_clean_episode(ep_dir: Path, qc_path: Path) -> tuple[dict, list[dict], dict] | None:
    ej = ep_dir / "episode.json"
    if not ej.exists() or not qc_path.exists():
        return None
    meta = json.loads(ej.read_text(encoding="utf-8"))
    if meta.get("outcome") != "success" and ep_dir.parent.parent != REC_ROOT:
        return None
    metrics = json.loads(qc_path.read_text(encoding="utf-8"))
    if metrics.get("issues"):
        return None
    rows = [json.loads(line) for line in (ep_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != meta["frames"]:
        raise ValueError(f"Frame count mismatch in {ep_dir}")
    for view in VIEWS:
        if len(list((ep_dir / view).glob("*.jpg"))) != len(rows):
            raise ValueError(f"Image count mismatch in {ep_dir / view}")
    return meta, rows, metrics


def main() -> int:
    if OUT_ROOT.exists():
        raise FileExistsError(f"Output directory already exists: {OUT_ROOT}")

    # 1. Enrich ArUco metadata offline
    enrich_session(V2_ROOT)
    enrich_session(REC_ROOT)

    # 2. Collect 50 clean success from v2 + 1 recovered from stacking_20261215 (7c0d4241)
    selected: list[tuple[Path, dict, list[dict], dict]] = []
    for ep_dir in sorted((V2_ROOT / "raw").iterdir(), key=lambda p: p.stat().st_mtime):
        loaded = _fast_load_clean_episode(ep_dir, V2_ROOT / "quality_checks" / f"{ep_dir.name}.json")
        if loaded is not None:
            meta, rows, metrics = loaded
            selected.append((ep_dir, meta, rows, metrics))

    rec_ep = REC_ROOT / "raw" / "episode_1797300767821737100_7c0d4241"
    rec_loaded = _fast_load_clean_episode(rec_ep, REC_ROOT / "quality_checks" / f"{rec_ep.name}.json")
    assert rec_loaded is not None, "Recovered candidate missing or failed QC"
    rec_meta, rec_rows, rec_metrics = rec_loaded
    selected.insert(0, (rec_ep, rec_meta, rec_rows, rec_metrics))

    assert len(selected) == 51, f"Expected 51 clean episodes, got {len(selected)}"

    # 3. Episode-level split: 41 train, 5 val, 5 test (even stride across v2 episodes; recovered in train)
    val_indices = {8, 18, 28, 38, 48}
    test_indices = {13, 23, 33, 43, 50}
    splits = {"train": [], "val": [], "test": []}
    episode_records = []
    for idx, (ep_dir, meta, rows, metrics) in enumerate(selected):
        split = "val" if idx in val_indices else ("test" if idx in test_indices else "train")
        splits[split].append(idx)
        episode_records.append(
            dict(
                act_episode_index=idx,
                episode_id=ep_dir.name,
                source_dataset=ep_dir.parent.parent.name,
                split=split,
                frames=len(rows),
                fps=metrics["fps"],
                max_sample_gap_ms=metrics["max_sample_gap_ms"],
                scene=meta["scene"],
                task=meta["task"],
                original_outcome=meta.get("original_outcome", meta["outcome"]),
            )
        )

    # 4. Spatial & grasp direction distribution from offline ArUco metadata
    src_xs, dst_xs, left_to_right, right_to_left = [], [], 0, 0
    for ep_dir, _, _, _ in selected:
        mpath = ep_dir.parent.parent / "metadata" / f"{ep_dir.name}.json"
        if not mpath.exists():
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        s = m.get("grasp_source_cube")
        t = m.get("stack_target_cube")
        if s and t:
            sx, tx = s["center_px"][0], t["center_px"][0]
            src_xs.append(sx)
            dst_xs.append(tx)
            if sx < tx:
                left_to_right += 1
            else:
                right_to_left += 1

    # 5. Train-only normalization statistics
    train_states = np.concatenate(
        [np.asarray([r["follower_state"] for r in selected[i][2]], dtype=np.float64) for i in splits["train"]],
        axis=0,
    )
    train_actions = np.concatenate(
        [np.asarray([r["sent_action"] for r in selected[i][2]], dtype=np.float64) for i in splits["train"]],
        axis=0,
    )
    train_stats = {
        "train_episode_count": len(splits["train"]),
        "train_frame_count": int(train_states.shape[0]),
        "joints": JOINTS,
        "units": ["deg", "deg", "deg", "deg", "deg", "pct"],
        "observation.state": {
            "mean": train_states.mean(axis=0).tolist(),
            "std": np.maximum(train_states.std(axis=0), 1e-6).tolist(),
            "min": train_states.min(axis=0).tolist(),
            "max": train_states.max(axis=0).tolist(),
        },
        "action": {
            "mean": train_actions.mean(axis=0).tolist(),
            "std": np.maximum(train_actions.std(axis=0), 1e-6).tolist(),
            "min": train_actions.min(axis=0).tolist(),
            "max": train_actions.max(axis=0).tolist(),
        },
    }

    # 6. Export LeRobot v3 dataset
    OUT_ROOT.mkdir(parents=True, exist_ok=False)
    features = {key: {"dtype": "float32", "shape": (6,), "names": JOINTS} for key in ("observation.state", "action")}
    features.update(
        {
            f"observation.images.{view}": {"dtype": "video", "shape": SHAPE, "names": ["height", "width", "channels"]}
            for view in VIEWS
        }
    )
    dataset = LeRobotDataset.create(
        "local/so101_stacking_success",
        fps=FPS,
        features=features,
        root=OUT_ROOT / "act_success",
        robot_type="so101_follower",
        rgb_encoder=RGBEncoderConfig(vcodec="h264"),
        encoder_threads=4,
    )
    try:
        for ep_dir, meta, rows, _ in selected:
            for i, row in enumerate(rows):
                frame = {
                    "observation.state": np.asarray(row["follower_state"], dtype=np.float32),
                    "action": np.asarray(row["sent_action"], dtype=np.float32),
                    "task": meta["task"],
                }
                for view in VIEWS:
                    image = cv2.imread(str(ep_dir / view / f"{i:06d}.jpg"))
                    frame[f"observation.images.{view}"] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                dataset.add_frame(frame)
            dataset.save_episode(parallel_encoding=False)
    finally:
        dataset.finalize()

    # 7. Verify exported LeRobot dataset decode + dataloader compatibility
    check = LeRobotDataset("local/so101_stacking_success", root=OUT_ROOT / "act_success", video_backend="pyav")
    expected_frames = sum(len(r) for _, _, r, _ in selected)
    assert len(check) == expected_frames, f"Frame mismatch: {len(check)} != {expected_frames}"
    for idx in (0, len(check) // 2, len(check) - 1):
        sample = check[idx]
        for view in VIEWS:
            assert tuple(sample[f"observation.images.{view}"].shape) == (3, SHAPE[0], SHAPE[1])
        assert tuple(sample["observation.state"].shape) == (6,)
        assert tuple(sample["action"].shape) == (6,)

    split_manifest = {
        "dataset_id": "local/so101_stacking_success",
        "lerobot_root": str(OUT_ROOT / "act_success"),
        "total_episodes": len(selected),
        "total_frames": expected_frames,
        "counts": {k: len(v) for k, v in splits.items()},
        "split_episode_indices": splits,
        "episodes": episode_records,
        "spatial_distribution": {
            "paired_episodes": len(src_xs),
            "source_x_px_range": [min(src_xs), max(src_xs)] if src_xs else [],
            "target_x_px_range": [min(dst_xs), max(dst_xs)] if dst_xs else [],
            "left_to_right_count": left_to_right,
            "right_to_left_count": right_to_left,
        },
    }
    (OUT_ROOT / "SPLIT_MANIFEST.json").write_text(json.dumps(split_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_ROOT / "TRAIN_ONLY_STATS.json").write_text(json.dumps(train_stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"EXPORTED & VERIFIED: {len(selected)} episodes, {expected_frames} frames -> {OUT_ROOT / 'act_success'}")
    print("Splits:", split_manifest["counts"], "Spatial:", split_manifest["spatial_distribution"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
