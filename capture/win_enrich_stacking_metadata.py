"""Offline ArUco detection & stacking metadata generator (zero real-time 30 Hz overhead)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def _detect_markers(img_path: Path, detector: cv2.aruco.ArucoDetector) -> list[dict]:
    img = cv2.imread(str(img_path))
    if img is None:
        return []
    corners, ids, _ = detector.detectMarkers(img)
    if ids is None:
        return []
    items: list[dict] = []
    for marker_corners, marker_id in zip(corners, ids.flatten().tolist()):
        pts = marker_corners.reshape(4, 2)
        cx, cy = pts.mean(axis=0)
        dx, dy = pts[1] - pts[0]
        angle_deg = float(math.degrees(math.atan2(dy, dx)))
        area = float(cv2.contourArea(pts.astype(np.float32)))
        items.append(
            dict(
                aruco_id=int(marker_id),
                center_px=[round(float(cx), 2), round(float(cy), 2)],
                angle_deg=round(angle_deg, 2),
                area_px=round(area, 1),
            )
        )
    items.sort(key=lambda m: (m["aruco_id"], m["center_px"][0], m["center_px"][1]))
    return items


def _cluster_initial_markers(ep_dir: Path, detector: cv2.aruco.ArucoDetector, n_frames: int) -> list[dict]:
    """Sample early frames on front view to get stable initial marker poses."""
    sample_indices = [i for i in range(0, min(n_frames, 30), 3)]
    for idx in sample_indices:
        found = _detect_markers(ep_dir / "front" / f"{idx:06d}.jpg", detector)
        if len(found) >= 2:
            return [dict(view="front", frame_index=idx, **m) for m in found]
    if sample_indices:
        found = _detect_markers(ep_dir / "front" / f"{sample_indices[0]:06d}.jpg", detector)
        return [dict(view="front", frame_index=sample_indices[0], **m) for m in found]
    return []


def _infer_source_and_target(initial: list[dict], final: list[dict]) -> tuple[dict | None, dict | None]:
    if len(initial) < 2:
        return (initial[0] if initial else None), None
    if not final:
        return initial[0], initial[1]
    # Stationary cube stays closest to one of its initial positions in the final frame
    def min_dist(m0: dict) -> float:
        p0 = np.array(m0["center_px"])
        return min(float(np.linalg.norm(p0 - np.array(mf["center_px"]))) for mf in final)

    dists = [(min_dist(m), m) for m in initial]
    dists.sort(key=lambda x: x[0])
    target = dists[0][1]
    source = dists[-1][1]
    return source, target


def enrich_session(session: Path) -> list[dict]:
    raw_dir = session / "raw"
    meta_dir = session / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    adict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(adict, cv2.aruco.DetectorParameters())
    summaries: list[dict] = []

    for ep_dir in sorted(raw_dir.iterdir(), key=lambda p: p.stat().st_mtime):
        ej = ep_dir / "episode.json"
        if not ej.exists():
            continue
        meta = json.loads(ej.read_text(encoding="utf-8"))
        n_frames = int(meta.get("frames", 0))
        initial = _cluster_initial_markers(ep_dir, detector, n_frames)
        final_idx = max(0, n_frames - 1)
        final = [dict(view="front", frame_index=final_idx, **m) for m in _detect_markers(ep_dir / "front" / f"{final_idx:06d}.jpg", detector)]
        source, target = _infer_source_and_target(initial, final)
        ids = sorted({m["aruco_id"] for m in initial + final})
        record = dict(
            episode_id=meta.get("episode_id", ep_dir.name),
            scene=meta.get("scene"),
            task=meta.get("task"),
            outcome=meta.get("outcome"),
            frames=n_frames,
            aruco_dictionary="DICT_4X4_50",
            cube_aruco_ids=ids,
            initial_cube_poses=initial,
            final_cube_poses=final,
            grasp_source_cube=source,
            stack_target_cube=target,
            stable_stack_completed=(meta.get("outcome") == "success"),
            future_base_interface=dict(
                state_key="base_velocity_counts",
                reserved_action_key="base_action_cmd",
                wheels=["base_left_wheel", "base_back_wheel", "base_right_wheel"],
                active=False,
            ),
        )
        (meta_dir / f"{ep_dir.name}.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        summaries.append(
            dict(
                episode_id=record["episode_id"],
                outcome=record["outcome"],
                scene=record["scene"],
                cube_aruco_ids=ids,
                stable_stack_completed=record["stable_stack_completed"],
            )
        )
    (meta_dir / "summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Dataset session directory containing raw/")
    args = parser.parse_args()
    summaries = enrich_session(args.session)
    print(f"Enriched {len(summaries)} episodes in {args.session / 'metadata'}")
    for s in summaries:
        print(" ", s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
