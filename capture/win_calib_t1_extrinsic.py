"""T1 Front Camera Extrinsic Calibration Capture (read-only Follower, static cube points)."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
from threading import Condition, Event
from time import sleep, time_ns

import cv2
import numpy as np

import win_runtime  # noqa: F401
from win_cameras import default_camera_specs, open_camera
from win_identify_arms import identify
from win_preview import Preview
from win_record_episode import (
    JOINTS,
    StdinReader,
    camera_frames,
    read_joint_counts,
    read_limits,
    safe_sync_read,
    scaled,
)
from win_runtime import CALIBRATION_ROOT, session_lock
from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig

TARGET_POSE = np.array([11.2, -24.7, 6.2, 71.9, -28.4, 23.2], dtype=np.float32)
OUT_DIR_DEFAULT = (WS(r"so101_real_datasets/real_calib_20261215/T1_front_extrinsic"))


def detect_aruco_id1(bgr: np.ndarray) -> dict:
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    detector = aruco.ArucoDetector(dictionary, aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(bgr)
    if ids is None:
        return {"detected": False, "id": None, "center_px": None, "corners_px": None}
    for c, mid in zip(corners, ids.flatten()):
        if int(mid) == 1:
            pts = c[0].astype(float)
            center = pts.mean(axis=0)
            return {
                "detected": True,
                "id": 1,
                "center_px": [round(float(center[0]), 2), round(float(center[1]), 2)],
                "corners_px": np.round(pts, 2).tolist(),
            }
    return {
        "detected": False,
        "id": int(ids.flatten()[0]),
        "center_px": None,
        "corners_px": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--follower", default=None)
    parser.add_argument("--front", default=None)
    parser.add_argument("--wrist", default=None)
    args = parser.parse_args()

    out_dir = args.out
    (out_dir / "front").mkdir(parents=True, exist_ok=True)
    (out_dir / "wrist").mkdir(parents=True, exist_ok=True)

    port_map = identify()
    follower_port = args.follower or port_map["matches"]["follower"][0]["port"]
    front_spec, wrist_spec = default_camera_specs()
    front_spec = args.front or front_spec
    wrist_spec = args.wrist or wrist_spec

    follower_cfg = LeKiwiConfig(
        port=follower_port,
        id="my_lekiwi_ext_20261215",
        calibration_dir=CALIBRATION_ROOT / "robots" / "lekiwi",
        cameras={},
    )
    follower = LeKiwi(follower_cfg)
    names = [f"arm_{j}" for j in JOINTS]

    points_path = out_dir / "points.json"
    if points_path.exists():
        points_doc = json.loads(points_path.read_text(encoding="utf-8"))
    else:
        points_doc = {
            "task": "T1_front_extrinsic",
            "target_arm_pose_deg_pct": TARGET_POSE.tolist(),
            "camera_mount_mm": "unknown",
            "aruco_dict": "DICT_4X4_50",
            "aruco_id": 1,
            "points": [],
        }

    stdin = StdinReader()

    with session_lock(out_dir / ".capture.lock"):
        follower.connect(calibrate=False)
        try:
            tq = safe_sync_read(follower.bus, "Torque_Enable", names, retries=3)
            if any(tq.values()):
                raise RuntimeError(f"Safety: follower torque must be OFF for T1 static capture, got {tq}")
            limits = read_limits(follower, names)
            print(f"[T1] Follower connected on {follower_port} (read-only, Torque=0 verified).", flush=True)
            print(f"[T1] Target pose (deg/pct): {TARGET_POSE.tolist()}", flush=True)

            latest = {"front": None, "wrist": None, "error": None}
            changed = Condition()
            stop = Event()

            with ExitStack() as stack:
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))
                f_fut = pool.submit(camera_frames, front_spec, "front", latest, changed, stop, open_camera)
                w_fut = pool.submit(camera_frames, wrist_spec, "wrist", latest, changed, stop, open_camera)

                # Wait for first frames
                for _ in range(100):
                    if latest["front"] is not None and latest["wrist"] is not None:
                        break
                    sleep(0.05)
                if latest["front"] is None or latest["wrist"] is None:
                    raise RuntimeError("Cameras failed to produce initial frames")

                preview = Preview(front_spec, wrist_spec)

                def pump_preview():
                    fr = latest["front"][1].copy()
                    wr = latest["wrist"][1].copy()
                    det = detect_aruco_id1(fr)
                    if det["detected"]:
                        pts = np.array(det["corners_px"], dtype=np.int32)
                        cv2.polylines(fr, [pts], True, (0, 255, 0), 2)
                        cx, cy = int(det["center_px"][0]), int(det["center_px"][1])
                        cv2.circle(fr, (cx, cy), 4, (0, 255, 0), -1)
                        cv2.putText(fr, f"ID1 ({cx},{cy})", (cx + 8, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                    else:
                        cv2.putText(fr, "ID1 NOT DETECTED", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                    counts = read_joint_counts(follower.bus, names)
                    state = np.round(scaled(counts, limits), 1)
                    preview.set_recording_state("idle", f"Pts={len(points_doc['points'])} | F={state.tolist()}")
                    preview.show({"front": fr, "wrist": wr})

                print("\n[T1] Step 1: First enter front camera mount offset on chassis if measurable (e.g. 'x=150 y=0 z=220'), or press Enter for 'unknown':", flush=True)
                while True:
                    pump_preview()
                    ok, line = stdin.poll(0.05)
                    if ok:
                        val = (line or "").strip()
                        if val:
                            points_doc["camera_mount_mm"] = val
                        break

                print("[T1] Step 2: Pose follower arm near Target pose (torque OFF), then place cube at each grid point.", flush=True)
                while True:
                    idx = len(points_doc["points"]) + 1
                    print(f"\n[T1] Point #{idx}: Enter 'x_mm y_mm yaw_deg' (e.g. '200 -80 0'), or 'q' to finish:", flush=True)
                    got = None
                    while True:
                        pump_preview()
                        ok, line = stdin.poll(0.05)
                        if ok:
                            got = (line or "").strip()
                            break
                    if got.lower() in ("q", "quit", "exit"):
                        break
                    parts = got.replace(",", " ").split()
                    if len(parts) != 3:
                        print("  Invalid format. Need 3 numbers: x_mm y_mm yaw_deg", flush=True)
                        continue
                    try:
                        x_mm, y_mm, yaw_deg = float(parts[0]), float(parts[1]), float(parts[2])
                    except ValueError:
                        print("  Invalid numbers.", flush=True)
                        continue

                    ts_ns = time_ns()
                    fr_ts, fr_img = latest["front"]
                    wr_ts, wr_img = latest["wrist"]
                    counts = read_joint_counts(follower.bus, names)
                    state = np.round(scaled(counts, limits), 4).tolist()
                    det = detect_aruco_id1(fr_img)

                    fr_rel = f"front/point_{idx:02d}.jpg"
                    wr_rel = f"wrist/point_{idx:02d}.jpg"
                    cv2.imwrite(str(out_dir / fr_rel), fr_img)
                    cv2.imwrite(str(out_dir / wr_rel), wr_img)

                    rec = {
                        "index": idx,
                        "timestamp_ns": ts_ns,
                        "x_mm": x_mm,
                        "y_mm": y_mm,
                        "yaw_deg": yaw_deg,
                        "follower_state": state,
                        "front_image": fr_rel,
                        "wrist_image": wr_rel,
                        "aruco_front": det,
                    }
                    points_doc["points"].append(rec)
                    points_path.write_text(json.dumps(points_doc, indent=2), encoding="utf-8")
                    with (out_dir / "samples.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    print(f"  [SAVED] point_{idx:02d}: ({x_mm}, {y_mm}) yaw={yaw_deg} | ArUco ID1={det['detected']} center={det['center_px']}", flush=True)

                stop.set()
                preview.close()
                f_fut.result(timeout=5)
                w_fut.result(timeout=5)
        finally:
            follower.disconnect()

    (out_dir / "episode.json").write_text(
        json.dumps(
            {
                "task": "T1_front_extrinsic",
                "num_points": len(points_doc["points"]),
                "camera_mount_mm": points_doc["camera_mount_mm"],
                "motor_writes": 0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[T1] Done. Saved {len(points_doc['points'])} points to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
