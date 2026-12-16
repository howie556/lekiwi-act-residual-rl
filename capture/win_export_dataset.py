"""Validate a Windows raw capture session and export approved successes to LeRobot v3."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

import win_runtime  # noqa: F401
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset


JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
VIEWS = ("front", "wrist")
CAPTURE_FIELDS = ("follower_state", "leader_state", "sent_action")
TIME_FIELDS = ("front_ns", "wrist_ns", "follower_ns", "leader_ns", "send_ns")


def read_episode(path: Path, shape: tuple[int, int, int], fps: int):
    meta = json.loads((path / "episode.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (path / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if meta["outcome"] not in {"success", "failure", "redo", "aborted"}:
        raise ValueError(f"Invalid outcome in {path}")
    if meta["phase"] not in {"pilot", "production"} or not meta["task"].strip():
        raise ValueError(f"Invalid phase or task in {path}")
    if len(rows) != meta["frames"]:
        raise ValueError(f"Frame count differs from manifest in {path}")
    clock = np.array([[row[key] for key in TIME_FIELDS] for row in rows], dtype=np.int64)
    gaps = np.diff(clock[:, -1]) / 1e6 if len(rows) else np.array([])
    issues = []
    for i, row in enumerate(rows):
        if row["frame_index"] != i:
            raise ValueError(f"Invalid frame index in {path}")
        signals = np.asarray([row[key] for key in CAPTURE_FIELDS], dtype=np.float64)
        if signals.shape != (3, 6) or not np.isfinite(signals).all():
            raise ValueError(f"Invalid motor data in {path}, frame {i}")
        for view in VIEWS:
            photo = cv2.imread(str(path / view / f"{i:06d}.jpg"))
            if photo is None or photo.shape != shape:
                raise ValueError(f"Missing or invalid {view} frame {i} in {path}")
    for view in VIEWS:
        if len(list((path / view).glob("*.jpg"))) != len(rows):
            raise ValueError(f"Unexpected {view} frame count in {path}")
    if not len(gaps) or np.any(np.diff(clock, axis=0) <= 0):
        issues.append("insufficient samples or non-increasing host timestamps")
    interval_ms = 1000 / fps
    span_ms = np.ptp(clock, axis=1) / 1e6 if len(rows) else np.array([])
    rate = 1000 / gaps.mean() if len(gaps) and gaps.mean() > 0 else None
    if rate is None or abs(rate - fps) > fps * 0.10:
        issues.append("observed rate deviates from nominal by more than 10%")
    if len(gaps) and gaps.max() > 2 * interval_ms:
        issues.append("sample gap exceeds two nominal periods")
    if len(span_ms) and span_ms.max() > 2 * interval_ms:
        issues.append("camera/encoder/send host span exceeds two nominal periods")
    stream_gaps = np.diff(clock[:, :2], axis=0) / 1e6 if len(rows) else np.empty((0, 2))
    stream_stats = {}
    if len(stream_gaps):
        for view, intervals in zip(VIEWS, stream_gaps.T, strict=True):
            stream_stats[view] = dict(
                p95_host_frame_gap_ms=float(np.percentile(intervals, 95)),
                estimated_skipped_periods=int(np.maximum(0, np.rint(intervals / interval_ms) - 1).sum()),
            )
    if len(rows) and np.any(np.diff(clock[:, 2:], axis=1) < 0):
        issues.append("encoder and send timestamps are out of order")
    metrics = dict(
        frames=len(rows),
        fps=rate,
        max_sample_gap_ms=float(gaps.max()) if len(gaps) else None,
        camera_streams=stream_stats,
        p95_leader_read_to_send_ms=float(np.percentile(clock[:, 4] - clock[:, 3], 95) / 1e6) if len(rows) else None,
        p95_camera_skew_ms=float(np.percentile(abs(clock[:, 0] - clock[:, 1]), 95) / 1e6) if len(rows) else None,
        p95_sensor_send_span_ms=float(np.percentile(span_ms, 95)) if len(span_ms) else None,
        issues=issues,
    )
    return meta, rows, metrics


def export_successes(root: Path, output: Path, *, include_pilot: bool = False):
    camera = json.loads((root / "cameras.json").read_text(encoding="utf-8"))
    fps = int(camera["fps"])
    shape = (int(camera["height"]), int(camera["width"]), 3)
    if fps <= 0 or min(shape) <= 0:
        raise ValueError("Invalid camera configuration")
    pending = sorted((root / "raw").glob("episode_*"))
    if not pending:
        raise ValueError("Session has no completed episode directories")
    episodes = []
    selected = []
    for path in pending:
        meta, rows, metrics = read_episode(path, shape, fps)
        report = dict(source_episode=path.name, outcome=meta["outcome"], phase=meta["phase"], **metrics)
        episodes.append(report)
        if meta["outcome"] == "success" and not metrics["issues"] and (meta["phase"] == "production" or include_pilot):
            report["act_episode_index"] = len(selected)
            selected.append((path, meta, rows))

    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        nominal_fps=fps,
        act_episodes=len(selected),
        episodes=episodes,
        include_pilot=include_pilot,
        timestamp_basis="host monotonic; image exposure time unavailable",
    )
    if selected:
        features = {key: {"dtype": "float32", "shape": (6,), "names": JOINTS} for key in ("observation.state", "action")}
        features.update(
            {
                f"observation.images.{view}": {"dtype": "video", "shape": shape, "names": ["height", "width", "channels"]}
                for view in VIEWS
            }
        )
        dataset = LeRobotDataset.create(
            "local/so101_grasp_success",
            fps=fps,
            features=features,
            root=output / "act_success",
            robot_type="so101_follower",
            rgb_encoder=RGBEncoderConfig(vcodec="h264"),
            encoder_threads=2,
        )
        try:
            for path, meta, rows in selected:
                for i, row in enumerate(rows):
                    frame = {
                        "observation.state": np.asarray(row["follower_state"], dtype=np.float32),
                        "action": np.asarray(row["sent_action"], dtype=np.float32),
                        "task": meta["task"],
                    }
                    for view in VIEWS:
                        image = cv2.imread(str(path / view / f"{i:06d}.jpg"))
                        frame[f"observation.images.{view}"] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    dataset.add_frame(frame)
                dataset.save_episode(parallel_encoding=False)
        finally:
            dataset.finalize()
        check = LeRobotDataset("local/so101_grasp_success", root=output / "act_success", video_backend="pyav")
        if len(check) != sum(len(rows) for _, _, rows in selected):
            raise RuntimeError("Exported row count differs from the raw manifests")
        for index in {0, len(check) - 1}:
            row = check[index]
            if any(tuple(row[f"observation.images.{view}"].shape) != (3, *shape[:2]) for view in VIEWS):
                raise RuntimeError("Exported video frame shape mismatch")
    (output / "quality.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack_session(root: Path, output: Path, archive: Path) -> None:
    files = [
        (root / "cameras.json", "cameras.json"),
        (output / "quality.json", "quality.json"),
        (Path(__file__).with_name("README_WINDOWS.md"), "README_WINDOWS.md"),
    ]
    for directory, prefix in ((root / "calibration", "calibration"), (output / "act_success", "act_success")):
        if not directory.is_dir():
            raise ValueError(f"Missing delivery directory: {directory}")
        for path in sorted(directory.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Unexpected symlink: {path}")
            if path.is_file():
                files.append((path, f"{prefix}/{path.relative_to(directory).as_posix()}"))
    for episode in json.loads((output / "quality.json").read_text(encoding="utf-8"))["episodes"]:
        name = episode["source_episode"]
        raw = root / "raw" / name
        relative = [Path("episode.json"), Path("samples.jsonl")]
        relative.extend(Path(view) / f"{i:06d}.jpg" for i in range(episode["frames"]) for view in VIEWS)
        for path in relative:
            if (raw / path).is_symlink() or not (raw / path).is_file():
                raise ValueError(f"Missing or unsafe raw file: {raw / path}")
            files.append((raw / path, f"raw/{name}/{path.as_posix()}"))
    with zipfile.ZipFile(archive, "x", allowZip64=True) as out:
        for path, name in files:
            out.write(path, name)
        out.writestr("SHA256SUMS.txt", "".join(f"{sha256(path)}  {name}\n" for path, name in files))
    with zipfile.ZipFile(archive) as result:
        if damaged := result.testzip():
            raise RuntimeError(f"Archive verification failed for {damaged}")
    with archive.with_name(archive.name + ".sha256").open("x", encoding="utf-8") as stream:
        stream.write(f"{sha256(archive)}  {archive.name}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--include-pilot", action="store_true", help="Include quality-checked pilot successes")
    args = parser.parse_args()
    report = export_successes(args.session, args.output, include_pilot=args.include_pilot)
    if args.zip:
        if not report["act_episodes"]:
            parser.error("No eligible successes. Quality report saved; ZIP not created.")
        pack_session(args.session, args.output, args.zip)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
