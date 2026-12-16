"""Record one attended Windows SO-101 / LeKiwi teleop episode with no wheel commands."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import ctypes
import json
from pathlib import Path
from queue import Empty, Queue
import shutil
import signal
import sys
from threading import Condition, Event, RLock, Thread
from time import perf_counter_ns as monotonic_ns, sleep, time_ns
from uuid import uuid4

import cv2
import numpy as np

import win_runtime  # noqa: F401
from win_cameras import default_camera_specs, open_camera, resolve_camera_spec
from win_export_dataset import JOINTS, read_episode
from win_identify_arms import identify
from win_runtime import CALIBRATION_ROOT, session_lock


FPS = 30
SHAPE = (480, 640, 3)
PERIOD_NS = round(1e9 / FPS)
DEGREES_PER_COUNT = 360 / 4095
ALIGNMENT_THRESHOLD = 5.0
ALIGNMENT_POLL_S = 0.125  # 8 Hz live alignment refresh

JOINT_META = {
    "shoulder_pan": ("1 shoulder_pan", "deg", "Turn + (inc)", "Turn - (dec)"),
    "shoulder_lift": ("2 shoulder_lift", "deg", "Lift UP (+)", "Lower DOWN (-)"),
    "elbow_flex": ("3 elbow_flex", "deg", "Bend/Fold (+)", "Extend/Open (-)"),
    "wrist_flex": ("4 wrist_flex", "deg", "Tilt UP (+)", "Tilt DOWN (-)"),
    "wrist_roll": ("5 wrist_roll", "deg", "Roll + (inc)", "Roll - (dec)"),
    "gripper": ("6 gripper", "%", "Open (+)", "Close (-)"),
}


class StdinReader:
    """Non-blocking Windows-compatible line reader over sys.stdin."""

    def __init__(self, stream=None):
        self._stream = sys.stdin if stream is None else stream
        self.lines: Queue[str | None] = Queue()
        self._thread = Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            try:
                line = self._stream.readline()
            except Exception:
                self.lines.put(None)
                return
            if line == "":
                self.lines.put(None)
                return
            self.lines.put(line)

    def poll(self, timeout: float = 0.0) -> tuple[bool, str | None]:
        try:
            item = self.lines.get(timeout=timeout) if timeout > 0 else self.lines.get_nowait()
            return True, item
        except Empty:
            return False, None


@contextmanager
def high_res_timer():
    """Request 1 ms Windows multimedia timer resolution so sleep/wait_for hit 30 Hz cleanly."""
    winmm = getattr(ctypes, "windll", None)
    winmm = getattr(winmm, "winmm", None) if winmm is not None else None
    enabled = bool(winmm and winmm.timeBeginPeriod(1) == 0)
    try:
        yield
    finally:
        if enabled:
            winmm.timeEndPeriod(1)


def camera_frames(spec: str, label: str, latest: dict, changed: Condition, stop: Event, camera_factory=open_camera):
    camera = camera_factory(spec, SHAPE[1], SHAPE[0], FPS)
    try:
        while not stop.is_set():
            ok, frame = camera.read()
            stamp = monotonic_ns()
            if not ok or frame is None or frame.shape != SHAPE:
                raise RuntimeError(f"Image read failed for {label}")
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise RuntimeError(f"JPEG conversion failed for {label}")
            with changed:
                latest[label] = (stamp, encoded.tobytes())
                changed.notify_all()
    finally:
        camera.release()


_BUS_LOCKS: dict[str, RLock] = {}
_BUS_LOCKS_GUARD = RLock()


def bus_lock(bus) -> RLock:
    key = str(getattr(bus, "port", id(bus))).upper()
    with _BUS_LOCKS_GUARD:
        lock = _BUS_LOCKS.get(key)
        if lock is None:
            lock = RLock()
            _BUS_LOCKS[key] = lock
        return lock


def _flush_rx_buffer(bus) -> int:
    ph = getattr(bus, "port_handler", None)
    ser = getattr(ph, "ser", None) if ph is not None else None
    if ser is not None and getattr(ser, "is_open", False):
        waiting = getattr(ser, "in_waiting", 0)
        if waiting:
            ser.reset_input_buffer()
        return int(waiting)
    return 0


def safe_sync_read(bus, reg: str, names=None, *, retries: int = 3) -> dict:
    """Serialized read-only sync_read with RX buffer flush and finite retry."""
    last_err = None
    with bus_lock(bus):
        for attempt in range(retries):
            try:
                return bus.sync_read(reg, names, normalize=False, num_retry=0)
            except Exception as exc:
                last_err = exc
                _flush_rx_buffer(bus)
                if attempt + 1 < retries:
                    sleep(0.003)
        raise last_err


def safe_sync_write(bus, reg: str, values: dict) -> None:
    """Serialized single-shot sync_write (never blindly retried)."""
    with bus_lock(bus):
        _flush_rx_buffer(bus)
        bus.sync_write(reg, values, normalize=False)


def read_joint_counts(bus, names: list[str]) -> np.ndarray:
    values = safe_sync_read(bus, "Present_Position", names, retries=3)
    return np.array([values[name] for name in names], dtype=np.int64)


def read_limits(arm, names: list[str]) -> np.ndarray:
    return np.array([(arm.calibration[name].range_min, arm.calibration[name].range_max) for name in names])


def scaled(counts: np.ndarray, limits: np.ndarray) -> np.ndarray:
    values = (counts - limits.mean(axis=1)) * DEGREES_PER_COUNT
    values[-1] = (counts[-1] - limits[-1, 0]) * 100 / np.ptp(limits[-1])
    return values


def targets_with_diag(
    leader_counts: np.ndarray,
    leader_limits: np.ndarray,
    follower_limits: np.ndarray,
    measured: np.ndarray,
    previous: np.ndarray,
    max_deg_s: float = 120.0,
    max_grip_pct_s: float = 150.0,
    lookahead_deg_override: list[float] | None = None,
) -> tuple[np.ndarray, list[str]]:
    if np.any(measured < follower_limits[:, 0]) or np.any(measured > follower_limits[:, 1]):
        raise RuntimeError("Follower encoder outside calibrated limits")
    if np.any(leader_counts < leader_limits[:, 0]) or np.any(leader_counts > leader_limits[:, 1]):
        raise RuntimeError("Leader encoder outside calibrated limits")
    if np.any(np.abs((measured - previous)[:5]) * DEGREES_PER_COUNT > 8):
        raise RuntimeError("Follower tracking deviation exceeds 8 degrees")
    leader = scaled(leader_counts, leader_limits)
    proposed = follower_limits.mean(axis=1) + leader / DEGREES_PER_COUNT
    proposed[-1] = follower_limits[-1, 0] + leader[-1] * np.ptp(follower_limits[-1]) / 100
    step = np.array(
        [max(1, int(max_deg_s / FPS / DEGREES_PER_COUNT))] * 5
        + [max(1, int(np.ptp(follower_limits[-1]) * (max_grip_pct_s / 100.0) / FPS))]
    )
    lookahead_deg = min(6.0, max(2.0, (max_deg_s / FPS) * 1.5))
    arm_lookahead_deg = (
        [float(x) for x in lookahead_deg_override]
        if lookahead_deg_override is not None
        else [lookahead_deg] * 5
    )
    lookahead_pct = min(20.0, max(5.0, (max_grip_pct_s / FPS) * 1.5))
    lookahead = np.array([int(d / DEGREES_PER_COUNT) for d in arm_lookahead_deg] + [int(np.ptp(follower_limits[-1]) * (lookahead_pct / 100.0))])
    lower = np.maximum.reduce([follower_limits[:, 0], previous - step, measured - lookahead])
    upper = np.minimum.reduce([follower_limits[:, 1], previous + step, measured + lookahead])
    if np.any(lower > upper):
        raise RuntimeError("Follower position outside bounded target tracking window")
    clipped = np.rint(np.clip(proposed, lower, upper)).astype(np.int64)
    reasons: list[str] = []
    for idx in range(len(JOINTS)):
        p = proposed[idx]
        if p < follower_limits[idx, 0] - 0.5:
            reasons.append("CLIP:MIN")
        elif p > follower_limits[idx, 1] + 0.5:
            reasons.append("CLIP:MAX")
        elif p < previous[idx] - step[idx] - 0.5 or p > previous[idx] + step[idx] + 0.5:
            reasons.append(f"CLIP:{int(max_grip_pct_s)}%/s" if idx == 5 else f"CLIP:{int(max_deg_s)}deg/s")
        elif p < measured[idx] - lookahead[idx] - 0.5 or p > measured[idx] + lookahead[idx] + 0.5:
            reasons.append(f"CLIP:{int(lookahead_pct)}%WIN" if idx == 5 else f"CLIP:{int(arm_lookahead_deg[idx])}degWIN")
        else:
            reasons.append("OK")
    return clipped, reasons


def targets(
    leader_counts: np.ndarray,
    leader_limits: np.ndarray,
    follower_limits: np.ndarray,
    measured: np.ndarray,
    previous: np.ndarray,
    max_deg_s: float = 120.0,
    max_grip_pct_s: float = 150.0,
) -> np.ndarray:
    return targets_with_diag(
        leader_counts,
        leader_limits,
        follower_limits,
        measured,
        previous,
        max_deg_s=max_deg_s,
        max_grip_pct_s=max_grip_pct_s,
    )[0]


def check_wheels(bus, wheels: list[str], baseline_pos: dict[str, int] | None = None) -> dict:
    if not wheels:
        return {}
    torque = safe_sync_read(bus, "Torque_Enable", wheels, retries=3)
    velocity = safe_sync_read(bus, "Present_Velocity", wheels, retries=3)
    if any(torque.values()) or any(abs(v) > 50 for v in velocity.values()):
        raise RuntimeError("LeKiwi wheels must remain stationary with torque disabled")
    if baseline_pos is not None:
        pos = safe_sync_read(bus, "Present_Position", wheels, retries=3)
        for w in wheels:
            delta = (int(pos[w]) - int(baseline_pos[w]) + 2048) % 4096 - 2048
            if abs(delta) > 4:
                raise RuntimeError(f"LeKiwi wheel {w} moved ({delta} counts) with torque disabled")
    return velocity


def verify_arm(arm, names: list[str], wheels: list[str]) -> None:
    if set(arm.calibration) != set(names + wheels) or any(data.drive_mode for data in arm.calibration.values()):
        raise RuntimeError(f"Missing or unsupported historical calibration for {arm.bus.port}")
    with bus_lock(arm.bus):
        if not arm.bus.is_calibrated:
            raise RuntimeError(f"Calibration does not match registers on {arm.bus.port}")
    if not wheels and any(arm.bus.ping(i) is not None for i in (7, 8, 9)):
        raise RuntimeError("Wheel IDs detected on a bus configured as a standalone arm")
    if any(safe_sync_read(arm.bus, "Torque_Enable", retries=3).values()):
        raise RuntimeError(f"Torque must be disabled before connecting {arm.bus.port}")
    volt = safe_sync_read(arm.bus, "Present_Voltage", retries=3)
    vmax = safe_sync_read(arm.bus, "Max_Voltage_Limit", retries=3)
    bad_v = {k: (volt[k] / 10.0, vmax[k] / 10.0) for k in volt if volt[k] > vmax[k]}
    if bad_v:
        raise RuntimeError(f"Voltage limit exceeded on {arm.bus.port}: {bad_v}")
    check_wheels(arm.bus, wheels)


def compute_alignment_status(
    leader_counts: np.ndarray,
    leader_limits: np.ndarray,
    follower_counts: np.ndarray,
    follower_limits: np.ndarray,
) -> tuple[list[dict], bool]:
    """Compare leader vs follower (torque-off reference) and produce directional hints."""
    l_vals = scaled(leader_counts, leader_limits)
    f_vals = scaled(follower_counts, follower_limits)
    rows: list[dict] = []
    all_ready = True
    for idx, joint in enumerate(JOINTS):
        label, unit, pos_cue, neg_cue = JOINT_META[joint]
        l_in = bool(leader_limits[idx, 0] <= leader_counts[idx] <= leader_limits[idx, 1])
        f_in = bool(follower_limits[idx, 0] <= follower_counts[idx] <= follower_limits[idx, 1])
        l_v = float(l_vals[idx])
        f_v = float(f_vals[idx])
        diff = l_v - f_v  # leader - follower
        needed = f_v - l_v  # how much leader must change to match follower
        within_tol = abs(diff) <= ALIGNMENT_THRESHOLD
        passed = within_tol and l_in and f_in
        if not l_in:
            hint = f"Leader OOB! Move {'+' if leader_counts[idx] < leader_limits[idx, 0] else '-'} into limits"
        elif not f_in:
            hint = "Follower OOB (adjust follower into limits)"
        elif within_tol:
            hint = "Aligned"
        elif needed > 0:
            hint = f"Leader {pos_cue} {abs(needed):.1f}{unit}"
        else:
            hint = f"Leader {neg_cue} {abs(needed):.1f}{unit}"
        if not passed:
            all_ready = False
        rows.append(
            dict(
                joint=joint,
                label=label,
                unit=unit,
                leader=l_v,
                follower=f_v,
                diff=diff,
                needed=needed,
                leader_in=l_in,
                follower_in=f_in,
                passed=passed,
                hint=hint,
            )
        )
    return rows, all_ready


def format_alignment_terminal(rows: list[dict], ready: bool) -> str:
    lines = ["--- Live Dual-Arm Alignment (Follower torque OFF reference; <=5 deg/% required; type START or q) ---"]
    for item in rows:
        badge = "\x1b[32mPASS\x1b[0m" if item["passed"] else "\x1b[31mFAIL\x1b[0m"
        u = item["unit"]
        lines.append(
            f"  {item['label']:16s} | L:{item['leader']:+6.1f}{u} F:{item['follower']:+6.1f}{u} "
            f"diff:{item['diff']:+6.1f}{u} | [{badge}] {item['hint']}"
        )
    banner = "\x1b[32m>>> READY TO START (type START + Enter to enable torque and record) <<<\x1b[0m" if ready else "\x1b[33m>>> Adjust leader arm until all 6 joints show PASS <<<\x1b[0m"
    lines.append(banner)
    return "\n".join(lines)


def write_episode(session: Path, args, rows: list[dict], pictures: list[tuple[bytes, bytes]], outcome: str, failure: str | None) -> Path:
    name = f"episode_{time_ns()}_{uuid4().hex[:8]}"
    staging = session / "raw" / f".{name}"
    staging.mkdir(parents=True, exist_ok=False)
    for view in ("front", "wrist"):
        (staging / view).mkdir()
    with (staging / "samples.jsonl").open("x", encoding="utf-8") as log:
        log.write("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
        for i, (front, wrist) in enumerate(pictures):
            (staging / "front" / f"{i:06d}.jpg").write_bytes(front)
            (staging / "wrist" / f"{i:06d}.jpg").write_bytes(wrist)
    (staging / "episode.json").write_text(
        json.dumps(
            dict(
                episode_id=name,
                phase=args.phase,
                task=args.task,
                scene=args.scene,
                outcome=outcome,
                frames=len(rows),
                error=failure,
            ),
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    completed = staging.with_name(name)
    staging.rename(completed)
    print(f"Saved {name}, {len(rows)} frames, outcome={outcome}", flush=True)
    return completed


def capture(
    args,
    follower,
    leader,
    names: list[str],
    wheels: list[str],
    latest: dict,
    changed: Condition,
    jobs: list,
    preview=None,
    stdin_reader: StdinReader | None = None,
    on_episode_complete=None,
):
    follower_limits = read_limits(follower, names)
    leader_limits = read_limits(leader, JOINTS)
    rows: list[dict] = []
    pictures: list[tuple[bytes, bytes]] = []
    saved_episodes: list[tuple[list[dict], list[tuple[bytes, bytes]], str, str | None]] = []
    failure: str | None = None
    outcome = "aborted"
    previous_stamps = (0, 0)
    armed = False
    reader = stdin_reader or StdinReader()
    abort_event = Event()

    prev_sigint = signal.getsignal(signal.SIGINT)

    def handle_signal(_sig, _frame):
        abort_event.set()
        raise KeyboardInterrupt()

    signal.signal(signal.SIGINT, handle_signal)

    def poll_command(timeout: float = 0.0) -> tuple[bool, str | None]:
        if preview is not None and not preview.commands.empty():
            return True, preview.commands.get_nowait()
        return reader.poll(timeout=timeout)

    def update_preview():
        if preview is None:
            return
        with changed:
            images = {name: item[1] for name, item in latest.items()}
        preview.show(images)
        if preview.closed:
            raise RuntimeError("Camera preview closed")

    try:
        with changed:
            if not changed.wait_for(lambda: len(latest) == 2, timeout=8):
                raise RuntimeError("Two camera streams did not start")
        print(
            "Live Alignment Mode (follower torque OFF). Adjust leader until READY TO START, then type START + Enter (or q to quit).",
            flush=True,
        )
        wheel_baseline = safe_sync_read(follower.bus, "Present_Position", wheels, retries=3) if wheels else None
        last_align_at = 0
        last_term_at = 0
        last_summary = None
        ansi_drawn = False
        authorized = False
        while not abort_event.is_set():
            update_preview()
            for job in jobs:
                if job.done():
                    job.result()
                    raise RuntimeError("Camera worker stopped")
            now_ns = monotonic_ns()
            if now_ns - last_align_at >= int(ALIGNMENT_POLL_S * 1e9):
                last_align_at = now_ns
                check_wheels(follower.bus, wheels, wheel_baseline)
                if any(safe_sync_read(follower.bus, "Torque_Enable", names, retries=3).values()):
                    raise RuntimeError("Follower torque unexpectedly enabled during alignment")
                f_now = read_joint_counts(follower.bus, names)
                l_now = read_joint_counts(leader.bus, JOINTS)
                align_rows, ready_to_start = compute_alignment_status(l_now, leader_limits, f_now, follower_limits)
                if preview is not None:
                    preview.update_alignment(align_rows, ready_to_start)
                    preview.set_recording_state("aligning", "ALIGNING | Type START + Enter in terminal")
                if now_ns - last_term_at >= 250_000_000:
                    last_term_at = now_ns
                    if preview is None:
                        block = format_alignment_terminal(align_rows, ready_to_start)
                        if ansi_drawn:
                            sys.stdout.write(f"\x1b[{len(align_rows) + 2}A\x1b[J")
                        sys.stdout.write(block + "\n")
                        sys.stdout.flush()
                        ansi_drawn = True
                    else:
                        summary = "READY TO START (type START + Enter)" if ready_to_start else "Not aligned: " + ", ".join(
                            f"{r['joint']}({r['diff']:+.1f}{r['unit']})" for r in align_rows if not r["passed"]
                        )
                        if summary != last_summary:
                            print(f"[Align] {summary}", flush=True)
                            last_summary = summary

            has_line, line = poll_command(timeout=0.025)
            if not has_line:
                continue
            cmd = "" if line is None else line.strip()
            if line is None or cmd.lower() in ("q", "quit", "exit"):
                return rows, pictures, outcome, "Operator exited before START"
            if cmd.upper() != "START":
                print(f"Waiting for alignment. Received {cmd!r}. Type START + Enter to begin, or q to quit.", flush=True)
                continue

            previous = read_joint_counts(follower.bus, names)
            leader_initial = read_joint_counts(leader.bus, JOINTS)
            align_rows, ready_to_start = compute_alignment_status(
                leader_initial, leader_limits, previous, follower_limits
            )
            if not ready_to_start:
                bad = ", ".join(f"{r['label']}: {r['hint']}" for r in align_rows if not r["passed"])
                print(f"\n[TORQUE REMAINS OFF] Not aligned yet (<=5 deg/% required). Returning to live alignment:\n  {bad}", flush=True)
                ansi_drawn = False
                continue
            targets(leader_initial, leader_limits, follower_limits, previous, previous)
            check_wheels(follower.bus, wheels, wheel_baseline)
            authorized = True
            break

        if not authorized:
            return rows, pictures, outcome, "Motion not authorized"

        if any(safe_sync_read(follower.bus, "Torque_Enable", names, retries=3).values()):
            raise RuntimeError("Follower torque must be 0 before arming")
        safe_sync_write(follower.bus, "Goal_Position", dict(zip(names, map(int, previous))))
        sleep(0.003)
        armed = True
        safe_sync_write(follower.bus, "Torque_Enable", dict.fromkeys(names, 1))
        sleep(0.006)
        if not all(safe_sync_read(follower.bus, "Torque_Enable", names, retries=3).values()):
            raise RuntimeError("SO-101 torque readback failed")

        # Continuous teleop loop: decouples active teleop from per-episode recording
        teleop_only = bool(getattr(args, "teleop_only", False))
        diag_log = None
        if teleop_only and hasattr(args, "session") and args.session is not None:
            diag_path = Path(args.session) / f"teleop_diag_{time_ns()}.jsonl"
            diag_log = diag_path.open("a", encoding="utf-8")
        session_started = monotonic_ns()
        session_limit_s = float(getattr(args, "session_seconds", 1200))
        session_warned: set[int] = set()
        counts = {"success": 0, "failure": 0, "redo": 0}
        episode_num = 1
        recording = not teleop_only
        ep_started = monotonic_ns()
        ep_epoch_ns = time_ns() - ep_started
        max_seconds = float(args.seconds)
        warned_marks: set[int] = set()
        last_hud_ns = 0
        latest_clip_reasons = ["OK"] * len(JOINTS)
        latest_l_vals = scaled(leader_initial, leader_limits)
        latest_a_vals = scaled(previous, follower_limits)
        latest_f_vals = scaled(previous, follower_limits)
        boundary_margin = np.array([int(3.0 / DEGREES_PER_COUNT)] * 5 + [int(np.ptp(leader_limits[-1]) * 0.05)])
        last_boundary_warn: dict[int, int] = {}
        active_boundary_msg = ""
        max_deg_s = float(getattr(args, "max_deg_s", 120.0))
        max_grip_pct_s = float(getattr(args, "max_grip_pct_s", 150.0))
        if teleop_only:
            print(
                f"TELEOP ONLY MODE STARTED (speed={int(max_deg_s)} deg/s, no training data saved). "
                "Verify 6-joint direction & tracking, then type Q/q + Enter to park & exit, Ctrl+C=emergency abort.",
                flush=True,
            )
        else:
            print(
                f"TELEOP & EPISODE #{episode_num} RECORDING STARTED (limit={args.seconds}s). "
                "S/s=success, F/f=fail, R/r=redo, Q/q=finish & park, Ctrl+C=emergency abort.",
                flush=True,
            )

        while not abort_event.is_set():
            tick_started = monotonic_ns()
            session_remaining_s = max(0.0, session_limit_s - (tick_started - session_started) / 1e9)
            for s_mark in (60, 30, 15):
                if session_limit_s > s_mark and session_remaining_s <= s_mark and s_mark not in session_warned:
                    session_warned.add(s_mark)
                    print(
                        f"[SESSION WARNING] {s_mark}s remaining in {int(session_limit_s)}s session! "
                        "Prepare to finish & safely park the follower arm.",
                        flush=True,
                    )
            if session_remaining_s <= 0.0:
                print(
                    f"[SESSION COMPLETE] {int(session_limit_s)}s session limit reached. "
                    "Saving completed data and entering safe park...",
                    flush=True,
                )
                if recording and rows:
                    ep_rows, ep_pics = rows, pictures
                    rows, pictures = [], []
                    recording = False
                    saved_episodes.append((ep_rows, ep_pics, "aborted", "session time limit reached"))
                    if on_episode_complete is not None:
                        on_episode_complete(ep_rows, ep_pics, "aborted", "session time limit reached", dict(counts))
                outcome = "parked_exit"
                break
            elapsed_s = (tick_started - ep_started) / 1e9 if recording else 0.0
            remaining_s = max(0.0, max_seconds - elapsed_s) if recording else max_seconds
            if recording:
                if len(rows) >= args.seconds * FPS:
                    failure = "time limit reached"
                    outcome = "aborted"
                    break
                for mark in (15, 10, 5):
                    if max_seconds > mark and remaining_s <= mark and mark not in warned_marks:
                        warned_marks.add(mark)
                        print(f"[TIME WARNING] {mark}s remaining before {args.seconds}s limit! Type s/f/r + Enter or finish.", flush=True)

            if preview is not None and (tick_started - last_hud_ns >= 250_000_000):
                last_hud_ns = tick_started
                s_min, s_sec = divmod(int(session_remaining_s), 60)
                sess_tag = f"SessLeft {s_min:02d}:{s_sec:02d}"
                if recording:
                    banner_msg = f"EP #{episode_num} REC | Ep {elapsed_s:5.1f}s/{args.seconds}s | {sess_tag} (S=ok, F=fail, R=redo, Q=park)"
                    if active_boundary_msg:
                        banner_msg = f"WARN {active_boundary_msg} | {banner_msg}"
                    preview.update_alignment(
                        align_rows,
                        True,
                        banner_override=banner_msg,
                    )
                    preview.set_recording_state("recording", f"REC Ep #{episode_num} | {elapsed_s:5.1f}s/{args.seconds}s | {sess_tag}")
                elif teleop_only:
                    track_rows = [
                        dict(
                            joint=joint,
                            label=JOINT_META[joint][0],
                            unit=JOINT_META[joint][1],
                            leader=float(latest_l_vals[idx]),
                            target=float(latest_a_vals[idx]),
                            follower=float(latest_f_vals[idx]),
                            err=float(latest_l_vals[idx] - latest_f_vals[idx]),
                            clip_reason=latest_clip_reasons[idx],
                        )
                        for idx, joint in enumerate(JOINTS)
                    ]
                    preview.update_teleop_tracking(
                        track_rows,
                        banner_text=f"TELEOP ONLY (No Save, {int(max_deg_s)} deg/s) | {sess_tag} | Q=Park & Exit",
                    )
                    preview.set_recording_state("idle", f"TELEOP ONLY | {sess_tag} | Q=Park & Exit")
                else:
                    preview.update_alignment(
                        align_rows,
                        True,
                        banner_override=f"TELEOP IDLE | Saved={len(saved_episodes)} | {sess_tag} | Click 'New Ep (N)' or type N + Enter",
                    )
                    preview.set_recording_state("idle", f"TELEOP IDLE | {sess_tag} | Ready for Ep #{episode_num}")

            update_preview()
            has_line, line = poll_command(timeout=0.0)
            if has_line:
                cmd = "" if line is None else line.strip().lower()
                if line is None:
                    outcome = "aborted"
                    failure = "stdin EOF"
                    break
                if cmd in ("s", "f", "r") and recording:
                    ep_outcome = {"s": "success", "f": "failure", "r": "redo"}[cmd]
                    counts[ep_outcome] += 1
                    ep_rows, ep_pics = rows, pictures
                    rows, pictures = [], []
                    recording = False
                    saved_episodes.append((ep_rows, ep_pics, ep_outcome, None))
                    if preview is not None:
                        preview.set_session_stats(counts["success"], counts["failure"], counts["redo"], "saving...", None)
                    if on_episode_complete is not None:
                        on_episode_complete(ep_rows, ep_pics, ep_outcome, None, dict(counts))
                    print(
                        f"Episode #{episode_num} queued ({len(ep_rows)} frames, {ep_outcome}). "
                        "TELEOP REMAINS ACTIVE! Type N + Enter (or click New Ep) for next episode, or Q + Enter to park & exit.",
                        flush=True,
                    )
                    episode_num += 1
                    continue
                if cmd in ("n", "start") and not recording and not teleop_only:
                    rows, pictures = [], []
                    recording = True
                    ep_started = monotonic_ns()
                    ep_epoch_ns = time_ns() - ep_started
                    warned_marks.clear()
                    print(f"EPISODE #{episode_num} RECORDING STARTED (limit={args.seconds}s).", flush=True)
                    continue
                if cmd in ("q", "quit", "exit"):
                    if recording and rows:
                        print("Current episode not saved yet! Press S/F/R first, or Ctrl+C to abort. Continuing teleop...", flush=True)
                        continue
                    outcome = "parked_exit"
                    break
                if cmd:
                    print(f"Ignored command {cmd!r}. Use S/F/R (while recording), N (when idle), or Q (finish & park).", flush=True)

            for job in jobs:
                if job.done():
                    job.result()
                    raise RuntimeError("Camera worker stopped")
            with changed:
                ready = changed.wait_for(
                    lambda: all(latest[name][0] > stamp for name, stamp in zip(("front", "wrist"), previous_stamps)),
                    timeout=0.20,
                )
                if not ready:
                    raise RuntimeError("Camera update timeout")
                (front_ns, front), (wrist_ns, wrist) = latest["front"], latest["wrist"]
            if monotonic_ns() - min(front_ns, wrist_ns) > 6 * PERIOD_NS:
                raise RuntimeError("Stale camera frame")
            previous_stamps = (front_ns, wrist_ns)
            wheel_velocity = check_wheels(follower.bus, wheels, wheel_baseline)
            measured = read_joint_counts(follower.bus, names)
            follower_ns = monotonic_ns()
            leader_counts = read_joint_counts(leader.bus, JOINTS)
            leader_ns = monotonic_ns()
            near_msgs: list[str] = []
            for j_idx, j_name in enumerate(JOINTS):
                d_lo = int(leader_counts[j_idx] - leader_limits[j_idx, 0])
                d_hi = int(leader_limits[j_idx, 1] - leader_counts[j_idx])
                if d_lo <= boundary_margin[j_idx] or d_hi <= boundary_margin[j_idx]:
                    side = "MIN" if d_lo <= d_hi else "MAX"
                    rem = max(0, min(d_lo, d_hi))
                    rem_str = f"{rem * 100.0 / np.ptp(leader_limits[-1]):.1f}%" if j_idx == 5 else f"{rem * DEGREES_PER_COUNT:.1f}deg"
                    near_msgs.append(f"{j_name}->{side}({rem_str})")
                    if leader_ns - last_boundary_warn.get(j_idx, 0) >= 2_000_000_000:
                        last_boundary_warn[j_idx] = leader_ns
                        print(f"[BOUNDARY WARNING] Leader {j_name} near {side} limit ({rem_str} left)!", flush=True)
            active_boundary_msg = ", ".join(near_msgs)
            previous, latest_clip_reasons = targets_with_diag(
                leader_counts,
                leader_limits,
                follower_limits,
                measured,
                previous,
                max_deg_s=max_deg_s,
                max_grip_pct_s=max_grip_pct_s,
            )
            goal = dict(zip(names, map(int, previous)))
            safe_sync_write(follower.bus, "Goal_Position", goal)
            send_ns = monotonic_ns()
            if teleop_only:
                latest_l_vals = scaled(leader_counts, leader_limits)
                latest_a_vals = scaled(previous, follower_limits)
                latest_f_vals = scaled(measured, follower_limits)
                if diag_log is not None and (len(JOINTS) == 6):
                    diag_log.write(
                        json.dumps(
                            dict(
                                t_s=round((send_ns - session_started) / 1e9, 3),
                                leader=np.round(latest_l_vals, 2).tolist(),
                                target=np.round(latest_a_vals, 2).tolist(),
                                follower=np.round(latest_f_vals, 2).tolist(),
                                err=np.round(latest_l_vals - latest_f_vals, 2).tolist(),
                                clip=latest_clip_reasons,
                            ),
                            allow_nan=False,
                        )
                        + "\n"
                    )
            if recording:
                rows.append(
                    dict(
                        frame_index=len(rows),
                        front_ns=front_ns,
                        wrist_ns=wrist_ns,
                        follower_ns=follower_ns,
                        leader_ns=leader_ns,
                        send_ns=send_ns,
                        unix_ns=ep_epoch_ns + send_ns,
                        action_encoder_counts=previous.tolist(),
                        follower_encoder_counts=measured.tolist(),
                        leader_encoder_counts=leader_counts.tolist(),
                        base_velocity_counts=wheel_velocity,
                        follower_state=scaled(measured, follower_limits).tolist(),
                        leader_state=scaled(leader_counts, leader_limits).tolist(),
                        sent_action=scaled(previous, follower_limits).tolist(),
                    )
                )
                pictures.append((front, wrist))
            wait_s = max(0.0, (tick_started + PERIOD_NS - 3_000_000 - monotonic_ns()) / 1e9)
            if wait_s > 0:
                sleep(wait_s)

        if outcome == "parked_exit" and not abort_event.is_set():
            print("TELEOP FINISHING. Support/rest the follower arm safely, then press Enter (or click Confirm Torque Off) to disable torque:", flush=True)
            if preview is not None:
                preview.update_alignment(
                    align_rows,
                    True,
                    banner_override="PARK FOLLOWER ARM — Support follower arm, then press Enter or click Confirm Torque Off",
                )
                preview.set_recording_state("parking", f"Saved={len(saved_episodes)} | Support follower arm -> Enter to disable torque")
            while not abort_event.is_set():
                update_preview()
                check_wheels(follower.bus, wheels, wheel_baseline)
                has_line, _ = poll_command(timeout=0.025)
                if has_line:
                    break
            outcome = "done"
    except (Exception, KeyboardInterrupt) as error:
        failure = repr(error)
        outcome = "aborted"
    finally:
        if "diag_log" in locals() and diag_log is not None:
            diag_log.close()
        signal.signal(signal.SIGINT, prev_sigint)
        if armed:
            try:
                safe_sync_write(follower.bus, "Torque_Enable", dict.fromkeys(names, 0))
                sleep(0.005)
                if any(safe_sync_read(follower.bus, "Torque_Enable", names, retries=3).values()):
                    raise RuntimeError("torque readback still enabled")
            except (Exception, KeyboardInterrupt) as error:
                failure = f"TORQUE OFF NOT VERIFIED: {error!r}; previous error: {failure}"
                outcome = "aborted"
                print(failure, file=sys.stderr, flush=True)
    if on_episode_complete is None and saved_episodes and not rows:
        return saved_episodes[-1]
    return rows, pictures, outcome, failure


def main(argv=None) -> int:
    from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--leader", help="Leader COM port (optional; auto-identified if omitted)")
    parser.add_argument("--follower", help="Follower COM port (optional; auto-identified if omitted)")
    parser.add_argument("--front", help="Front camera DirectShow PnP suffix or index")
    parser.add_argument("--wrist", help="Wrist camera DirectShow PnP suffix or index")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--phase", choices=("pilot", "production"), required=True)
    parser.add_argument("--follower-kind", choices=("standalone", "lekiwi"), default="standalone")
    parser.add_argument("--leader-id", default=None)
    parser.add_argument("--follower-id", default=None)
    parser.add_argument("--task", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--reviewed-pilot", action="append", default=[], metavar="EPISODE_ID")
    parser.add_argument("--seconds", type=int, choices=range(3, 601), default=120, metavar="3-600")
    parser.add_argument("--session-seconds", type=int, choices=range(30, 7201), default=1200, metavar="30-7200")
    parser.add_argument("--teleop-only", action="store_true", help="Teleoperation-only practice mode without saving episodes")
    parser.add_argument("--max-deg-s", type=float, default=120.0, help="Max joint slew rate in deg/s (default 120)")
    parser.add_argument("--max-grip-pct-s", type=float, default=150.0, help="Max gripper slew rate in %%/s (default 150)")
    args = parser.parse_args(argv)
    if not (5.0 <= args.max_deg_s <= 150.0):
        parser.error("--max-deg-s must be between 5 and 150")
    if not (10.0 <= args.max_grip_pct_s <= 200.0):
        parser.error("--max-grip-pct-s must be between 10 and 200")

    if not sys.stdin.isatty():
        parser.error("A foreground terminal with a local operator is required")
    if (args.leader is None) != (args.follower is None):
        parser.error("Specify both COM ports, or omit both to identify them automatically")
    if args.leader is None:
        identity = identify()
        if not identity["identified"]:
            print(json.dumps(identity, indent=2, ensure_ascii=False), file=sys.stderr)
            parser.error("Identity check did not match two distinct controllers to saved calibrations")
        leader_match, follower_match = (identity["matches"][role][0] for role in ("leader", "follower"))
        args.leader, args.follower = leader_match["port"], follower_match["port"]
        args.follower_kind = follower_match["kind"]
        if args.leader_id is None:
            args.leader_id = leader_match["calibration"]
        if args.follower_id is None:
            args.follower_id = follower_match["calibration"]
    if args.leader_id is None:
        args.leader_id = "my_leader_arm"
    if args.follower_id is None:
        args.follower_id = "my_lekiwi" if args.follower_kind == "lekiwi" else "my_follower_arm"

    if not args.front or not args.wrist:
        def_front, def_wrist = default_camera_specs()
        args.front = args.front or def_front
        args.wrist = args.wrist or def_wrist

    if not args.task.strip() or not args.scene.strip():
        parser.error("Task and scene description must be nonempty")
    if args.leader.upper() == args.follower.upper():
        parser.error(f"Leader and follower point to the same COM port: {args.leader}")
    if resolve_camera_spec(args.front) == resolve_camera_spec(args.wrist):
        parser.error(f"Front and wrist point to the same camera: {args.front}")

    args.session.mkdir(parents=True, exist_ok=True)
    for folder in ("raw", "calibration"):
        (args.session / folder).mkdir(exist_ok=True)
    config = dict(
        front=str(args.front),
        wrist=str(args.wrist),
        fps=FPS,
        width=SHAPE[1],
        height=SHAPE[0],
        transport="MJPG",
        leader=str(args.leader),
        follower=str(args.follower),
        follower_kind=args.follower_kind,
        leader_id=args.leader_id,
        follower_id=args.follower_id,
    )
    config_file = args.session / "cameras.json"
    if config_file.exists():
        if json.loads(config_file.read_text(encoding="utf-8")) != config:
            parser.error("Hardware configuration changed; create a new session directory or confirm camera_roles.json")
    else:
        with config_file.open("x", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2, ensure_ascii=False)

    if args.follower_kind == "lekiwi":
        follower = LeKiwi(
            LeKiwiConfig(
                port=str(args.follower),
                id=args.follower_id,
                calibration_dir=CALIBRATION_ROOT / "robots/lekiwi",
                cameras={},
            )
        )
        names = [f"arm_{joint}" for joint in JOINTS]
        wheels = list(follower.base_motors)
    else:
        follower = SO101Follower(
            SO101FollowerConfig(
                port=str(args.follower),
                id=args.follower_id,
                calibration_dir=CALIBRATION_ROOT / "robots/so_follower",
            )
        )
        names, wheels = list(JOINTS), []
    leader = SO101Leader(
        SO101LeaderConfig(
            port=str(args.leader),
            id=args.leader_id,
            calibration_dir=CALIBRATION_ROOT / "teleoperators/so_leader",
        )
    )

    latest, changed, stop = {}, Condition(), Event()
    with ExitStack() as stack:
        stack.enter_context(high_res_timer())
        stack.enter_context(session_lock(args.session / ".capture.lock"))
        if args.phase == "production":
            if len(set(args.reviewed_pilot)) != 3:
                parser.error("Supply three distinct locally reviewed pilot episode IDs")
            for name in set(args.reviewed_pilot):
                if Path(name).name != name or not name.startswith("episode_"):
                    parser.error(f"Invalid pilot episode ID: {name}")
                meta, _, quality = read_episode(args.session / "raw" / name, SHAPE, FPS)
                if meta["phase"] != "pilot" or meta["outcome"] in {"redo", "aborted"} or quality["issues"]:
                    parser.error(f"Pilot episode did not pass quality checks: {name}")

        for arm, motor_names, motor_wheels in ((follower, names, wheels), (leader, JOINTS, [])):
            stack.callback(lambda bus=arm.bus: bus.disconnect(disable_torque=False) if bus.is_connected else None)
            arm.bus.connect()
            verify_arm(arm, motor_names, motor_wheels)
            source = arm.calibration_fpath
            copy = args.session / "calibration" / source.name
            if copy.exists() and copy.read_bytes() != source.read_bytes():
                parser.error("Calibration changed; create a new session directory")
            if not copy.exists():
                with source.open("rb") as original, copy.open("xb") as duplicate:
                    shutil.copyfileobj(original, duplicate)

        if any(follower.bus.sync_read("Operating_Mode", names, normalize=False).values()):
            parser.error("Follower is not in position mode")
        for register, limit in (("Max_Torque_Limit", 500), ("Protection_Current", 250), ("Overload_Torque", 25)):
            if not 0 < follower.bus.read(register, names[-1], normalize=False) <= limit:
                parser.error(f"Follower gripper {register} is outside configured safety limit")

        pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))
        stack.callback(stop.set)
        jobs = [
            pool.submit(camera_frames, getattr(args, view), view, latest, changed, stop)
            for view in ("front", "wrist")
        ]
        display = None
        if args.preview:
            from win_preview import Preview

            display = Preview(str(args.front), str(args.wrist), joint_names=JOINTS, controls=True)
            stack.callback(display.close)

        save_futures = []
        saver_pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        qc_pass_state = {"count": 0}

        def persist_episode(ep_rows, ep_pics, ep_outcome, ep_failure, snapshot_counts=None):
            if not ep_rows:
                return
            completed = write_episode(args.session, args, ep_rows, ep_pics, ep_outcome, ep_failure)
            _, _, quality = read_episode(completed, SHAPE, FPS)
            checks = args.session / "quality_checks"
            checks.mkdir(exist_ok=True)
            with (checks / f"{completed.name}.json").open("x", encoding="utf-8") as stream:
                json.dump(quality, stream, indent=2, allow_nan=False)
            print(json.dumps(quality, indent=2, allow_nan=False, ensure_ascii=False), flush=True)
            if quality["issues"]:
                print(f"Episode {completed.name} failed quality checks: {quality['issues']}", file=sys.stderr, flush=True)
            else:
                qc_pass_state["count"] += 1
            if display is not None and snapshot_counts is not None:
                qc_ok = not quality["issues"]
                qc_text = (
                    f"PASS ({quality['fps']:.1f}fps, gap={quality['max_sample_gap_ms']:.1f}ms)"
                    if qc_ok
                    else f"FAIL ({quality['fps']:.1f}fps, {len(quality['issues'])} issue)"
                )
                display.set_session_stats(
                    snapshot_counts["success"],
                    snapshot_counts["failure"],
                    snapshot_counts["redo"],
                    qc_text,
                    qc_ok=qc_ok,
                    qc_pass=qc_pass_state["count"],
                )

        rows, pictures, outcome, failure = capture(
            args,
            follower,
            leader,
            names,
            wheels,
            latest,
            changed,
            jobs,
            preview=display,
            on_episode_complete=lambda r, p, o, f, c: save_futures.append(saver_pool.submit(persist_episode, r, p, o, f, c)),
        )
        if rows:
            persist_episode(rows, pictures, outcome, failure)
        for fut in save_futures:
            fut.result()
    if failure:
        print(failure, file=sys.stderr)
    return int(outcome == "aborted")


if __name__ == "__main__":
    raise SystemExit(main())
