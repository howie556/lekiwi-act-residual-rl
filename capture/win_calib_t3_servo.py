"""T3 Servo Response Identification Capture (Leader teleop only, 8 segments at 30 Hz + current/load)."""
from __future__ import annotations
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402


import argparse
import json
from pathlib import Path
import signal
import sys
from threading import Event
from time import perf_counter_ns as monotonic_ns, sleep, time_ns

import numpy as np

import win_runtime  # noqa: F401
from win_identify_arms import identify
from win_record_episode import (
    ALIGNMENT_POLL_S,
    FPS,
    JOINTS,
    PERIOD_NS,
    StdinReader,
    check_wheels,
    compute_alignment_status,
    format_alignment_terminal,
    high_res_timer,
    read_joint_counts,
    read_limits,
    safe_sync_read,
    safe_sync_write,
    scaled,
    targets,
    verify_arm,
)
from win_runtime import CALIBRATION_ROOT, session_lock
from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

OUT_DIR_DEFAULT = (WS(r"so101_real_datasets/real_calib_20261215/T3_servo_id"))

SEGMENTS = [
    {"joint": 0, "joint_name": "shoulder_pan", "case": "step_3x", "guide": "Joint 0 (shoulder_pan): fast +-5 deg flick x3, pause 1s each"},
    {"joint": 1, "joint_name": "shoulder_lift", "case": "step_3x", "guide": "Joint 1 (shoulder_lift): fast +-5 deg flick x3, pause 1s each"},
    {"joint": 2, "joint_name": "elbow_flex", "case": "step_3x", "guide": "Joint 2 (elbow_flex): fast +-5 deg flick x3, pause 1s each"},
    {"joint": 3, "joint_name": "wrist_flex", "case": "step_3x", "guide": "Joint 3 (wrist_flex): fast +-5 deg flick x3, pause 1s each"},
    {"joint": 4, "joint_name": "wrist_roll", "case": "step_3x", "guide": "Joint 4 (wrist_roll): fast +-5 deg flick x3, pause 1s each"},
    {"joint": 5, "joint_name": "gripper", "case": "empty", "guide": "Gripper (empty): open ~50%, fast close to 0%, pause 2s, open"},
    {"joint": 5, "joint_name": "gripper", "case": "cube", "guide": "Gripper (cube): place cube in jaws, close, pause 3s, open"},
    {"joint": 5, "joint_name": "gripper", "case": "slow_3x", "guide": "Gripper (slow): slowly open & close 3 times"},
]


def _enable_ansi() -> None:
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(h, ctypes.byref(mode)):
            k32.SetConsoleMode(h, mode.value | 0x0004)
    except Exception:
        pass


def run_t3(
    out_dir: Path,
    leader,
    follower,
    names: list[str],
    wheels: list[str],
    stdin: StdinReader | None = None,
    show_gui: bool = True,
) -> int:
    stdin = stdin or StdinReader()
    abort_event = Event()
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda *_: abort_event.set())
    if show_gui:
        _enable_ansi()

    armed = False
    try:
        leader_limits = read_limits(leader, JOINTS)
        follower_limits = read_limits(follower, names)
        wheel_baseline = safe_sync_read(follower.bus, "Present_Position", wheels, retries=3) if wheels else None

        tq = safe_sync_read(follower.bus, "Torque_Enable", names, retries=3)
        if any(tq.values()):
            safe_sync_write(follower.bus, "Torque_Enable", dict.fromkeys(names, 0))

        print("[T3] Terminal Alignment Mode (follower torque OFF). Type START + Enter when all GREEN PASS:", flush=True)
        last_term_at = 0
        ansi_drawn = False
        while not abort_event.is_set():
            l_cnt = read_joint_counts(leader.bus, JOINTS)
            f_cnt = read_joint_counts(follower.bus, names)
            align_rows, all_ok = compute_alignment_status(l_cnt, leader_limits, f_cnt, follower_limits)
            now_ns = monotonic_ns()
            if show_gui and now_ns - last_term_at >= int(ALIGNMENT_POLL_S * 1e9):
                last_term_at = now_ns
                block = format_alignment_terminal(align_rows, all_ok)
                if ansi_drawn:
                    sys.stdout.write(f"\x1b[{len(block.splitlines())}F\x1b[J")
                sys.stdout.write(block + "\n")
                sys.stdout.flush()
                ansi_drawn = True
            ok, cmd = stdin.poll(0.05)
            if ok and (cmd or "").strip().upper() == "START":
                if all_ok:
                    break
                bad = [f"{r['joint']}({r['diff']:+.1f}{r['unit']})" for r in align_rows if not r["passed"]]
                print(f"\n[T3] Not aligned yet: {bad}", flush=True)
                ansi_drawn = False
            sleep(0.05)

        if abort_event.is_set():
            return 1

        safe_sync_write(follower.bus, "Torque_Enable", dict.fromkeys(names, 1))
        armed = True
        previous = read_joint_counts(follower.bus, names)
        seg_idx = 0
        recording = False
        rows: list[dict] = []

        print(f"\n[T3] TELEOP ARMED. Segment 1/{len(SEGMENTS)}: {SEGMENTS[0]['guide']}", flush=True)
        print("[T3] Commands: 'n'+Enter=record, 's'+Enter=save & next, 'r'+Enter=redo, 'q'+Enter=park & quit", flush=True)

        with high_res_timer():
            next_tick = monotonic_ns()
            last_hud_ns = 0
            while not abort_event.is_set() and seg_idx < len(SEGMENTS):
                l_cnt = read_joint_counts(leader.bus, JOINTS)
                f_cnt = read_joint_counts(follower.bus, names)
                check_wheels(follower.bus, wheels, wheel_baseline)
                goal = targets(l_cnt, leader_limits, follower_limits, f_cnt, previous, max_deg_s=120.0, max_grip_pct_s=150.0)
                safe_sync_write(follower.bus, "Goal_Position", dict(zip(names, goal.tolist())))
                previous = goal

                l_s = scaled(l_cnt, leader_limits)
                f_s = scaled(f_cnt, follower_limits)
                a_s = scaled(goal, follower_limits)

                if recording:
                    cur = safe_sync_read(follower.bus, "Present_Current", names, retries=1)
                    load = safe_sync_read(follower.bus, "Present_Load", names, retries=1)
                    rows.append(
                        {
                            "frame_index": len(rows),
                            "timestamp_ns": time_ns(),
                            "leader_state": np.round(l_s, 4).tolist(),
                            "sent_action": np.round(a_s, 4).tolist(),
                            "follower_state": np.round(f_s, 4).tolist(),
                            "present_current": [int(cur[n]) for n in names],
                            "present_load": [int(load[n]) for n in names],
                        }
                    )

                now_ns = monotonic_ns()
                if show_gui and now_ns - last_hud_ns >= 250_000_000:
                    last_hud_ns = now_ns
                    seg = SEGMENTS[seg_idx]
                    j = seg["joint"]
                    u = "%" if j == 5 else "deg"
                    state_txt = f"REC {len(rows)}f ({len(rows)/FPS:.1f}s)" if recording else "READY ('n'+Enter)"
                    sys.stdout.write(f"\r[Seg {seg_idx+1}/{len(SEGMENTS)} {seg['joint_name']}/{seg['case']} | {state_txt} | L={l_s[j]:+6.1f}{u} F={f_s[j]:+6.1f}{u}]   ")
                    sys.stdout.flush()

                ok, cmd = stdin.poll(0.0)
                if ok:
                    c = (cmd or "").strip().lower()
                    if c == "n" and not recording:
                        rows = []
                        recording = True
                        print(f"\n[T3] Recording Seg {seg_idx+1}/{len(SEGMENTS)} ({SEGMENTS[seg_idx]['joint_name']} / {SEGMENTS[seg_idx]['case']})...", flush=True)
                    elif c == "s" and recording:
                        seg = SEGMENTS[seg_idx]
                        ep_dir = out_dir / (f"ep_{seg.get('redo_of', seg_idx+1):02d}_j{seg['joint']}_{seg['joint_name']}_{seg['case']}" + ("_redo" if "redo_of" in seg else ""))
                        ep_dir.mkdir(parents=True, exist_ok=True)
                        with (ep_dir / "samples.jsonl").open("w", encoding="utf-8") as fh:
                            for r in rows:
                                fh.write(json.dumps(r) + "\n")
                        dt_s = (rows[-1]["timestamp_ns"] - rows[0]["timestamp_ns"]) / 1e9 if len(rows) > 1 else 0.0
                        hz = (len(rows) - 1) / dt_s if dt_s > 0 else float(FPS)
                        (ep_dir / "episode.json").write_text(
                            json.dumps(
                                {
                                    "task": "T3_servo_id",
                                    "joint": seg["joint"],
                                    "joint_name": seg["joint_name"],
                                    "case": seg["case"],
                                    "frames": len(rows),
                                    "duration_s": round(dt_s, 3),
                                    "measured_hz": round(hz, 2),
                                    "outcome": "success",
                                },
                                indent=2,
                            ),
                            encoding="utf-8",
                        )
                        print(f"\n[T3] SAVED {ep_dir.name} ({len(rows)} frames, {hz:.1f} Hz)", flush=True)
                        recording = False
                        rows = []
                        seg_idx += 1
                        if seg_idx < len(SEGMENTS):
                            print(f"\n[T3] Next Seg {seg_idx+1}/{len(SEGMENTS)}: {SEGMENTS[seg_idx]['guide']} -> type 'n'+Enter", flush=True)
                    elif c == "r":
                        recording = False
                        rows = []
                        print(f"\n[T3] Reset Seg {seg_idx+1}. Type 'n'+Enter to re-record.", flush=True)
                    elif c == "q":
                        break

                next_tick += PERIOD_NS
                rem = (next_tick - monotonic_ns()) / 1e9
                if rem > 0:
                    sleep(rem)
                else:
                    next_tick = monotonic_ns()

        if not abort_event.is_set():
            print("\n[T3] Support/rest follower arm safely, then press Enter to disable torque:", flush=True)
            while not abort_event.is_set():
                l_cnt = read_joint_counts(leader.bus, JOINTS)
                f_cnt = read_joint_counts(follower.bus, names)
                goal = targets(l_cnt, leader_limits, follower_limits, f_cnt, previous, max_deg_s=120.0, max_grip_pct_s=150.0)
                safe_sync_write(follower.bus, "Goal_Position", dict(zip(names, goal.tolist())))
                previous = goal
                ok, _ = stdin.poll(0.02)
                if ok:
                    break
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        if armed:
            safe_sync_write(follower.bus, "Torque_Enable", dict.fromkeys(names, 0))
            sleep(0.01)
            tq = safe_sync_read(follower.bus, "Torque_Enable", names, retries=3)
            if any(tq.values()):
                print(f"WARNING: Torque_Enable readback non-zero: {tq}", flush=True)
    return 0


def main() -> int:
    from contextlib import ExitStack
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--segments", type=str, default="", help="1-based segment numbers to (re)record, e.g. 3,5,6,7")
    args = parser.parse_args()

    out_dir = args.out
    if args.segments:
        keep = [int(x) for x in args.segments.split(",")]
        global SEGMENTS
        SEGMENTS = [dict(s, redo_of=i) for i, s in enumerate(SEGMENTS, 1) if i in keep]
    out_dir.mkdir(parents=True, exist_ok=True)

    port_map = identify()
    if not port_map.get("identified"):
        raise RuntimeError(f"Hardware identity check failed: {port_map}")
    leader_match = port_map["matches"]["leader"][0]
    follower_match = port_map["matches"]["follower"][0]

    leader = SO101Leader(
        SO101LeaderConfig(
            port=leader_match["port"],
            id=leader_match["calibration"],
            calibration_dir=CALIBRATION_ROOT / "teleoperators" / "so_leader",
        )
    )
    follower = LeKiwi(
        LeKiwiConfig(
            port=follower_match["port"],
            id=follower_match["calibration"],
            calibration_dir=CALIBRATION_ROOT / "robots" / "lekiwi",
            cameras={},
        )
    )
    names = [f"arm_{j}" for j in JOINTS]
    wheels = list(follower.base_motors)

    with ExitStack() as stack:
        stack.enter_context(session_lock(out_dir / ".capture.lock"))
        for arm, motor_names, motor_wheels in ((follower, names, wheels), (leader, JOINTS, [])):
            stack.callback(lambda bus=arm.bus: bus.disconnect(disable_torque=False) if bus.is_connected else None)
            arm.bus.connect()
            verify_arm(arm, motor_names, motor_wheels)
        return run_t3(out_dir, leader, follower, names, wheels)


if __name__ == "__main__":
    raise SystemExit(main())
