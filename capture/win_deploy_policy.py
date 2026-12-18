"""P4: Unified ACT + Residual PPO Shadow Mode & guarded real-robot deployment entrypoint."""
from __future__ import annotations
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402


import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Condition, Event
from time import perf_counter_ns as monotonic_ns, sleep, time_ns

import cv2
import numpy as np

import win_runtime  # noqa: F401
from win_cameras import default_camera_specs, resolve_camera_spec
from win_export_dataset import JOINTS
from win_identify_arms import identify
from win_record_episode import (
    DEGREES_PER_COUNT,
    FPS,
    PERIOD_NS,
    SHAPE,
    StdinReader,
    camera_frames,
    check_wheels,
    read_joint_counts,
    read_limits,
    safe_sync_read,
    safe_sync_write,
    scaled,
    targets_with_diag,
    verify_arm,
)
from win_runtime import CALIBRATION_ROOT, session_lock


DEFAULT_ACT_V3_CKPT = (WS(r"runs/act_stacking_v3_retreat/checkpoints/001500"))
DEFAULT_ACT_V3_STATS = (WS(r"runs/act_stacking_v3_retreat/joint_train_stats.json"))
DEFAULT_ACT_GC_CKPT = (REPO / r"runs/stage08-act/act_gc_r1/checkpoints/004000")
DEFAULT_ACT_GC_STATS = (REPO / r"runs/stage08-act/act_gc_r1/joint_train_stats.json")
DEFAULT_ACT_INDEX = (WS(r"runs/act_stacking_20261215_strict_v2/ACT_BEST_CHECKPOINT.json"))
RESEARCH_ROOT = (REPO)
if str(RESEARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(RESEARCH_ROOT))


class V6RealPolicy:
    """Closed-loop DemoExpert (default V8) + real_cube_pose (front ArUco) + nominal StackEnv FK/IK."""

    def __init__(self, cube_rule: str = "source_is_left", base_name: str = "demo_expert_v8"):
        from stage08.policies import make_base
        from stage08.real_cube_pose import CubeTracker, detect
        from stage08.stack_env import StackEnv

        self._detect = detect
        self._tracker_cls = CubeTracker
        self.env = StackEnv(randomize=False)
        self.env.reset(seed=0)
        self.v6 = make_base(base_name)
        self.cube_rule = cube_rule
        self.reset(cube_rule)

    def reset(self, cube_rule: str | None = None) -> None:
        if cube_rule is not None:
            self.cube_rule = cube_rule
        self.v6.reset()
        self.tracker = self._tracker_cls(rule=self.cube_rule)
        self.prev_q: np.ndarray | None = None

    def step(self, front_bgr: np.ndarray, follower_state: np.ndarray, dt: float = 1.0 / FPS) -> dict:
        q = np.asarray(follower_state, dtype=np.float64)
        qvel = np.zeros(6, dtype=np.float64) if self.prev_q is None else (q - self.prev_q) / max(1e-3, dt)
        self.prev_q = q.copy()
        dets = self._detect(front_bgr)
        est = self.tracker.update(dets)
        ee_fk = self.env.fk(q)
        if est is None:
            return {
                "ready": False,
                "action": q.copy(),
                "phase": -1,
                "n_dets": len(dets),
                "source_est": None,
                "target_est": None,
                "ee_fk": ee_fk,
            }
        obs = {
            "state": q,
            "qvel": qvel,
            "ee_fk": ee_fk,
            "source_est": np.asarray(est["source"], dtype=np.float64),
            "target_est": np.asarray(est["target"], dtype=np.float64),
        }
        act = np.asarray(self.v6.act(obs, self.env), dtype=np.float64)
        # Under 50% low-speed (75%/s), ensure Phase 2 finishes closing before Phase 3 lifts
        if int(getattr(self.v6, "phase", -1)) == 3 and q[5] > 18.0:
            self.v6.phase = 2
            self.v6.t = 12
            act[5] = 0.0
        return {
            "ready": True,
            "action": act,
            "phase": int(getattr(self.v6, "phase", -1)),
            "n_dets": len(dets),
            "source_est": obs["source_est"],
            "target_est": obs["target_est"],
            "ee_fk": ee_fk,
        }


class UnifiedStackingPolicy:
    """Loads V3/V2 ACT checkpoint (+ optional Residual PPO policy) with normalization & delay offset."""

    def __init__(
        self,
        act_index: Path = DEFAULT_ACT_V3_CKPT,
        stats_path: Path = DEFAULT_ACT_V3_STATS,
        residual_ckpt: Path | None = None,
        device: str = "cpu",
        chunk_offset: int = 2,
    ):
        import torch
        self.device = device
        self.chunk_offset = max(0, int(chunk_offset))
        if act_index.is_dir():
            from lerobot.policies.act.modeling_act import ACTPolicy
            self._v3_policy = ACTPolicy.from_pretrained(act_index).to(device).eval()
            stats = json.loads(Path(stats_path).read_text(encoding="utf-8"))
            self._sm = torch.tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
            self._ss = torch.tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
            self._am = torch.tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
            self._ast = torch.tensor(stats["action"]["std"], device=device, dtype=torch.float32)
            self._im = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            self._isd = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            if "observation.environment_state" in stats:
                self._em = torch.tensor(stats["observation.environment_state"]["mean"], device=device, dtype=torch.float32)
                self._es = torch.tensor(stats["observation.environment_state"]["std"], device=device, dtype=torch.float32)
                self._env_relative = bool(stats["observation.environment_state"].get("relative", False))
            else:
                self._em = self._es = None
                self._env_relative = False
            self.act = None
            self.model_id = f"v3:{act_index.name}"
        else:
            sys.path.insert(0, str(act_index.parent))
            from ACT_INFERENCE_API import StackingACT
            self.act = StackingACT(device=device, index=act_index)
            self._v3_policy = None
            self.model_id = self.act.id
        self.residual = None
        if residual_ckpt is not None and residual_ckpt.exists():
            if residual_ckpt.suffix == ".zip":
                from stable_baselines3 import PPO
                self.residual = PPO.load(str(residual_ckpt), device=device)
            elif residual_ckpt.suffix == ".pt":
                self.residual = torch.jit.load(str(residual_ckpt), map_location=device)

    def step(
        self,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        follower_state: np.ndarray,
        *,
        frame_index: int,
        mode: str,
        env_state: np.ndarray | None = None,
    ) -> dict:
        import torch
        if self._v3_policy is not None:
            with torch.inference_mode():
                f_t = torch.from_numpy(np.transpose(front_rgb.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(self.device)
                w_t = torch.from_numpy(np.transpose(wrist_rgb.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(self.device)
                s_t = (torch.as_tensor(follower_state, device=self.device, dtype=torch.float32).unsqueeze(0) - self._sm) / self._ss
                batch = {
                    "observation.state": s_t,
                    "observation.images.front": (f_t - self._im) / self._isd,
                    "observation.images.wrist": (w_t - self._im) / self._isd,
                }
                if self._em is not None:
                    es = np.zeros(4, dtype=np.float32) if env_state is None else np.asarray(env_state, dtype=np.float32)
                    batch["observation.environment_state"] = (torch.as_tensor(es, device=self.device).unsqueeze(0) - self._em) / self._es
                chunk = (self._v3_policy.predict_action_chunk(batch)[0] * self._ast + self._am).cpu().numpy()
            model_sha = self.model_id
        else:
            pred = self.act.predict(front_rgb, wrist_rgb, follower_state, mode=mode, frame_index=frame_index)
            chunk = pred["action_chunk"]
            model_sha = pred["model_sha256"]
        idx = min(self.chunk_offset, len(chunk) - 1)
        base_action = chunk[idx].astype(np.float64)
        delta = np.zeros(6, dtype=np.float64)
        combined = base_action + delta
        return {
            "frame_index": frame_index,
            "model_sha256": model_sha,
            "base_action": base_action,
            "residual_delta": delta,
            "combined_action": combined,
            "action_chunk": chunk,
        }


def deg_to_counts(action_deg: np.ndarray, follower_limits: np.ndarray) -> np.ndarray:
    counts = follower_limits.mean(axis=1) + action_deg / DEGREES_PER_COUNT
    counts[-1] = follower_limits[-1, 0] + action_deg[-1] * np.ptp(follower_limits[-1]) / 100.0
    return np.rint(np.clip(counts, follower_limits[:, 0], follower_limits[:, 1])).astype(np.int64)


def run_shadow_loop(
    args,
    policy: UnifiedStackingPolicy,
    v6_policy: V6RealPolicy | None,
    follower,
    names: list[str],
    wheels: list[str],
    latest: dict,
    changed: Condition,
    jobs: list,
    leader=None,
    stdin_reader: StdinReader | None = None,
) -> Path:
    follower_limits = read_limits(follower, names)
    leader_limits = read_limits(leader, JOINTS) if leader is not None else None
    wheel_baseline = safe_sync_read(follower.bus, "Present_Position", wheels, retries=3) if wheels else None
    out_log = Path(args.session) / f"shadow_eval_{time_ns()}.jsonl"
    out_log.parent.mkdir(parents=True, exist_ok=True)
    reader = stdin_reader or StdinReader()
    prev_stamps = (0, 0)
    frame_idx = 0
    v6_lat_ms, v3_lat_ms, src_pts = [], [], []
    started = monotonic_ns()
    with changed:
        if not changed.wait_for(lambda: len(latest) == 2, timeout=8):
            raise RuntimeError("Two camera streams did not start")
    print(f"SHADOW MODE ACTIVE (write_motor_channel=DISCONNECTED, motor_writes=0, limit={args.seconds}s). Type q + Enter to stop.", flush=True)
    with out_log.open("w", encoding="utf-8") as log_f:
        while (monotonic_ns() - started) / 1e9 < args.seconds:
            tick = monotonic_ns()
            has_line, line = reader.poll(timeout=0.0)
            if has_line and (line is None or line.strip().lower() in ("q", "quit", "exit")):
                break
            for job in jobs:
                if job.done():
                    job.result()
                    raise RuntimeError("Camera worker stopped")
            with changed:
                ready = changed.wait_for(
                    lambda: all(latest[n][0] > s for n, s in zip(("front", "wrist"), prev_stamps)),
                    timeout=0.20,
                )
                if not ready:
                    raise RuntimeError("Camera update timeout")
                (f_ns, f_bytes), (w_ns, w_bytes) = latest["front"], latest["wrist"]
            prev_stamps = (f_ns, w_ns)
            check_wheels(follower.bus, wheels, wheel_baseline)
            if any(safe_sync_read(follower.bus, "Torque_Enable", names, retries=3).values()):
                raise RuntimeError("Follower torque must remain 0 in shadow mode")
            measured = read_joint_counts(follower.bus, names)
            f_state = scaled(measured, follower_limits)
            l_state = scaled(read_joint_counts(leader.bus, JOINTS), leader_limits) if leader is not None else None
            f_bgr = cv2.imdecode(np.frombuffer(f_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            f_rgb = cv2.cvtColor(f_bgr, cv2.COLOR_BGR2RGB)
            w_rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(w_bytes, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

            t0 = monotonic_ns()
            out = policy.step(f_rgb, w_rgb, f_state, frame_index=frame_idx, mode="shadow")
            v3_lat_ms.append((monotonic_ns() - t0) / 1e6)

            v6_out = None
            if v6_policy is not None:
                t1 = monotonic_ns()
                v6_out = v6_policy.step(f_bgr, f_state)
                v6_lat_ms.append((monotonic_ns() - t1) / 1e6)
                if v6_out["source_est"] is not None:
                    src_pts.append(v6_out["source_est"][:2])

            rec = {
                "frame_index": frame_idx,
                "t_s": round((monotonic_ns() - started) / 1e9, 3),
                "follower_state": np.round(f_state, 3).tolist(),
                "v3_action": np.round(out["combined_action"], 3).tolist(),
                "motor_writes": 0,
            }
            if l_state is not None:
                rec["leader_state"] = np.round(l_state, 3).tolist()
            if v6_out is not None:
                rec["v6_ready"] = v6_out["ready"]
                rec["v6_phase"] = v6_out["phase"]
                rec["v6_action"] = np.round(v6_out["action"], 3).tolist()
                if v6_out["source_est"] is not None:
                    rec["source_est_m"] = np.round(v6_out["source_est"], 4).tolist()
                    rec["target_est_m"] = np.round(v6_out["target_est"], 4).tolist()
            log_f.write(json.dumps(rec) + "\n")
            frame_idx += 1
            wait_s = max(0.0, (tick + PERIOD_NS - 2_000_000 - monotonic_ns()) / 1e9)
            if wait_s > 0:
                sleep(wait_s)
    meta = {
        "write_motor_channel": "DISCONNECTED",
        "motor_writes": 0,
        "frames": frame_idx,
        "v3_latency_p50_ms": round(float(np.median(v3_lat_ms)), 2) if v3_lat_ms else None,
        "v6_latency_p50_ms": round(float(np.median(v6_lat_ms)), 2) if v6_lat_ms else None,
        "source_xy_std_mm": round(float(np.linalg.norm(np.std(src_pts, axis=0)) * 1000.0), 2) if len(src_pts) > 5 else None,
    }
    (out_log.parent / "shadow_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"SHADOW MODE COMPLETE: {frame_idx} frames logged -> {out_log} | meta={meta}", flush=True)
    return out_log


def lock_left_cubes(front_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Enforce left-cube rule (larger y) with ID=1 filter and |dy| >= 20 mm check."""
    from stage08.real_cube_pose import _DET, ray_to_world
    gray = cv2.cvtColor(front_bgr, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = _DET.detectMarkers(gray)
    dets = []
    if ids is not None:
        for c, mid in zip(corners, ids.flatten()):
            if int(mid) != 1:
                continue
            c2 = c.reshape(4, 2)
            ctr = c2.mean(0)
            e = c2[1] - c2[0]
            yaw = float((np.degrees(np.arctan2(e[1], e[0])) + 45) % 90 - 45)
            dets.append(np.r_[ray_to_world(ctr), yaw])
    if len(dets) < 2:
        raise RuntimeError(f"Need 2 ArUco ID=1 cubes visible at t=0, detected {len(dets)}")
    # Keep two most separated cubes in y (avoids duplicate face detections on same cube if 3 markers seen)
    dets.sort(key=lambda p: -p[1])
    best_pair = (dets[0], dets[-1])
    dy_mm = abs(float(best_pair[0][1] - best_pair[1][1])) * 1000.0
    if dy_mm < 20.0:
        raise RuntimeError(f"Left/right cubes too close in y (|dy|={dy_mm:.1f}mm < 20mm)")
    return best_pair[0], best_pair[1]


def run_act_gc_diagnostic(
    args,
    policy: UnifiedStackingPolicy,
    follower,
    names: list[str],
    wheels: list[str],
    latest: dict,
    changed: Condition,
    jobs: list,
    stdin_reader: StdinReader | None = None,
) -> Path:
    """Progressive ACT-GC real-world diagnostic: Stage 1 (hover, no close) or Stage 2 (grasp + lift)."""
    if not args.allow_motor_write:
        raise RuntimeError("Refusing autonomous motor motion without --allow-motor-write")
    from stage08.stack_env import StackEnv
    env = StackEnv(randomize=False)
    env.reset(seed=0)
    follower_limits = read_limits(follower, names)
    wheel_baseline = safe_sync_read(follower.bus, "Present_Position", wheels, retries=3) if wheels else None
    reader = stdin_reader or StdinReader()
    out_dir = Path(args.session) / f"{args.mode}_{time_ns()}"
    (out_dir / "front").mkdir(parents=True, exist_ok=True)
    (out_dir / "wrist").mkdir(parents=True, exist_ok=True)
    out_log = out_dir / "samples.jsonl"

    with changed:
        if not changed.wait_for(lambda: len(latest) == 2, timeout=8):
            raise RuntimeError("Two camera streams did not start")
    src_samples, tgt_samples = [], []
    last_err = "no frames"
    for _ in range(40):
        with changed:
            f_bgr0 = cv2.imdecode(np.frombuffer(latest["front"][1], dtype=np.uint8), cv2.IMREAD_COLOR)
        try:
            s_i, t_i = lock_left_cubes(f_bgr0)
            src_samples.append(s_i)
            tgt_samples.append(t_i)
            if len(src_samples) >= 5:
                break
        except RuntimeError as exc:
            last_err = str(exc)
        sleep(0.04)
    if len(src_samples) < 5:
        raise RuntimeError(f"Failed to lock 2 ID=1 cubes stably across 5 frames (got {len(src_samples)}/5; last={last_err})")
    src0 = np.median(src_samples, axis=0)
    tgt0 = np.median(tgt_samples, axis=0)

    stage_name = "STAGE1_HOVER (no gripper close)" if args.mode == "act_gc_hover" else "STAGE2_GRASP_LIFT"
    confirm_tok = "START_ACT_GC_HOVER" if args.mode == "act_gc_hover" else "START_ACT_GC_GRASP"
    print(f"[ACT-GC {stage_name}] Locked left-source={np.round(src0[:3]*1000,1).tolist()}mm, target={np.round(tgt0[:3]*1000,1).tolist()}mm", flush=True)
    print(f"[ACT-GC] 50% low-speed (60 deg/s, 75 %/s). Type {confirm_tok} + Enter to arm torque:", flush=True)
    while True:
        ok, line = reader.poll(timeout=0.05)
        if ok:
            if (line or "").strip() == confirm_tok:
                break
            raise RuntimeError(f"Operator aborted before {confirm_tok}")

    armed = False
    prev_stamps = (0, 0)
    frame_idx = 0
    stop_reason = "timeout"
    lat_ms = []
    chunk_cache = None
    chunk_pos = 0
    started = monotonic_ns()
    try:
        safe_sync_write(follower.bus, "Torque_Enable", dict.fromkeys(names, 1))
        armed = True
        previous = read_joint_counts(follower.bus, names)
        with out_log.open("w", encoding="utf-8") as log_f:
            while (monotonic_ns() - started) / 1e9 < args.seconds:
                tick = monotonic_ns()
                ok, line = reader.poll(timeout=0.0)
                if ok and (line is None or line.strip().lower() in ("q", "quit", "exit")):
                    stop_reason = "operator_quit"
                    break
                for job in jobs:
                    if job.done():
                        job.result()
                        raise RuntimeError("Camera worker stopped")
                with changed:
                    ready = changed.wait_for(
                        lambda: all(latest[n][0] > s for n, s in zip(("front", "wrist"), prev_stamps)),
                        timeout=0.20,
                    )
                    if not ready:
                        raise RuntimeError("Camera update timeout")
                    (f_ns, f_bytes), (w_ns, w_bytes) = latest["front"], latest["wrist"]
                prev_stamps = (f_ns, w_ns)
                check_wheels(follower.bus, wheels, wheel_baseline)
                measured = read_joint_counts(follower.bus, names)
                f_state = scaled(measured, follower_limits)
                ee = env.fk(f_state)
                if policy._env_relative:
                    env_state = np.array([src0[0] - ee[0], src0[1] - ee[1], tgt0[0] - ee[0], tgt0[1] - ee[1]], dtype=np.float32)
                else:
                    env_state = np.array([src0[0], src0[1], tgt0[0], tgt0[1]], dtype=np.float32)

                if chunk_cache is None or chunk_pos >= 25:
                    f_rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(f_bytes, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                    w_rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(w_bytes, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                    t0 = monotonic_ns()
                    out = policy.step(f_rgb, w_rgb, f_state, frame_index=frame_idx, mode=args.mode, env_state=env_state)
                    lat_ms.append((monotonic_ns() - t0) / 1e6)
                    chunk_cache = out["action_chunk"]
                    chunk_pos = 0
                    tick = monotonic_ns()
                raw_cmd = chunk_cache[min(policy.chunk_offset + chunk_pos, len(chunk_cache) - 1)].astype(np.float64).copy()
                chunk_pos += 1

                if args.mode == "act_gc_hover":
                    xy_err_mm = float(np.linalg.norm(ee[:2] - src0[:2]) * 1000.0)
                    if xy_err_mm <= 30.0 and ee[2] <= 0.085 and frame_idx >= 15:
                        stop_reason = f"safe_hover_reached(xy_err={xy_err_mm:.1f}mm,z={ee[2]*1000:.1f}mm)"
                        break
                    if raw_cmd[5] < 15.0 and xy_err_mm > 45.0:
                        stop_reason = f"act_requested_close_early({raw_cmd[5]:.1f}%,xy_err={xy_err_mm:.1f}mm)"
                        break
                    raw_cmd[5] = max(float(raw_cmd[5]), 35.0)
                elif args.mode == "act_gc_grasp":
                    if ee[2] >= 0.085 and f_state[5] < 22.0 and frame_idx >= 40:
                        stop_reason = f"grasp_lift_reached(z={ee[2]*1000:.1f}mm,grip={f_state[5]:.1f}%)"
                        break

                prop_counts = deg_to_counts(raw_cmd, follower_limits)
                goal, reasons = targets_with_diag(
                    prop_counts,
                    follower_limits,
                    follower_limits,
                    measured,
                    previous,
                    max_deg_s=60.0,
                    max_grip_pct_s=75.0,
                    lookahead_deg_override=[3.0, 8.0, 6.0, 3.0, 3.0],
                )
                safe_sync_write(follower.bus, "Goal_Position", dict(zip(names, goal.tolist())))
                previous = goal
                (out_dir / "front" / f"{frame_idx:06d}.jpg").write_bytes(f_bytes)
                (out_dir / "wrist" / f"{frame_idx:06d}.jpg").write_bytes(w_bytes)
                log_f.write(json.dumps({
                    "frame_index": frame_idx,
                    "timestamp_ns": time_ns(),
                    "follower_state": np.round(f_state, 3).tolist(),
                    "sent_action": np.round(scaled(goal, follower_limits), 3).tolist(),
                    "ee_fk_mm": np.round(ee * 1000, 1).tolist(),
                    "reasons": reasons,
                }) + "\n")
                frame_idx += 1
                wait_s = max(0.0, (tick + PERIOD_NS - 2_000_000 - monotonic_ns()) / 1e9)
                if wait_s > 0:
                    sleep(wait_s)

        summary = {
            "mode": args.mode,
            "frames": frame_idx,
            "stop_reason": stop_reason,
            "source_t0_mm": np.round(src0[:3] * 1000, 1).tolist(),
            "target_t0_mm": np.round(tgt0[:3] * 1000, 1).tolist(),
            "final_ee_mm": np.round(env.fk(scaled(previous, follower_limits)) * 1000, 1).tolist(),
            "inference_p50_ms": round(float(np.median(lat_ms)), 2) if lat_ms else None,
        }
        (out_dir / "diag_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (out_dir / "episode.json").write_text(json.dumps({"episode_id": out_dir.name, "frames": frame_idx, "outcome": args.mode, "stop_reason": stop_reason}, indent=2), encoding="utf-8")
        print(f"[ACT-GC] {stop_reason} | summary={summary}", flush=True)
        print("[ACT-GC] Hold/support follower arm safely, then press Enter to disable torque:", flush=True)
        while True:
            safe_sync_write(follower.bus, "Goal_Position", dict(zip(names, previous.tolist())))
            ok, _ = reader.poll(timeout=0.03)
            if ok:
                break
    finally:
        if armed:
            safe_sync_write(follower.bus, "Torque_Enable", dict.fromkeys(names, 0))
            sleep(0.01)
            if any(safe_sync_read(follower.bus, "Torque_Enable", names, retries=3).values()):
                raise RuntimeError("Torque off readback failed!")
    return out_dir


REAL_TRIAL_LOCK = (WS(r"multi_agent_robotics/stacking_20261215/REAL_TRIAL_LOCK.json"))
ACT_GC_SKILLS_BASE = (REPO / r"runs/stage08-act/act_gc_r1")


def run_act_gc_skills(
    args,
    follower,
    names: list[str],
    wheels: list[str],
    latest: dict,
    changed: Condition,
    jobs: list,
    stdin_reader: StdinReader | None = None,
) -> Path:
    """ACT-GC + gated IK grasp/place skills via stage08.deploy_adapter.RealPolicy (50% low-speed)."""
    if not args.allow_motor_write:
        raise RuntimeError("Refusing autonomous motor motion without --allow-motor-write")
    from stage08.deploy_adapter import RealPolicy

    follower_limits = read_limits(follower, names)
    wheel_baseline = safe_sync_read(follower.bus, "Present_Position", wheels, retries=3) if wheels else None
    reader = stdin_reader or StdinReader()
    out_dir = Path(args.session) / f"act_gc_skills_{time_ns()}"
    (out_dir / "front").mkdir(parents=True, exist_ok=True)
    (out_dir / "wrist").mkdir(parents=True, exist_ok=True)
    out_log = out_dir / "samples.jsonl"

    with changed:
        if not changed.wait_for(lambda: len(latest) == 2, timeout=8):
            raise RuntimeError("Two camera streams did not start")
    src_samples, tgt_samples = [], []
    last_err = "no frames"
    for _ in range(40):
        with changed:
            f_bgr0 = cv2.imdecode(np.frombuffer(latest["front"][1], dtype=np.uint8), cv2.IMREAD_COLOR)
        try:
            s_i, t_i = lock_left_cubes(f_bgr0)
            src_samples.append(s_i)
            tgt_samples.append(t_i)
            if len(src_samples) >= 5:
                break
        except RuntimeError as exc:
            last_err = str(exc)
        sleep(0.04)
    if len(src_samples) < 5:
        raise RuntimeError(f"Failed to lock 2 ID=1 cubes stably across 5 frames (got {len(src_samples)}/5; last={last_err})")
    src0 = np.median(src_samples, axis=0)
    tgt0 = np.median(tgt_samples, axis=0)
    if float(src0[0]) > 0.365:
        raise RuntimeError(f"Left source cube too far (x={src0[0]*1000:.1f}mm > 365mm reach limit); move closer")

    pol = RealPolicy(str(ACT_GC_SKILLS_BASE), 4000, device=args.device)
    pol.reset(source_est_t0=src0.tolist(), target_est_t0=tgt0.tolist())

    print(f"[ACT-GC-SKILLS] Locked left-source={np.round(src0[:3]*1000,1).tolist()}mm, target={np.round(tgt0[:3]*1000,1).tolist()}mm, grasp_z={getattr(pol.pol, 'grasp_z', None)}, WRIST_SERVO={os.environ.get('STAGE08_WRIST_SERVO')}, PLACE_SERVO={os.environ.get('STAGE08_PLACE_SERVO')}, PLACE_ROLL={os.environ.get('STAGE08_PLACE_ROLL')}, RESIDUAL={getattr(pol, 'res', None) is not None}, C_SHADOW={getattr(pol, 'cs', None) is not None}, lookahead_deg=[3,8,6,3,3]", flush=True)
    print("[ACT-GC-SKILLS] 50% low-speed (60 deg/s, 75 %/s). Type START_ACT_GC_SKILLS + Enter to arm torque:", flush=True)
    while True:
        ok, line = reader.poll(timeout=0.05)
        if ok:
            if (line or "").strip() == "START_ACT_GC_SKILLS":
                break
            raise RuntimeError("Operator aborted before START_ACT_GC_SKILLS")

    armed = False
    prev_stamps = (0, 0)
    frame_idx = 0
    stop_reason = "timeout"
    started = monotonic_ns()
    REAL_TRIAL_LOCK.write_text(json.dumps({"owner": "antigravity", "start": time_ns(), "mode": "act_gc_skills"}), encoding="utf-8")
    try:
        safe_sync_write(follower.bus, "Torque_Enable", dict.fromkeys(names, 1))
        armed = True
        previous = read_joint_counts(follower.bus, names)
        with out_log.open("w", encoding="utf-8") as log_f:
            while (monotonic_ns() - started) / 1e9 < args.seconds:
                tick = monotonic_ns()
                ok, line = reader.poll(timeout=0.0)
                if ok and (line is None or line.strip().lower() in ("q", "quit", "exit")):
                    stop_reason = "operator_quit"
                    break
                for job in jobs:
                    if job.done():
                        job.result()
                        raise RuntimeError("Camera worker stopped")
                with changed:
                    ready = changed.wait_for(
                        lambda: all(latest[n][0] > s for n, s in zip(("front", "wrist"), prev_stamps)),
                        timeout=0.20,
                    )
                    if not ready:
                        raise RuntimeError("Camera update timeout")
                    (f_ns, f_bytes), (w_ns, w_bytes) = latest["front"], latest["wrist"]
                prev_stamps = (f_ns, w_ns)
                check_wheels(follower.bus, wheels, wheel_baseline)
                measured = read_joint_counts(follower.bus, names)
                f_state = scaled(measured, follower_limits)
                f_rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(f_bytes, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                w_rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(w_bytes, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                q_cmd = np.asarray(pol.step(f_rgb, w_rgb, f_state), dtype=np.float64)
                tick = monotonic_ns()
                prop_counts = deg_to_counts(q_cmd, follower_limits)
                goal, reasons = targets_with_diag(
                    prop_counts,
                    follower_limits,
                    follower_limits,
                    measured,
                    previous,
                    max_deg_s=60.0,
                    max_grip_pct_s=75.0,
                    lookahead_deg_override=[3.0, 8.0, 6.0, 3.0, 3.0],
                )
                safe_sync_write(follower.bus, "Goal_Position", dict(zip(names, goal.tolist())))
                previous = goal
                (out_dir / "front" / f"{frame_idx:06d}.jpg").write_bytes(f_bytes)
                (out_dir / "wrist" / f"{frame_idx:06d}.jpg").write_bytes(w_bytes)
                def _jsonable(v):
                    if v is None:
                        return None
                    if hasattr(v, "tolist"):
                        return v.tolist()
                    if isinstance(v, np.floating):
                        return float(v)
                    if isinstance(v, np.integer):
                        return int(v)
                    if isinstance(v, (list, tuple)):
                        return [_jsonable(x) for x in v]
                    return v

                mode_str = str(getattr(pol, "mode", ""))
                log_f.write(json.dumps({
                    "frame_index": frame_idx,
                    "timestamp_ns": time_ns(),
                    "phase": str(getattr(pol, "phase", "")),
                    "mode": mode_str,
                    "follower_state": np.round(f_state, 3).tolist(),
                    "sent_action": np.round(scaled(goal, follower_limits), 3).tolist(),
                    "ee_fk_mm": np.round(pol.kin.fk(f_state) * 1000, 1).tolist(),
                    "wrist_log": _jsonable(getattr(pol, "wrist_log", None)),
                    "place_log": _jsonable(getattr(pol, "place_log", None)),
                    "residual_log": _jsonable(getattr(pol, "residual_log", None)),
                    "c_shadow_log": _jsonable(getattr(pol, "c_shadow_log", None)),
                    "reasons": reasons,
                }) + "\n")
                frame_idx += 1
                if mode_str == "done":
                    stop_reason = "done"
                    break
                wait_s = max(0.0, (tick + PERIOD_NS - 2_000_000 - monotonic_ns()) / 1e9)
                if wait_s > 0:
                    sleep(wait_s)
        print(f"[ACT-GC-SKILLS] {stop_reason} ({frame_idx} frames) -> {out_dir}", flush=True)
        print("[ACT-GC-SKILLS] Hold/support follower arm safely, then press Enter to disable torque:", flush=True)
        while True:
            safe_sync_write(follower.bus, "Goal_Position", dict(zip(names, previous.tolist())))
            ok, _ = reader.poll(timeout=0.03)
            if ok:
                break
    except BaseException as exc:
        stop_reason = f"exception:{type(exc).__name__}:{exc}"
        raise
    finally:
        (out_dir / "episode.json").write_text(
            json.dumps({"episode_id": out_dir.name, "frames": frame_idx, "outcome": "act_gc_skills", "stop_reason": stop_reason, "source_t0_mm": np.round(src0[:3]*1000,1).tolist(), "target_t0_mm": np.round(tgt0[:3]*1000,1).tolist()}, indent=2),
            encoding="utf-8",
        )
        if REAL_TRIAL_LOCK.exists():
            REAL_TRIAL_LOCK.unlink()
        if armed:
            safe_sync_write(follower.bus, "Torque_Enable", dict.fromkeys(names, 0))
            sleep(0.01)
            if any(safe_sync_read(follower.bus, "Torque_Enable", names, retries=3).values()):
                raise RuntimeError("Torque off readback failed!")
    return out_dir


def run_act_gc_skills_shadow(
    args,
    follower,
    names: list[str],
    wheels: list[str],
    latest: dict,
    changed: Condition,
    jobs: list,
) -> Path:
    """Shadow of act_gc_skills (2026-12-18): same cube lock, RealPolicy and rate limiter, but NO register writes.
    Every register write path on the bus is replaced by a raising stub before anything else runs; torque must read 0."""
    from stage08.deploy_adapter import RealPolicy

    def _forbid(*_a, **_k):
        raise RuntimeError("act_gc_skills_shadow forbids register writes")
    follower.bus.sync_write = follower.bus.write = follower.bus.enable_torque = follower.bus.disable_torque = _forbid

    follower_limits = read_limits(follower, names)
    wheel_baseline = safe_sync_read(follower.bus, "Present_Position", wheels, retries=3) if wheels else None
    if any(safe_sync_read(follower.bus, "Torque_Enable", names, retries=3).values()):
        raise RuntimeError("Follower torque must be 0 for shadow")
    reader = StdinReader()
    out_dir = Path(args.session) / f"act_gc_skills_shadow_{time_ns()}"
    (out_dir / "front").mkdir(parents=True, exist_ok=True)
    (out_dir / "wrist").mkdir(parents=True, exist_ok=True)
    with changed:
        if not changed.wait_for(lambda: len(latest) == 2, timeout=8):
            raise RuntimeError("Two camera streams did not start")
    src_samples, tgt_samples, last_err = [], [], "no frames"
    for _ in range(40):
        with changed:
            f_bgr0 = cv2.imdecode(np.frombuffer(latest["front"][1], dtype=np.uint8), cv2.IMREAD_COLOR)
        try:
            s_i, t_i = lock_left_cubes(f_bgr0)
            src_samples.append(s_i); tgt_samples.append(t_i)
            if len(src_samples) >= 5:
                break
        except RuntimeError as exc:
            last_err = str(exc)
        sleep(0.04)
    if len(src_samples) < 5:
        raise RuntimeError(f"Failed to lock 2 ID=1 cubes stably across 5 frames (got {len(src_samples)}/5; last={last_err})")
    src0, tgt0 = np.median(src_samples, axis=0), np.median(tgt_samples, axis=0)
    spread_mm = float(np.max(np.ptp(np.asarray(src_samples)[:, :2], axis=0)) * 1000)
    t_load = monotonic_ns()
    pol = RealPolicy(str(ACT_GC_SKILLS_BASE), 4000, device=args.device)
    pol.reset(source_est_t0=src0.tolist(), target_est_t0=tgt0.tolist())
    load_s = (monotonic_ns() - t_load) / 1e9
    print(f"[SHADOW] motor_writes=0 | left-source={np.round(src0[:3]*1000,1).tolist()}mm target={np.round(tgt0[:3]*1000,1).tolist()}mm "
          f"lock spread {spread_mm:.1f}mm | ACT sha {pol.sha256[:12]} load {load_s:.1f}s | RESIDUAL={pol.res is not None}. q+Enter stops.", flush=True)
    prev_stamps, frame_idx, previous = (0, 0), 0, read_joint_counts(follower.bus, names)
    started = monotonic_ns()
    stop_reason = "timeout"
    lo, hi = pol.kin.limits[:, 0], pol.kin.limits[:, 1]
    try:
        with (out_dir / "samples.jsonl").open("w", encoding="utf-8") as log_f:
            while (monotonic_ns() - started) / 1e9 < args.seconds:
                tick = monotonic_ns()
                ok, line = reader.poll(timeout=0.0)
                if ok and (line is None or line.strip().lower() in ("q", "quit", "exit")):
                    stop_reason = "operator_quit"; break
                for job in jobs:
                    if job.done():
                        job.result(); raise RuntimeError("Camera worker stopped")
                with changed:
                    if not changed.wait_for(lambda: all(latest[n][0] > s for n, s in zip(("front", "wrist"), prev_stamps)), timeout=0.20):
                        raise RuntimeError("Camera update timeout")
                    (f_ns, f_bytes), (w_ns, w_bytes) = latest["front"], latest["wrist"]
                prev_stamps = (f_ns, w_ns)
                check_wheels(follower.bus, wheels, wheel_baseline)
                if frame_idx % 30 == 0 and any(safe_sync_read(follower.bus, "Torque_Enable", names, retries=3).values()):
                    raise RuntimeError("Torque became enabled during shadow")
                measured = read_joint_counts(follower.bus, names)
                f_state = scaled(measured, follower_limits)
                f_rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(f_bytes, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                w_rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(w_bytes, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                t0 = monotonic_ns()
                q_cmd = np.asarray(pol.step(f_rgb, w_rgb, f_state), dtype=np.float64)
                infer_ms = (monotonic_ns() - t0) / 1e6
                goal, reasons = targets_with_diag(deg_to_counts(q_cmd, follower_limits), follower_limits, follower_limits, measured, previous,
                                                  max_deg_s=60.0, max_grip_pct_s=75.0, lookahead_deg_override=[3.0, 8.0, 6.0, 3.0, 3.0])
                previous = goal   # what the real loop WOULD send; never written
                if frame_idx % 3 == 0:
                    (out_dir / "front" / f"{frame_idx:06d}.jpg").write_bytes(f_bytes)
                    (out_dir / "wrist" / f"{frame_idx:06d}.jpg").write_bytes(w_bytes)
                log_f.write(json.dumps({
                    "frame_index": frame_idx, "timestamp_ns": time_ns(), "cam_skew_ms": round(abs(f_ns - w_ns) / 1e6, 1),
                    "infer_ms": round(infer_ms, 1), "phase": int(pol.phase), "mode": str(pol.mode),
                    "follower_state": np.round(f_state, 3).tolist(), "q_cmd": np.round(q_cmd, 3).tolist(),
                    "would_send": np.round(scaled(goal, follower_limits), 3).tolist(),
                    "q_cmd_in_limits": bool(np.all(q_cmd >= lo - 1e-6) and np.all(q_cmd <= hi + 1e-6)),
                    "ee_fk_mm": np.round(pol.kin.fk(f_state) * 1000, 1).tolist(),
                    "ee_cmd_mm": np.round(pol.kin.fk(q_cmd) * 1000, 1).tolist(),
                    "wrist_log": json.loads(json.dumps(pol.wrist_log, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))),
                    "residual_log": json.loads(json.dumps(pol.residual_log, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))),
                    "c_shadow_log": json.loads(json.dumps(getattr(pol, "c_shadow_log", None), default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))),
                    "reasons": reasons,
                }) + "\n")
                frame_idx += 1
                wait_s = max(0.0, (tick + PERIOD_NS - 2_000_000 - monotonic_ns()) / 1e9)
                if wait_s > 0:
                    sleep(wait_s)
    except BaseException as exc:
        stop_reason = f"exception:{type(exc).__name__}:{exc}"
        raise
    finally:
        (out_dir / "episode.json").write_text(json.dumps({
            "episode_id": out_dir.name, "mode": "act_gc_skills_shadow", "motor_writes": 0, "frames": frame_idx, "stop_reason": stop_reason,
            "source_t0_mm": np.round(src0[:3]*1000, 1).tolist(), "target_t0_mm": np.round(tgt0[:3]*1000, 1).tolist(),
            "lock_spread_mm": round(spread_mm, 1), "policy_load_s": round(load_s, 1), "act_sha256": pol.sha256,
            "env": {k: v for k, v in os.environ.items() if k.startswith("STAGE08_")}}, indent=2), encoding="utf-8")
    print(f"[SHADOW] {stop_reason} ({frame_idx} frames, motor_writes=0) -> {out_dir}", flush=True)
    return out_dir


def run_v6_autonomous(
    args,
    v6_policy: V6RealPolicy,
    follower,
    names: list[str],
    wheels: list[str],
    latest: dict,
    changed: Condition,
    jobs: list,
    stdin_reader: StdinReader | None = None,
) -> Path:
    if not args.allow_motor_write:
        raise RuntimeError("Refusing autonomous motor motion without --allow-motor-write")
    follower_limits = read_limits(follower, names)
    wheel_baseline = safe_sync_read(follower.bus, "Present_Position", wheels, retries=3) if wheels else None
    reader = stdin_reader or StdinReader()
    out_dir = Path(args.session) / f"trial_{time_ns()}"
    (out_dir / "front").mkdir(parents=True, exist_ok=True)
    (out_dir / "wrist").mkdir(parents=True, exist_ok=True)
    out_log = out_dir / "samples.jsonl"
    with changed:
        if not changed.wait_for(lambda: len(latest) == 2, timeout=8):
            raise RuntimeError("Two camera streams did not start")
    probe = None
    for _ in range(30):
        with changed:
            changed.wait_for(lambda: "front" in latest, timeout=0.2)
            f_bgr0 = cv2.imdecode(np.frombuffer(latest["front"][1], dtype=np.uint8), cv2.IMREAD_COLOR)
        f_cnt0 = read_joint_counts(follower.bus, names)
        v6_policy.reset(args.cube_rule)
        probe = v6_policy.step(f_bgr0, scaled(f_cnt0, follower_limits))
        if probe["ready"]:
            break
        sleep(0.05)
    if not probe or not probe["ready"]:
        raise RuntimeError(f"Need 2 ArUco cubes visible at t=0, detected {probe['n_dets'] if probe else 0}")
    print(
        f"[V6-AUTO] Cubes locked ({args.cube_rule}): source={np.round(probe['source_est'][:3]*1000,1).tolist()}mm, "
        f"target={np.round(probe['target_est'][:3]*1000,1).tolist()}mm",
        flush=True,
    )
    print("[V6-AUTO] Fixed-scene 50% low-speed (60 deg/s, 75 %/s). Type START_V6_AUTONOMOUS + Enter to arm torque:", flush=True)
    while True:
        ok, line = reader.poll(timeout=0.05)
        if ok:
            if (line or "").strip() == "START_V6_AUTONOMOUS":
                break
            raise RuntimeError("Operator aborted before arming autonomous V6")

    v6_policy.reset(args.cube_rule)
    armed = False
    prev_stamps = (0, 0)
    started = monotonic_ns()
    frame_idx = 0
    try:
        safe_sync_write(follower.bus, "Torque_Enable", dict.fromkeys(names, 1))
        armed = True
        previous = read_joint_counts(follower.bus, names)
        with out_log.open("w", encoding="utf-8") as log_f:
            while (monotonic_ns() - started) / 1e9 < args.seconds:
                tick = monotonic_ns()
                ok, line = reader.poll(timeout=0.0)
                if ok and (line is None or line.strip().lower() in ("q", "quit", "exit")):
                    break
                for job in jobs:
                    if job.done():
                        job.result()
                        raise RuntimeError("Camera worker stopped")
                with changed:
                    ready = changed.wait_for(
                        lambda: all(latest[n][0] > s for n, s in zip(("front", "wrist"), prev_stamps)),
                        timeout=0.20,
                    )
                    if not ready:
                        raise RuntimeError("Camera update timeout")
                    (f_ns, f_bytes), (w_ns, w_bytes) = latest["front"], latest["wrist"]
                prev_stamps = (f_ns, w_ns)
                check_wheels(follower.bus, wheels, wheel_baseline)
                measured = read_joint_counts(follower.bus, names)
                f_state = scaled(measured, follower_limits)
                f_bgr = cv2.imdecode(np.frombuffer(f_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                out = v6_policy.step(f_bgr, f_state)
                prop_counts = deg_to_counts(out["action"], follower_limits)
                goal, reasons = targets_with_diag(
                    prop_counts,
                    follower_limits,
                    follower_limits,
                    measured,
                    previous,
                    max_deg_s=60.0,
                    max_grip_pct_s=75.0,
                    lookahead_deg_override=[3.0, 8.0, 6.0, 3.0, 3.0],
                )
                safe_sync_write(follower.bus, "Goal_Position", dict(zip(names, goal.tolist())))
                previous = goal
                (out_dir / "front" / f"{frame_idx:06d}.jpg").write_bytes(f_bytes)
                (out_dir / "wrist" / f"{frame_idx:06d}.jpg").write_bytes(w_bytes)
                log_f.write(json.dumps({"frame_index": frame_idx, "timestamp_ns": time_ns(), "phase": out["phase"], "follower_state": np.round(f_state, 3).tolist(), "sent_action": np.round(scaled(goal, follower_limits), 3).tolist(), "reasons": reasons}) + "\n")
                frame_idx += 1
                if out["phase"] == 7 and frame_idx > 30:
                    if getattr(v6_policy.v6, "t", 0) > 20:
                        break
                wait_s = max(0.0, (tick + PERIOD_NS - 2_000_000 - monotonic_ns()) / 1e9)
                if wait_s > 0:
                    sleep(wait_s)
        print("[V6-AUTO] Done. Hold/support follower arm safely, then press Enter to disable torque:", flush=True)
        (out_dir / "episode.json").write_text(
            json.dumps({"episode_id": out_dir.name, "frames": frame_idx, "outcome": "autonomous_trial", "policy": "demo_expert_v8"}, indent=2),
            encoding="utf-8",
        )
        while True:
            safe_sync_write(follower.bus, "Goal_Position", dict(zip(names, previous.tolist())))
            ok, _ = reader.poll(timeout=0.03)
            if ok:
                break
    finally:
        if armed:
            safe_sync_write(follower.bus, "Torque_Enable", dict.fromkeys(names, 0))
            sleep(0.01)
            if any(safe_sync_read(follower.bus, "Torque_Enable", names, retries=3).values()):
                raise RuntimeError("Torque off readback failed!")
    print(f"[V6-AUTO] Complete ({frame_idx} frames), torque disabled -> {out_log}", flush=True)
    return out_log


def main(argv=None) -> int:
    from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--mode", choices=("shadow", "v6_autonomous", "act_gc_hover", "act_gc_grasp", "act_gc_skills", "act_gc_skills_shadow"), default="shadow")
    parser.add_argument("--cube-rule", choices=("source_is_left", "source_is_right"), default="source_is_left")
    parser.add_argument("--allow-motor-write", action="store_true")
    parser.add_argument("--act-index", type=Path, default=DEFAULT_ACT_V3_CKPT)
    parser.add_argument("--stats-path", type=Path, default=DEFAULT_ACT_V3_STATS)
    parser.add_argument("--residual-ckpt", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunk-offset", type=int, default=2)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--follower", default=None)
    parser.add_argument("--follower-kind", choices=("standalone", "lekiwi"), default="lekiwi")
    parser.add_argument("--follower-id", default=None)
    parser.add_argument("--front", default=None)
    parser.add_argument("--wrist", default=None)
    args = parser.parse_args(argv)

    if args.follower is None:
        identity = identify()
        follower_match = identity["matches"]["follower"][0]
        args.follower = follower_match["port"]
        args.follower_kind = follower_match["kind"]
        args.follower_id = args.follower_id or follower_match["calibration"]
    args.follower_id = args.follower_id or "my_lekiwi_ext_20261215"
    if not args.front or not args.wrist:
        def_front, def_wrist = default_camera_specs()
        args.front = args.front or def_front
        args.wrist = args.wrist or def_wrist

    if args.mode in ("act_gc_hover", "act_gc_grasp") and args.act_index == DEFAULT_ACT_V3_CKPT:
        args.act_index = DEFAULT_ACT_GC_CKPT
        args.stats_path = DEFAULT_ACT_GC_STATS
    # 2026-12-18: act_gc_skills* load their own RealPolicy; the legacy V3 ACT weights were removed in the 12-17 cleanup.
    if args.mode.startswith("act_gc_skills"):
        v6_policy = policy = None
    else:
        v6_policy = V6RealPolicy(cube_rule=args.cube_rule)
        policy = UnifiedStackingPolicy(args.act_index, args.stats_path, args.residual_ckpt, device=args.device, chunk_offset=args.chunk_offset)
    if args.follower_kind == "lekiwi":
        follower = LeKiwi(LeKiwiConfig(port=str(args.follower), id=args.follower_id, calibration_dir=CALIBRATION_ROOT / "robots/lekiwi", cameras={}))
        names, wheels = [f"arm_{j}" for j in JOINTS], list(follower.base_motors)
    else:
        follower = SO101Follower(SO101FollowerConfig(port=str(args.follower), id=args.follower_id, calibration_dir=CALIBRATION_ROOT / "robots/so_follower"))
        names, wheels = list(JOINTS), []

    if args.mode == "act_gc_skills_shadow":
        def _forbid_write(*_a, **_k):
            raise RuntimeError("act_gc_skills_shadow forbids register writes")
        follower.bus.sync_write = follower.bus.write = follower.bus.enable_torque = follower.bus.disable_torque = _forbid_write

    latest, changed, stop = {}, Condition(), Event()
    with ExitStack() as stack:
        stack.enter_context(session_lock(args.session / ".deploy.lock"))
        stack.callback(lambda bus=follower.bus: bus.disconnect(disable_torque=False) if bus.is_connected else None)
        follower.bus.connect()
        verify_arm(follower, names, wheels)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))
        stack.callback(stop.set)
        jobs = [pool.submit(camera_frames, getattr(args, v), v, latest, changed, stop) for v in ("front", "wrist")]
        if args.mode == "v6_autonomous":
            run_v6_autonomous(args, v6_policy, follower, names, wheels, latest, changed, jobs)
        elif args.mode == "act_gc_skills_shadow":
            run_act_gc_skills_shadow(args, follower, names, wheels, latest, changed, jobs)
        elif args.mode == "act_gc_skills":
            run_act_gc_skills(args, follower, names, wheels, latest, changed, jobs)
        elif args.mode in ("act_gc_hover", "act_gc_grasp"):
            run_act_gc_diagnostic(args, policy, follower, names, wheels, latest, changed, jobs)
        else:
            run_shadow_loop(args, policy, v6_policy, follower, names, wheels, latest, changed, jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
