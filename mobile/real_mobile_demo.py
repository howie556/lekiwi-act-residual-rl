"""Real LeKiwi mobile demo v1: base APPROACH with the front camera, then the existing fixed-base stack (P1-2 pipeline).

Requested on site by the operator (2026-12-18) instead of the separate wheel-direction test. The direction test is
therefore done *inside* the demo: after every short base segment the cubes are re-detected and the observed shift is
compared with the commanded one. A reversed / wrong-axis / too-large response stops the base at once (SAFE_STOP) and
is logged, so the log tells which sign/axis mapping to fix.

Flow:
  1. front camera locks left source + right target (same lock_left_cubes as the deploy);
  2. base translation only (no rotation): segments <= 0.03 m/s x 1.0 s toward source at (PARK_X, PARK_Y);
     after each segment: stop, settle, re-detect, check the response; max MAX_SEG segments, max MAX_TOTAL_M travel;
  3. when the scene passes the deploy lock window, the serial port is closed and the unchanged P1-2 command
     (win_deploy_policy.py --mode act_gc_skills) is started; it asks for START_ACT_GC_SKILLS itself.
Safety:
  * typed token START_BASE_DEMO before any wheel write; any key press during a segment stops it;
  * only Goal_Velocity / Torque_Enable on the 3 wheels; refuses unless wheels already in velocity mode;
  * Goal_Velocity=0 + wheel torque off after every segment and in `finally`;
  * RESIDUAL RISK: no independent watchdog on Windows-direct; if the process dies mid-segment the wheels keep the last
    speed (<= 0.03 m/s). Operator stays at the power switch. Run on the FLOOR, never on a table.

usage:
  python real_mobile_demo.py --dry        (camera only: prints the plan, opens no serial port)
  python real_mobile_demo.py              (on site; base moves, then hands over to the stack)
"""
import sys as _sys; from pathlib import Path as _P; _sys.path[:0] = [str(_P(__file__).resolve().parents[1] / 'capture'), str(_P(__file__).resolve().parents[1])]
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
setup_sys_path()
import argparse
import json
import msvcrt
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

CAP = str(REPO / 'capture')
import win_runtime  # noqa: F401,E402

FRONT, WRIST = '8&37e57649&0&0000', '8&9eceda5&0&0000'
PARK_X, PARK_Y = .335, .000          # source target in robot frame (P1-2 source was 342, +8 mm)
TOL = .008                            # park tolerance per axis
V = .025                              # m/s, below the 0.03 cap
T_SEG = 1.0                           # s per segment (<= 2.5 cm)
MAX_SEG, MAX_TOTAL_M, MAX_ROT = 40, .30, 100.
W = 8.                                # deg/s, below the 10 cap
SEP = (.080, .140)                    # cube spacing the stack pipeline handles
TGT_X = (.300, .410)                  # target x where real stacks worked (332, 367, 384 mm)
CENTER_DEG = 8.                       # rotate only while the cube pair is near the image centre
OUT = WS('mobile_runs')
STACK_CMD = [sys.executable, '-B', 'win_deploy_policy.py',
             str(WS('so101_real_datasets/real_runs')), '--mode', 'act_gc_skills',
             '--allow-motor-write', '--seconds', '70', '--follower', 'COM3', '--follower-kind', 'lekiwi',
             '--follower-id', 'my_lekiwi_ext_20261215', '--front', FRONT, '--wrist', WRIST, '--device', 'cpu']


class Stop(Exception):
    pass


class LatestCam:
    """The ffmpeg camera is a sequential pipe: frames queue up while the script waits (prompt, base segment), so a
    plain read() after a segment returns PRE-motion frames (bug seen in run 1797559413: cube shift exactly 0.0).
    A thread drains the pipe continuously; read() returns only frames captured after the call."""
    def __init__(self, spec):
        import threading
        from win_cameras import open_camera
        self.cam = open_camera(spec); self.lock = threading.Condition(); self.frame = None; self.seq = 0; self.run = True
        self.th = threading.Thread(target=self._loop, daemon=True); self.th.start()

    def _loop(self):
        while self.run:
            r = self.cam.read(); fr = r[1] if isinstance(r, tuple) else r
            if fr is not None:
                with self.lock:
                    self.frame = fr; self.seq += 1; self.lock.notify_all()

    def read(self):
        with self.lock:
            s0 = self.seq
            if not self.lock.wait_for(lambda: self.seq > s0, timeout=2.):
                return False, None
            return True, self.frame

    def release(self):
        self.run = False; self.th.join(timeout=2)
        self.cam.release() if hasattr(self.cam, 'release') else self.cam.close()


def wrap(deg):
    return (deg + 180.) % 360. - 180.


def rot(deg):
    c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s_], [s_, c]])


def frame_cubes(fr):
    """ID=1 marker centres on the floor plane, side faces of one cube merged (<= 30 mm apart)."""
    import cv2
    from stage08.real_cube_pose import _DET, ray_to_world
    corners, ids, _ = _DET.detectMarkers(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    pts = [np.asarray(ray_to_world(c.reshape(4, 2).mean(0)))[:2] for c, m in zip(corners, ids.flatten() if ids is not None else []) if int(m) == 1]
    out = []
    for q in pts:
        for g in out:
            if np.linalg.norm(np.mean(g, 0) - q) < .030:
                g.append(q); break
        else:
            out.append([q])
    return [np.mean(g, 0) for g in out]


def observe(cam, pred=None, n=12, need=6):
    """Median positions of the two cubes. pred=(a, b): keep identities by nearest prediction; else sorted left->right."""
    for _ in range(5):
        cam.read()
    A, B, err = [], [], 'no frame'
    for _ in range(n + 4):
        r = cam.read(); fr = r[1] if isinstance(r, tuple) else r
        if fr is None:
            continue
        c = frame_cubes(fr)
        if len(c) != 2:
            err = f'{len(c)} cubes in view'; continue
        a, b = c
        if pred is None:
            a, b = (a, b) if a[1] >= b[1] else (b, a)
        elif np.linalg.norm(a - pred[0]) + np.linalg.norm(b - pred[1]) > np.linalg.norm(b - pred[0]) + np.linalg.norm(a - pred[1]):
            a, b = b, a
        A.append(a); B.append(b)
    if len(A) < need:
        raise Stop(f'lost the cubes: {len(A)}/{n} good frames ({err})')
    return np.median(A, 0), np.median(B, 0), len(A)


def align_error(src, tgt):
    """Base rotation (deg, +CCW) that puts the target straight to the right (-y) of the source."""
    v = tgt - src
    return wrap(np.degrees(np.arctan2(v[1], v[0])) + 90.)


def needs_rotation(src, tgt):
    """Pure translation keeps the source->target vector. Rotate only if that vector cannot pass the stack window."""
    v = tgt - src
    return not (v[1] <= -.082 and TGT_X[0] <= PARK_X + v[0] <= TGT_X[1])


def parked(src, tgt):
    return deploy_window_ok(src, tgt) and abs(src[1] - PARK_Y) <= .015 and TGT_X[0] <= tgt[0] <= TGT_X[1]


def deploy_window_ok(src, tgt):
    return bool(.320 <= src[0] <= .350 and np.hypot(*src) <= .350 and (src[1] - tgt[1]) >= .080)


class Base:
    def __init__(self):
        from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig
        from win_deploy_policy import CALIBRATION_ROOT
        self.robot = LeKiwi(LeKiwiConfig(port='COM3', id='my_lekiwi_ext_20261215',
                                         calibration_dir=CALIBRATION_ROOT / 'robots/lekiwi', cameras={}))
        self.wheels = list(self.robot.base_motors); arm = set(self.robot.arm_motors)
        bus = self.robot.bus; real = bus.sync_write

        def guarded(reg, values, *k, **kw):
            if set(values) & arm or reg not in ('Goal_Velocity', 'Torque_Enable'):
                raise RuntimeError(f'real_mobile_demo refuses {reg} on {sorted(values)}')
            return real(reg, values, *k, **kw)
        self.w = guarded; bus.write = bus.enable_torque = bus.disable_torque = None
        self.connected = False

    def connect(self):
        self.robot.bus.connect(); self.connected = True
        modes = self.robot.bus.sync_read('Operating_Mode', self.wheels)
        if any(int(v) != 1 for v in modes.values()):
            raise Stop(f'wheels not in velocity mode {modes}; this script never changes modes')

    def ticks(self):
        return {m: int(v) for m, v in self.robot.bus.sync_read('Present_Position', self.wheels).items()}

    def stop(self):
        try:
            self.w('Goal_Velocity', dict.fromkeys(self.wheels, 0), num_retry=5); time.sleep(.3)
        finally:
            self.w('Torque_Enable', dict.fromkeys(self.wheels, 0), num_retry=5)

    def segment(self, vx, vy, secs, wz=0.):
        cmd = {m: int(v) for m, v in self.robot._body_to_wheel_raw(vx, vy, wz).items()}
        p0 = self.ticks(); vel = []; aborted = False
        try:
            self.w('Torque_Enable', dict.fromkeys(self.wheels, 1)); t0 = time.monotonic()
            while time.monotonic() - t0 < secs:
                if msvcrt.kbhit():
                    msvcrt.getch(); aborted = True; break
                self.w('Goal_Velocity', cmd)
                vel.append({m: int(v) for m, v in self.robot.bus.sync_read('Present_Velocity', self.wheels).items()})
                time.sleep(.05)
            elapsed = time.monotonic() - t0
        finally:
            self.stop()
        p1 = self.ticks()
        return dict(wheel_cmd=cmd, elapsed_s=round(elapsed, 3), aborted=aborted,
                    delta_ticks={m: p1[m] - p0[m] for m in self.wheels}, present_velocity=vel)

    def close(self):
        if self.connected:
            try:
                self.stop()
            finally:
                self.robot.bus.disconnect(disable_torque=False); self.connected = False


def check_response(exp, obs_d):
    """exp: cube shift the commanded base motion should cause (robot frame); obs_d: measured shift."""
    n2 = float(exp @ exp)
    if n2 < .012 ** 2:                                  # too small to judge against ~2 mm detection noise
        return dict(along_ratio=None, perp_m=None, verdict='ok_small')
    along = float(obs_d @ exp) / n2                     # 1.0 = exactly as commanded
    perp = float(np.linalg.norm(obs_d - along * exp))
    verdict = 'ok'
    if along < -.3:
        verdict = 'REVERSED'
    elif along < .3 and float(np.linalg.norm(obs_d)) > .006:
        verdict = 'WRONG_AXIS'
    elif along < .3:
        verdict = 'NO_MOTION'
    elif along > 2.5 or perp > max(.015, .8 * np.sqrt(n2)):
        verdict = 'TOO_LARGE_OR_SIDEWAYS'
    return dict(along_ratio=round(along, 3), perp_m=round(perp, 4), verdict=verdict)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dry', action='store_true')
    ap.add_argument('--no-stack', action='store_true', help='stop after the approach')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = dict(start=time.strftime('%Y-%m-%d %H:%M:%S'), dry=args.dry, park=[PARK_X, PARK_Y], v=V, w=W, t_seg=T_SEG, segments=[])
    path = OUT / f'mobile_demo_{int(time.time())}.json'
    cam = LatestCam(FRONT); base = None
    try:
        for _ in range(10):
            cam.read()
        a_, b_, n = observe(cam)
        a, b = a_, b_; sep = float(np.linalg.norm(b - a))
        # source = the cube that needs the smaller base rotation to have the other one on its right
        src, tgt = (a, b) if abs(align_error(a, b)) <= abs(align_error(b, a)) else (b, a)
        log['initial'] = dict(source=src.round(4).tolist(), target=tgt.round(4).tolist(), sep=round(sep, 4), lock=n)
        print(f'[demo] source x={src[0]*1e3:.0f} y={src[1]*1e3:.0f} mm, target x={tgt[0]*1e3:.0f} y={tgt[1]*1e3:.0f} mm, spacing {sep*1e3:.0f} mm')
        if not SEP[0] <= sep <= SEP[1]:
            raise Stop(f'cube spacing {sep*1e3:.0f} mm: the stack needs {SEP[0]*1e3:.0f}-{SEP[1]*1e3:.0f} mm (the base cannot change it)')
        rem = src - np.array([PARK_X, PARK_Y]); th = align_error(src, tgt)
        th = th if needs_rotation(src, tgt) else 0.
        print(f'[demo] plan: rotate up to {th:+.0f} deg (only until the cubes fit), translate x={rem[0]*1e3:+.0f} y={rem[1]*1e3:+.0f} mm (+x forward, +y left, +rot CCW)')
        if np.linalg.norm(rem) > MAX_TOTAL_M or abs(th) > MAX_ROT:
            raise Stop('too far for this demo: bring the cubes closer')
        if args.dry:
            log['plan'] = dict(rotate_deg=round(th, 1), translate_m=rem.round(4).tolist(), executed=False); log['state'] = 'DRY'; return 0
        if input('Robot on the FLOOR, area clear, hand on the power switch. Type START_BASE_DEMO: ').strip() != 'START_BASE_DEMO':
            raise Stop('operator did not confirm; nothing sent')
        base = Base(); base.connect()
        travelled = rotated = 0.
        for k in range(MAX_SEG):
            rem = src - np.array([PARK_X, PARK_Y]); th = align_error(src, tgt)
            mid = (src + tgt) / 2; bearing = np.degrees(np.arctan2(mid[1], mid[0]))   # keep BOTH cubes in view
            if parked(src, tgt):
                break
            rot_needed = needs_rotation(src, tgt) and abs(th) > 5.
            if rot_needed and abs(bearing) < CENTER_DEG:
                wz = float(np.sign(th) * W); secs = min(T_SEG, abs(th) / W); vx = vy = 0.
                print(f'[demo] segment {k+1}: rotate {wz:+.0f} deg/s for {secs:.2f} s  (press any key to stop)')
            else:
                if rot_needed and abs(mid[1]) > .02:    # pair off-centre: strafe it back to the centre line first
                    rem = np.array([0., mid[1]])
                dist = float(np.linalg.norm(rem)); secs = min(T_SEG, dist / V); wz = 0.
                vx, vy = (V * rem / dist).tolist()
                print(f'[demo] segment {k+1}: v=({vx:+.3f},{vy:+.3f}) m/s for {secs:.2f} s  (press any key to stop)')
            seg = base.segment(vx, vy, secs, wz)
            el = seg['elapsed_s']; alpha = wz * el; d = np.array([vx, vy]) * el
            exp_s = rot(-alpha) @ (src - d) - src; exp_t = rot(-alpha) @ (tgt - d) - tgt
            time.sleep(.4)
            src2, tgt2, n = observe(cam, pred=(src + .5 * exp_s, tgt + .5 * exp_t))
            obs = src2 - src
            seg.update(cmd=dict(vx=vx, vy=vy, wz_degps=wz, secs=el), source_before=src.round(4).tolist(),
                       source_after=src2.round(4).tolist(), expected_shift=exp_s.round(4).tolist(), cube_shift=obs.round(4).tolist(),
                       target_shift=(tgt2 - tgt).round(4).tolist(), lock=n, **check_response(exp_s, obs))
            log['segments'].append(seg); travelled += float(np.linalg.norm(d)); rotated += abs(alpha)
            print(f"[demo]   source shift {obs[0]*1e3:+.1f},{obs[1]*1e3:+.1f} mm (expected {exp_s[0]*1e3:+.1f},{exp_s[1]*1e3:+.1f})"
                  f" -> {seg['verdict']} ratio {seg['along_ratio']}")
            src, tgt = src2, tgt2
            if seg['aborted']:
                raise Stop('operator key press')
            if seg['verdict'] not in ('ok', 'ok_small'):
                raise Stop(f"base response {seg['verdict']}: see the segment log")
            if travelled > MAX_TOTAL_M or rotated > MAX_ROT:
                raise Stop('travel limit')
        else:
            raise Stop(f'not parked after {MAX_SEG} segments')
        base.close(); base = None
        log['parked'] = dict(source=src.round(4).tolist(), target=tgt.round(4).tolist(), deploy_window=deploy_window_ok(src, tgt))
        print(f'[demo] PARKED: source x={src[0]*1e3:.0f} y={src[1]*1e3:.0f}, target x={tgt[0]*1e3:.0f} y={tgt[1]*1e3:.0f} mm')
        if not parked(src, tgt):
            raise Stop('parked, but the scene is outside the deploy lock window')
        log['state'] = 'APPROACH_DONE'
    except Stop as e:
        log['state'] = 'SAFE_STOP'; log['reason'] = str(e); print(f'[demo] SAFE_STOP: {e}')
    finally:
        if base is not None:
            base.close()
        cam.release()
        path.write_text(json.dumps(log, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)), encoding='utf-8'); print('[demo] log:', path)
    if log['state'] == 'APPROACH_DONE' and not args.no_stack:
        print('[demo] handing over to the unchanged P1-2 stack; it will ask for START_ACT_GC_SKILLS')
        return subprocess.call(STACK_CMD, cwd=CAP)
    return 0 if log['state'] in ('DRY', 'APPROACH_DONE') else 1


if __name__ == '__main__':
    raise SystemExit(main())
