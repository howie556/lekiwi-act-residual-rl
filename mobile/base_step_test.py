"""LeKiwi chassis single-step test (Phase 4). DRY RUN BY DEFAULT.

STATUS 2026-12-18: written unattended; only the dry-run path has been executed. The --execute path has NEVER run on the
robot. It may only be run with the operator on site, wheels OFF THE GROUND first, hand on the power switch / E-stop.

What it does with --execute (one call = one short command):
  * existing driver only: lerobot LeKiwi bus + LeKiwi._body_to_wheel_raw (the formulas, not this script, decide signs);
  * refuses unless the 3 wheels already report Operating_Mode = 1 (velocity) - it never calls configure() and never
    writes Operating_Mode, PID or limit registers; arm motors are never written;
  * caps |x|,|y| <= 0.03 m/s, |theta| <= 10 deg/s, duration <= 1.0 s;
  * typed token required: WHEELS_OFF_GROUND (first tests) or FLOOR_TEST (only after the off-ground direction check);
  * Torque_Enable=1 on the 3 wheels only, Goal_Velocity at 20 Hz, then Goal_Velocity=0 (5 retries) and Torque_Enable=0
    on the wheels in `finally` (also on Ctrl+C / exception);
  * logs wheel Present_Position before/after and the per-wheel tick deltas to a JSON file.
RESIDUAL RISK (not solved by this script): STS3215 wheels in velocity mode keep the last Goal_Velocity if the Windows
process dies or the USB link drops before `finally` runs (no independent watchdog on the Windows-direct setup). Keep the
duration short and the operator at the power switch.

usage:
  python base_step_test.py --x 0.02                      (dry run: prints the wheel commands, opens no port)
  python base_step_test.py --x 0.02 --seconds 0.5 --execute --allow-motor-write   (on site only)
"""
import sys as _sys; from pathlib import Path as _P; _sys.path[:0] = [str(_P(__file__).resolve().parents[1] / 'capture'), str(_P(__file__).resolve().parents[1])]
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
setup_sys_path()
import argparse
import json
import sys
import time
from pathlib import Path

import win_runtime  # noqa: F401,E402
from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig  # noqa: E402

V_CAP, W_CAP, T_CAP = .03, 10., 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--x', type=float, default=0.); ap.add_argument('--y', type=float, default=0.)
    ap.add_argument('--theta', type=float, default=0., help='deg/s')
    ap.add_argument('--seconds', type=float, default=.5)
    ap.add_argument('--port', default='COM3'); ap.add_argument('--id', default='my_lekiwi_ext_20261215')
    ap.add_argument('--execute', action='store_true'); ap.add_argument('--allow-motor-write', action='store_true')
    ap.add_argument('--out', type=Path, default=WS('base_tests'))
    a = ap.parse_args()
    if abs(a.x) > V_CAP or abs(a.y) > V_CAP or abs(a.theta) > W_CAP or not 0 < a.seconds <= T_CAP:
        raise SystemExit(f'refused: caps |x|,|y|<={V_CAP} m/s, |theta|<={W_CAP} deg/s, 0<seconds<={T_CAP}')
    from win_deploy_policy import CALIBRATION_ROOT
    robot = LeKiwi(LeKiwiConfig(port=a.port, id=a.id, calibration_dir=CALIBRATION_ROOT / 'robots/lekiwi', cameras={}))
    wheels = list(robot.base_motors)
    cmd = {m: int(v) for m, v in robot._body_to_wheel_raw(a.x, a.y, a.theta).items()}
    plan = dict(body_cmd=dict(x=a.x, y=a.y, theta_degps=a.theta, seconds=a.seconds), wheel_goal_velocity_raw=cmd,
                note='signs come from the lerobot driver; real chassis direction NOT verified')
    if not a.execute:
        print(json.dumps(dict(dry_run=True, **plan), indent=1)); return
    if not a.allow_motor_write:
        raise SystemExit('refused: --execute needs --allow-motor-write')
    tok = input('Wheels off the ground (first test) -> type WHEELS_OFF_GROUND; verified floor test -> FLOOR_TEST: ').strip()
    if tok not in ('WHEELS_OFF_GROUND', 'FLOOR_TEST'):
        raise SystemExit('not confirmed; nothing sent')
    arm_names = set(robot.arm_motors)
    real_sync_write = robot.bus.sync_write

    def guarded_sync_write(reg, values, *k, **kw):
        if set(values) & arm_names or reg not in ('Goal_Velocity', 'Torque_Enable'):
            raise RuntimeError(f'base_step_test refuses {reg} on {sorted(values)}')
        return real_sync_write(reg, values, *k, **kw)
    robot.bus.sync_write = guarded_sync_write
    robot.bus.write = robot.bus.enable_torque = robot.bus.disable_torque = None   # not used here
    log = dict(token=tok, **plan); a.out.mkdir(parents=True, exist_ok=True)
    robot.bus.connect()
    try:
        modes = robot.bus.sync_read('Operating_Mode', wheels)
        if any(int(v) != 1 for v in modes.values()):
            raise SystemExit(f'refused: wheels not in velocity mode {modes} (this script never changes modes)')
        p0 = {m: int(v) for m, v in robot.bus.sync_read('Present_Position', wheels).items()}
        guarded_sync_write('Torque_Enable', dict.fromkeys(wheels, 1))
        t0 = time.monotonic(); samples = []
        while time.monotonic() - t0 < a.seconds:
            guarded_sync_write('Goal_Velocity', cmd)
            samples.append({m: int(v) for m, v in robot.bus.sync_read('Present_Velocity', wheels).items()})
            time.sleep(.05)
    finally:
        try:
            guarded_sync_write('Goal_Velocity', dict.fromkeys(wheels, 0), num_retry=5)
            time.sleep(.3)
        finally:
            guarded_sync_write('Torque_Enable', dict.fromkeys(wheels, 0), num_retry=5)
            p1 = {m: int(v) for m, v in robot.bus.sync_read('Present_Position', wheels).items()}
            robot.bus.disconnect(disable_torque=False)
    log.update(present_position_before=p0, present_position_after=p1, delta_ticks={m: p1[m] - p0[m] for m in wheels},
               present_velocity_samples=samples)
    f = a.out/f'base_step_{int(time.time())}.json'; f.write_text(json.dumps(log, indent=1), encoding='utf-8')
    print(json.dumps({k: log[k] for k in ('body_cmd', 'wheel_goal_velocity_raw', 'delta_ticks')}, indent=1)); print('log:', f)


if __name__ == '__main__':
    main()
