"""Move the follower arm SLOWLY to the start pose of today's successful real trials, then release torque.

MOTOR MOTION: operator on site, area clear, hand on the power switch. Requested by the operator on 2026-12-18.
  * typed token GO_START before torque is enabled;
  * arm motors only: Goal_Position / Torque_Enable on the 6 arm joints; the wheels are never written;
  * Goal_Position is first set to the measured pose, so enabling torque does not jump;
  * joint-space ramp at <= 15 deg/s (gripper <= 20 %/s), 30 Hz;
  * stops if a joint lags its command by > 15 deg (blocked / collision) or any key is pressed: the arm then HOLDS
    where it is; press Enter to release torque (it sags under gravity - keep a hand under it);
  * refuses if a joint is > 120 deg from the start pose (move it closer by hand first);
  * at the end torque is released (the deploy requires torque 0 at start) and the final pose is printed.
RESIDUAL RISK: no independent watchdog on Windows-direct; if this process dies with torque on, the arm keeps its last
goal. Power switch = emergency stop.

usage:  python arm_go_start.py --dry   (reads the pose, prints the plan, no writes)
        python arm_go_start.py         (on site)
"""
import sys as _sys; from pathlib import Path as _P; _sys.path[:0] = [str(_P(__file__).resolve().parents[1] / 'capture'), str(_P(__file__).resolve().parents[1])]
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
setup_sys_path()
import argparse
import msvcrt
import sys
import time

import numpy as np

import win_runtime  # noqa: F401,E402
from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig  # noqa: E402
from win_deploy_policy import CALIBRATION_ROOT  # noqa: E402

START = dict(shoulder_pan=26.4, shoulder_lift=-86.4, elbow_flex=96.6, wrist_flex=72.8, wrist_roll=-29.5, gripper=29.8)  # P1-3 t=0
JOINT_SPEED, GRIP_SPEED, HZ, LAG_MAX, FAR_MAX = 15., 20., 30, 15., 120.


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dry', action='store_true'); a = ap.parse_args()
    r = LeKiwi(LeKiwiConfig(port='COM3', id='my_lekiwi_ext_20261215', calibration_dir=CALIBRATION_ROOT / 'robots/lekiwi', cameras={}))
    b = r.bus; arm = list(r.arm_motors); wheels = set(r.base_motors); real = b.sync_write

    def w(reg, values, **kw):
        if set(values) & wheels or reg not in ('Goal_Position', 'Torque_Enable'):
            raise RuntimeError(f'arm_go_start refuses {reg} on {sorted(values)}')
        if a.dry:
            raise RuntimeError('dry run: no writes')
        return real(reg, values, **kw)
    b.sync_write = b.write = b.enable_torque = b.disable_torque = None
    goal = np.array([START[m.replace('arm_', '')] for m in arm])
    b.connect(); armed = False
    try:
        tq = b.sync_read('Torque_Enable', arm, normalize=False)
        q0 = np.array([b.sync_read('Present_Position', arm)[m] for m in arm], float)
        d = goal - q0
        speed = np.array([GRIP_SPEED if m == 'arm_gripper' else JOINT_SPEED for m in arm])
        T = float(np.max(np.abs(d) / speed))
        for m, x, g in zip(arm, q0, goal):
            print(f'{m.replace("arm_", ""):14s} now {x:7.1f} -> {g:7.1f}  ({g - x:+6.1f})')
        print(f'torque {dict(tq)}; ramp {T:.1f} s')
        if np.max(np.abs(d[:5])) > FAR_MAX:
            raise SystemExit(f'refused: a joint is > {FAR_MAX} deg from the start pose; move the arm closer by hand first')
        if a.dry:
            print('dry run: nothing written'); return
        if T < .2:
            print('already at the start pose'); return
        if input('Area clear, hand on the power switch. Type GO_START: ').strip() != 'GO_START':
            raise SystemExit('not confirmed; nothing written')
        w('Goal_Position', {m: float(x) for m, x in zip(arm, q0)})
        w('Torque_Enable', dict.fromkeys(arm, 1)); armed = True
        t0 = time.monotonic(); stop = None
        while True:
            s = min(1., (time.monotonic() - t0) / T); s = s * s * (3 - 2 * s)        # smooth start / stop
            cmd = q0 + s * d
            w('Goal_Position', {m: float(x) for m, x in zip(arm, cmd)})
            q = np.array([b.sync_read('Present_Position', arm)[m] for m in arm], float)
            lag = np.abs(q - cmd)[:5]
            if msvcrt.kbhit():
                msvcrt.getch(); stop = 'key press'
            elif np.max(lag) > LAG_MAX:
                stop = f'joint {arm[int(np.argmax(lag))]} lags {np.max(lag):.0f} deg (blocked?)'
            if stop:
                w('Goal_Position', {m: float(x) for m, x in zip(arm, q)})
                input(f'STOPPED ({stop}); holding. Hand under the arm, then press Enter to release torque: ')
                break
            if s >= 1. and np.max(lag) < 3.:
                time.sleep(.3); break
            if time.monotonic() - t0 > T + 3.:
                break
            time.sleep(1. / HZ)
    finally:
        if armed:
            w('Torque_Enable', dict.fromkeys(arm, 0), num_retry=5)
        q = np.array([b.sync_read('Present_Position', arm)[m] for m in arm], float)
        b.disconnect(disable_torque=False)
    print('final pose after torque release (diff to start):')
    for m, x, g in zip(arm, q, goal):
        print(f'{m.replace("arm_", ""):14s} {x:7.1f}  ({x - g:+6.1f})')


if __name__ == '__main__':
    main()
