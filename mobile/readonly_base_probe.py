"""READ-ONLY LeKiwi chassis probe (Phase 4, 2026-12-18). Never writes a register.

1. Opens the follower bus (COM3 by default) through the existing lerobot LeKiwi driver with every write method replaced
   by a function that raises, then reads the wheel motors' registers (Operating_Mode, Torque_Enable, positions,
   velocities, voltage, temperature) twice, 0.5 s apart.
2. Prints what the EXISTING driver (lerobot LeKiwi._body_to_wheel_raw) would send to each wheel for small body
   velocities. These are the driver's formulas, NOT a verified direction on this robot: which way the chassis really
   moves for +x / +y / +theta must be checked on site with the wheels off the ground (RETURN_TEST_CHECKLIST.md, step 6).

usage (PowerShell, from any folder):
  python -B mobile/readonly_base_probe.py
  add --no-serial to print only the kinematics table.
"""
import sys as _sys; from pathlib import Path as _P; _sys.path[:0] = [str(_P(__file__).resolve().parents[1] / 'capture'), str(_P(__file__).resolve().parents[1])]
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
setup_sys_path()
import argparse
import json
import sys
import time

import win_runtime  # noqa: F401,E402  (deps overlay / sys.path, as the deploy loop)
from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig  # noqa: E402

REGS = ('Operating_Mode', 'Torque_Enable', 'Present_Position', 'Present_Velocity', 'Present_Voltage', 'Present_Temperature')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', default='COM3'); ap.add_argument('--id', default='my_lekiwi_ext_20261215')
    ap.add_argument('--no-serial', action='store_true')
    a = ap.parse_args()
    from win_deploy_policy import CALIBRATION_ROOT
    robot = LeKiwi(LeKiwiConfig(port=a.port, id=a.id, calibration_dir=CALIBRATION_ROOT / 'robots/lekiwi', cameras={}))

    def forbid(*_a, **_k):
        raise RuntimeError('readonly_base_probe forbids register writes')
    robot.bus.sync_write = robot.bus.write = robot.bus.enable_torque = robot.bus.disable_torque = forbid

    out = dict(motor_writes=0, base_motors={m: robot.bus.motors[m].id for m in robot.base_motors})
    cases = {'x +0.02 m/s': (0.02, 0, 0), 'y +0.02 m/s': (0, 0.02, 0), 'theta +5 deg/s': (0, 0, 5.)}
    out['driver_wheel_commands_UNVERIFIED_DIRECTION'] = {k: {m: int(v) for m, v in robot._body_to_wheel_raw(*c).items()} for k, c in cases.items()}
    if not a.no_serial:
        robot.bus.connect()
        try:
            reads = []
            for _ in range(2):
                reads.append({r: {m: int(v) for m, v in robot.bus.sync_read(r, robot.base_motors).items()} for r in REGS})
                time.sleep(.5)
            out['wheel_registers'] = reads
            out['wheels_stationary'] = all(abs(reads[0]['Present_Position'][m] - reads[1]['Present_Position'][m]) <= 2 for m in robot.base_motors)
            out['velocity_mode'] = {m: reads[0]['Operating_Mode'][m] == 1 for m in robot.base_motors}
        finally:
            robot.bus.disconnect(disable_torque=False)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
