"""READ-ONLY: print the follower arm joint angles (deg) next to the start pose of today's successful trials.
Every bus write is disabled; torque is never touched. Use it to put the arm back in the known-good start pose by hand."""
import sys as _sys; from pathlib import Path as _P; _sys.path[:0] = [str(_P(__file__).resolve().parents[1] / 'capture'), str(_P(__file__).resolve().parents[1])]
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
setup_sys_path()
import sys
import win_runtime  # noqa: F401,E402
from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig  # noqa: E402
from win_deploy_policy import CALIBRATION_ROOT  # noqa: E402

GOOD = dict(shoulder_pan=26.4, shoulder_lift=-86.4, elbow_flex=96.6, wrist_flex=72.8, wrist_roll=-29.5, gripper=29.8)  # P1-3 start
r = LeKiwi(LeKiwiConfig(port='COM3', id='my_lekiwi_ext_20261215', calibration_dir=CALIBRATION_ROOT / 'robots/lekiwi', cameras={}))
b = r.bus
for name in ('write', 'sync_write', 'enable_torque', 'disable_torque'):
    setattr(b, name, None)
b.connect()
try:
    tq = b.sync_read('Torque_Enable', list(r.arm_motors), normalize=False)
    q = b.sync_read('Present_Position', list(r.arm_motors))
finally:
    b.disconnect(disable_torque=False)
print('torque', dict(tq))
for m in r.arm_motors:
    j = m.replace('arm_', '')
    print(f'{j:14s} now {q[m]:7.1f}   good start {GOOD[j]:7.1f}   diff {q[m]-GOOD[j]:+7.1f}')
