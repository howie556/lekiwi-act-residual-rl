"""Windows read-only dual-arm, safety-register, and dual-camera preflight."""

from __future__ import annotations

import argparse
import json

import win_runtime  # noqa: F401
from win_cameras import default_camera_specs, probe_cameras
from win_identify_arms import identify
from win_runtime import HOME_REFERENCE


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", help="Front camera DirectShow PnP suffix, moniker, or index")
    parser.add_argument("--wrist", help="Wrist camera DirectShow PnP suffix, moniker, or index")
    parser.add_argument("--port", action="append", default=None, help="Optional COMx filter")
    args = parser.parse_args()

    serial = identify(args.port)
    report: dict = {"serial": serial, "motor_writes": 0, "blockers": []}
    if not serial["identified"]:
        report["blockers"].append("Two distinct controllers have not matched the saved calibrations")

    for ctrl in serial["controllers"]:
        if ctrl.get("voltage_faults"):
            report["blockers"].append(f"Voltage fault on {ctrl['port']}: {ctrl['voltage_faults']}")
        regs = ctrl.get("arm_registers", {})
        trq = regs.get("Torque_Enable", {})
        if any(trq.values()):
            report["blockers"].append(f"Torque must be disabled on {ctrl['port']}: {trq}")

    followers = serial["matches"]["follower"]
    if len(followers) == 1 and followers[0]["kind"] == "lekiwi":
        follower = next(bus for bus in serial["controllers"] if bus["port"] == followers[0]["port"])
        counts = follower["arm_registers"]["Present_Position"]
        if HOME_REFERENCE.is_file():
            home = json.loads(HOME_REFERENCE.read_text(encoding="utf-8"))["encoders"]
            report["lekiwi_home_reading"] = {
                "reference": str(HOME_REFERENCE),
                "axis_delta_counts": {axis: counts[axis.removeprefix("arm_")] - target for axis, target in home.items()},
                "motion_authorized": False,
            }
        # Check gripper safety registers
        regs = follower["arm_registers"]
        for reg, limit in (("Max_Torque_Limit", 500), ("Protection_Current", 250), ("Overload_Torque", 25)):
            val = regs[reg]["gripper"]
            if not 0 < val <= limit:
                report["blockers"].append(f"Follower gripper {reg}={val} outside safety limit <= {limit}")

    try:
        if args.front and args.wrist:
            front_spec, wrist_spec = args.front, args.wrist
        else:
            front_spec, wrist_spec = default_camera_specs()
        report["camera_paths"] = {"front": front_spec, "wrist": wrist_spec}
        report["camera_readout"] = probe_cameras((front_spec, wrist_spec))
    except Exception as error:
        report["blockers"].append(f"Dual-camera check failed: {error}")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return int(bool(report["blockers"]))


if __name__ == "__main__":
    raise SystemExit(main())
