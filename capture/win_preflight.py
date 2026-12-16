"""Read-only Windows SO-101 / LeKiwi controller and dual-camera preflight."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import win_runtime  # noqa: F401  (configures sys.path before lerobot/serial imports)
from serial.tools import list_ports

from win_cameras import probe_cameras
from win_runtime import CALIBRATION_ROOT


CH343_VID_PID = (0x1A86, 0x55D3)


def discover_serial_ports(ports: Iterable[str] | None = None) -> list[dict]:
    """Enumerate Windows COM ports, prioritizing CH343 (1A86:55D3) controllers."""
    available = list(list_ports.comports())
    if ports:
        wanted = {str(p).upper() for p in ports}
        matched = []
        for item in available:
            if item.device.upper() in wanted or (item.serial_number and item.serial_number.upper() in wanted):
                matched.append(item)
        found_ports = {item.device.upper() for item in matched}
        found_serials = {item.serial_number.upper() for item in matched if item.serial_number}
        for w in wanted:
            if w not in found_ports and w not in found_serials:
                matched.append(type("MissingPort", (), dict(device=w, serial_number=None, location=None, vid=None, pid=None, description="MISSING"))())
        selected = matched
    else:
        selected = [p for p in available if (p.vid, p.pid) == CH343_VID_PID]
        if not selected:
            selected = available
    return [
        dict(
            port=item.device,
            serial=getattr(item, "serial_number", None),
            location=getattr(item, "location", None),
            vid=getattr(item, "vid", None),
            pid=getattr(item, "pid", None),
            description=getattr(item, "description", ""),
        )
        for item in sorted(selected, key=lambda x: str(x.device))
    ]


def probe_bus(port: str, usb_serial: str | None = None) -> dict:
    """Connect read-only to one Feetech STS3215 bus on Windows COMx and compare calibrations."""
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    arm = SO101Follower(SO101FollowerConfig(port=str(port), id="my_follower_arm", calibration_dir=CALIBRATION_ROOT / "robots/so_follower"))
    bus = arm.bus

    def forbid_write(*_args, **_kwargs):
        raise RuntimeError("Read-only check forbids register writes")

    bus.sync_write = bus.write = bus.enable_torque = bus.disable_torque = forbid_write
    try:
        bus.connect()
        registers = {
            name: bus.sync_read(name, normalize=False)
            for name in (
                "Present_Position",
                "Torque_Enable",
                "Operating_Mode",
                "Present_Velocity",
                "Present_Voltage",
                "Max_Voltage_Limit",
                "Max_Torque_Limit",
                "Protection_Current",
                "Overload_Torque",
            )
        }
        actual = bus.read_calibration()
        voltage_faults = {
            name: dict(present_v=registers["Present_Voltage"][name] / 10.0, max_v=registers["Max_Voltage_Limit"][name] / 10.0)
            for name in registers["Present_Position"]
            if registers["Present_Voltage"][name] > registers["Max_Voltage_Limit"][name]
        }
        cal_paths = list(
            dict.fromkeys(
                [
                    *sorted((CALIBRATION_ROOT / "robots/so_follower").glob("*.json")),
                    *sorted((CALIBRATION_ROOT / "teleoperators/so_leader").glob("*.json")),
                    *sorted((CALIBRATION_ROOT / "robots/lekiwi").glob("*.json")),
                ]
            )
        )
        candidates = {}
        for path in cal_paths:
            if not path.is_file():
                continue
            content = path.read_bytes()
            cal = json.loads(content)
            matches = []
            for name, motor in actual.items():
                saved = cal.get(name, cal.get(f"arm_{name}", {}))
                if all(saved.get(key) == getattr(motor, key) for key in ("id", "range_min", "range_max", "homing_offset")):
                    matches.append(name)
            candidates[str(path)] = dict(matching_joints=matches, sha256=hashlib.sha256(content).hexdigest())
        extra_ids = {str(motor_id): bus.ping(motor_id) for motor_id in (7, 8, 9)}
        return dict(
            port=str(port),
            usb_serial=usb_serial,
            motor_writes=0,
            arm_registers=registers,
            voltage_faults=voltage_faults,
            extra_ids=extra_ids,
            calibration_comparison=candidates,
        )
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", nargs=2, metavar=("FRONT", "WRIST"))
    parser.add_argument("--port", action="append", default=[])
    args = parser.parse_args()
    report: dict = {}
    if args.cameras:
        report.update(probe_cameras((args.cameras[0], args.cameras[1])))
    ports = discover_serial_ports(args.port or None)
    report["controllers"] = []
    failed = False
    for info in ports:
        if info["description"] == "MISSING":
            failed = True
            report["controllers"].append(dict(port=info["port"], error="Expected COM port not found", motor_writes=0))
            continue
        try:
            res = probe_bus(info["port"], usb_serial=info["serial"])
            if res.get("voltage_faults"):
                failed = True
            report["controllers"].append(res)
        except Exception as error:
            failed = True
            report["controllers"].append(dict(port=info["port"], usb_serial=info["serial"], error=str(error), motor_writes=0))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
