"""Identify SO-101 leader and LeKiwi/SO-101 follower on Windows COM ports by read-only calibration match."""

from __future__ import annotations

import json
from pathlib import Path

import win_runtime  # noqa: F401
from win_preflight import discover_serial_ports, probe_bus


def identify(ports: list[str] | None = None) -> dict:
    discovered = discover_serial_ports(ports)
    controller_checks = []
    matches = {"leader": [], "follower": []}
    for info in discovered:
        port = info["port"]
        if info["description"] == "MISSING":
            controller_checks.append(dict(port=port, error="Expected COM port missing", motor_writes=0))
            continue
        try:
            report = probe_bus(port, usb_serial=info["serial"])
        except Exception as error:
            controller_checks.append(dict(port=port, usb_serial=info["serial"], error=str(error), motor_writes=0))
            continue
        controller_checks.append(report)
        fingerprints = {
            Path(path).stem
            for path, comp in report["calibration_comparison"].items()
            if len(comp["matching_joints"]) == 6
        }
        extra_ids = [key for key, model in report["extra_ids"].items() if model is not None]
        leader_cals = {s for s in fingerprints if s == "my_leader_arm" or s.startswith("my_leader_arm_")}
        lekiwi_cals = {s for s in fingerprints if s == "my_lekiwi" or s.startswith("my_lekiwi_")}
        if len(leader_cals) == 1 and fingerprints == leader_cals and not extra_ids:
            matches["leader"].append(
                dict(port=port, usb_serial=info["serial"], calibration=next(iter(leader_cals)))
            )
        elif fingerprints == {"my_follower_arm"} and not extra_ids:
            matches["follower"].append(
                dict(port=port, usb_serial=info["serial"], calibration="my_follower_arm", kind="standalone")
            )
        elif len(lekiwi_cals) == 1 and fingerprints == lekiwi_cals and len(extra_ids) == 3:
            matches["follower"].append(
                dict(port=port, usb_serial=info["serial"], calibration=next(iter(lekiwi_cals)), kind="lekiwi")
            )
    unique_ports = {item["port"].upper() for candidates in matches.values() for item in candidates}
    ready = len(unique_ports) == 2 and all(len(candidates) == 1 for candidates in matches.values())
    return dict(identified=ready, matches=matches, controllers=controller_checks)


def main() -> int:
    result = identify()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["identified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
