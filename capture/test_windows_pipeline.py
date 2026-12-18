"""Offline & Mock verification suite for Windows SO-101/LeKiwi teleop capture and export."""
from __future__ import annotations
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402


from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
from queue import Queue
import sys
import tempfile
from threading import Condition, Event
from types import SimpleNamespace
import zipfile

import numpy as np

import win_runtime  # noqa: F401
from win_export_dataset import JOINTS, export_successes, pack_session, read_episode
from win_record_episode import (
    FPS,
    SHAPE,
    StdinReader,
    camera_frames,
    capture,
    check_wheels,
    compute_alignment_status,
    safe_sync_read,
    safe_sync_write,
    targets,
    verify_arm,
    write_episode,
)
from win_runtime import CALIBRATION_ROOT, session_lock


class MockMotorCal:
    def __init__(self, id, drive_mode, homing_offset, range_min, range_max):
        self.id = id
        self.drive_mode = drive_mode
        self.homing_offset = homing_offset
        self.range_min = range_min
        self.range_max = range_max


def load_cal_objects(path: Path) -> dict[str, MockMotorCal]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: MockMotorCal(**v) for k, v in raw.items()}


class MockBus:
    def __init__(self, port: str, cal: dict[str, MockMotorCal], *, wheels: list[str] | None = None, voltage_fault: bool = False):
        self.port = port
        self.cal = cal
        self.wheels = wheels or []
        self.is_connected = False
        self.is_calibrated = True
        self.torque = {k: 0 for k in cal}
        self.mode = {k: (1 if k in self.wheels else 0) for k in cal}
        self.pos = {k: int((m.range_min + m.range_max) // 2) for k, m in cal.items()}
        self.vel = {k: 0 for k in cal}
        self.voltage_fault = voltage_fault
        self.writes: list[tuple[str, dict]] = []

    def connect(self):
        self.is_connected = True

    def disconnect(self, disable_torque: bool = True):
        if disable_torque:
            for k in self.torque:
                self.torque[k] = 0
        self.is_connected = False

    def ping(self, motor_id: int):
        if self.wheels and motor_id in (7, 8, 9):
            return 777
        return None

    def sync_read(self, reg: str, names=None, normalize: bool = False, num_retry: int = 0):
        keys = list(self.cal) if names is None else list(names)
        if reg == "Present_Position":
            return {k: self.pos[k] for k in keys}
        if reg == "Torque_Enable":
            return {k: self.torque[k] for k in keys}
        if reg == "Operating_Mode":
            return {k: self.mode[k] for k in keys}
        if reg == "Present_Velocity":
            return {k: self.vel[k] for k in keys}
        if reg == "Present_Voltage":
            return {k: (126 if self.voltage_fault else 55) for k in keys}
        if reg == "Max_Voltage_Limit":
            return {k: (80 if self.voltage_fault else 140) for k in keys}
        raise KeyError(reg)

    def sync_write(self, reg: str, values: dict, normalize: bool = False):
        self.writes.append((reg, dict(values)))
        if reg == "Torque_Enable":
            for k, v in values.items():
                self.torque[k] = int(v)
        elif reg == "Goal_Position":
            for k, v in values.items():
                self.pos[k] = int(v)


class MockCamera:
    def __init__(self, spec, width=640, height=480, fps=30):
        self.idx = 0
        self.spec = spec

    def read(self):
        from time import sleep

        sleep(0.015)
        self.idx += 1
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        x = (self.idx * 8) % 560
        img[180:260, x : x + 60] = (40, 180, 220) if "front" in str(self.spec) else (220, 140, 40)
        return True, img

    def release(self):
        pass


class ScriptedStdin:
    def __init__(self, lines: list[tuple[float, str]]):
        self.lines: Queue[str | None] = Queue()
        from threading import Thread
        from time import sleep

        def feed():
            for delay, text in lines:
                sleep(delay)
                self.lines.put(text)

        Thread(target=feed, daemon=True).start()

    def poll(self, timeout: float = 0.0):
        from queue import Empty

        try:
            item = self.lines.get(timeout=timeout) if timeout > 0 else self.lines.get_nowait()
            return True, item
        except Empty:
            return False, None


def test_safety_guards():
    f_cal = load_cal_objects(CALIBRATION_ROOT / "robots/lekiwi/my_lekiwi.json")
    l_cal = load_cal_objects(CALIBRATION_ROOT / "teleoperators/so_leader/my_leader_arm_5B79014681.json")
    names = [f"arm_{j}" for j in JOINTS]
    f_lim = np.array([(f_cal[n].range_min, f_cal[n].range_max) for n in names])
    l_lim = np.array([(l_cal[j].range_min, l_cal[j].range_max) for j in JOINTS])
    mid_f = np.rint(f_lim.mean(axis=1)).astype(np.int64)
    mid_l = np.rint(l_lim.mean(axis=1)).astype(np.int64)

    # 1. Step speed clamp preserves configured ceiling (20 deg/s and 120 deg/s normal)
    cmd_slow = targets(mid_l + np.array([600, 0, 0, 0, 0, 0]), l_lim, f_lim, mid_f, mid_f, max_deg_s=20.0)
    assert 0 < cmd_slow[0] - mid_f[0] <= int(20 / FPS / (360 / 4095))
    cmd = targets(mid_l + np.array([600, 0, 0, 0, 0, 0]), l_lim, f_lim, mid_f, mid_f, max_deg_s=120.0)
    assert int(20 / FPS / (360 / 4095)) < cmd[0] - mid_f[0] <= int(120 / FPS / (360 / 4095))

    # 2. Out-of-range follower rejection
    try:
        bad_f = mid_f.copy()
        bad_f[0] = f_lim[0, 1] + 5
        targets(mid_l, l_lim, f_lim, bad_f, mid_f)
        raise AssertionError("Should have rejected out-of-range follower")
    except RuntimeError as e:
        assert "outside calibrated limits" in str(e)

    # 3. 8-degree tracking error guard
    try:
        lag_f = mid_f.copy()
        lag_f[0] -= 150
        targets(mid_l, l_lim, f_lim, lag_f, mid_f)
        raise AssertionError("Should have tripped 8-deg tracking guard")
    except RuntimeError as e:
        assert "exceeds 8 degrees" in str(e)

    # 4. Wheel velocity / torque guard (allows 1-LSB +/-50 idle flicker only if position holds)
    f_bus = MockBus("COM_F", f_cal, wheels=["base_left_wheel", "base_back_wheel", "base_right_wheel"])
    f_bus.connect()
    f_bus.vel["base_left_wheel"] = 100
    try:
        check_wheels(f_bus, ["base_left_wheel", "base_back_wheel", "base_right_wheel"])
        raise AssertionError("Should have rejected nonzero wheel velocity > 50")
    except RuntimeError as e:
        assert "stationary" in str(e)

    # 5. Voltage fault guard
    l_bus = MockBus("COM_L", l_cal, voltage_fault=True)
    l_bus.connect()
    try:
        verify_arm(SimpleNamespace(bus=l_bus, calibration=l_cal), JOINTS, [])
        raise AssertionError("Should have rejected overvoltage")
    except RuntimeError as e:
        assert "Voltage limit exceeded" in str(e)

    # 6. Live alignment status & directional hint check
    rows_bad, ready_bad = compute_alignment_status(
        mid_l - np.array([200, 0, 0, 0, 0, 0]), l_lim, mid_f, f_lim
    )
    assert not ready_bad and not rows_bad[0]["passed"] and "+" in rows_bad[0]["hint"]
    rows_ok, ready_ok = compute_alignment_status(mid_l, l_lim, mid_f, f_lim)
    assert ready_ok and all(r["passed"] for r in rows_ok)

    # 7. safe_sync_read transient recovery vs safe_sync_write single-shot (no blind retry)
    orig_sr = f_bus.sync_read
    calls = {"n": 0}
    def flaky_sr(reg, names=None, normalize=False, num_retry=0):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("[TxRxResult] Incorrect status packet!")
        return orig_sr(reg, names, normalize=normalize, num_retry=num_retry)
    f_bus.sync_read = flaky_sr
    res = safe_sync_read(f_bus, "Torque_Enable", ["arm_shoulder_pan"], retries=3)
    assert res == {"arm_shoulder_pan": 0} and calls["n"] == 2
    f_bus.sync_read = orig_sr
    before_w = len(f_bus.writes)
    safe_sync_write(f_bus, "Goal_Position", {"arm_shoulder_pan": 2000})
    assert len(f_bus.writes) == before_w + 1


def test_start_retry_when_misaligned():
    f_cal = load_cal_objects(CALIBRATION_ROOT / "robots/lekiwi/my_lekiwi.json")
    l_cal = load_cal_objects(CALIBRATION_ROOT / "teleoperators/so_leader/my_leader_arm_5B79014681.json")
    names = [f"arm_{j}" for j in JOINTS]
    wheels = ["base_left_wheel", "base_back_wheel", "base_right_wheel"]
    f_bus = MockBus("COM_F", f_cal, wheels=wheels)
    l_bus = MockBus("COM_L", l_cal)
    f_bus.connect(); l_bus.connect()
    f_bus.pos["arm_gripper"] = int((f_cal["arm_gripper"].range_min + f_cal["arm_gripper"].range_max) // 2)
    l_bus.pos["gripper"] = int((l_cal["gripper"].range_min + l_cal["gripper"].range_max) // 2)
    # Misalign pan by 200 counts (>5 deg)
    l_bus.pos["shoulder_pan"] -= 200

    follower = SimpleNamespace(bus=f_bus, calibration=f_cal)
    leader = SimpleNamespace(bus=l_bus, calibration=l_cal)
    latest, changed, stop = {}, Condition(), Event()
    args = SimpleNamespace(phase="pilot", task="Pick up the cube and hold it.", scene="retry_test", seconds=5)

    from threading import Thread
    from time import sleep
    stdin_mock = ScriptedStdin([(0.08, "START\n")])
    def align_later():
        sleep(0.25)
        assert all(f_bus.torque[n] == 0 for n in names), "Torque must remain 0 after rejected START"
        l_bus.pos["shoulder_pan"] += 200
        stdin_mock.lines.put("start\n")
        sleep(0.35)
        # Uppercase F should save as failure AND keep torque enabled for next episode!
        stdin_mock.lines.put("F\n")
        sleep(0.15)
        assert all(f_bus.torque[n] == 1 for n in names), "Torque must remain enabled between episodes"
        stdin_mock.lines.put("N\n")
        sleep(0.35)
        stdin_mock.lines.put("S\n")
        sleep(0.12)
        stdin_mock.lines.put("Q\n")
        sleep(0.08)
        assert all(f_bus.torque[n] == 1 for n in names), "Torque must stay enabled until operator confirms park"
        stdin_mock.lines.put("\n")
    Thread(target=align_later, daemon=True).start()

    saved = []
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))
        stack.callback(stop.set)
        jobs = [pool.submit(camera_frames, f"mock_{v}", v, latest, changed, stop, MockCamera) for v in ("front", "wrist")]
        rows, _, outcome, failure = capture(
            args, follower, leader, names, wheels, latest, changed, jobs, preview=None, stdin_reader=stdin_mock,
            on_episode_complete=lambda r, p, o, f, c: saved.append((len(r), o, c)),
        )
    assert outcome == "done" and not rows and saved[0][1] == "failure" and saved[1][1] == "success", (outcome, saved, failure)
    assert saved[1][2] == {"success": 1, "failure": 1, "redo": 0}, saved
    assert all(f_bus.torque[n] == 0 for n in names)


def test_mock_session_and_export():
    f_cal = load_cal_objects(CALIBRATION_ROOT / "robots/lekiwi/my_lekiwi.json")
    l_cal = load_cal_objects(CALIBRATION_ROOT / "teleoperators/so_leader/my_leader_arm_5B79014681.json")
    names = [f"arm_{j}" for j in JOINTS]
    wheels = ["base_left_wheel", "base_back_wheel", "base_right_wheel"]

    with tempfile.TemporaryDirectory(dir=str(WS(r"temp"))) as tmp:
        session = Path(tmp) / "mock_session"
        (session / "raw").mkdir(parents=True)
        (session / "calibration").mkdir()
        (session / "cameras.json").write_text(
            json.dumps(dict(front="mock_front", wrist="mock_wrist", fps=FPS, width=640, height=480)),
            encoding="utf-8",
        )
        shutil_src = CALIBRATION_ROOT / "robots/lekiwi/my_lekiwi.json"
        (session / "calibration/my_lekiwi.json").write_bytes(shutil_src.read_bytes())

        # Verify Windows msvcrt session lock works and blocks concurrent lock
        with session_lock(session / ".capture.lock"):
            try:
                with session_lock(session / ".capture.lock"):
                    raise AssertionError("Concurrent lock should fail")
            except RuntimeError:
                pass

        for outcome_key, expected_outcome in (("s\n", "success"), ("f\n", "failure")):
            f_bus = MockBus("COM_F", f_cal, wheels=wheels)
            l_bus = MockBus("COM_L", l_cal)
            f_bus.connect()
            l_bus.connect()
            # Align gripper to match midpoint (50%)
            f_bus.pos["arm_gripper"] = int((f_cal["arm_gripper"].range_min + f_cal["arm_gripper"].range_max) // 2)
            l_bus.pos["gripper"] = int((l_cal["gripper"].range_min + l_cal["gripper"].range_max) // 2)

            follower = SimpleNamespace(bus=f_bus, calibration=f_cal)
            leader = SimpleNamespace(bus=l_bus, calibration=l_cal)
            verify_arm(follower, names, wheels)
            verify_arm(leader, JOINTS, [])

            latest, changed, stop = {}, Condition(), Event()
            args = SimpleNamespace(phase="pilot", task="Pick up the cube and hold it.", scene="mock_center", seconds=5)
            with ExitStack() as stack:
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))
                stack.callback(stop.set)
                jobs = [
                    pool.submit(camera_frames, f"mock_{v}", v, latest, changed, stop, MockCamera)
                    for v in ("front", "wrist")
                ]
                stdin_mock = ScriptedStdin([(0.05, "START\n"), (0.45, outcome_key), (0.55, "Q\n"), (0.65, "\n")])
                rows, pics, outcome, failure = capture(
                    args, follower, leader, names, wheels, latest, changed, jobs, preview=None, stdin_reader=stdin_mock
                )
            assert outcome == expected_outcome, (outcome, failure)
            assert len(rows) >= 5, f"Expected >=5 frames, got {len(rows)}"
            # Torque must be verified disabled on exit
            assert all(f_bus.torque[n] == 0 for n in names)
            # Zero writes to wheel IDs
            for _, written in f_bus.writes:
                assert not any(w in written for w in wheels), "Wheels must never be written"
            ep = write_episode(session, args, rows, pics, outcome, failure)
            _, _, q = read_episode(ep, SHAPE, FPS)
            assert not q["issues"], f"Quality issues in mock capture: {q['issues']}"

        # Test LeRobot v3 H.264 export + PyAV verification + ZIP SHA256
        out_dir = Path(tmp) / "exported"
        zip_path = Path(tmp) / "mock_bundle.zip"
        report = export_successes(session, out_dir, include_pilot=True)
        assert report["act_episodes"] == 1
        pack_session(session, out_dir, zip_path)
        assert zip_path.is_file() and zip_path.with_name(zip_path.name + ".sha256").is_file()
        with zipfile.ZipFile(zip_path) as zf:
            assert "SHA256SUMS.txt" in zf.namelist()


if __name__ == "__main__":
    test_safety_guards()
    print("PASS: test_safety_guards")
    test_start_retry_when_misaligned()
    print("PASS: test_start_retry_when_misaligned")
    test_mock_session_and_export()
    print("PASS: test_mock_session_and_export")
