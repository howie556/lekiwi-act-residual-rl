"""Windows DirectShow dual-camera enumeration, PnP-stable capture, and sync probe."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
from threading import Barrier
from time import perf_counter_ns as monotonic_ns

import cv2
import numpy as np

from win_runtime import CAPTURE_ROOT, find_ffmpeg


INTEGRATED_VID_PID = "vid_13d3&pid_56bb"
EXTERNAL_CAM_VID_PID = "vid_05a3&pid_9230"
CAMERA_ROLES_FILE = CAPTURE_ROOT / "camera_roles.json"


@dataclass(frozen=True)
class DShowDevice:
    friendly_name: str
    alternative_name: str
    pnp_suffix: str
    vid_pid: str


class _LivePipe:
    def __init__(self, source):
        self.source = source

    def read(self, size):
        return self.source.read1(size)

    def readable(self):
        return True

    def seekable(self):
        return False


def list_dshow_video_devices() -> list[DShowDevice]:
    """List Windows DirectShow video devices with their unique USB PnP monikers."""
    ffmpeg = find_ffmpeg()
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=10,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    lines = proc.stderr.splitlines()
    devices: list[DShowDevice] = []
    last_video_name: str | None = None
    for line in lines:
        m_name = re.search(r'"([^"]+)"\s+\(video\)', line)
        if m_name:
            last_video_name = m_name.group(1)
            continue
        if "(audio)" in line:
            last_video_name = None
            continue
        m_alt = re.search(r'Alternative name "([^"]+)"', line)
        if m_alt and last_video_name is not None:
            alt = m_alt.group(1)
            parts = alt.split("#")
            vid_pid = parts[1].lower() if len(parts) > 1 else ""
            pnp_suffix = parts[2] if len(parts) > 2 else alt
            devices.append(
                DShowDevice(
                    friendly_name=last_video_name,
                    alternative_name=alt,
                    pnp_suffix=pnp_suffix,
                    vid_pid=vid_pid,
                )
            )
            last_video_name = None
    return devices


def resolve_camera_spec(spec: str | Path) -> tuple[str, str]:
    """Resolve a camera spec (OpenCV index, PnP suffix, or @device_pnp moniker) -> (kind, value)."""
    text = str(spec).strip()
    if text.isdigit():
        return ("dshow_index", text)
    devices = list_dshow_video_devices()
    exact = [d for d in devices if d.alternative_name.lower() == text.lower()]
    if len(exact) == 1:
        return ("dshow_moniker", exact[0].alternative_name)
    by_suffix = [d for d in devices if text.lower() in d.pnp_suffix.lower() or text.lower() in d.alternative_name.lower()]
    if len(by_suffix) == 1:
        return ("dshow_moniker", by_suffix[0].alternative_name)
    if len(by_suffix) > 1:
        raise ValueError(f"Ambiguous camera selector '{text}' matched {len(by_suffix)} devices")
    raise ValueError(f"Camera selector '{text}' not found in DirectShow video devices: {[d.pnp_suffix for d in devices]}")


def default_camera_specs() -> tuple[str, str]:
    """Load saved camera_roles.json if present and valid, else auto-detect two external USB2.0_CAM1 devices."""
    if CAMERA_ROLES_FILE.is_file():
        saved = json.loads(CAMERA_ROLES_FILE.read_text(encoding="utf-8"))
        if "front" in saved and "wrist" in saved:
            return str(saved["front"]), str(saved["wrist"])
    devices = list_dshow_video_devices()
    external = [d for d in devices if EXTERNAL_CAM_VID_PID in d.vid_pid]
    if len(external) == 2:
        return external[0].pnp_suffix, external[1].pnp_suffix
    non_integrated = [d for d in devices if INTEGRATED_VID_PID not in d.vid_pid]
    if len(non_integrated) == 2:
        return non_integrated[0].pnp_suffix, non_integrated[1].pnp_suffix
    raise RuntimeError(f"Expected 2 external cameras, found {[ (d.friendly_name, d.pnp_suffix) for d in devices ]}")


class DShowFFmpegCamera:
    """Capture 640x480 MJPG frames from an exact DirectShow @device_pnp moniker via ffmpeg + PyAV."""

    def __init__(self, moniker: str, width: int = 640, height: int = 480, fps: int = 30):
        import av

        self.moniker = moniker
        self.width = width
        self.height = height
        self.fps = fps
        ffmpeg = find_ffmpeg()
        args = [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "dshow",
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
            "-rtbufsize",
            "32M",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(fps),
            "-vcodec",
            "mjpeg",
            "-i",
            f"video={moniker}",
            "-an",
            "-c:v",
            "copy",
            "-flush_packets",
            "1",
            "-f",
            "nut",
            "pipe:1",
        ]
        self._proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            self._container = av.open(
                _LivePipe(self._proc.stdout),
                format="nut",
                buffer_size=4096,
                options={"analyzeduration": "0", "probesize": "32"},
            )
            self._iter = self._container.decode(video=0)
        except BaseException:
            self.release()
            raise

    def isOpened(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FPS:
            return float(self.fps)
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        try:
            frame = next(self._iter)
            arr = frame.to_ndarray(format="bgr24")
            return True, arr
        except StopIteration:
            return False, None
        except Exception:
            return False, None

    def release(self) -> None:
        container = getattr(self, "_container", None)
        if container is not None:
            try:
                container.close()
            except Exception:
                pass
            self._container = None
        proc = getattr(self, "_proc", None)
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            self._proc = None


def open_camera(spec: str | Path, width: int = 640, height: int = 480, fps: int = 30):
    """Open either a PnP-moniker ffmpeg DirectShow stream or an OpenCV CAP_DSHOW index."""
    kind, value = resolve_camera_spec(spec)
    if kind == "dshow_moniker":
        return DShowFFmpegCamera(value, width=width, height=height, fps=fps)
    camera = cv2.VideoCapture(int(value), cv2.CAP_DSHOW)
    try:
        if not camera.isOpened():
            raise OSError(f"Cannot open DirectShow camera index {value}")
        for prop, val in (
            (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
            (cv2.CAP_PROP_FRAME_WIDTH, width),
            (cv2.CAP_PROP_FRAME_HEIGHT, height),
            (cv2.CAP_PROP_FPS, fps),
            (cv2.CAP_PROP_BUFFERSIZE, 1),
        ):
            camera.set(prop, val)
        return camera
    except BaseException:
        camera.release()
        raise


def _read_camera_bench(spec: str, count: int, start: Barrier):
    camera = open_camera(spec, 640, 480, 30)
    try:
        for _ in range(12):
            camera.read()
        start.wait(timeout=8)
        stamps: list[int] = []
        failures = 0
        for _ in range(count):
            ok, frame = camera.read()
            stamp = monotonic_ns()
            if not ok or frame is None or frame.shape != (480, 640, 3):
                failures += 1
                continue
            stamps.append(stamp)
        if len(stamps) < 2:
            raise RuntimeError(f"Insufficient frames from {spec}")
        intervals = np.diff(stamps) / 1e6
        return (
            dict(
                path=str(spec),
                negotiated_fps=camera.get(cv2.CAP_PROP_FPS),
                good_reads=len(stamps),
                failed_reads=failures,
                measured_fps=(len(stamps) - 1) * 1e9 / (stamps[-1] - stamps[0]),
                read_interval_p95_ms=float(np.percentile(intervals, 95)),
            ),
            stamps,
        )
    finally:
        camera.release()


def probe_cameras(specs: tuple[str, str], count: int = 120) -> dict:
    """Verify two distinct Windows cameras read concurrently at 30 Hz and report host receipt skew."""
    r0, r1 = resolve_camera_spec(specs[0]), resolve_camera_spec(specs[1])
    if r0 == r1:
        raise ValueError(f"Both camera selectors point to the same endpoint: {r0}")
    start = Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as threads:
        jobs = [threads.submit(_read_camera_bench, spec, count, start) for spec in specs]
        (first, a), (second, b) = [job.result() for job in jobs]
    pairs = np.abs(np.asarray(a)[:, None] - np.asarray(b)[None, :]).min(axis=1) / 1e6
    return dict(
        camera_candidates=[first, second],
        timestamp_basis="host monotonic after read, not camera exposure",
        nearest_host_receipt_skew_p95_ms=float(np.percentile(pairs, 95)),
        nearest_host_receipt_skew_max_ms=float(pairs.max()),
    )
