"""Live read-only Front/Wrist ArUco debug window (zero motors, zero ACT, Tkinter preview)."""
from __future__ import annotations
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402


from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import sys
from pathlib import Path
from threading import Condition, Event
from time import sleep

import cv2
import numpy as np

import win_runtime  # noqa: F401
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from win_cameras import default_camera_specs, open_camera
from win_preview import Preview
from win_record_episode import SHAPE, camera_frames
from stage08.real_cube_pose import _DET, ray_to_world


def main() -> int:
    front_spec, wrist_spec = default_camera_specs()
    latest, changed, stop = {}, Condition(), Event()
    preview = Preview(front_spec, wrist_spec)

    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))
        stack.callback(stop.set)
        jobs = [pool.submit(camera_frames, spec, lbl, latest, changed, stop, open_camera) for spec, lbl in ((front_spec, "front"), (wrist_spec, "wrist"))]
        with changed:
            if not changed.wait_for(lambda: len(latest) == 2, timeout=8):
                raise RuntimeError("Two camera streams did not start")

        print("[CUBE-VIEW] Live debug window open. Move cubes until GREEN READY, then close window or Ctrl+C.", flush=True)
        try:
            while not preview.closed:
                for job in jobs:
                    if job.done():
                        job.result()
                        return 1
                with changed:
                    fr_bgr = cv2.imdecode(np.frombuffer(latest["front"][1], dtype=np.uint8), cv2.IMREAD_COLOR)
                    wr_bgr = cv2.imdecode(np.frombuffer(latest["wrist"][1], dtype=np.uint8), cv2.IMREAD_COLOR)
                gray = cv2.cvtColor(fr_bgr, cv2.COLOR_BGR2GRAY)
                corners, ids, rejected = _DET.detectMarkers(gray)
                id1_pts = []
                if ids is not None:
                    for c, mid in zip(corners, ids.flatten()):
                        pts = c.reshape(4, 2)
                        ctr = pts.mean(0)
                        xyz_mm = np.round(ray_to_world(ctr) * 1000.0, 1)
                        col = (0, 255, 0) if int(mid) == 1 else (0, 165, 255)
                        cv2.polylines(fr_bgr, [pts.astype(np.int32)], True, col, 2)
                        cv2.putText(fr_bgr, f"ID{int(mid)} [{xyz_mm[0]:.0f},{xyz_mm[1]:.0f}]", (int(ctr[0]) - 40, max(20, int(ctr[1]) - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
                        if int(mid) == 1:
                            id1_pts.append(xyz_mm)
                dy_mm = abs(float(id1_pts[0][1] - id1_pts[-1][1])) if len(id1_pts) >= 2 else 0.0
                ready = len(id1_pts) >= 2 and dy_mm >= 20.0
                status = f"READY: {len(id1_pts)} ID=1 | dy={dy_mm:.1f}mm" if ready else f"NOT READY: ID1={len(id1_pts)} rej={len(rejected)} (move cubes forward if clipped at bottom)"
                preview.set_recording_state("recording" if ready else "idle", status)
                preview.show({"front": fr_bgr, "wrist": wr_bgr})
                sleep(0.03)
        except KeyboardInterrupt:
            pass
        finally:
            preview.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
