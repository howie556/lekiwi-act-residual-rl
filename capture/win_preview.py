"""Windows Tkinter dual-camera live preview, front/wrist role confirmation, and leader alignment HUD."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from queue import Queue
from threading import Event, Lock
from time import monotonic
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

import win_runtime  # noqa: F401
from win_cameras import CAMERA_ROLES_FILE, default_camera_specs, open_camera, resolve_camera_spec


class Preview:
    """Side-by-side Tkinter preview window with optional 6-axis alignment HUD."""

    def __init__(
        self,
        front_label: str = "",
        wrist_label: str = "",
        swap_cb=None,
        save_cb=None,
        joint_names: list[str] | None = None,
        controls: bool = False,
    ):
        self.window = tk.Tk()
        self.window.title("SO-101 Windows | Front & Wrist Cameras")
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.lift()
        self.window.attributes("-topmost", True)
        self.window.after(300, lambda: self.window.attributes("-topmost", False))
        self.window.bind("<Escape>", lambda _: self.close())
        self.labels = {}
        self.titles = {}
        self.images = {}
        self.closed = False
        self.updated = 0.0
        self.commands: Queue[str] = Queue()
        if not controls:
            self.window.bind("<q>", lambda _: self.close())
        for idx, (key, title) in enumerate((("front", f"Front  {front_label}"), ("wrist", f"Wrist  {wrist_label}"))):
            lbl = tk.Label(self.window, text=title, font=("Consolas", 10, "bold"))
            lbl.grid(row=0, column=idx, pady=(6, 2))
            self.titles[key] = lbl
            panel = tk.Label(self.window, text="Waiting for video...", width=55, height=18, bg="#181818", fg="#ddd")
            panel.grid(row=1, column=idx, padx=6, pady=6)
            self.labels[key] = panel

        self._align_frame = None
        self._align_banner = None
        self._align_headers: list[tk.Label] = []
        self._align_rows = {}
        self._ctrl_buttons = {}
        self._timer_var = None
        self._stats_var = None
        self._stats_label = None
        self._stats_lock = Lock()
        self._pending_stats = None
        if joint_names:
            self._build_alignment_panel(joint_names)
        if controls:
            self._build_recording_controls()

        if swap_cb is not None or save_cb is not None:
            bar = tk.Frame(self.window)
            bar.grid(row=3, column=0, columnspan=2, pady=(2, 8))
            if swap_cb is not None:
                tk.Button(bar, text="Swap Front / Wrist", command=swap_cb, padx=12, pady=4).pack(side=tk.LEFT, padx=8)
            if save_cb is not None:
                tk.Button(bar, text="Save Camera Roles (camera_roles.json)", command=save_cb, padx=12, pady=4).pack(side=tk.LEFT, padx=8)
            self.status_var = tk.StringVar(value="Verify views: Left = Front table view, Right = Wrist gripper view. Press q or Esc to close.")
            tk.Label(self.window, textvariable=self.status_var, fg="#0a5").grid(row=4, column=0, columnspan=2, pady=(0, 8))

    def _build_alignment_panel(self, joint_names: list[str]) -> None:
        frame = tk.Frame(self.window, bg="#111827", padx=10, pady=8)
        frame.grid(row=2, column=0, columnspan=2, sticky="ew", padx=6, pady=(0, 6))
        self._align_frame = frame

        self._align_banner = tk.Label(
            frame,
            text="ALIGNING — Keep follower idle (torque OFF), move leader until all 6 joints are GREEN PASS",
            font=("Consolas", 11, "bold"),
            bg="#7f1d1d",
            fg="#ffffff",
            pady=5,
        )
        self._align_banner.grid(row=0, column=0, columnspan=6, sticky="ew", pady=(0, 6))

        headers = ("Joint", "Leader", "Follower (Ref)", "Diff (L - F)", "Move Leader", "Status")
        widths = (16, 14, 16, 12, 26, 8)
        for col, (text, w) in enumerate(zip(headers, widths)):
            hdr = tk.Label(
                frame,
                text=text,
                width=w,
                anchor="w" if col in (0, 4) else "e",
                font=("Consolas", 9, "bold"),
                bg="#1f2937",
                fg="#d1d5db",
                padx=4,
                pady=2,
            )
            hdr.grid(row=1, column=col, sticky="ew", padx=1, pady=1)
            self._align_headers.append(hdr)

        for r_idx, name in enumerate(joint_names, start=2):
            row_widgets = {}
            for col, w in enumerate(widths):
                anchor = "w" if col in (0, 4) else ("center" if col == 5 else "e")
                lbl = tk.Label(
                    frame,
                    text=name if col == 0 else "--",
                    width=w,
                    anchor=anchor,
                    font=("Consolas", 10, "bold" if col == 5 else "normal"),
                    bg="#1f2937",
                    fg="#f9fafb",
                    padx=4,
                    pady=2,
                )
                lbl.grid(row=r_idx, column=col, sticky="ew", padx=1, pady=1)
                row_widgets[col] = lbl
            self._align_rows[name] = row_widgets

    def _build_recording_controls(self) -> None:
        bar = tk.Frame(self.window, bg="#0f172a", padx=10, pady=8)
        bar.grid(row=3, column=0, columnspan=2, sticky="ew", padx=6, pady=(0, 6))
        info_row = tk.Frame(bar, bg="#0f172a")
        info_row.pack(fill=tk.X, pady=(0, 6))
        self._timer_var = tk.StringVar(value="ALIGNING | Waiting for START")
        tk.Label(
            info_row,
            textvariable=self._timer_var,
            font=("Consolas", 11, "bold"),
            bg="#0f172a",
            fg="#f8fafc",
            anchor="w",
        ).pack(side=tk.LEFT, padx=(4, 16))
        self._stats_var = tk.StringVar(value="Success: 0 | Fail: 0 | Redo: 0 | QC_Pass: 0 | QC: --")
        self._stats_label = tk.Label(
            info_row,
            textvariable=self._stats_var,
            font=("Consolas", 10, "bold"),
            bg="#0f172a",
            fg="#93c5fd",
            anchor="e",
        )
        self._stats_label.pack(side=tk.RIGHT, padx=(8, 4))

        btn_row = tk.Frame(bar, bg="#0f172a")
        btn_row.pack(fill=tk.X)
        specs = [
            ("start_ep", "New Ep (N)", "n", "#2563eb"),
            ("success", "Save Success (S)", "s", "#16a34a"),
            ("failure", "Save Fail (F)", "f", "#d97706"),
            ("redo", "Redo (R)", "r", "#64748b"),
            ("park", "Finish & Park (Q)", "q", "#dc2626"),
        ]
        for key, text, cmd, color in specs:
            btn = tk.Button(
                btn_row,
                text=text,
                command=lambda c=cmd: self.commands.put(c),
                bg=color,
                fg="#ffffff",
                font=("Consolas", 9, "bold"),
                padx=10,
                pady=4,
                state=tk.DISABLED,
            )
            btn.pack(side=tk.LEFT, padx=4)
            self._ctrl_buttons[key] = btn

    def set_session_stats(
        self,
        success: int,
        failure: int,
        redo: int,
        qc_text: str,
        qc_ok: bool | None = None,
        qc_pass: int = 0,
    ) -> None:
        if self.closed or self._stats_var is None:
            return
        color = "#93c5fd" if qc_ok is None else ("#86efac" if qc_ok else "#fca5a5")
        text = f"Success: {success} | Fail: {failure} | Redo: {redo} | QC_Pass: {qc_pass} | QC: {qc_text}"
        with self._stats_lock:
            self._pending_stats = (text, color)

    def set_recording_state(self, state: str, timer_text: str) -> None:
        if self.closed or self._timer_var is None:
            return
        self._timer_var.set(timer_text)
        states = {
            "aligning": {"start_ep": tk.DISABLED, "success": tk.DISABLED, "failure": tk.DISABLED, "redo": tk.DISABLED, "park": tk.NORMAL},
            "recording": {"start_ep": tk.DISABLED, "success": tk.NORMAL, "failure": tk.NORMAL, "redo": tk.NORMAL, "park": tk.NORMAL},
            "idle": {"start_ep": tk.NORMAL, "success": tk.DISABLED, "failure": tk.DISABLED, "redo": tk.DISABLED, "park": tk.NORMAL},
            "parking": {"start_ep": tk.NORMAL, "success": tk.DISABLED, "failure": tk.DISABLED, "redo": tk.DISABLED, "park": tk.NORMAL},
        }.get(state, {})
        if state == "parking":
            self._ctrl_buttons["start_ep"].configure(text="Confirm Torque Off (Enter)", command=lambda: self.commands.put(""))
            states["park"] = tk.DISABLED
        else:
            self._ctrl_buttons["start_ep"].configure(text="New Ep (N)", command=lambda: self.commands.put("n"))
        for key, st in states.items():
            if key in self._ctrl_buttons:
                self._ctrl_buttons[key].configure(state=st)

    def update_alignment(self, rows: list[dict], ready: bool, banner_override: str | None = None) -> None:
        if self.closed or self._align_banner is None:
            return
        if banner_override:
            self._align_banner.configure(text=banner_override, bg="#1d4ed8", fg="#ffffff")
            return
        elif ready:
            self._align_banner.configure(
                text="READY TO START — All 6 joints PASS! Type START + Enter in terminal",
                bg="#15803d",
                fg="#ffffff",
            )
        else:
            self._align_banner.configure(
                text="ALIGNING — Keep follower idle (torque OFF), move leader until all GREEN PASS",
                bg="#991b1b",
                fg="#ffffff",
            )
        for item in rows:
            widgets = self._align_rows.get(item["joint"])
            if not widgets:
                continue
            unit = item["unit"]
            widgets[0].configure(text=item["label"])
            widgets[1].configure(text=f"{item['leader']:+6.1f}{unit}" if item["leader_in"] else f"{item['leader']:+6.1f}{unit}(OOB)",
                                 fg="#f9fafb" if item["leader_in"] else "#fca5a5")
            widgets[2].configure(text=f"{item['follower']:+6.1f}{unit}" if item["follower_in"] else f"{item['follower']:+6.1f}{unit}(OOB)",
                                 fg="#f9fafb" if item["follower_in"] else "#fca5a5")
            widgets[3].configure(text=f"{item['diff']:+6.1f}{unit}")
            widgets[4].configure(text=item["hint"], fg="#86efac" if item["passed"] else "#fde047")
            if item["passed"]:
                widgets[5].configure(text="PASS", bg="#16a34a", fg="#ffffff")
            else:
                widgets[5].configure(text="FAIL", bg="#dc2626", fg="#ffffff")

    def update_teleop_tracking(self, rows: list[dict], banner_text: str, banner_bg: str = "#1d4ed8") -> None:
        if self.closed or self._align_banner is None:
            return
        self._align_banner.configure(text=banner_text, bg=banner_bg, fg="#ffffff")
        teleop_headers = ("Joint", "Leader", "Target (A)", "Follower (F)", "Err (L - F)", "Status / Clip")
        for hdr, title in zip(self._align_headers, teleop_headers):
            hdr.configure(text=title)
        for item in rows:
            widgets = self._align_rows.get(item["joint"])
            if not widgets:
                continue
            u = item["unit"]
            clip = item["clip_reason"]
            widgets[0].configure(text=item["label"])
            widgets[1].configure(text=f"{item['leader']:+6.1f}{u}", fg="#93c5fd")
            widgets[2].configure(text=f"{item['target']:+6.1f}{u}", fg="#fde68a")
            widgets[3].configure(text=f"{item['follower']:+6.1f}{u}", fg="#f9fafb")
            widgets[4].configure(
                text=f"{item['err']:+6.1f}{u}",
                fg="#86efac" if abs(item["err"]) <= 5.0 else "#fde047",
            )
            if clip == "OK":
                widgets[5].configure(text="OK", bg="#16a34a", fg="#ffffff")
            else:
                widgets[5].configure(text=clip, bg="#d97706" if "deg/s" in clip or "%/s" in clip else "#dc2626", fg="#ffffff")

    def set_titles(self, front_label: str, wrist_label: str) -> None:
        self.titles["front"].configure(text=f"Front  {front_label}")
        self.titles["wrist"].configure(text=f"Wrist  {wrist_label}")

    def show(self, frames: dict) -> None:
        if self.closed:
            return
        with self._stats_lock:
            pending = self._pending_stats
            self._pending_stats = None
        if pending is not None and self._stats_var is not None:
            self._stats_var.set(pending[0])
            if self._stats_label is not None:
                self._stats_label.configure(fg=pending[1])
        now = monotonic()
        if now - self.updated >= 0.1:
            for key, frame in frames.items():
                if key not in self.labels:
                    continue
                if isinstance(frame, bytes):
                    frame = cv2.imdecode(np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                image = cv2.cvtColor(cv2.resize(frame, (480, 360)), cv2.COLOR_BGR2RGB)
                self.images[key] = ImageTk.PhotoImage(Image.fromarray(image))
                self.labels[key].configure(image=self.images[key], width=480, height=360)
            self.updated = now
        self.window.update()

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            try:
                self.window.destroy()
            except Exception:
                pass


def _preview_worker(name: str, spec: str, stop: Event, lock: Lock, frames: dict, role_map: dict):
    camera = open_camera(spec, 640, 480, 30)
    try:
        while not stop.is_set():
            ok, frame = camera.read()
            if not ok or frame is None or frame.shape != (480, 640, 3):
                raise RuntimeError(f"Camera read failed: {name} ({spec})")
            with lock:
                target_role = role_map.get(spec, name)
                frames[target_role] = frame
    finally:
        camera.release()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", help="Front camera selector (PnP suffix or index)")
    parser.add_argument("--wrist", help="Wrist camera selector (PnP suffix or index)")
    args = parser.parse_args()

    if args.front and args.wrist:
        front_spec, wrist_spec = args.front, args.wrist
    else:
        front_spec, wrist_spec = default_camera_specs()

    if resolve_camera_spec(front_spec) == resolve_camera_spec(wrist_spec):
        parser.error("The two camera selectors point to the same device")

    specs = {"front": front_spec, "wrist": wrist_spec}
    role_map = {front_spec: "front", wrist_spec: "wrist"}
    frames, stop, lock = {}, Event(), Lock()

    def do_swap():
        with lock:
            specs["front"], specs["wrist"] = specs["wrist"], specs["front"]
            role_map[specs["front"]] = "front"
            role_map[specs["wrist"]] = "wrist"
            frames.clear()
        display.set_titles(specs["front"], specs["wrist"])
        display.status_var.set("Swapped! Verify views then click 'Save Camera Roles'.")

    def do_save():
        payload = {"front": specs["front"], "wrist": specs["wrist"]}
        CAMERA_ROLES_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        display.status_var.set(f"Saved to {CAMERA_ROLES_FILE.name}: front={specs['front']}, wrist={specs['wrist']}")
        print(json.dumps({"saved_camera_roles": payload}, ensure_ascii=False), flush=True)

    display = Preview(specs["front"], specs["wrist"], swap_cb=do_swap, save_cb=do_save)
    announced = False
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(_preview_worker, "front", specs["front"], stop, lock, frames, role_map),
            pool.submit(_preview_worker, "wrist", specs["wrist"], stop, lock, frames, role_map),
        ]
        try:
            deadline = monotonic() + 10.0
            while not display.closed:
                for job in jobs:
                    if job.done():
                        job.result()
                with lock:
                    current = frames.copy()
                display.show(current)
                if len(current) == 2 and not announced:
                    print(f"LIVE: front={specs['front']}, wrist={specs['wrist']}", flush=True)
                    announced = True
                if not announced and monotonic() > deadline:
                    raise RuntimeError("Both cameras did not start within 10 seconds")
                stop.wait(0.02)
        finally:
            stop.set()
            display.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
