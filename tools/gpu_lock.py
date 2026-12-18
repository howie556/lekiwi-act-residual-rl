"""OS-level atomic GPU lock with stale-PID recovery and nvidia-smi health check."""
from __future__ import annotations
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402


import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


LOCK_DIR = (WS(r"multi_agent_robotics/stacking_20261215"))


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    import ctypes

    SYNCHRONIZE = 0x00100000
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, pid)
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if k32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return code.value == 259  # STILL_ACTIVE
        return False
    finally:
        k32.CloseHandle(handle)


def query_gpu_health() -> dict:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"available": False, "raw": proc.stderr.strip()}
    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
    return {
        "available": True,
        "name": parts[0],
        "vram_used_mb": int(parts[1]),
        "vram_total_mb": int(parts[2]),
        "temp_c": int(parts[3]),
        "util_pct": int(parts[4]),
    }


class GPULockError(RuntimeError):
    pass


@contextmanager
def acquire_gpu_lock(owner: str, purpose: str, lock_dir: Path = LOCK_DIR):
    """Atomic file-based GPU lock using O_CREAT | O_EXCL + PID liveness check."""
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_file = lock_dir / "GPU_LOCK.lock"
    meta_file = lock_dir / "GPU_LOCK.json"
    pid = os.getpid()
    payload = {
        "gpu": "NVIDIA GeForce RTX 3060 Laptop GPU",
        "owner": owner,
        "pid": pid,
        "status": "LOCKED",
        "purpose": purpose,
        "acquired_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "health": query_gpu_health(),
    }

    for attempt in range(2):
        try:
            fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, json.dumps(payload, indent=2).encode("utf-8"))
            finally:
                os.close(fd)
            meta_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            break
        except FileExistsError:
            if attempt == 0 and lock_file.exists():
                try:
                    existing = json.loads(lock_file.read_text(encoding="utf-8"))
                    old_pid = int(existing.get("pid", 0))
                except Exception:
                    old_pid = 0
                if old_pid and not _pid_alive(old_pid):
                    lock_file.unlink(missing_ok=True)
                    continue
                raise GPULockError(f"GPU already locked by PID {old_pid} ({existing.get('owner') if 'existing' in locals() else 'unknown'})")
            raise GPULockError("GPU lock contention")

    try:
        yield payload
    finally:
        if lock_file.exists():
            try:
                cur = json.loads(lock_file.read_text(encoding="utf-8"))
                if int(cur.get("pid", 0)) == pid:
                    lock_file.unlink(missing_ok=True)
            except Exception:
                lock_file.unlink(missing_ok=True)
        free_meta = {
            "gpu": "NVIDIA GeForce RTX 3060 Laptop GPU",
            "owner": None,
            "pid": None,
            "status": "FREE",
            "purpose": f"Released by {owner} ({purpose})",
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
            "health": query_gpu_health(),
        }
        meta_file.write_text(json.dumps(free_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
