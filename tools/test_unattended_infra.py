"""Verify atomic GPU lock exclusion, stale-PID recovery, and detached process survival."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from detached_runner import launch_detached
from gpu_lock import GPULockError, acquire_gpu_lock, query_gpu_health


def test_gpu_lock_and_health():
    health = query_gpu_health()
    assert health["available"] and "3060" in health["name"], health
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        with acquire_gpu_lock("codex", "test_act", lock_dir=tdir):
            # Competing acquisition in another process must fail
            code = (
                f"import sys\nsys.path.insert(0, r'{Path(__file__).parent}')\n"
                f"from pathlib import Path\nfrom gpu_lock import acquire_gpu_lock, GPULockError\n"
                f"try:\n"
                f"  with acquire_gpu_lock('claude', 'test_rl', lock_dir=Path(r'{tdir}')): pass\n"
                f"  sys.exit(2)\n"
                f"except GPULockError:\n"
                f"  sys.exit(0)"
            )
            res = subprocess.run([sys.executable, "-c", code], capture_output=True)
            assert res.returncode == 0, f"Contention check failed: {res.returncode} {res.stderr}"
        # Stale lock recovery test
        (tdir / "GPU_LOCK.lock").write_text('{"pid": 999999, "owner": "dead"}', encoding="utf-8")
        with acquire_gpu_lock("claude", "stale_recover", lock_dir=tdir):
            assert (tdir / "GPU_LOCK.json").exists()
    print("PASS: test_gpu_lock_and_health", health)


def test_detached_survival():
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        marker = tdir / "survived.txt"
        log_f = tdir / "detached.log"
        # Spawn a parent process that spawns a detached child and immediately exits
        child_script = tdir / "child.py"
        child_script.write_text(
            f"import time, pathlib\ntime.sleep(1.0)\npathlib.Path(r'{marker}').write_text('ALIVE')\n",
            encoding="utf-8",
        )
        parent_script = tdir / "parent.py"
        parent_script.write_text(
            f"import sys\nsys.path.insert(0, r'{Path(__file__).parent}')\n"
            f"from pathlib import Path\nfrom detached_runner import launch_detached\n"
            f"print(launch_detached([sys.executable, r'{child_script}'], Path(r'{log_f}')))\n",
            encoding="utf-8",
        )
        res = subprocess.run([sys.executable, str(parent_script)], capture_output=True, text=True, check=True)
        child_pid = int(res.stdout.strip())
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not marker.exists():
            time.sleep(0.2)
        assert marker.exists() and marker.read_text() == "ALIVE", f"Detached child {child_pid} did not survive parent exit"
        time.sleep(0.3)
    print("PASS: test_detached_survival")


if __name__ == "__main__":
    test_gpu_lock_and_health()
    test_detached_survival()
