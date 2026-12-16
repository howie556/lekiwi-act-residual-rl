"""Cross-agent unattended handoff gate & GPU-locked detached trainer wrapper."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from detached_runner import launch_detached
from gpu_lock import GPULockError, acquire_gpu_lock, query_gpu_health


GROUP_DIR = (WS(r"multi_agent_robotics/stacking_20261215"))
PYTHON_GPU = (REPO / r".venv_gpu/Scripts/python.exe")
CAPTURE_DIR = (REPO / "capture")


def check_handoff_ready(role: str, group_dir: Path = GROUP_DIR) -> tuple[bool, str]:
    ds_ready_p = group_dir / "DATASET_READY.json"
    if not ds_ready_p.exists():
        return False, "DATASET_READY.json not found"
    ds_ready = json.loads(ds_ready_p.read_text(encoding="utf-8"))
    if not ds_ready.get("ready"):
        return False, "DATASET_READY.ready is false"

    if role == "codex":
        return True, "Ready for Codex ACT training (T-B01)"
    if role == "claude":
        state_p = group_dir / "PROJECT_STATE.json"
        if not state_p.exists():
            return False, "PROJECT_STATE.json not found"
        st = json.loads(state_p.read_text(encoding="utf-8"))
        act_status = st.get("stages", {}).get("act_training", {}).get("status")
        if act_status != "DONE":
            return False, f"Claude GPU Residual RL waiting for act_training=DONE (current={act_status}); CPU sim/reward prep can run now"
        return True, "Ready for Claude Residual RL GPU training"
    return False, f"Unknown role: {role}"


def run_with_gpu_oom_fallback(
    owner: str,
    purpose: str,
    cmd_builder,
    batch_sizes: tuple[int, ...] = (16, 8, 4),
    group_dir: Path = GROUP_DIR,
) -> int:
    """Run a GPU training command under atomic GPU lock with automatic OOM batch-size fallback."""
    import subprocess

    with acquire_gpu_lock(owner, purpose, lock_dir=group_dir):
        for bs in batch_sizes:
            cmd = cmd_builder(bs)
            proc = subprocess.run(cmd, capture_output=False)
            if proc.returncode == 0:
                return 0
            print(f"[handoff_watcher] Batch size {bs} exited with code {proc.returncode}; checking next fallback...", flush=True)
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=("codex", "claude"), required=True)
    args = parser.parse_args()
    ok, msg = check_handoff_ready(args.check)
    health = query_gpu_health()
    print(json.dumps({"role": args.check, "ready": ok, "message": msg, "gpu": health}, indent=2, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
