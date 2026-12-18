"""Unattended ACT training runner for Codex (Agent 2) with atomic GPU lock, OOM fallback, and resume."""
from __future__ import annotations
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402


import json
import os
import subprocess
import sys
import time
from pathlib import Path

CAPTURE_DIR = (REPO / "capture")
GROUP_DIR = (WS(r"multi_agent_robotics/stacking_20261215"))
TOOLS_DIR = GROUP_DIR / "tools"
sys.path.insert(0, str(CAPTURE_DIR))
sys.path.insert(0, str(TOOLS_DIR))

import win_runtime  # noqa: F401
from gpu_lock import acquire_gpu_lock
from handoff_watcher import check_handoff_ready


PYTHON_GPU = (REPO / r".venv_gpu/Scripts/python.exe")
OUT_DIR = (WS(r"runs/act_stacking_20261215_v1"))


def _update_state(stage_status: str, note: str, extra: dict | None = None) -> None:
    st_path = GROUP_DIR / "PROJECT_STATE.json"
    if not st_path.exists():
        return
    st = json.loads(st_path.read_text(encoding="utf-8"))
    st.setdefault("stages", {})["act_training"] = {
        "owner": "codex",
        "status": stage_status,
        "output_dir": str(OUT_DIR),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "note": note,
        **(extra or {}),
    }
    st_path.write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    ready, msg = check_handoff_ready("codex", GROUP_DIR)
    if not ready:
        print(f"[Codex ACT] Blocked: {msg}", file=sys.stderr, flush=True)
        return 2

    split_manifest = json.loads((GROUP_DIR / "SPLIT_MANIFEST.json").read_text(encoding="utf-8"))
    train_eps = split_manifest["split_episode_indices"]["train"]
    ds_root = split_manifest["lerobot_root"]

    with acquire_gpu_lock("codex", "EXP-STK-ACT-01", lock_dir=GROUP_DIR):
        _update_state("IN_PROGRESS", "Training ACT baseline on 41 train episodes", {"pid": os.getpid()})
        last_ckpt_cfg = OUT_DIR / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
        train_entry = str(TOOLS_DIR / "win_lerobot_train.py")
        for batch_size in (8, 4, 2):
            if last_ckpt_cfg.exists():
                cmd = [
                    str(PYTHON_GPU),
                    "-B",
                    train_entry,
                    f"--config_path={last_ckpt_cfg}",
                    "--resume=true",
                    f"--batch_size={batch_size}",
                ]
            else:
                cmd = [
                    str(PYTHON_GPU),
                    "-B",
                    train_entry,
                    "--dataset.repo_id=local/so101_stacking_success",
                    f"--dataset.root={ds_root}",
                    f"--dataset.episodes={json.dumps(train_eps)}",
                    "--dataset.video_backend=pyav",
                    "--policy.type=act",
                    "--policy.device=cuda",
                    "--policy.push_to_hub=false",
                    f"--output_dir={OUT_DIR}",
                    "--job_name=act_stacking_20261215",
                    f"--batch_size={batch_size}",
                    "--num_workers=2",
                    "--steps=5000",
                    "--log_freq=50",
                    "--save_checkpoint=true",
                    "--save_freq=1000",
                    "--seed=42",
                    "--wandb.enable=false",
                ]
            print(f"[Codex ACT] Launching batch_size={batch_size}: {' '.join(cmd[:4])} ...", flush=True)
            proc = subprocess.run(cmd)
            if proc.returncode == 0:
                _update_state("DONE", f"ACT training completed (batch_size={batch_size})")
                return 0
            print(f"[Codex ACT] batch_size={batch_size} failed with exit={proc.returncode}", file=sys.stderr, flush=True)
        _update_state("FAILED", "All batch sizes (8,4,2) failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
