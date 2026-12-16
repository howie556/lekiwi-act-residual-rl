"""Windows-safe lerobot_train wrapper replacing os.symlink with NTFS junction/copy for checkpoints/last."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(REPO / "capture"))
import win_runtime  # noqa: F401
import lerobot.common.train_utils as tu
import lerobot.scripts.lerobot_train as lt


def _win_update_last_checkpoint(checkpoint_dir: Path) -> None:
    last_dir = checkpoint_dir.parent / "last"
    if last_dir.exists() or os.path.lexists(last_dir):
        subprocess.run(["cmd", "/c", "rmdir", str(last_dir)], capture_output=True)
        if last_dir.exists():
            shutil.rmtree(last_dir, ignore_errors=True)
    res = subprocess.run(["cmd", "/c", "mklink", "/J", str(last_dir), str(checkpoint_dir)], capture_output=True)
    if res.returncode != 0:
        shutil.copytree(checkpoint_dir, last_dir)


tu.update_last_checkpoint = _win_update_last_checkpoint
lt.update_last_checkpoint = _win_update_last_checkpoint

if __name__ == "__main__":
    raise SystemExit(lt.main())
