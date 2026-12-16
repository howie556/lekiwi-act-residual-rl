"""Launch independent detached Python processes that survive parent shell/chat exit."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_BREAKAWAY_FROM_JOB = 0x01000000


def launch_detached(cmd: list[str], log_path: Path, cwd: Path | None = None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log_f:
        for flags in (
            DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB,
            DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
        ):
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(cwd) if cwd else None,
                    stdin=subprocess.DEVNULL,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                    creationflags=flags,
                )
                return int(proc.pid)
            except PermissionError:
                continue
        raise RuntimeError("Failed to launch detached process")


if __name__ == "__main__":
    # CLI helper: python detached_runner.py <log_path> -- <cmd...>
    sep = sys.argv.index("--")
    log_file = Path(sys.argv[1])
    pid = launch_detached(sys.argv[sep + 1 :], log_file)
    print(json.dumps({"pid": pid, "log": str(log_file)}))
