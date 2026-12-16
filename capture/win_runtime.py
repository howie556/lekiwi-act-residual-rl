"""Windows runtime environment setup, path resolution, and file locking."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import sys


CAPTURE_ROOT = Path(__file__).resolve().parent
RL_PRACTICE_ROOT = CAPTURE_ROOT.parent
CALIBRATION_ROOT = CAPTURE_ROOT / "calibration"
HOME_REFERENCE = CAPTURE_ROOT / "references" / "batch_new_home.json"
DATASETS_ROOT = RL_PRACTICE_ROOT / "so101_real_datasets"

DEPS_DIR = RL_PRACTICE_ROOT / "lekiwi_lab_deploy" / "deps"
OVERLAY_DIR = RL_PRACTICE_ROOT / "lekiwi_home_20261214" / "gpu-dataset-overlay"


def configure_sys_path() -> None:
    """Ensure pyserial, feetech-servo-sdk, datasets, and av are importable before lerobot."""
    for path in (OVERLAY_DIR, DEPS_DIR, CAPTURE_ROOT):
        text = str(path)
        if path.is_dir() and text not in sys.path:
            sys.path.insert(0, text)


def find_ffmpeg() -> str:
    """Locate ffmpeg.exe for Windows DirectShow enumeration and capture."""
    env = os.environ.get("FFMPEG_BINARY")
    if env and Path(env).is_file():
        return env
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    candidates = sorted(
        (RL_PRACTICE_ROOT.parent / "Robot-Learning-Lab" / ".venv" / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries").glob(
            "ffmpeg*.exe"
        )
    )
    if candidates:
        return str(candidates[0])
    for root in (RL_PRACTICE_ROOT / "lekiwi_cube_pickup.venv", RL_PRACTICE_ROOT / "lekiwi_rl_research" / ".venv_gpu"):
        found = list((root / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries").glob("ffmpeg*.exe"))
        if found:
            return str(found[0])
    raise FileNotFoundError("Could not locate ffmpeg.exe; set FFMPEG_BINARY or install imageio-ffmpeg.")


@contextmanager
def session_lock(lock_path: Path):
    """Acquire a non-blocking exclusive Windows lock on lock_path."""
    import msvcrt

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    stream = lock_path.open("a+b")
    try:
        stream.seek(0)
        if stream.tell() == 0 and lock_path.stat().st_size == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError(f"Another capture session holds {lock_path}") from exc
        try:
            yield
        finally:
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
    finally:
        stream.close()


configure_sys_path()
