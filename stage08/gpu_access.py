"""GPU exclusivity that interoperates with ALL three lock schemes found in the shared folder.

The shared folder <LEKIWI_WORKSPACE>/multi_agent_robotics/stacking_20261215 contains:
  A. Codex run.py      : O_EXCL 'GPU_LOCK.acquire' mutex around read-check-write of GPU_LOCK.json (owner/status/token)
  B. gpu_guard.py      : msvcrt byte lock on 'GPU_LOCK.lck' held for the whole job + same JSON fields
  C. tools/gpu_lock.py : O_EXCL 'GPU_LOCK.lock' file held for the whole job (does NOT read the JSON)
A holder of only one of them is invisible to some of the others. This lock takes B and C for the
whole job and A for the JSON transaction, and requires the JSON to say FREE, so it can never overlap
with a job started through any of the three. Never kills or edits another agent's lock.
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import contextlib
import json
import msvcrt
import os
import subprocess
import time
import uuid
from pathlib import Path

import psutil

SHARED = (WS(r"multi_agent_robotics/stacking_20261215"))


class Busy(RuntimeError):
    pass


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S+08:00')


def health():
    q = 'temperature.gpu,memory.free,memory.used,utilization.gpu'
    s = subprocess.check_output(['nvidia-smi', '-i', '0', f'--query-gpu={q}', '--format=csv,noheader,nounits'],
                                text=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW)
    t, free, used, util = map(int, s.strip().split(','))
    procs = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW).stdout.strip()
    return dict(temperature_c=t, free_mb=free, used_mb=used, util_pct=util, compute_apps=procs,
                ram_available_mb=psutil.virtual_memory().available//2**20)


def _read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _write(path, doc):
    tmp = path.with_name(f'{path.name}.{uuid.uuid4().hex}.tmp')
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    for i in range(8):
        try:
            os.replace(tmp, path); return
        except PermissionError:
            time.sleep(.1)
    raise PermissionError(path)


def status(folder=SHARED):
    """Non-intrusive view of every scheme (for polling)."""
    doc = _read(folder/'GPU_LOCK.json') if (folder/'GPU_LOCK.json').exists() else {}
    return dict(json_owner=doc.get('owner'), json_status=doc.get('status'), json_pid=doc.get('pid'),
                json_pid_alive=bool(doc.get('pid')) and psutil.pid_exists(int(doc['pid'])),
                lock_file_C=(folder/'GPU_LOCK.lock').exists(), mutex_A=(folder/'GPU_LOCK.acquire').exists())


@contextlib.contextmanager
def exclusive_gpu(owner, purpose, folder=SHARED, max_temp=82, min_free_mb=2500, check_health=True):
    folder = Path(folder)
    meta = folder/'GPU_LOCK.json'
    # B: msvcrt byte lock for the whole job
    fb = open(folder/'GPU_LOCK.lck', 'a+b'); fb.seek(0)
    try:
        msvcrt.locking(fb.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        fb.close(); raise Busy('gpu_guard byte lock held')
    fc = None; token = uuid.uuid4().hex; acquired = False
    try:
        # C: O_EXCL lock file for the whole job (stale only if its pid is dead)
        cpath = folder/'GPU_LOCK.lock'
        if cpath.exists():
            try:
                pid = int(json.loads(cpath.read_text(encoding='utf8')).get('pid', 0))
            except Exception:
                pid = -1
            if pid > 0 and not psutil.pid_exists(pid):
                cpath.unlink(missing_ok=True)
            else:
                raise Busy(f'tools/gpu_lock file held by pid {pid}')
        fc = os.open(cpath, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fc, json.dumps(dict(pid=os.getpid(), owner=owner, purpose=purpose)).encode()); os.close(fc); fc = True
        # A: Codex mutex only around the JSON transaction
        apath = folder/'GPU_LOCK.acquire'
        try:
            fa = os.open(apath, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise Busy('Codex acquire mutex present')
        try:
            doc = _read(meta)
            if doc.get('owner') or str(doc.get('status', '')).upper() != 'FREE':
                pid = doc.get('pid')
                raise Busy(f"GPU_LOCK.json owner={doc.get('owner')} status={doc.get('status')} pid={pid} alive={bool(pid) and psutil.pid_exists(int(pid))}")
            h = health() if check_health else {}
            if check_health and (h['temperature_c'] >= max_temp or h['free_mb'] < min_free_mb or h['util_pct'] >= 60):
                raise Busy(f'GPU not idle/healthy: {h}')
            _write(meta, dict(doc, owner=owner, status='BUSY', purpose=purpose, pid=os.getpid(), token=token,
                              protocol='msvcrt-1', updated_at=now(), health=h))
        finally:
            os.close(fa); apath.unlink(missing_ok=True)
        if _read(meta).get('token') != token:
            raise Busy('lost JSON ownership race')
        acquired = True
        yield dict(token=token)
    finally:
        if acquired:
            try:
                if _read(meta).get('token') == token:
                    _write(meta, dict(gpu=_read(meta).get('gpu'), owner=None, status='FREE', protocol='msvcrt-1',
                                      last_owner=owner, purpose='Released ' + purpose, updated_at=now()))
            except Exception:
                pass
        if fc is True:
            try:
                if int(json.loads((folder/'GPU_LOCK.lock').read_text(encoding='utf8')).get('pid', 0)) == os.getpid():
                    (folder/'GPU_LOCK.lock').unlink(missing_ok=True)
            except Exception:
                pass
        fb.seek(0)
        try:
            msvcrt.locking(fb.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            fb.close()
