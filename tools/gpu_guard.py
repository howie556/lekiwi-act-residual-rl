"""Cross-process Windows byte lock, held for the entire GPU job. JSON is informational."""
import contextlib, datetime, json, os, subprocess, time, uuid, msvcrt, shutil
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent
def now():return datetime.datetime.now().astimezone().isoformat()
def atomic(path,value):
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('x',encoding='utf8') as f:
        json.dump(value,f,indent=2,ensure_ascii=False)
        f.flush();os.fsync(f.fileno())
    for i in range(8):
        try:os.replace(tmp,path);return
        except PermissionError:
            if i==7:raise
            time.sleep(.1)
class Busy(RuntimeError):pass
class Cooling(RuntimeError):pass
@contextlib.contextmanager
def exclusive(path):
    with open(path,'a+b') as f:
        f.seek(0)
        try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:raise Busy(str(path)) from exc
        try:yield
        finally:
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
def resources():
    query='temperature.gpu,memory.free,memory.used,utilization.gpu'
    result=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu='+query,'--format=csv,noheader,nounits'],
         creationflags=subprocess.CREATE_NO_WINDOW,text=True,timeout=15)
    temp,free,used,util=map(int,result.strip().split(','))
    return dict(time=now(),temperature_c=temp,free_mb=free,used_mb=used,util_pct=util,
        ram_available_mb=psutil.virtual_memory().available//2**20,disk_free_mb=shutil.disk_usage(ROOT).free//2**20)
def acceptable(s,starting=False):
    if s['temperature_c']>=85:raise Cooling('temperature pause')
    if s['disk_free_mb']<8000 or s['ram_available_mb']<384:raise Cooling('host resource pause')
    if starting and (s['free_mb']<3000 or s['util_pct']>=60):raise Busy('GPU occupied')
@contextlib.contextmanager
def gpu(owner,purpose,*,folder=ROOT):
    import sys
    sys.path.insert(0,str(ROOT/'tools'))
    from gpu_lock import acquire_gpu_lock, GPULockError
    if folder==ROOT:acceptable(resources(),True)
    try:
        with acquire_gpu_lock(owner,purpose,lock_dir=folder) as payload:
            yield payload
    except GPULockError as e:raise Busy(str(e)) from e
