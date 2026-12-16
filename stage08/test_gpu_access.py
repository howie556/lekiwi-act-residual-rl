"""Interop test of stage08.gpu_access against the three shared lock schemes, in a temp folder copy.
Imports the other agents' code unchanged (gpu_guard.gpu, tools/gpu_lock.acquire_gpu_lock) and
re-implements Codex run.py's gpu() verbatim-equivalent against the temp folder."""
import contextlib, json, os, shutil, subprocess, sys, tempfile, uuid
from pathlib import Path

from stage08.gpu_access import Busy, SHARED, exclusive_gpu

sys.path.insert(0, str(SHARED)); sys.path.insert(0, str(SHARED/'tools'))
import gpu_guard                                  # noqa: E402  (scheme B)
from gpu_lock import GPULockError, acquire_gpu_lock  # noqa: E402  (scheme C)


@contextlib.contextmanager
def codex_gpu(folder):                            # scheme A, same logic as runs/act_stacking_20261215/run.py
    lock = folder/'GPU_LOCK.json'; token = uuid.uuid4().hex
    fd = os.open(folder/'GPU_LOCK.acquire', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        doc = json.loads(lock.read_text(encoding='utf-8-sig'))
        if doc['owner'] or doc['status'].upper() != 'FREE':
            raise RuntimeError('GPU already in use')
        lock.write_text(json.dumps(dict(doc, owner='Codex', status='BUSY', pid=os.getpid(), token=token)), encoding='utf8')
    finally:
        os.close(fd); (folder/'GPU_LOCK.acquire').unlink()
    try:
        yield
    finally:
        lock.write_text(json.dumps(dict(doc, owner=None, status='FREE')), encoding='utf8')


def blocked(fn):
    try:
        with fn():
            return False
    except (Busy, RuntimeError, GPULockError, gpu_guard.Busy, OSError):
        return True


def main():
    results = {}
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        (d/'GPU_LOCK.json').write_text(json.dumps(dict(gpu='test', owner=None, status='FREE')), encoding='utf8')
        mine = lambda: exclusive_gpu('claude', 'test', folder=d, check_health=False)
        others = {'codex_run_py': lambda: codex_gpu(d),
                  'gpu_guard': lambda: gpu_guard.gpu('x', 'test', folder=d),
                  'tools_gpu_lock': lambda: acquire_gpu_lock('x', 'test', lock_dir=d)}
        # while I hold the GPU, every other scheme must fail (run in a child process for msvcrt semantics)
        with mine():
            for name in others:
                code = (f"import sys;sys.path[:0]=[r'{Path.cwd()}',r'{SHARED}',r'{SHARED/'tools'}'];"
                        f"from pathlib import Path;import stage08.test_gpu_access as T;"
                        f"d=Path(r'{d}');print(T.blocked({{'codex_run_py':lambda:T.codex_gpu(d),'gpu_guard':lambda:T.gpu_guard.gpu('x','t',folder=d),"
                        f"'tools_gpu_lock':lambda:T.acquire_gpu_lock('x','t',lock_dir=d)}}['{name}']))")
                r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
                results[f'{name}_blocked_while_claude_holds'] = r.stdout.strip().endswith('True')
        # while each other scheme holds, mine must fail
        for name, fn in others.items():
            with fn():
                results[f'claude_blocked_while_{name}_holds'] = blocked(mine)
        results['claude_reacquires_when_free'] = not blocked(mine)
        results['json_free_after'] = json.loads((d/'GPU_LOCK.json').read_text())['status'] == 'FREE'
    ok = all(results.values())
    print(json.dumps(dict(results, PASS=ok), indent=1))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
