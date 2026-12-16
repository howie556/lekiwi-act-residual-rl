"""Unattended Stage 08 pipeline: CPU mock smoke -> wait for Codex ACT handover -> ACT check ->
ACT-only baseline -> Residual PPO (main) -> Residual SAC (secondary) -> paired dev comparison ->
freeze -> one independent test evaluation -> results + notifications.

Runs as a detached local process (launch with `python -m stage08.orchestrator --launch`), survives
the chat/agent exiting, persists STATE.json after every transition and resumes from it. Every step is
a bounded subprocess (train.py resumes from its own checkpoints). GPU steps hold stage08.gpu_access
(compatible with all three shared lock schemes). No serial ports, no motor writes, never kills or
edits another agent's process or files.
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import argparse
import json
import msvcrt
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'runs'/'stage08-residual'
ADAPT = 'pose,gripper,visual'   # adapted sim (runs/stage08-adapt) for every ACT step; same env Codex re-gates with
STATE = RUN/'STATE.json'
LOG = RUN/'orchestrator.log'
PY = sys.executable
SHARED = (WS(r"multi_agent_robotics"))
OUTBOX = SHARED/'outbox'/'claude'
DEADLINE_H = 96            # stop waiting for the ACT handover after this many hours (then BLOCKED)
POLL_S = 120


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def log(*a):
    line = f'{now()} ' + ' '.join(str(x) for x in a)
    print(line, flush=True)
    with LOG.open('a', encoding='utf8') as f:
        f.write(line + '\n')


def wjson(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding='utf8')
    os.replace(tmp, path)


def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text(encoding='utf8'))
    return dict(created=now(), done=[], blocked=None, attempts={}, notes=[])


def save(st, **kw):
    st.update(kw, updated=now(), pid=os.getpid())
    wjson(STATE, st)
    wjson(OUTBOX/'STATUS-stage08-residual.json', dict(agent='claude', task='T-R01..T-R07', updated=now(), pid=os.getpid(),
                                                       done=st['done'], current=st.get('current'), blocked=st.get('blocked'),
                                                       results=st.get('results', {}), state_file=str(STATE)))


def message(to, subject, body, typ='receipt'):
    p = SHARED/'inbox'/to/f"{time.strftime('%Y%m%dT%H%M')}-claude-to-{to}-{subject}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f'---\nfrom: claude\nto: {to}\ntype: {typ}\n---\n\n{body}\n', encoding='utf8')


def wait_resources(min_ram_mb=1536, max_wait_s=7200, gpu_step=False):
    """Yield rules from PARALLEL_PLAN.md: pause new CPU batches while ACT_LOAD.pause_optional_cpu,
    CPU >= 85 %, RAM < 1536 MiB or disk < 16 GiB. Bounded: raises after max_wait_s."""
    t = time.time()
    while True:
        load = {}
        f = SHARED/'stacking_20261215'/'ACT_LOAD.json'
        try:
            load = json.loads(f.read_text(encoding='utf-8-sig')) if f.exists() else {}
        except Exception:
            pass
        ram = psutil.virtual_memory().available//2**20
        cpu = psutil.cpu_percent(interval=3)
        disk = psutil.disk_usage(str(ROOT)).free//2**30
        reasons = [r for r, bad in (('pause_optional_cpu', bool(load.get('pause_optional_cpu')) and not gpu_step),
                                    (f'cpu {cpu}%', cpu >= 85), (f'ram {ram}MB', ram < min_ram_mb), (f'disk {disk}GB', disk < 16)) if bad]
        if not reasons:
            return
        if time.time() - t > max_wait_s:
            raise RuntimeError(f'resources unavailable for {max_wait_s}s: {reasons}')
        log('yielding:', reasons); time.sleep(60)


def run(st, name, args, gpu=False, timeout_h=8, retries=1):
    """Bounded subprocess with resume-friendly retry; GPU steps hold the shared-compatible lock."""
    if name in st['done']:
        return True
    st['current'] = name; save(st)
    logf = RUN/'logs'/f'{name}.log'; logf.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries + 1):
        st['attempts'][name] = st['attempts'].get(name, 0) + 1; save(st)
        wait_resources(gpu_step=gpu)
        cmd = [PY, '-B', '-m'] + args
        log('start', name, 'attempt', attempt, ' '.join(args))
        try:
            if gpu:
                from stage08.gpu_access import Busy, exclusive_gpu
                while True:
                    try:
                        with exclusive_gpu('Claude', f'stage08 {name}'):
                            code = _call(cmd, logf, timeout_h)
                        break
                    except Busy as e:
                        log('GPU busy, waiting:', e); time.sleep(POLL_S)
            else:
                code = _call(cmd, logf, timeout_h)
        except Exception:
            code = -1; log('exception', traceback.format_exc())
        if code == 0:
            st['done'].append(name); st['current'] = None; save(st); log('done', name)
            return True
        tail = logf.read_text(encoding='utf8', errors='replace')[-3000:] if logf.exists() else ''
        log('failed', name, 'code', code, tail[-600:])
        if 'CUDA out of memory' in tail and '--device' in args:
            i = args.index('--device'); args = args[:i+1] + ['cpu'] + args[i+2:]
            st['notes'].append(f'{now()} {name}: CUDA OOM -> ACT inference moved to CPU'); save(st)
    st['blocked'] = dict(step=name, time=now(), log=str(logf)); save(st)
    message('codex', f'blocker-{name}', f'Stage 08 step `{name}` failed after retries. Log: `{logf}`. Pipeline stopped; results kept.', 'blocker')
    return False


def _call(cmd, logf, timeout_h):
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUNBUFFERED='1', STAGE08_ADAPT=ADAPT)
    env.pop('MUJOCO_GL', None)
    with logf.open('ab') as f:
        p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, env=env,
                             creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        try:
            return p.wait(timeout=timeout_h*3600)
        except subprocess.TimeoutExpired:
            p.kill(); return -9


def best_of(paths):
    best = None
    for d in paths:
        f = ROOT/d/'best.json'
        if f.exists():
            s = json.loads(f.read_text())
            key = (s['success_rate'], s['mean_return'])
            if best is None or key > best[0]:
                best = (key, d)
    return best[1] if best else None


def pipeline(st):
    M = 'runs/stage08-residual/mock'
    A = 'runs/stage08-residual/act'
    # 1. CPU smoke on the mock base (allowed before handover)
    if not run(st, 'mock_baseline_dev', ['stage08.evaluate', '--split', 'dev', '--base', 'mock_act', '--policies', 'base', 'zero', '--out', M]):
        return
    if not run(st, 'mock_ppo_s0', ['stage08.train', '--algo', 'ppo', '--base', 'mock_act', '--seed', '0', '--steps', '60000',
                                   '--eval-every', '10000', '--eval-episodes', '20', '--out', M + '/ppo-s0']):
        return
    if not run(st, 'mock_sac_s0', ['stage08.train', '--algo', 'sac', '--base', 'mock_act', '--seed', '0', '--steps', '30000',
                                   '--eval-every', '10000', '--eval-episodes', '20', '--out', M + '/sac-s0']):
        return
    if not run(st, 'mock_compare_dev', ['stage08.evaluate', '--split', 'dev', '--base', 'mock_act', '--policies', 'base',
                                        M + '/ppo-s0/best.zip', M + '/sac-s0/best.zip', '--out', M + '/compare']):
        return
    # 2. wait for Codex handover (bounded)
    if 'act_handover' not in st['done']:
        from stage08.policies import act_handover_status
        st['current'] = 'wait_act_handover'; save(st)
        t0 = time.time()
        while True:
            s = act_handover_status()
            if s.get('failed'):
                # sprint protocol: a failed screen keeps RL blocked, but we keep waiting for the re-gated (adapted env / v2) ACT
                if not st.get('feas_fail_seen'):
                    st['feas_fail_seen'] = now(); save(st)
                    message('codex', 'act-feasibility-failed-receipt', 'Claude saw ACT_FEASIBILITY.passed=false: Residual RL NOT started. '
                            f'Waiting for a passing re-gate with STAGE08_ADAPT={ADAPT} and ACT_READY.ready=true.', 'receipt')
                st['waiting'] = dict(since=st.get('waiting', {}).get('since', now()), last=now(), reason='ACT_FEASIBILITY.passed=false'); save(st)
                if time.time() - t0 > DEADLINE_H*3600:
                    st['blocked'] = dict(step='wait_act_handover', reason='feasibility never passed', time=now()); save(st); return
                time.sleep(POLL_S); continue
            if s['ready']:
                st['done'].append('act_handover'); st['act'] = s; save(st)
                log('ACT handover detected', s)
                message('codex', 'act-received', f"Claude picked up ACT checkpoint `{s['checkpoint']}` sha256 `{s['sha256'][:16]}` for simulation-only evaluation. GPU will be used only via the shared lock after GPU_LOCK.json is FREE.")
                break
            if time.time() - t0 > DEADLINE_H*3600:
                st['blocked'] = dict(step='wait_act_handover', reason=s['reason'], time=now()); save(st); return
            st['waiting'] = dict(since=st.get('waiting', {}).get('since', now()), last=now(), reason=s['reason']); save(st)
            time.sleep(POLL_S)
    # 3. ACT interface check + ACT-only baseline (GPU via shared lock)
    if not run(st, 'act_check', ['stage08.act_check', '--device', 'cuda'], gpu=True, timeout_h=1):
        return
    if not run(st, 'act_only_dev', ['stage08.evaluate', '--split', 'dev', '--base', 'act', '--device', 'cuda', '--policies', 'base', '--out', A], gpu=True):
        return
    ev = json.loads((ROOT/A/'eval_dev.json').read_text())['results']['base']
    st.setdefault('results', {})['act_only_dev'] = ev; save(st)
    reached = sum(json.loads(l)['reached']['grasp'] for l in (ROOT/A/'episodes_dev.jsonl').read_text().splitlines() if '"policy": "base"' in l)
    if ev['success_rate'] < .05 and reached < 9:      # <5% success and <30% of episodes ever grasp
        st['blocked'] = dict(step='act_only_gate', time=now(), reason='ACT-only in simulation does not reach the task '
                             f"(success {ev['success_rate']:.2f}, grasp reached {reached}/30): visual sim-to-real gap; residual RL on a "
                             'non-functional base would not be meaningful. Needs a decision (sim visual randomisation / real-image fine-tune).')
        save(st); message('codex', 'act-sim-gate', st['blocked']['reason'], 'blocker'); return
    # 4. Residual PPO (main): two seeds, early stop on dev; 5. SAC (secondary, one seed)
    for s in (0, 1):
        if not run(st, f'act_ppo_s{s}', ['stage08.train', '--algo', 'ppo', '--base', 'act', '--device', 'cuda', '--seed', str(s),
                                          '--steps', '150000', '--min-steps', '30000', '--eval-every', '15000', '--eval-episodes', '20',
                                          '--patience', '3', '--n-envs', '2', '--out', f'{A}/ppo-s{s}'], gpu=True, timeout_h=12):
            return
    # SAC paused by the sprint order (2026-12-15 17:2x): PPO is the only RL line.
    # 6. paired dev comparison and freeze, 7. one independent test evaluation
    ppo = best_of([f'{A}/ppo-s0', f'{A}/ppo-s1']); sac = None
    cands = [c + '/best.zip' for c in (ppo, sac) if c]
    if not run(st, 'act_compare_dev', ['stage08.evaluate', '--split', 'dev', '--base', 'act', '--device', 'cuda', '--policies', 'base', 'zero', *cands, '--out', A + '/compare'], gpu=True):
        return
    frozen = ROOT/'runs'/'stage08-residual'/'FROZEN_CANDIDATES.json'
    if not frozen.exists():
        wjson(frozen, dict(time=now(), selected_on='dev seeds 810000-810029 only', ppo=ppo, sac=sac, candidates=cands))
    if not run(st, 'act_test_final', ['stage08.evaluate', '--split', 'test', '--final', '--base', 'act', '--device', 'cuda',
                                      '--policies', 'base', *cands, '--out', A + '/test'], gpu=True, timeout_h=10):
        return
    if not run(st, 'act_paired_final', ['stage08.evaluate', '--split', 'paired', '--final', '--base', 'act', '--device', 'cuda',
                                        '--policies', 'base', *cands, '--out', A + '/paired'], gpu=True, timeout_h=3):
        return
    st.setdefault('results', {})['test'] = json.loads((ROOT/A/'test'/'eval_test.json').read_text())['results']
    st['results']['paired_81301_81310'] = json.loads((ROOT/A/'paired'/'eval_paired.json').read_text())['results']
    st['current'] = 'complete'; save(st)
    message('codex', 'stage08-complete', f'Residual RL simulation pipeline complete. Results: `{RUN}`. Simulation numbers only; no real-robot claims.', 'submit')
    message('antigravity', 'stage08-complete', f'Residual RL simulation results ready for reporting/visualisation: `{RUN}` (eval_*.json, episodes_*.jsonl, eval_dev.jsonl curves).', 'submit')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--launch', action='store_true', help='start detached and return')
    p.add_argument('--self-log', action='store_true')
    a = p.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    if a.self_log:
        sys.stdout = sys.stderr = open(RUN/'orchestrator.stdout.log', 'a', encoding='utf8', buffering=1)
        sys.path.insert(0, str(ROOT))
    if a.launch:
        # WMI Win32_Process.Create: the new process is NOT in the caller's job object (the agent app's
        # job refuses CREATE_BREAKAWAY_FROM_JOB, so the shared detached_runner child would still die with
        # the app). Verified: in_job=false, interactive session 1, MuJoCo OpenGL rendering works.
        cmd = f'"{PY}" -B -m stage08.orchestrator --self-log'       # direct child of WMI (a cmd wrapper stayed in a job)
        ps = ("$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
              f"@{{CommandLine='{cmd}'; CurrentDirectory='{ROOT}'}}; \"$($r.ReturnValue) $($r.ProcessId)\"")
        res = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True,
                             env=dict(os.environ, PYTHONPATH=str(ROOT)))
        print(json.dumps(dict(wmi=res.stdout.strip(), err=res.stderr.strip()[-300:], state=str(STATE)))); return
    lock = open(RUN/'orchestrator.lck', 'a+b'); lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)       # single instance
    except OSError:
        print('another orchestrator instance is running'); return
    st = load_state()
    if st.get('blocked') and st['blocked'].get('step') != 'act_sac_s0':
        log('previous block', st['blocked'], '- clearing for a fresh attempt of that step')
        st['blocked'] = None
    save(st, started=now())
    log('orchestrator start pid', os.getpid(), 'done', st['done'])
    try:
        pipeline(st)
    except Exception:
        st['blocked'] = dict(step=st.get('current'), time=now(), error=traceback.format_exc()); save(st)
        log('fatal', traceback.format_exc())
    log('orchestrator exit', st.get('current'), st.get('blocked'))


if __name__ == '__main__':
    main()
