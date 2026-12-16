"""Plan S3 (dwell 40 + hover-only): skill-target Selective Residual PPO (dx, dy offsets of the IK grasp/place skill targets, active only in align/down/p_align/p_down) + simulated wrist sensor. argv as planV2_launch."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import os, sys, subprocess, json, time
ROOT = str(REPO); name, base, gate, seed, steps, cs, qe = sys.argv[1:8]
out = os.path.join(ROOT, 'runs', 'stage08-act', 'planS3', name); os.makedirs(out, exist_ok=True)
env = dict(os.environ, PYTHONPATH=ROOT, PYTHONUNBUFFERED='1', STAGE08_ADAPT='pose,gripper,visual,camera,servo,jaw,recorder,estimator', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='-1', STAGE08_ACT_QUERY=qe, STAGE08_LEFT_SOURCE='1', STAGE08_SPEED_SCALE='0.5', STAGE08_ACT_LATENCY_STEPS='13', STAGE08_WRIST_SENSOR='1', STAGE08_SKILL_RES='1', STAGE08_SKILL_BOUND='0.02', STAGE08_SKILL_HOVER='1', STAGE08_SKILL_DWELL='40')
cmd = [sys.executable.replace('pythonw.exe', 'python.exe'), '-B', '-m', 'stage08.train', '--algo', 'ppo', '--base', base, '--device', 'cpu', '--seed', seed,
       '--residual-mode', 'cart', '--steps', steps, '--min-steps', '16000', '--eval-every', '8000', '--eval-episodes', '20',
       '--checkpoint-every', '4000', '--patience', '4', '--n-envs', '2', '--subproc', '--n-steps', '256', '--batch-size', '256',
       '--alpha-ramp', '8000', '--cart-scale', cs, '--log-std-init', '-1.0', '--residual-penalty', '0.1', '--threads', '1',
       '--gate-phases', gate, '--phase-bounds', '--carry-start-p', '0.8', '--place-shaping', '3.0', '--obs-v2', '--scene-bank-p', '0.3', '--phase-reward', '1.0', '--out', out]
with open(os.path.join(out, 'stdout.log'), 'a') as log:
    code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=log, creationflags=0x4000 | 0x08000000).returncode
json.dump(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), exit_code=code), open(os.path.join(out, 'launcher_exit.json'), 'w'))
