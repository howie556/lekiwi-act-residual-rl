"""Plan V2 (obs v2: locked t=0 cubes + in-hand cube = FK + frozen grasp offset + slip flag; real timing: 50 % speed, 13-frame ACT latency; dense place shaping, ACT-GC base, left-cube rule, phase bounds + carry-end curriculum): ACT(+gated IK grasp) + Selective Residual PPO on place/release phases (5,6). argv: name base gate seed steps cart_scale query
argv: name act_base gate_phases seed [steps]"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import os, sys, subprocess, json, time
ROOT = str(REPO); name, base, gate, seed, steps, cs, qe = sys.argv[1:8]
out = os.path.join(ROOT, 'runs', 'stage08-act', 'planV2', name); os.makedirs(out, exist_ok=True)
env = dict(os.environ, PYTHONPATH=ROOT, PYTHONUNBUFFERED='1', STAGE08_ADAPT='pose,gripper,visual,camera,servo,jaw,recorder,estimator', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='-1', STAGE08_ACT_QUERY=qe, STAGE08_LEFT_SOURCE='1', STAGE08_SPEED_SCALE='0.5', STAGE08_ACT_LATENCY_STEPS='13')
cmd = [sys.executable.replace('pythonw.exe', 'python.exe'), '-B', '-m', 'stage08.train', '--algo', 'ppo', '--base', base, '--device', 'cpu', '--seed', seed,
       '--residual-mode', 'cart', '--steps', steps, '--min-steps', '16000', '--eval-every', '8000', '--eval-episodes', '20',
       '--checkpoint-every', '4000', '--patience', '2', '--n-envs', '2', '--subproc', '--n-steps', '256', '--batch-size', '256',
       '--alpha-ramp', '8000', '--cart-scale', cs, '--log-std-init', '-2.5', '--residual-penalty', '0.1', '--threads', '1',
       '--gate-phases', gate, '--phase-bounds', '--carry-start-p', '0.8', '--place-shaping', '3.0', '--obs-v2', '--scene-bank-p', '0.3', '--phase-reward', '1.0', '--out', out]
with open(os.path.join(out, 'stdout.log'), 'a') as log:
    code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=log, creationflags=0x4000 | 0x08000000).returncode
json.dump(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), exit_code=code), open(os.path.join(out, 'launcher_exit.json'), 'w'))
