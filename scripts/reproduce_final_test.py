"""Re-run the frozen 150-scene paired simulation test (arms A-D) or a subset of it.

Usage:
  python scripts/reproduce_final_test.py --act checkpoints/act_gc_r1_4000 [--seeds 5] [--arms C,B]

Runs on CPU. A full 4-arm x 150-scene run takes many hours; --seeds N runs the first N scenes.
Episodes are written to outputs/<timestamp>/episodes.jsonl and compared with results/test_episodes.jsonl.
"""
import argparse, datetime, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--act', required=True, help='folder holding checkpoints/004000/ (Release asset act_gc_r1_4000.zip)')
    ap.add_argument('--seeds', type=int, default=0, help='first N test scenes (0 = all 150)')
    ap.add_argument('--arms', default='A,B,C,D')
    a = ap.parse_args()
    spec = json.loads((REPO / 'configs/final_test_spec.json').read_text(encoding='utf-8-sig'))
    out = REPO / 'outputs' / datetime.datetime.now().strftime('test_%Y%m%d_%H%M%S')
    shutil.copytree(REPO / 'stage08', out / 'src/stage08', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(REPO / 'weights/residual_ppo_C.zip', out / 'C.zip')
    act = Path(a.act).resolve().as_posix()
    keep = a.arms.split(',')
    spec['arms'] = {k: v for k, v in spec['arms'].items() if k in keep}
    for v in spec['arms'].values():
        if '@' in v['base']:
            v['base'] = v['base'].split(':')[0] + ':' + act + '@4000'
    if a.seeds:
        spec['seeds'] = spec['seeds'][:a.seeds]
    spec['name'] = out.name
    spec['deadline'] = time.time() + 7 * 24 * 3600
    spec['hashes'] = {p.relative_to(out).as_posix(): sha(p) for p in out.rglob('*') if p.is_file()}
    (out / 'spec.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', HF_HUB_OFFLINE='1', MUJOCO_GL=os.environ.get('MUJOCO_GL', 'glfw'),
               PYTHONPATH=os.pathsep.join([str(REPO), str(REPO / 'third_party/lekiwi_cube_pickup')]))
    env.setdefault('TORCH_HOME', str(REPO / 'outputs/torch-cache'))
    subprocess.run([sys.executable, '-B', '-u', str(REPO / 'evaluation/paired.py'), str(out / 'spec.json')], env=env, cwd=out, check=True)
    ref = {(r['seed'], r['arm']): r['success'] for r in map(json.loads, (REPO / 'results/test_episodes.jsonl').read_text().splitlines()) if r}
    got = [json.loads(l) for l in (out / 'episodes.jsonl').read_text().splitlines() if l]
    diff = [(r['seed'], r['arm']) for r in got if ref.get((r['seed'], r['arm'])) != r['success']]
    wins = {k: sum(r['success'] for r in got if r['arm'] == k) for k in spec['arms']}
    print('episodes', len(got), 'successes', wins, 'differing from published:', len(diff))


if __name__ == '__main__':
    main()
