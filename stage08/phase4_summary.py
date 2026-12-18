"""Summarise Phase 4 MuJoCo runs (episodes.jsonl written by stage08.mobile_stack sim).

usage: python -m stage08.phase4_summary runs/phase4_mobile [--md out.md]
All numbers are SIMULATION results. 'success' is the privileged StackEnv judgement; 'vision_ok' is the real-obtainable
front-camera verification of the state machine; they are reported separately.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def load(p):
    return [json.loads(l) for l in Path(p).read_text(encoding='utf-8').splitlines() if l.strip()]


def ev(r, state):
    return [e for e in r['events'] if e['state'] == state]


def stats(rows):
    n = len(rows)
    if not n:
        return None
    grasp = sum(any(e.get('ok') for e in ev(r, 'VERIFY_GRASP')) for r in rows)
    succ = [r for r in rows if r['success']]
    vis = [r for r in rows if any(e.get('vision_ok') for e in ev(r, 'VERIFY_STACK'))]
    done = sum(r['final_state'] == 'DONE' for r in rows)
    fp = sum(1 for r in vis if not r['success']); fn = sum(1 for r in succ if r not in vis)
    base_err = [1000*float(np.linalg.norm(np.subtract(r['robot_pose_W'][:2], r['odom_W'][:2]))) for r in rows]
    yaw_drift = [abs(float(np.degrees(r['robot_pose_W'][2] - r['odom_W'][2]))) for r in rows]
    dec = [d for r in rows for d in r['residual_decisions']]
    mag = {k: [float(np.linalg.norm(d['offset_mm'])) for d in dec if d['kind'] == k] for k in ('grasp', 'place')}
    reasons = Counter(r['events'][-1].get('reason', '').split(':')[1].strip()[:70] if r['final_state'] == 'SAFE_STOP' else 'DONE' for r in rows)
    ms = [1000*r['seconds']/max(r['frames'], 1) for r in rows]
    q = lambda v: (round(float(np.median(v)), 1), round(float(np.percentile(v, 90)), 1)) if v else None
    return dict(n=n, success=len(succ), done_state=done, grasp_verified=grasp, vision_verified=len(vis),
                vision_false_pos=fp, vision_false_neg=fn, safe_stops=n - done,
                xy_err_mm_success_median_p90=q([r['xy_err_mm'] for r in succ]),
                yaw_err_deg_success_median_p90=q([r['yaw_err_deg'] for r in succ]),
                base_odom_err_mm_median_p90=q(base_err), base_yaw_drift_deg_median_p90=q(yaw_drift),
                residual_decisions=dict(grasp=len(mag['grasp']), place=len(mag['place'])),
                residual_offset_mm_median_max=dict((k, (round(float(np.median(v)), 1), round(float(max(v)), 1)) if v else None) for k, v in mag.items()),
                sim_wall_ms_per_frame_median=round(float(np.median(ms)), 1),
                frames_median=int(np.median([r['frames'] for r in rows])), reasons=dict(reasons))


def paired(a, b):
    A = {r['seed']: r for r in a}; B = {r['seed']: r for r in b}; s = sorted(set(A) & set(B))
    both = sum(A[k]['success'] and B[k]['success'] for k in s); only_a = sum(A[k]['success'] and not B[k]['success'] for k in s)
    only_b = sum(B[k]['success'] and not A[k]['success'] for k in s)
    return dict(seeds=len(s), both=both, only_first=only_a, only_second=only_b, neither=len(s) - both - only_a - only_b)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('root', type=Path); ap.add_argument('--md', type=Path)
    a = ap.parse_args()
    out = {}
    for d in sorted(p for p in a.root.iterdir() if (p/'episodes.jsonl').exists()):
        out[d.name] = stats(load(d/'episodes.jsonl'))
    if (a.root/'baseline/episodes.jsonl').exists() and (a.root/'residual_c/episodes.jsonl').exists():
        out['paired_baseline_vs_residual_c'] = paired(load(a.root/'baseline/episodes.jsonl'), load(a.root/'residual_c/episodes.jsonl'))
    if (a.root/'baseline/episodes.jsonl').exists() and (a.root/'shadow/episodes.jsonl').exists():
        B = {r['seed']: r for r in load(a.root/'baseline/episodes.jsonl')}
        S = load(a.root/'shadow/episodes.jsonl')
        same = [r['seed'] for r in S if r['seed'] in B and r['frames'] == B[r['seed']]['frames'] and r['xy_err_mm'] == B[r['seed']]['xy_err_mm']
                and r['final_state'] == B[r['seed']]['final_state']]
        out['shadow_equals_baseline'] = dict(compared=sum(r['seed'] in B for r in S), identical=len(same),
                                             shadow_decisions_logged=sum(len(r['residual_decisions']) for r in S))
    txt = json.dumps(out, indent=1)
    print(txt)
    (a.root/'summary.json').write_text(txt, encoding='utf-8')
    if a.md:
        a.md.write_text('```json\n' + txt + '\n```\n', encoding='utf-8')


if __name__ == '__main__':
    main()
