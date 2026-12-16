"""Select first-stage RL checkpoint, then train across sizes/workspace and test separately."""
import os,time,json,subprocess
from pathlib import Path
os.environ['MUJOCO_GL']='egl';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='2'
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'box_policy/runs/pickup/act_rl_ik';DEST=ROOT/'box_policy/runs/pickup/act_rl_ik_workspace';PY='/home/team8/miniforge3/envs/ros_mujoco/bin/python'
def run(*args):subprocess.run([PY,'-u','-m','box_policy.pickup.act_rl_ik',*args],cwd=ROOT,check=True)
def wait(path):
 while not path.exists():time.sleep(3)
 time.sleep(2)
def main():
 for step in [8,16,24]:
  ckpt=OUT/f'checkpoint_{step}.pt';wait(ckpt)
  run('--evaluate','--checkpoint',str(ckpt),'--seed','700','--episodes','4','--result',f'validation_{step}.json')
 scores={s:sum(r['success'] for r in json.loads((OUT/f'validation_{s}.json').read_text())) for s in [8,16,24]};best=max(scores,key=scores.get)
 (OUT/'selection.json').write_text(json.dumps({'validation_successes_out_of_4':scores,'selected_update':best},indent=2))
 run('--resume',str(OUT/f'checkpoint_{best}.pt'),'--out',str(DEST),'--updates','40','--seed','20000','--sizes','.025','.03','.035','--workspace','--cartesian-limit','.04')
 # Validation and final test use disjoint seeds; record infeasible resets as failures.
 for step in [10,20,30,40]:
  for size in ['.025','.03','.035']:
   run('--evaluate','--checkpoint',str(DEST/f'checkpoint_{step}.pt'),'--out',str(DEST),'--seed','800','--episodes','4','--size',size,'--workspace','--result',f'validation_{step}_{size}.json')
 scores={s:sum(r['success'] for size in ['.025','.03','.035'] for r in json.loads((DEST/f'validation_{s}_{size}.json').read_text())) for s in [10,20,30,40]};best=max(scores,key=scores.get)
 (DEST/'selection.json').write_text(json.dumps({'validation_successes_out_of_12':scores,'selected_update':best},indent=2))
 for size in ['.025','.03','.035']:
  run('--evaluate','--checkpoint',str(DEST/f'checkpoint_{best}.pt'),'--out',str(DEST),'--seed','2000','--episodes','10','--size',size,'--workspace','--result',f'test_{size}.json')
 report={'validation_scores':scores,'selected_update':best,'scripted_runtime_fallback':False,'real_robot_validated':False,'tests':{}}
 for size in ['.025','.03','.035']:
  r=json.loads((DEST/f'test_{size}.json').read_text());report['tests'][size]={'success':sum(x['success'] for x in r),'trials':len(r),'unreachable':sum('not reachable' in x.get('error','') for x in r)}
 (DEST/'report.json').write_text(json.dumps(report,indent=2));print('HYBRID REPORT',report,flush=True)
if __name__=='__main__':main()
