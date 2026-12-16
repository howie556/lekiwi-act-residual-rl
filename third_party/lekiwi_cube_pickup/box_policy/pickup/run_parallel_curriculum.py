"""Select seed-stage policy, run parallel randomized training, then independent evaluation."""
import os,json,subprocess
from pathlib import Path
os.environ['MUJOCO_GL']='egl';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'box_policy/runs/pickup';OLD=BASE/'act_rl_ik';NEW=BASE/'parallel_hybrid';PY='/home/team8/miniforge3/envs/ros_mujoco/bin/python'
def evaluate(checkpoint,out,seed,episodes,size,result,workspace=False):
 command=[PY,'-u','-m','box_policy.pickup.act_rl_ik','--evaluate','--checkpoint',str(checkpoint),'--out',str(out),'--seed',str(seed),'--episodes',str(episodes),'--size',str(size),'--result',result]
 if workspace:command.append('--workspace')
 subprocess.run(command,cwd=ROOT,check=True)
def main():
 for step in [16,24]:evaluate(OLD/f'checkpoint_{step}.pt',OLD,700,4,.03,f'validation_{step}.json')
 scores={step:sum(r['success'] for r in json.loads((OLD/f'validation_{step}.json').read_text())) for step in [8,16,24]};best=max(scores,key=scores.get)
 (OLD/'selection.json').write_text(json.dumps({'scores_out_of_4':scores,'selected':best},indent=2))
 subprocess.run([PY,'-u','-m','box_policy.pickup.parallel_hybrid','--workers','2','--updates','40','--resume',str(OLD/f'checkpoint_{best}.pt')],cwd=ROOT,check=True)
 for step in [10,20,30,40]:
  for size in [.025,.03,.035]:evaluate(NEW/f'checkpoint_{step}.pt',NEW,800,4,size,f'validation_{step}_{size}.json',True)
 scores={step:sum(r['success'] for size in [.025,.03,.035] for r in json.loads((NEW/f'validation_{step}_{size}.json').read_text())) for step in [10,20,30,40]};best=max(scores,key=scores.get)
 (NEW/'selection.json').write_text(json.dumps({'scores_out_of_12':scores,'selected':best},indent=2))
 # Include two cube sizes absent from training; test seeds are disjoint.
 for size in [.025,.0275,.03,.0325,.035]:evaluate(NEW/f'checkpoint_{best}.pt',NEW,2000,6,size,f'test_{size}.json',True)
 report={'selected_checkpoint':str(NEW/f'checkpoint_{best}.pt'),'validation_scores':scores,'runtime_scripted_fallback':False,'physical_deployment_validated':False,'tests':{}}
 for size in [.025,.0275,.03,.0325,.035]:
  rows=json.loads((NEW/f'test_{size}.json').read_text());unreachable=sum('not reachable' in r.get('error','') for r in rows);report['tests'][str(size)]={'success':sum(r['success'] for r in rows),'total':len(rows),'unreachable':unreachable,'failures':[r for r in rows if not r['success']]}
 (NEW/'report.json').write_text(json.dumps(report,indent=2));print('FINAL PARALLEL REPORT',report,flush=True)
if __name__=='__main__':main()
