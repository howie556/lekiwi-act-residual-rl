"""Finish workspace training, then validate across independent seeds and cube sizes."""
import json,time,subprocess,os
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'box_policy/runs/pickup';PY='/home/team8/miniforge3/envs/ros_mujoco/bin/python'
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='2'
def run(*args):subprocess.run([PY,'-u',*args],cwd=ROOT,check=True)
def wait_for(path):
 while not path.exists():time.sleep(3)
def main():
 # Preliminary normalized-policy validation runs while collection continues.
 for step in [500,1000,1500]:
  checkpoint=OUT/f'act_precision/checkpoint_{step}';wait_for(checkpoint/'normalization.json')
  run('-m','box_policy.pickup.evaluate','--checkpoint',str(checkpoint),'--episodes','4','--seed','50','--size','.03','--initial-camera-only','--result-name',f'precision_validation_{step}.json')
 while True:
  try:results=json.loads((OUT/'workspace_collection.json').read_text())
  except (FileNotFoundError,json.JSONDecodeError):results=[]
  if len(results)>=80:break
  time.sleep(3)
 demos=torch.load(OUT/'expanded_demos.pt',weights_only=False)+torch.load(OUT/'workspace_demos.pt',weights_only=False)
 torch.save(demos,OUT/'generalized_demos.pt')
 counts={s:sum(r['success'] for r in json.loads((OUT/f'precision_validation_{s}.json').read_text())) for s in [500,1000,1500]};best=max(counts,key=counts.get)
 run('-m','box_policy.pickup.precision_train','--steps','2000','--warm-start',str(OUT/f'act_precision/checkpoint_{best}'),'--demos',str(OUT/'generalized_demos.pt'),'--out',str(OUT/'act_workspace'))
 for step in [500,1000,1500,2000]:
  for size in ['.025','.03','.035']:
   run('-m','box_policy.pickup.evaluate','--checkpoint',str(OUT/f'act_workspace/checkpoint_{step}'),'--episodes','4','--seed','500','--size',size,'--workspace','--initial-camera-only','--result-name',f'workspace_validation_{step}_{size}.json')
 scores={s:sum(r['success'] for size in ['.025','.03','.035'] for r in json.loads((OUT/f'workspace_validation_{s}_{size}.json').read_text())) for s in [500,1000,1500,2000]};best=max(scores,key=scores.get)
 checkpoint=OUT/f'act_workspace/checkpoint_{best}'
 (OUT/'workspace_selection.json').write_text(json.dumps({'validation_successes_out_of_12':scores,'selected_step':best,'checkpoint':str(checkpoint)},indent=2))
 for size in ['.025','.03','.035']:
  run('-m','box_policy.pickup.evaluate','--checkpoint',str(checkpoint),'--episodes','10','--seed','1000','--size',size,'--workspace','--initial-camera-only','--result-name',f'workspace_test_{size}.json')
 report={'training_demonstrations':len(demos),'validation_scores':scores,'selected_checkpoint':str(checkpoint),'tests':{}}
 for size in ['.025','.03','.035']:
  data=json.loads((OUT/f'workspace_test_{size}.json').read_text());report['tests'][size]={'successes':sum(r['success'] for r in data),'episodes':len(data),'failures':[r for r in data if not r['success']]}
 report['real_robot_validated']=False;report['scripted_runtime_fallback']=False
 (OUT/'workspace_report.json').write_text(json.dumps(report,indent=2));print('FINAL WORKSPACE REPORT',report,flush=True)
if __name__=='__main__':main()
