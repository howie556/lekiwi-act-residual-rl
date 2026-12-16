"""Task acceptance for one SAC/ACT/IK controller, followed by fresh-scene verification."""
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import json,time,hashlib
from pathlib import Path
from box_policy.pickup.env import ROOT
from box_policy.pickup.evaluate_cartesian import evaluate
OUT=ROOT/'box_policy/runs/pickup/sac_cartesian_v2';ACT=ROOT/'box_policy/runs/pickup/cartesian_act'
def wait(path):
 deadline=time.monotonic()+1800
 while not path.exists():
  if time.monotonic()>deadline:raise TimeoutError(f'Training did not produce {path}')
  time.sleep(3)
def main():
 candidates=['demonstration_refined.pt','checkpoint_2000.pt','checkpoint_4000.pt','checkpoint_6000.pt'];scores={}
 for name in candidates:
  weights=OUT/name;wait(weights);rows=[]
  for size in [.025,.03,.035]:rows.extend(evaluate(ACT,weights,seed=60000,episodes=3,size=size,workspace=True))
  (OUT/f'acceptance_{weights.stem}.json').write_text(json.dumps(rows,indent=2));scores[name]=sum(r['success'] for r in rows)
 best=max(scores,key=scores.get);weights=OUT/best;selected=OUT/'selected.pt'
 if selected.is_symlink():selected.unlink()
 if not selected.exists():selected.symlink_to(weights.name)
 report={'controller':'Cartesian ACT + official SAC per-tick residual + causal history + bounded IK','selected_checkpoint':str(weights),'acceptance_successes_out_of_9':scores,'scripted_runtime_fallback':False,'physical_robot_tested':False,'base_parked':True,'camera':'initial rendered ArUco pose, retained during grasp; live joint feedback','tests':{}}
 allrows=[]
 for size in [.025,.0275,.03,.0325,.035]:
  rows=evaluate(ACT,weights,seed=61000,episodes=5,size=size,workspace=True);allrows.extend(rows);report['tests'][str(size)]={'successes':sum(r['success'] for r in rows),'episodes':len(rows),'reset_unreachable':sum('not reachable' in r.get('error','') for r in rows),'distractors_moved':sum(r.get('wrong_object_moved',False) for r in rows)};(OUT/f'task_test_{size}.json').write_text(json.dumps(rows,indent=2));(OUT/'task_report.json').write_text(json.dumps(report,indent=2))
 report['successful_pickups']=sum(r['success'] for r in allrows);report['total_test_cases']=len(allrows);report['unreachable_resets']=sum('not reachable' in r.get('error','') for r in allrows);report['completed']=True
 report['general_pickup_validated']=report['successful_pickups']==len(allrows)
 (OUT/'task_report.json').write_text(json.dumps(report,indent=2));print('PICKUP TASK REPORT',json.dumps(report),flush=True)
 manifest={'selected_checkpoint':str(weights),'physical_deployment_ready':False,'files_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ACT/'model.safetensors',ACT/'normalization.json',ROOT/'box_policy/pickup/cartesian_loop.py',ROOT/'box_policy/pickup/ik_actions.py',ROOT/'box_policy/pickup/mount.json',ROOT/'assignment4/config/camera_intrinsics.yaml']}}
 (OUT/'controller_manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
