"""Autonomous task verification of the success-trained Cartesian ACT controller."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import argparse,json
from pathlib import Path
from box_policy.pickup.evaluate_cartesian import evaluate
from box_policy.pickup.env import ROOT

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',default=str(ROOT/'box_policy/runs/pickup/cartesian_act_success/checkpoint_3000'));p.add_argument('--seed',type=int,default=63000);p.add_argument('--episodes',type=int,default=6);a=p.parse_args();out=ROOT/'box_policy/runs/pickup/cartesian_act_success';report={'checkpoint':a.checkpoint,'runtime_scripted_fallback':False,'physical_robot_tested':False,'base_parked':True,'test_seed':a.seed,'tests':{}}
 for size in [.025,.0275,.03,.0325,.035]:
  rows=evaluate(a.checkpoint,seed=a.seed,episodes=a.episodes,size=size,workspace=True);(out/f'active_{a.seed}_{size}.json').write_text(json.dumps(rows,indent=2));report['tests'][str(size)]={'successful_pickups':sum(r['success'] for r in rows),'total_scenes':len(rows),'pickup_attempts':sum('error' not in r for r in rows),'unreachable_resets':sum('not reachable' in r.get('error','') for r in rows),'marker_not_detected':sum('detect target' in r.get('error','') for r in rows),'disturbed_distractors':sum(r.get('wrong_object_moved',False) for r in rows)};(out/'active_task_report.json').write_text(json.dumps(report,indent=2));print('ACTIVE PICKUP',size,report['tests'][str(size)],flush=True)
 report['completed']=True;report['successful_pickups']=sum(r['successful_pickups'] for r in report['tests'].values());report['total_scenes']=sum(r['total_scenes'] for r in report['tests'].values());report['pickup_attempts']=sum(r['pickup_attempts'] for r in report['tests'].values());(out/'active_task_report.json').write_text(json.dumps(report,indent=2));print('ACTIVE FINAL',report,flush=True)
if __name__=='__main__':main()
