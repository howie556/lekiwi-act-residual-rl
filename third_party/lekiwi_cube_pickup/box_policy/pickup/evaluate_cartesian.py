"""Pure learned-controller evaluation; no demonstration teacher or scripted fallback."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import argparse,json
from pathlib import Path
import numpy as np,torch
from box_policy.pickup.cartesian_loop import CartesianLoop
from box_policy.pickup.sac_factory import make
from box_policy.pickup.env import ROOT

def evaluate(act,weights=None,seed=900,episodes=6,size=.03,workspace=True):
 torch.set_num_threads(1);loop=CartesianLoop(act,size);policy=None;results=[]
 if weights:
  policy,_=make();policy.load_state_dict(torch.load(weights,weights_only=False)['policy']);policy.eval()
 try:
  for i in range(episodes):
   try:state=loop.reset(seed+i,workspace)
   except RuntimeError as error:results.append({'seed':seed+i,'size':size,'success':False,'error':str(error)});continue
   maximum=0
   for t in range(200):
    if policy:
     with torch.no_grad():_,_,mean=policy.actor({'observation.state':torch.tensor(state)[None]});action=torch.tanh(mean)[0].numpy()
    else:action=np.zeros(5)
    state,reward,done,info=loop.step(action);maximum=max(maximum,info['lift_m'])
    if done:break
   info.update(seed=seed+i,size=size,max_lift_m=maximum,scripted_runtime_fallback=False,policy='ACT Cartesian + SAC + history + IK' if weights else 'ACT Cartesian + IK');results.append(info);print('CARTESIAN LEARNED EVAL',info,flush=True)
 finally:loop.close()
 return results

def main():
 p=argparse.ArgumentParser();p.add_argument('--act',default=str(ROOT/'box_policy/runs/pickup/cartesian_act'));p.add_argument('--weights');p.add_argument('--seed',type=int,default=900);p.add_argument('--episodes',type=int,default=6);p.add_argument('--size',type=float,default=.03);p.add_argument('--narrow',action='store_true');p.add_argument('--result',required=True);a=p.parse_args();rows=evaluate(a.act,a.weights,a.seed,a.episodes,a.size,not a.narrow);Path(a.result).write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
