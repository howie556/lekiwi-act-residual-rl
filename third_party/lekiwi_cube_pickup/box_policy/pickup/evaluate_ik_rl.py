"""Evaluate learned RL/BC Cartesian policies with IK and no scripted pickup fallback."""
import argparse,json
import numpy as np,torch
from box_policy.pickup.ik_rl import ActorCritic,OUT
from box_policy.pickup.env import PickupEnv
from box_policy.pickup.ik_actions import CartesianIK

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',default=str(OUT/'latest.pt'));p.add_argument('--seed',type=int,default=700);p.add_argument('--episodes',type=int,default=6);p.add_argument('--size',type=float,default=.03);p.add_argument('--workspace',action='store_true');p.add_argument('--result',default='evaluation.json');a=p.parse_args()
 torch.set_num_threads(2);norm=json.loads((OUT/'normalization.json').read_text());mean=np.asarray(norm['mean']);std=np.asarray(norm['std']);model=ActorCritic();model.load_state_dict(torch.load(a.checkpoint,weights_only=True));model.eval();env=PickupEnv(a.size);adapter=CartesianIK(env);results=[]
 for i in range(a.episodes):
  env.render_observations=True
  try:obs,info=env.reset(seed=a.seed+i,options={'spawn_x_range':[.22,.34],'spawn_y_range':[-.065,.065]} if a.workspace else None)
  except RuntimeError as error:
   results.append({'seed':a.seed+i,'success':False,'error':str(error)});continue
  if not env.visible:
   results.append({'seed':a.seed+i,'success':False,'error':'Target not detected at reset'});continue
  env.render_observations=False;maxlift=0
  for t in range(200):
   with torch.no_grad():dist,_=model(torch.tensor((obs-mean)/std,dtype=torch.float32))
   obs,reward,done,trunc,info=adapter.step(np.tanh(dist.mean.numpy()));maxlift=max(maxlift,info['lift_m'])
   if done or trunc:break
  info.update(seed=a.seed+i,cube_size_m=a.size,max_lift_m=maxlift,checkpoint=a.checkpoint,action_space='Cartesian RL + coupled differential IK',runtime_scripted_fallback=False);results.append(info);print('IK RL EVAL',info,flush=True);(OUT/a.result).write_text(json.dumps(results,indent=2))
 (OUT/a.result).write_text(json.dumps(results,indent=2));env.close()
if __name__=='__main__':main()
