"""Convert successful joint demonstrations to ACT-conditioned residual BC examples.
This supplies supervision only: rewards are never synthesized from old observations.
"""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import json
import numpy as np,torch,mujoco
from box_policy.pickup.sac_loop import TickLoop
from box_policy.pickup.env import ROOT
OUT=ROOT/'box_policy/runs/pickup/sac_baseline'

def build():
 OUT.mkdir(parents=True,exist_ok=True);path=OUT/'bc_examples.pt'
 if path.exists():return torch.load(path,weights_only=False)
 episodes=torch.load(ROOT/'box_policy/runs/pickup/generalized_demos.pt',weights_only=False);loop=TickLoop(ROOT/'box_policy/runs/pickup/act_selected');env=loop.env;states=[];labels=[];scales=np.array([20,80,82,95,180,100])
 def xyz(q):
  env.data.qpos[env.qadr]=env.to_model(q);mujoco.mj_forward(env.model,env.data);return env.ee()
 for n,episode in enumerate(episodes):
  yaw=episode['info']['approach_yaw_deg']*np.pi/180;env.planar_R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]]);body=env.model.body('base_plate_layer1-v5-1').id;env.model.body_quat[body]=[np.cos((yaw-np.pi/2)/2),0,0,np.sin((yaw-np.pi/2)/2)]
  for t,(obs,command) in enumerate(zip(episode['obs'],episode['actions'])):
   q=obs[:6]*scales;env.data.qpos[env.qadr]=env.to_model(q);mujoco.mj_forward(env.model,env.data);loop.obs=obs
   if t%10==0:loop.propose()
   loop.index=t%10;states.append(loop.state());target=q+np.clip(command[:6]-q,[-2]*5+[-5],[2]*5+[5]);position=xyz(target);labels.append(loop.residual_for(position,target[4],target[5]))
  print('RESIDUAL BC CONVERSION',n+1,'/',len(episodes),flush=True)
 examples={'state':np.asarray(states,np.float32),'action':np.asarray(labels,np.float32),'source_episodes':len(episodes),'source_seeds':[e['info']['seed'] for e in episodes]};torch.save(examples,path);loop.close();return examples
if __name__=='__main__':
 torch.set_num_threads(1);r=build();print('BC examples',len(r['state']),flush=True)
