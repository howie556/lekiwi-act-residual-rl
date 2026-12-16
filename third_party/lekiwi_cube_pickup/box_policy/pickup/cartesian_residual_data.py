"""Supervised residual initialization with ACT and SAC's exact causal history layout."""
import numpy as np,torch,mujoco
from box_policy.pickup.cartesian_loop import CartesianLoop,MEMORY
from box_policy.pickup.cartesian_act import HISTORY
from box_policy.pickup.env import ROOT

def build(checkpoint,out):
 file=out/'bc_examples.pt'
 if file.exists():return torch.load(file,weights_only=False)
 episodes=torch.load(ROOT/'box_policy/runs/pickup/generalized_demos.pt',weights_only=False);loop=CartesianLoop(checkpoint);env=loop.env;states=[];labels=[];scales=np.array([20,80,82,95,180,100])
 for i,ep in enumerate(episodes):
  yaw=ep['info']['approach_yaw_deg']*np.pi/180;R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]]);body=env.model.body('base_plate_layer1-v5-1').id;env.model.body_quat[body]=[np.cos((yaw-np.pi/2)/2),0,0,np.sin((yaw-np.pi/2)/2)];loop.act_history.clear();loop.memory.clear();loop.last_action=np.zeros(5)
  for t,(obs,action) in enumerate(zip(ep['obs'],ep['actions'])):
   loop.obs=obs
   if t==0:loop.act_history.extend([obs.copy() for _ in range(HISTORY)])
   else:loop.act_history.append(obs.copy())
   if t%10==0:loop.propose()
   loop.index=t%10
   if t==0:loop.memory.extend([loop.frame().copy() for _ in range(MEMORY)])
   else:loop.memory.append(loop.frame())
   states.append(loop.state());q=obs[:6]*scales;target=q+np.clip(action[:6]-q,[-2]*5+[-5],[2]*5+[5]);env.data.qpos[env.qadr]=env.to_model(target);mujoco.mj_forward(env.model,env.data);position=env.ee();position[:2]=R.T@position[:2];label=loop.residual_for(position,target[4],target[5]);labels.append(label);loop.last_action=label
  print('CAUSAL RESIDUAL DATA',i+1,len(episodes),flush=True)
 result={'state':np.asarray(states,np.float32),'action':np.asarray(labels,np.float32),'episodes':len(episodes),'training_seeds':[e['info']['seed'] for e in episodes]};torch.save(result,file);loop.close();return result
