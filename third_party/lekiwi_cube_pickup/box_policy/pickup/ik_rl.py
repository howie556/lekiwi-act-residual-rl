"""Demonstration-initialized PPO: RL learns Cartesian actions; IK executes geometry."""
import os
os.environ.setdefault("MUJOCO_GL","egl")
import argparse,json,time
from pathlib import Path
import numpy as np
import mujoco,torch
from torch import nn
from box_policy.pickup.env import PickupEnv,ROOT
from box_policy.pickup.ik_actions import CartesianIK
OUT=ROOT/'box_policy/runs/pickup/ik_rl'
class ActorCritic(nn.Module):
 def __init__(self):
  super().__init__();self.body=nn.Sequential(nn.Linear(19,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh());self.actor=nn.Linear(128,5);self.value=nn.Linear(128,1);self.logstd=nn.Parameter(torch.full((5,),-2.))
 def forward(self,x):
  h=self.body(x);return torch.distributions.Normal(self.actor(h),self.logstd.exp()),self.value(h).squeeze(-1)
def make_labels(env,episodes):
 states=[];labels=[];scale=np.array([20,80,82,95,180,100]);saved=env.data.qpos.copy()
 for ep in episodes:
  yaw=ep['info']['approach_yaw_deg']*np.pi/180;R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
  body=env.model.body('base_plate_layer1-v5-1').id;env.model.body_quat[body]=[np.cos((yaw-np.pi/2)/2),0,0,np.sin((yaw-np.pi/2)/2)]
  for ob,command in zip(ep['obs'],ep['actions']):
   q=ob[:6]*scale;target=q+np.clip(command[:6]-q,[-2]*5+[-5],[2]*5+[5])
   env.data.qpos[env.qadr]=env.to_model(q);mujoco.mj_forward(env.model,env.data);start=env.ee()
   env.data.qpos[env.qadr]=env.to_model(target);mujoco.mj_forward(env.model,env.data);delta=env.ee()-start;delta[:2]=R.T@delta[:2]
   action=np.r_[delta/.005,(target[4]-q[4])/2,(target[5]-q[5])/5]
   states.append(ob);labels.append(np.arctanh(np.clip(action,-.95,.95)))
 env.data.qpos[:]=saved;mujoco.mj_forward(env.model,env.data)
 return np.asarray(states),np.asarray(labels)
def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=12000);p.add_argument('--seed',type=int,default=310);p.add_argument('--demos',default=str(ROOT/'box_policy/runs/pickup/expanded_demos.pt'));a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(2);torch.manual_seed(a.seed);env=PickupEnv();adapter=CartesianIK(env);episodes=torch.load(a.demos,weights_only=False)
 observations,labels=make_labels(env,episodes);mean=observations.mean(0);std=np.maximum(observations.std(0),np.r_[[.01]*12,[.002]*3,[1],[.002]*3]);states=torch.tensor((observations-mean)/std,dtype=torch.float32);labels=torch.tensor(labels,dtype=torch.float32)
 norm={'mean':mean.tolist(),'std':std.tolist(),'action_description':['local_dx','local_dy','dz','wrist_roll_delta','gripper_delta'],'action_scales':adapter.scales.tolist(),'runtime_scripted_trajectory':False}
 (OUT/'normalization.json').write_text(json.dumps(norm,indent=2));model=ActorCritic();opt=torch.optim.Adam(model.parameters(),lr=1e-4)
 for i in range(1500):
  idx=torch.randint(len(states),(128,));dist,_=model(states[idx]);loss=(dist.mean-labels[idx]).square().mean();opt.zero_grad();loss.backward();opt.step()
 torch.save(model.state_dict(),OUT/'bc.pt');print('IK PPO BC initialization',float(loss.detach()),flush=True)
 def reset(seed):
  env.render_observations=True;ob,info=env.reset(seed=seed);env.render_observations=False
  if not env.visible:raise RuntimeError('No camera target at reset')
  return ob
 obs=reset(a.seed);history=[];begin=time.monotonic()
 for update in range(max(1,a.steps//128)):
  buffer=[]
  for t in range(128):
   state=torch.tensor((obs-mean)/std,dtype=torch.float32)
   with torch.no_grad():dist,v=model(state);raw=dist.sample();lp=dist.log_prob(raw).sum()
   nxt,reward,done,trunc,info=adapter.step(np.tanh(raw.numpy()));buffer.append((state,raw,float(lp),float(v),reward,done or trunc));obs=nxt
   if done or trunc:history.append(info);obs=reset(a.seed+len(history))
  with torch.no_grad():_,v=model(torch.tensor((obs-mean)/std,dtype=torch.float32))
  gae=0;nv=float(v);advantages=[]
  for r in reversed(buffer):
   mask=1-float(r[5]);delta=r[4]+.99*nv*mask-r[3];gae=delta+.99*.95*mask*gae;advantages.insert(0,gae);nv=r[3]
  st=torch.stack([r[0] for r in buffer]);ac=torch.stack([r[1] for r in buffer]);old=torch.tensor([r[2] for r in buffer]);adv=torch.tensor(advantages);returns=adv+torch.tensor([r[3] for r in buffer]);adv=(adv-adv.mean())/(adv.std()+1e-8)
  for _ in range(4):
   dist,v=model(st);ratio=(dist.log_prob(ac).sum(-1)-old).exp();loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+.5*(v-returns).square().mean()-.001*dist.entropy().sum(-1).mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step()
  status={'steps':(update+1)*128,'total_steps':a.steps,'episodes':len(history),'successes':sum(r['success'] for r in history),'elapsed_s':time.monotonic()-begin,'loss':float(loss.detach())};print('IK PPO',status,flush=True);(OUT/'status.json').write_text(json.dumps(status));torch.save(model.state_dict(),OUT/'latest.pt')
  if (update+1)%10==0:torch.save(model.state_dict(),OUT/f'checkpoint_{(update+1)*128}.pt')
 env.close()
if __name__=='__main__':main()
