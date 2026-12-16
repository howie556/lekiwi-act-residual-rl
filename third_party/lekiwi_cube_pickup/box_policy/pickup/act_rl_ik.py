"""Frozen ACT sequencing + PPO Cartesian corrections + differential IK.
RL observes only robot feedback, camera-derived target memory and ACT proposals.
Rewards integrate over a chunk; there is no scripted pickup fallback.
"""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np,torch,mujoco
from torch import nn
from box_policy.pickup.env import PickupEnv,ROOT
from box_policy.pickup.ik_actions import CartesianIK
from lerobot.policies.act.modeling_act import ACTPolicy
OUT=ROOT/'box_policy/runs/pickup/act_rl_ik'

class SequencePolicy(nn.Module):
 def __init__(self):
  super().__init__();self.body=nn.Sequential(nn.Linear(27,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh());self.actor=nn.Linear(128,5);self.value=nn.Linear(128,1);self.logstd=nn.Parameter(torch.full((5,),-2.))
  nn.init.zeros_(self.actor.weight);nn.init.zeros_(self.actor.bias)
 def forward(self,x):
  h=self.body(x);return torch.distributions.Normal(self.actor(h),self.logstd.exp()),self.value(h).squeeze(-1)

class SequenceLoop:
 def __init__(self,checkpoint,size=.03,chunk=10,cartesian_limit=.015):
  self.env=PickupEnv(size);self.ik=CartesianIK(self.env);self.act=ACTPolicy.from_pretrained(checkpoint);self.act.eval();self.chunk=chunk;self.checkpoint=str(checkpoint)
  path=Path(checkpoint)/'normalization.json';self.norm=json.loads(path.read_text()) if path.exists() else None
  # State normalization is fixed from demonstrations and saved with each RL run.
  path=ROOT/'box_policy/runs/pickup/act_precision/checkpoint_500/normalization.json'
  stats=json.loads(path.read_text());self.om=np.asarray(stats['observation_mean']);self.os=np.asarray(stats['observation_std'])
  self.steps=0;self.cartesian_limit=cartesian_limit
 def reset(self,seed,workspace=False):
  self.env.render_observations=True
  self.obs,self.info=self.env.reset(seed=seed,options={'spawn_x_range':[.22,.34],'spawn_y_range':[-.065,.065],'hover_xy_jitter':.015,'hover_height':float(np.random.default_rng(seed+42).uniform(.065,.1))} if workspace else None)
  if not self.env.visible:raise RuntimeError('Camera cannot detect target at reset')
  self.env.render_observations=False;self.act.reset();self.steps=0;self.propose();return self.state()
 def propose(self):
  ob=self.obs
  if self.norm:ob=((ob-np.asarray(self.norm['observation_mean']))/np.asarray(self.norm['observation_std'])).astype(np.float32)
  with torch.no_grad():prediction=self.act.predict_action_chunk({'observation.state':torch.tensor(ob[:6])[None],'observation.environment_state':torch.tensor(ob[6:])[None]})[0,:self.chunk].numpy()
  if self.norm:self.targets=prediction*np.asarray(self.norm['action_std'])+np.asarray(self.norm['action_mean'])
  else:self.targets=self.env.action_space.low+(np.clip(prediction,-1,1)+1)/2*(self.env.action_space.high-self.env.action_space.low)
  self.targets=np.clip(self.targets,self.env.action_space.low,self.env.action_space.high)
  saved=self.env.data.qpos.copy();positions=[]
  for target in self.targets:
   self.env.data.qpos[self.env.qadr]=self.env.to_model(target[:6]);mujoco.mj_forward(self.env.model,self.env.data);positions.append(self.env.ee())
  self.env.data.qpos[:]=saved;mujoco.mj_forward(self.env.model,self.env.data);self.positions=np.asarray(positions)
 def state(self):
  relative=self.positions[[0,-1]]-self.env.ee();relative[:,:2]=relative[:,:2]@self.env.planar_R
  return np.r_[(self.obs-self.om)/self.os,relative.ravel()/.1,self.targets[[0,-1],5]/100].astype(np.float32)
 def step(self,correction):
  a=np.clip(correction,-1,1);offset=a[:3]*self.cartesian_limit;offset[:2]=self.env.planar_R@offset[:2];reward=0;gamma=.99;trace=[]
  for i,target in enumerate(self.targets):
   goal=self.positions[i]+offset;delta=goal-self.env.ee();delta[:2]=self.env.planar_R.T@delta[:2];q=self.env.joints()
   action=np.r_[np.clip(delta/.005,-1,1),np.clip((target[4]+a[3]*5-q[4])/2,-1,1),np.clip((target[5]+a[4]*15-q[5])/5,-1,1)]
   self.obs,r,done,trunc,self.info=self.ik.step(action);reward+=gamma**i*r;self.steps+=1
   trace.append({'reward':r,'success':self.info['success'],'lift_m':self.info['lift_m'],'bilateral_grasp':self.info['bilateral_grasp']})
   if done or trunc:break
  ended=done or trunc;discount=gamma**len(trace)
  if not ended:self.propose()
  return self.state(),reward,ended,self.info,discount,trace
 def close(self):self.env.close()

def evaluate(checkpoint,rl_checkpoint=None,episodes=6,seed=700,size=.03,result='evaluation.json',workspace=False):
 torch.set_num_threads(2);loop=SequenceLoop(checkpoint,size);model=SequencePolicy();results=[]
 if rl_checkpoint:
  model.load_state_dict(torch.load(rl_checkpoint,weights_only=True))
  run_config=Path(rl_checkpoint).parent/'config.json'
  if run_config.exists():
   saved=json.loads(run_config.read_text());loop.cartesian_limit=saved.get('cartesian_limit_m',.015)
   loop.om=np.asarray(saved['state_normalization']['mean']);loop.os=np.asarray(saved['state_normalization']['std'])
 model.eval()
 for i in range(episodes):
  try:state=loop.reset(seed+i,workspace)
  except RuntimeError as error:results.append({'seed':seed+i,'success':False,'error':str(error)});continue
  while True:
   with torch.no_grad():dist,_=model(torch.tensor(state));correction=np.tanh(dist.mean.numpy())
   state,reward,done,info,discount,trace=loop.step(correction)
   if done:break
  info.update(seed=seed+i,cube_size_m=size,steps=loop.steps,act_checkpoint=str(checkpoint),rl_checkpoint=str(rl_checkpoint),runtime_scripted_fallback=False);results.append(info);print('ACT RL IK EVAL',info,flush=True)
 OUT.mkdir(parents=True,exist_ok=True);(OUT/result).write_text(json.dumps(results,indent=2));loop.close();return results

def main():
 global OUT
 p=argparse.ArgumentParser();p.add_argument('--out',default=str(OUT));p.add_argument('--cartesian-limit',type=float,default=.015);p.add_argument('--resume');p.add_argument('--sizes',nargs='+',type=float,default=[.03]);p.add_argument('--act',default=str(ROOT/'box_policy/runs/pickup/act_selected'));p.add_argument('--updates',type=int,default=32);p.add_argument('--seed',type=int,default=310);p.add_argument('--evaluate',action='store_true');p.add_argument('--checkpoint');p.add_argument('--episodes',type=int,default=6);p.add_argument('--size',type=float,default=.03);p.add_argument('--workspace',action='store_true');p.add_argument('--result',default='evaluation.json');a=p.parse_args();OUT=Path(a.out);OUT.mkdir(parents=True,exist_ok=True)
 if a.evaluate:evaluate(a.act,a.checkpoint,a.episodes,a.seed,a.size,a.result,a.workspace);return
 torch.set_num_threads(2);torch.manual_seed(a.seed);model=SequencePolicy()
 if a.resume:model.load_state_dict(torch.load(a.resume,weights_only=True))
 opt=torch.optim.Adam(model.parameters(),lr=5e-5);loops=[SequenceLoop(a.act,s,cartesian_limit=a.cartesian_limit) for s in a.sizes];loop=loops[0];history=[];logs=[];begin=time.monotonic();steps=0;rejected=[]
 def start_episode(index):
  selected=loops[index%len(loops)]
  for attempt in range(50):
   seed=a.seed+index*53+attempt
   try:return selected,selected.reset(seed,a.workspace)
   except RuntimeError as error:rejected.append({'seed':seed,'size':selected.env.size,'error':str(error)})
  raise RuntimeError('No feasible camera-visible reset after 50 attempts')
 loop,state=start_episode(0)
 provenance={'act_checkpoint':str(Path(a.act).resolve()),'act_weights_sha256':hashlib.sha256((Path(a.act)/'model.safetensors').read_bytes()).hexdigest(),'chunk_size':10,'control_hz':10,'RL_action':'Cartesian offset xyz +/-15 mm, wrist +/-5 degrees, gripper +/-15 percent per sequence','reward_assignment':'discounted sum of per-step rewards over ACT chunk; semi-Markov PPO discount gamma**chunk_steps','cartesian_limit_m':a.cartesian_limit,'resume_weights':a.resume,'cube_sizes_m':a.sizes,'workspace_randomization':a.workspace,'state_normalization':{'mean':loop.om.tolist(),'std':loop.os.tolist()},'runtime_scripted_fallback':False,'ground_truth_policy_inputs':False,'physical_deployment_validated':False}
 (OUT/'config.json').write_text(json.dumps(provenance,indent=2))
 try:
  for update in range(a.updates):
   buffer=[]
   for sequence in range(32):
    st=torch.tensor(state)
    with torch.no_grad():dist,value=model(st);raw=dist.sample();lp=dist.log_prob(raw).sum()
    nxt,reward,done,info,discount,trace=loop.step(np.tanh(raw.numpy()));steps+=len(trace);buffer.append((st,raw,float(lp),float(value),reward,done,discount));logs.append({'sequence':len(logs),'reward':reward,'steps':len(trace),'episode_success':info['success'],'correction':np.tanh(raw.numpy()).tolist(),'trace':trace});state=nxt
    if done:history.append({**info,'cube_size_m':loop.env.size});loop,state=start_episode(len(history))
   with torch.no_grad():_,value=model(torch.tensor(state))
   nv=float(value);gae=0;advantages=[]
   for r in reversed(buffer):
    mask=1-float(r[5]);delta=r[4]+r[6]*nv*mask-r[3];gae=delta+r[6]*.95*mask*gae;advantages.insert(0,gae);nv=r[3]
   st=torch.stack([r[0] for r in buffer]);ac=torch.stack([r[1] for r in buffer]);old=torch.tensor([r[2] for r in buffer]);adv=torch.tensor(advantages);returns=adv+torch.tensor([r[3] for r in buffer]);adv=(adv-adv.mean())/(adv.std()+1e-8)
   for _ in range(4):
    dist,value=model(st);ratio=(dist.log_prob(ac).sum(-1)-old).exp();loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+.5*(value-returns).square().mean()-.001*dist.entropy().sum(-1).mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step()
   status={'algorithm':'ACT sequence prior + PPO corrections + IK','update':update+1,'total_updates':a.updates,'environment_steps':steps,'episodes':len(history),'successes':sum(r['success'] for r in history),'reset_rejections':len(rejected),'cube_sizes_m':a.sizes,'elapsed_s':time.monotonic()-begin,'loss':float(loss.detach())};print(status,flush=True);(OUT/'status.json').write_text(json.dumps(status,indent=2));torch.save(model.state_dict(),OUT/'latest.pt');torch.save(model.state_dict(),OUT/f'checkpoint_{update+1}.pt');(OUT/'sequence_rewards.json').write_text(json.dumps(logs));(OUT/'reset_rejections.json').write_text(json.dumps(rejected));(OUT/'episode_results.json').write_text(json.dumps(history,indent=2))
 finally:
  for instance in loops:instance.close()
if __name__=='__main__':main()
