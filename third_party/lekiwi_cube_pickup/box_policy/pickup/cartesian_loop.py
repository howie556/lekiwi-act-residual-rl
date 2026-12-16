"""Direct Cartesian ACT prior + per-step residual + IK, with finite observation memory."""
from collections import deque
from pathlib import Path
import json,numpy as np,torch
from box_policy.pickup.env import PickupEnv
from box_policy.pickup.ik_actions import CartesianIK
from box_policy.pickup.cartesian_act import history_features,HISTORY
from lerobot.policies.act.modeling_act import ACTPolicy

MEMORY=8
STATE_DIM=33*MEMORY
class CartesianLoop:
 def __init__(self,checkpoint,size=.03):
  self.env=PickupEnv(size);self.ik=CartesianIK(self.env);self.act=ACTPolicy.from_pretrained(checkpoint);self.act.eval();self.norm=json.loads((Path(checkpoint)/'normalization.json').read_text());self.om=np.asarray(self.norm['observation_mean']);self.os=np.asarray(self.norm['observation_std']);self.am=np.asarray(self.norm['action_mean']);self.ast=np.asarray(self.norm['action_std']);self.act_history=deque(maxlen=HISTORY);self.memory=deque(maxlen=MEMORY);self.last_action=np.zeros(5);self.index=0;self.steps=0
 def propose(self):
  state,environment=history_features(self.act_history,self.om,self.os)
  with torch.no_grad():prediction=self.act.predict_action_chunk({'observation.state':torch.tensor(state)[None],'observation.environment_state':torch.tensor(environment)[None]})[0].numpy()
  self.proposal=prediction*self.ast+self.am;self.reference=self.obs[12:15]+self.obs[-3:];self.index=0
 def frame(self):
  index=min(self.index,len(self.proposal)-1);relative=self.proposal[[index,-1],:3]+self.reference-self.obs[-3:]
  return np.r_[(self.obs-self.om)/self.os,relative.ravel()/.1,self.proposal[[index,-1],4]/100,index/10,self.last_action].astype(np.float32)
 def state(self):return np.concatenate(self.memory).astype(np.float32)
 def reset(self,seed,workspace=True):
  settings={'spawn_x_range':[.23,.33],'spawn_y_range':[-.055,.055],'hover_xy_jitter':.01,'hover_height':float(np.random.default_rng(seed+42).uniform(.07,.10))} if workspace else None
  self.env.render_observations=True;self.obs,info=self.env.reset(seed=seed,options=settings)
  if not self.env.visible:raise RuntimeError('Camera cannot detect target marker')
  self.env.render_observations=False;self.act.reset();self.steps=0;self.last_action=np.zeros(5);self.act_history.clear();self.act_history.extend([self.obs.copy() for _ in range(HISTORY)]);self.propose();self.memory.clear();self.memory.extend([self.frame().copy() for _ in range(MEMORY)]);return self.state()
 def residual_for(self,local_position,wrist,gripper):
  target=self.proposal[self.index]
  return np.clip(np.r_[(np.asarray(local_position)-(target[:3]+self.reference))/.06,(wrist-target[3])/20,(gripper-target[4])/100],-1,1).astype(np.float32)
 def step(self,residual):
  a=np.clip(np.asarray(residual,float),-1,1)
  if a.shape!=(5,) or not np.isfinite(a).all():raise ValueError('Five finite residuals required')
  target=self.proposal[self.index];goal=target[:3]+self.reference+a[:3]*.06;ee=self.obs[-3:];delta=goal-ee;q=self.env.joints()
  command=np.r_[np.clip(delta/.005,-1,1),np.clip((target[3]+a[3]*20-q[4])/2,-1,1),np.clip((target[4]+a[4]*100-q[5])/5,-1,1)]
  self.obs,reward,done,trunc,info=self.ik.step(command);self.steps+=1;self.last_action=a;self.act_history.append(self.obs.copy());self.index+=1
  if self.index==len(self.proposal) and not(done or trunc):self.propose()
  self.memory.append(self.frame());return self.state(),reward,done or trunc,info
 def close(self):self.env.close()
