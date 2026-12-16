"""Per-tick ACT proposals, learned Cartesian corrections, one bounded IK execution."""
import numpy as np
from box_policy.pickup.act_rl_ik import SequenceLoop

class TickLoop(SequenceLoop):
 def __init__(self,checkpoint,size=.03):
  super().__init__(checkpoint,size,cartesian_limit=.12);self.index=0
 def propose(self):
  super().propose();self.index=0
 def state(self):
  index=min(self.index,len(self.positions)-1)
  relative=self.positions[[index,-1]]-self.env.ee();relative[:,:2]=relative[:,:2]@self.env.planar_R
  return np.r_[(self.obs-self.om)/self.os,relative.ravel()/.1,self.targets[[index,-1],5]/100,index/10].astype(np.float32)
 def residual_for(self,position,wrist,gripper):
  delta=np.asarray(position)-self.positions[self.index];delta[:2]=self.env.planar_R.T@delta[:2]
  return np.clip(np.r_[delta/.12,(wrist-self.targets[self.index,4])/20,(gripper-self.targets[self.index,5])/100],-1,1).astype(np.float32)
 def step(self,correction):
  a=np.clip(np.asarray(correction,float),-1,1)
  if a.shape!=(5,) or not np.isfinite(a).all():raise ValueError('Expected five finite residual actions')
  offset=a[:3]*.12;offset[:2]=self.env.planar_R@offset[:2];goal=self.positions[self.index]+offset;delta=goal-self.env.ee();delta[:2]=self.env.planar_R.T@delta[:2];q=self.env.joints();target=self.targets[self.index]
  ik_action=np.r_[np.clip(delta/.005,-1,1),np.clip((target[4]+a[3]*20-q[4])/2,-1,1),np.clip((target[5]+a[4]*100-q[5])/5,-1,1)]
  self.obs,reward,done,trunc,self.info=self.ik.step(ik_action);self.steps+=1;self.index+=1
  if self.index==len(self.targets) and not(done or trunc):self.propose()
  return self.state(),reward,done or trunc,self.info
