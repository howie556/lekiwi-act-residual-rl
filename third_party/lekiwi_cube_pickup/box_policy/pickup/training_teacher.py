"""Training-only corrective labels. Never imported by autonomous evaluation."""
import numpy as np,mujoco
class CorrectiveTeacher:
 def __init__(self,loop):
  self.loop=loop;self.phase=0;env=loop.env;target=env.target_estimate.copy();down,_=env.ik(target,env.joints());closed=down.copy();closed[5]=0;lift,_=env.ik(target+[0,0,.08],closed);lift[5]=0;self.goals=[down,closed,lift];self.positions=[];saved=env.data.qpos.copy()
  for q in self.goals:
   env.data.qpos[env.qadr]=env.to_model(q);mujoco.mj_forward(env.model,env.data);position=env.ee();position[:2]=env.planar_R.T@position[:2];self.positions.append(position)
  env.data.qpos[:]=saved;mujoco.mj_forward(env.model,env.data)
 def action(self):
  loop=self.loop
  if self.phase==0 and np.linalg.norm(loop.obs[-3:]-self.positions[0])<.006:self.phase=1
  if self.phase==1 and loop.env._contacts():self.phase=2
  goal=self.goals[self.phase];return loop.residual_for(self.positions[self.phase],goal[4],goal[5])
