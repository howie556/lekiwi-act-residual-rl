"""Check Cartesian frame mapping, finite commands and hardware bounds without motor I/O."""
import numpy as np
from box_policy.pickup.env import PickupEnv
from box_policy.pickup.ik_actions import CartesianIK

def main():
 env=PickupEnv(render_observations=False)
 for yaw in [-150,0,120]:
  env.reset(seed=1,options={'approach_yaw_deg':yaw});adapter=CartesianIK(env)
  for axis in range(5):
   for sign in [-1,1]:
    action=np.zeros(5);action[axis]=sign;command=adapter.command(action)
    assert command.shape==(9,) and np.isfinite(command).all()
    assert np.all(command[:6]>=env.limits[:,0]-1e-9) and np.all(command[:6]<=env.limits[:,1]+1e-9)
    assert np.all(command[6:]==0)
    assert np.max(np.abs(command[:5]-env.joints()[:5]))<=2.00001
    if axis<3:
     original=env.data.qpos.copy();start=env.ee();env.data.qpos[env.qadr]=env.to_model(command[:6])
     import mujoco
     mujoco.mj_forward(env.model,env.data);delta=env.ee()-start;delta[:2]=env.planar_R.T@delta[:2]
     assert delta[axis]*sign>0,(yaw,axis,sign,delta)
     env.data.qpos[:]=original;mujoco.mj_forward(env.model,env.data)
 env.close();print('IK adapter: frame directions, command bounds and parked base passed across three headings')
if __name__=='__main__':main()
