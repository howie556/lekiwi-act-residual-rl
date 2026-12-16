"""Cartesian RL action -> differential IK -> bounded real LeKiwi joint targets.
No object ground truth, phase switch, pickup trajectory, or position lookup is used.
"""
import numpy as np
import mujoco

class CartesianIK:
    action_size=5
    scales=np.array([.005,.005,.005,2.,5.]) # local metres, wrist-roll degrees, gripper percentage
    def __init__(self,env):self.env=env
    def command(self,action):
        a=np.clip(np.asarray(action,float),-1,1)
        if a.shape!=(5,) or not np.isfinite(a).all():raise ValueError('Expected five finite Cartesian actions')
        env=self.env;q=env.joints();delta=a[:3]*self.scales[:3];delta[:2]=env.planar_R@delta[:2]
        # One local DLS solve; use all four positioning joints together.
        jac=np.zeros((3,env.model.nv));rot=np.zeros_like(jac)
        mujoco.mj_jacSite(env.model,env.data,jac,rot,env.site)
        axis=env.data.site_xmat[env.site].reshape(3,3)[:,0]
        skew=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
        # Soft downward tool alignment is an IK constraint, not a movement sequence.
        J=np.vstack([jac[:,env.dadr[:4]],.04*(-skew@rot[:,env.dadr[:4]])])
        task=np.r_[delta,.04*.2*(np.array([0.,0.,-1.])-axis)]
        dq=J.T@np.linalg.solve(J@J.T+.015**2*np.eye(6),task)
        target=q.copy();target[:4]+=np.clip(np.degrees(dq),-2,2)
        target[4]+=a[3]*2.;target[5]+=a[4]*5.
        target=np.clip(target,env.limits[:,0],env.limits[:,1])
        return np.r_[target,0.,0.,0.]
    def step(self,action):return self.env.step(self.command(action))
