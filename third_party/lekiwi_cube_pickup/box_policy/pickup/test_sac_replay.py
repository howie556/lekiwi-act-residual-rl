"""Verify return horizons, episode separation, replay wrap and official SAC batch compatibility."""
import numpy as np,torch
from box_policy.pickup.sac_replay import Replay,NStep
from box_policy.pickup.sac_factory import make
from box_policy.pickup.cartesian_loop import STATE_DIM

def main():
 torch.set_num_threads(1);replay=Replay(8);writer=NStep(replay,n=3,gamma=.5)
 for i,reward in enumerate([1,2,3,4]):writer.push(np.full(STATE_DIM,i),np.zeros(5),reward,np.full(STATE_DIM,i+1),i==3)
 assert len(replay)==4 and not writer.pending
 assert np.allclose([r[2] for r in replay.items],[2.75,4.5,5,4])
 assert [r[4] for r in replay.items]==[False,True,True,True]
 assert [r[3][0] for r in replay.items]==[3,4,4,4]
 writer.push(np.zeros(STATE_DIM),np.zeros(5),10,np.ones(STATE_DIM),True)
 assert replay.items[-1][2]==10 and not writer.pending
 small=Replay(2)
 for i in range(3):small.add(np.zeros(STATE_DIM),np.zeros(5),i,np.zeros(STATE_DIM),False)
 assert len(small)==2 and sorted(r[2] for r in small.items)==[1,2]
 policy,algorithm=make();batch=replay.sample(8,np.random.default_rng(0));stats=algorithm.update(iter([batch]));assert all(np.isfinite(v) for v in stats.losses.values())
 assert batch['state']['observation.state'].shape==(8,STATE_DIM)
 print('Passed: n-step rewards, terminal isolation, buffer wrap, official SAC finite update, memory feature shape',STATE_DIM)
if __name__=='__main__':main()
