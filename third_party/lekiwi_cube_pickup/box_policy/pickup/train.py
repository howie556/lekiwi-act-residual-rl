"""PPO pickup training on manufacturer SO-101 geometry and LeKiwi action adapter."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from box_policy.pickup.env import PickupEnv,ROOT

OUT=ROOT/'box_policy/runs/pickup'

class Policy(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(19,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.actor=nn.Linear(64,6);self.critic=nn.Linear(64,1);self.logstd=nn.Parameter(torch.full((6,),-.8))
    def forward(self,x):
        h=self.net(x);return torch.distributions.Normal(self.actor(h),self.logstd.exp()),self.critic(h).squeeze(-1)


def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=2048);p.add_argument('--size',type=float,default=.03);p.add_argument('--seed',type=int,default=1);p.add_argument('--warm-start',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(a.seed)
    env=PickupEnv(a.size);model=Policy();opt=torch.optim.Adam(model.parameters(),lr=3e-4)
    if a.warm_start:
        demos=torch.load(OUT/'demos.pt',weights_only=False)
        if not demos or not all(d.get('success') for d in demos):raise RuntimeError('Warm start requires successful pickup demonstrations')
        observations=torch.tensor(np.concatenate([d['obs'] for d in demos]),dtype=torch.float32)
        actions=np.concatenate([d['actions'][:,:6] for d in demos])
        measured=observations[:,:6].numpy()*[20,80,82,95,180,100]
        labels=torch.tensor(np.arctanh(np.clip((actions-measured)/[2,2,2,2,2,5],-.95,.95)),dtype=torch.float32)
        for iteration in range(1000):
            indices=torch.randint(len(observations),(64,));dist,_=model(observations[indices])
            loss=(dist.mean-labels[indices]).square().mean();opt.zero_grad();loss.backward();opt.step()
        model.logstd.data.fill_(-2.5)
        torch.save(model.state_dict(),OUT/'ppo_warm_start.pt')
        print('PICKUP PPO DEMONSTRATION WARM START:',len(demos),'successful episodes; residual action MSE',float(loss.detach()),flush=True)
    if a.resume:
        model.load_state_dict(torch.load(OUT/'ppo.pt',weights_only=True))
        print('RESUMED pickup PPO checkpoint',flush=True)
    obs,info=env.reset(seed=a.seed)
    if not info['target_visible']:raise RuntimeError('No target camera detection: training not started')
    print('PICKUP PPO STARTED: SO101 manufacturer mesh; front-edge mount; real degree/percent adapter; camera target + joints.',flush=True)
    history=[];began=time.monotonic()
    try:
        for update in range(max(1,a.steps//64)):
            rollout=[]
            for step in range(64):
                state=torch.tensor(obs);dist,value=model(state)
                with torch.no_grad():raw=dist.sample();lp=dist.log_prob(raw).sum()
                # Learned residuals are converted to absolute real-robot targets here.
                q=env.joints();goal=q+np.tanh(raw.numpy())*np.array([2,2,2,2,2,5])
                nxt,reward,done,truncated,info=env.step(np.r_[goal,0,0,0])
                rollout.append((obs,raw.numpy(),float(lp),float(value.detach()),reward,done or truncated))
                obs=nxt
                if step%16==0:print('pickup rollout',update,step,info,flush=True)
                if done or truncated:history.append(info);obs,info=env.reset()
            with torch.no_grad():_,v=model(torch.tensor(obs))
            next_value=float(v);gae=0;advantages=[]
            for r in reversed(rollout):
                mask=1-float(r[5]);delta=r[4]+.99*next_value*mask-r[3]
                gae=delta+.99*.95*mask*gae;advantages.insert(0,gae);next_value=r[3]
            states=torch.tensor(np.stack([r[0] for r in rollout]));actions=torch.tensor(np.stack([r[1] for r in rollout]));old=torch.tensor([r[2] for r in rollout]);adv=torch.tensor(advantages)
            returns=adv+torch.tensor([r[3] for r in rollout]);adv=(adv-adv.mean())/(adv.std()+1e-8)
            for _ in range(4):
                dist,values=model(states);ratio=(dist.log_prob(actions).sum(-1)-old).exp()
                loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+.5*(values-returns).square().mean()-.001*dist.entropy().sum(-1).mean()
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step()
            status={'algorithm':'PPO','stage':'pickup','update':update,'steps':(update+1)*64,'loss':float(loss.detach()),'completed_episodes':len(history),'successes':sum(r['success'] for r in history),'elapsed_s':time.monotonic()-began,'trained_pickup_validated':False}
            torch.save(model.state_dict(),OUT/'ppo.pt');(OUT/'training_status.json').write_text(json.dumps(status,indent=2)+'\n')
            with (OUT/'metrics.jsonl').open('a') as f:f.write(json.dumps(status)+'\n')
            print('PICKUP PPO UPDATE',json.dumps(status),flush=True)
    finally:env.close()
if __name__=='__main__':main()
