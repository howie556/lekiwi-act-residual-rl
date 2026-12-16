"""Reward-weighted ACT distillation from physically successful replay trajectories.
Only measured executed rewards determine weights, never a prediction's plausibility.
"""
import argparse,json
from pathlib import Path
import numpy as np,torch
from box_policy.pickup.env import ROOT
from box_policy.pickup.cartesian_act import HISTORY,history_features
from lerobot.policies.act.modeling_act import ACTPolicy
SOURCE=ROOT/'box_policy/runs/pickup/cartesian_act'
RUN=ROOT/'box_policy/runs/pickup/sac_cartesian_v2'
OUT=ROOT/'box_policy/runs/pickup/cartesian_act_success'

def extract():
 norm=json.loads((SOURCE/'normalization.json').read_text())
 cached=OUT/'successful_demonstrations.pt'
 if cached.exists():return torch.load(cached,weights_only=False),norm
 om=np.asarray(norm['observation_mean']);std=np.asarray(norm['observation_std']);rows=torch.load(RUN/'replay.pt',weights_only=False)['demo'];episodes=[];current=None
 metadata=[r for r in json.loads((RUN/'bootstrap_episodes.json').read_text()) if r['success']]
 for state,action,reward,nxt,done in rows:
  frames=np.asarray(state).reshape(8,33);frame=frames[-1];reset=np.allclose(frames,frame[None],atol=1e-6)
  if current is None or reset:
   if current:episodes.append(current)
   current={'obs':[],'actions':[],'reward':[]}
  obs=(frame[:19]*std+om).astype(np.float32);reference=obs[12:15]+obs[-3:];prior_position=frame[19:22]*.1+obs[-3:];desired=prior_position+np.asarray(action[:3])*.06
  label=np.r_[desired-reference,obs[4]*180,np.clip(frame[25]*100+action[4]*100,0,100)]
  current['obs'].append(obs);current['actions'].append(label);current['reward'].append(reward)
 if current:episodes.append(current)
 assert len(episodes)==len(metadata),(len(episodes),len(metadata))
 for ep,info in zip(episodes,metadata):
  for key in ['obs','actions','reward']:ep[key]=np.asarray(ep[key],np.float32)
  ep['info']=info
 return episodes,norm

def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=3000);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(81);rng=np.random.default_rng(81);episodes,norm=extract();torch.save(episodes,OUT/'successful_demonstrations.pt');om=np.asarray(norm['observation_mean']);os=np.asarray(norm['observation_std']);am=np.asarray(norm['action_mean']);ast=np.asarray(norm['action_std']);model=ACTPolicy.from_pretrained(SOURCE);model.train();opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
 for step in range(a.steps):
  samples=[]
  for _ in range(32):
   ep=episodes[rng.integers(len(episodes))];t=int(rng.integers(len(ep['obs'])));hist=ep['obs'][np.maximum(np.arange(t-HISTORY+1,t+1),0)];state,environment=history_features(hist,om,os);ind=np.minimum(np.arange(t,t+10),len(ep['actions'])-1);weights=1+4*np.clip(ep['reward'][ind],0,1)
   samples.append((state,environment,(ep['actions'][ind]-am)/ast,np.arange(t,t+10)>=len(ep['actions']),weights))
  batch={k:torch.tensor(np.stack([s[i] for s in samples]),dtype=torch.bool if i==3 else torch.float32) for i,k in enumerate(['observation.state','observation.environment_state','action','action_is_pad'])};weights=torch.tensor(np.stack([s[4] for s in samples]),dtype=torch.float32);pred,_=model.model(batch);mask=(~batch['action_is_pad']).float()*weights;error=(pred-batch['action']).abs()*torch.tensor([2.,2.,2.,.5,2.]);loss=(error*mask[:,:,None]).sum()/(mask.sum()*6.5).clamp_min(1);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
  if step%100==0:
   report={'step':step+1,'total_steps':a.steps,'weighted_trajectory_loss':float(loss.detach()),'verified_successful_episodes':len(episodes),'source':'executed successful trajectories only','reward_weight':'1 + 4*clip(actual discounted execution reward,0,1)'};print('SUCCESS WEIGHTED ACT',report,flush=True);(OUT/'status.json').write_text(json.dumps(report,indent=2))
  if (step+1)%1000==0:
   dest=OUT/f'checkpoint_{step+1}';model.save_pretrained(dest);(dest/'normalization.json').write_text(json.dumps(norm,indent=2))
 model.save_pretrained(OUT);(OUT/'normalization.json').write_text(json.dumps(norm,indent=2));(OUT/'training_manifest.json').write_text(json.dumps({'verified_successful_episodes':len(episodes),'source_training_seeds':[e['info']['seed'] for e in episodes],'source_replay':str(RUN/'replay.pt'),'not_claimed':'AWAC; this is reward-weighted behavioral cloning of ACT','physical_deployment_verified':False},indent=2))
if __name__=='__main__':main()
