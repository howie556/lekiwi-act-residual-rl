"""ACT with data normalization for millimetre-sensitive camera-conditioned pickup.
No pose lookup or scripted motion is used by the learned controller.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from box_policy.pickup.env import ROOT
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.configs.types import FeatureType,PolicyFeature

def main():
 p=argparse.ArgumentParser();p.add_argument('--warm-start',default=None);p.add_argument('--steps',type=int,default=3000);p.add_argument('--demos',default=str(ROOT/'box_policy/runs/pickup/expanded_demos.pt'));p.add_argument('--out',default=str(ROOT/'box_policy/runs/pickup/act_precision'));p.add_argument('--seed',type=int,default=17);a=p.parse_args()
 torch.set_num_threads(2);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
 episodes=torch.load(a.demos,weights_only=False);assert all(e['success'] for e in episodes)
 obs=np.concatenate([e['obs'] for e in episodes]);actions=np.concatenate([e['actions'] for e in episodes])
 om=obs.mean(0);os=np.maximum(obs.std(0),np.r_[[.01]*6,[.01]*6,[.002]*3,[1],[.002]*3]);am=actions.mean(0);ast=np.maximum(actions.std(0),[.5,.5,.5,.5,.5,5,.01,.01,1])
 norm={'observation_mean':om.tolist(),'observation_std':os.tolist(),'action_mean':am.tolist(),'action_std':ast.tolist()}
 config=ACTConfig(input_features={'observation.state':PolicyFeature(FeatureType.STATE,(6,)),'observation.environment_state':PolicyFeature(FeatureType.ENV,(13,))},output_features={'action':PolicyFeature(FeatureType.ACTION,(9,))},chunk_size=10,n_action_steps=1,dim_model=128,n_heads=4,dim_feedforward=256,n_encoder_layers=2,n_decoder_layers=2,use_vae=False,dropout=0.,pretrained_backbone_weights=None,device='cpu')
 model=ACTPolicy.from_pretrained(a.warm_start) if a.warm_start else ACTPolicy(config)
 if a.warm_start:
  norm=json.loads((Path(a.warm_start)/'normalization.json').read_text());om=np.asarray(norm['observation_mean']);os=np.asarray(norm['observation_std']);am=np.asarray(norm['action_mean']);ast=np.asarray(norm['action_std'])
 model.train();opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 for step in range(a.steps):
  samples=[]
  for _ in range(32):
   e=episodes[rng.integers(len(episodes))];t=int(rng.integers(len(e['obs'])));ind=np.minimum(np.arange(t,t+10),len(e['actions'])-1)
   samples.append(((e['obs'][t]-om)/os,(e['actions'][ind]-am)/ast,np.arange(t,t+10)>=len(e['actions'])))
  ob=torch.tensor(np.stack([s[0] for s in samples]),dtype=torch.float32);batch={'observation.state':ob[:,:6],'observation.environment_state':ob[:,6:],'action':torch.tensor(np.stack([s[1] for s in samples]),dtype=torch.float32),'action_is_pad':torch.tensor(np.stack([s[2] for s in samples]))}
  loss,stats=model(batch);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
  if step%50==0:
   status={'step':step+1,'total_steps':a.steps,'loss':float(loss.detach()),'episodes':len(episodes),'algorithm':'normalized deterministic ACT'};print(status,flush=True);(out/'training_status.json').write_text(json.dumps(status))
  if (step+1)%500==0:
   dest=out/f'checkpoint_{step+1}';model.save_pretrained(dest);(dest/'normalization.json').write_text(json.dumps(norm))
 model.save_pretrained(out);(out/'normalization.json').write_text(json.dumps(norm));(out/'data_manifest.json').write_text(json.dumps({'training_seeds':[e['info']['seed'] for e in episodes],'demonstrations':len(episodes),'steps':a.steps},indent=2))
if __name__=='__main__':main()
