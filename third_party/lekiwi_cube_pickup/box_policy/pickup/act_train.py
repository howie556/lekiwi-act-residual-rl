"""Official LeRobot ACT trainer for successful pickup demonstrations only."""
import argparse,json
import numpy as np
import torch
from box_policy.pickup.env import PickupEnv,ROOT
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.configs.types import FeatureType,PolicyFeature


def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=1000);p.add_argument('--warm-start',default=None);p.add_argument('--save-every',type=int,default=500);p.add_argument('--out',default=str(ROOT/'box_policy/runs/pickup/act_expanded'));p.add_argument('--demos',type=str,default=str(ROOT/'box_policy/runs/pickup/demos.pt'));a=p.parse_args()
    episodes=torch.load(a.demos,weights_only=False)
    if not episodes or not all(e.get('success',False) for e in episodes):raise RuntimeError('Only contact-validated successful pickup demos may train ACT')
    torch.set_num_threads(2);env=PickupEnv(render_observations=False)
    low=env.action_space.low;high=env.action_space.high;env.close()
    config=ACTConfig(input_features={'observation.state':PolicyFeature(FeatureType.STATE,(6,)), 'observation.environment_state':PolicyFeature(FeatureType.ENV,(13,))},output_features={'action':PolicyFeature(FeatureType.ACTION,(9,))},chunk_size=10,n_action_steps=1,dim_model=64,n_heads=4,dim_feedforward=128,n_encoder_layers=2,n_decoder_layers=1,n_vae_encoder_layers=1,pretrained_backbone_weights=None,device='cpu')
    torch.manual_seed(7);model=ACTPolicy.from_pretrained(a.warm_start) if a.warm_start else ACTPolicy(config);model.train();opt=torch.optim.AdamW(model.parameters(),lr=3e-4);rng=np.random.default_rng(1);losses=[]
    for step in range(a.steps):
        samples=[]
        for _ in range(16):
            ep=episodes[rng.integers(len(episodes))];t=int(rng.integers(len(ep['obs'])));indices=np.minimum(np.arange(t,t+10),len(ep['actions'])-1)
            samples.append((ep['obs'][t],2*(ep['actions'][indices]-low)/(high-low)-1,np.arange(t,t+10)>=len(ep['actions'])))
        obs=torch.tensor(np.stack([s[0] for s in samples]),dtype=torch.float32)
        batch={'observation.state':obs[:,:6],'observation.environment_state':obs[:,6:],'action':torch.tensor(np.stack([s[1] for s in samples]),dtype=torch.float32),'action_is_pad':torch.tensor(np.stack([s[2] for s in samples]))}
        loss,_=model(batch);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        if step%20==0:
            print('PICKUP ACT',step,losses[-1],flush=True)
            progress=__import__('pathlib').Path(a.out);progress.mkdir(parents=True,exist_ok=True)
            (progress/'training_status.json').write_text(json.dumps({'step':step+1,'total_steps':a.steps,'loss':losses[-1],'demonstrations':len(episodes),'algorithm':'ACT imitation learning'}))
        if (step+1)%a.save_every==0:model.save_pretrained(__import__('pathlib').Path(a.out)/f'checkpoint_{step+1}')
    out=__import__('pathlib').Path(a.out);model.save_pretrained(out);(out/'losses.json').write_text(json.dumps(losses));(out/'dataset_metadata.json').write_text(json.dumps({'episodes':len(episodes),'steps':a.steps,'seeds':[e['info'].get('seed') for e in episodes],'sizes':[e['info'].get('cube_size_m') for e in episodes]},indent=2))
if __name__=='__main__':main()
