"""ACT learns future object-relative end-effector positions, wrist and gripper.
Inputs include four past observations; outputs contain no predefined pickup locations.
"""
import argparse,json
from pathlib import Path
import numpy as np,torch,mujoco
from box_policy.pickup.env import PickupEnv,ROOT
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.configs.types import FeatureType,PolicyFeature
OUT=ROOT/'box_policy/runs/pickup/cartesian_act'
HISTORY=4

def convert():
 file=OUT/'demonstrations.pt'
 if file.exists():return torch.load(file,weights_only=False)
 episodes=torch.load(ROOT/'box_policy/runs/pickup/generalized_demos.pt',weights_only=False);env=PickupEnv(render_observations=False);result=[];scale=np.array([20,80,82,95,180,100])
 for i,ep in enumerate(episodes):
  yaw=ep['info']['approach_yaw_deg']*np.pi/180;R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]]);body=env.model.body('base_plate_layer1-v5-1').id;env.model.body_quat[body]=[np.cos((yaw-np.pi/2)/2),0,0,np.sin((yaw-np.pi/2)/2)];labels=[]
  for obs,action in zip(ep['obs'],ep['actions']):
   q=obs[:6]*scale;target=q+np.clip(action[:6]-q,[-2]*5+[-5],[2]*5+[5]);env.data.qpos[env.qadr]=env.to_model(target);mujoco.mj_forward(env.model,env.data);position=env.ee();position[:2]=R.T@position[:2]
   camera_target=obs[12:15]+obs[-3:];labels.append(np.r_[position-camera_target,target[4],target[5]])
  result.append({'obs':ep['obs'],'actions':np.asarray(labels,np.float32),'info':ep['info']});print('CARTESIAN DEMO',i+1,len(episodes),flush=True)
 env.close();torch.save(result,file);return result

def history_features(history,mean,std):
 ob=(np.asarray(history)-mean)/std
 return np.concatenate(ob[:,:6]).astype(np.float32),np.concatenate(ob[:,6:]).astype(np.float32)

def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=2500);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(29);rng=np.random.default_rng(29);episodes=convert()
 observations=np.concatenate([e['obs'] for e in episodes]);actions=np.concatenate([e['actions'] for e in episodes]);om=observations.mean(0);os=np.maximum(observations.std(0),np.r_[[.01]*12,[.002]*3,[1],[.002]*3]);am=actions.mean(0);ast=np.maximum(actions.std(0),[.005,.005,.005,5,5]);norm={'observation_mean':om.tolist(),'observation_std':os.tolist(),'action_mean':am.tolist(),'action_std':ast.tolist(),'history':HISTORY,'action_representation':['object_relative_x_m','object_relative_y_m','object_relative_z_m','wrist_roll_deg','gripper_percent'],'object_reference':'camera-derived target in base frame','training_seeds':[e['info']['seed'] for e in episodes]}
 cfg=ACTConfig(input_features={'observation.state':PolicyFeature(FeatureType.STATE,(6*HISTORY,)),'observation.environment_state':PolicyFeature(FeatureType.ENV,(13*HISTORY,))},output_features={'action':PolicyFeature(FeatureType.ACTION,(5,))},chunk_size=10,n_action_steps=1,dim_model=64,n_heads=4,dim_feedforward=128,n_encoder_layers=2,n_decoder_layers=1,use_vae=False,dropout=0.,pretrained_backbone_weights=None,device='cpu');model=ACTPolicy(cfg);model.train();opt=torch.optim.AdamW(model.parameters(),lr=2e-4)
 for step in range(a.steps):
  samples=[]
  for _ in range(32):
   ep=episodes[rng.integers(len(episodes))];t=int(rng.integers(len(ep['obs'])));hist=ep['obs'][np.maximum(np.arange(t-HISTORY+1,t+1),0)];state,environment=history_features(hist,om,os);indices=np.minimum(np.arange(t,t+10),len(ep['actions'])-1);samples.append((state,environment,(ep['actions'][indices]-am)/ast,np.arange(t,t+10)>=len(ep['actions'])))
  batch={k:torch.tensor(np.stack([s[i] for s in samples]),dtype=torch.bool if i==3 else torch.float32) for i,k in enumerate(['observation.state','observation.environment_state','action','action_is_pad'])};loss,_=model(batch);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
  if step%50==0:
   status={'step':step+1,'total_steps':a.steps,'loss':float(loss.detach()),'demonstrations':len(episodes),'action':'future end-effector positions, wrist and gripper','history_frames':HISTORY};print('CARTESIAN ACT',status,flush=True);(OUT/'status.json').write_text(json.dumps(status))
  if (step+1)%500==0:
   dest=OUT/f'checkpoint_{step+1}';model.save_pretrained(dest);(dest/'normalization.json').write_text(json.dumps(norm,indent=2))
 model.save_pretrained(OUT);(OUT/'normalization.json').write_text(json.dumps(norm,indent=2))
if __name__=='__main__':main()
