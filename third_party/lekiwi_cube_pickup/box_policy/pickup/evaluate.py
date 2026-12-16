"""Held-out learned-controller evaluation, separate from scripted lift validation."""
import argparse,json
import numpy as np
import torch
from box_policy.pickup.env import PickupEnv,ROOT
from box_policy.pickup.train import Policy,OUT


def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',action='store_true');p.add_argument('--action-steps',type=int,default=1);p.add_argument('--checkpoint',default=str(OUT/'act'));p.add_argument('--result-name',default=None);p.add_argument('--policy',choices=['act','ppo','warm'],default='act');p.add_argument('--episodes',type=int,default=3);p.add_argument('--seed',type=int,default=10);p.add_argument('--size',type=float,default=.03);p.add_argument('--initial-camera-only',action='store_true');a=p.parse_args();torch.set_num_threads(2)
    env=PickupEnv(a.size);results=[];normalization=None
    from pathlib import Path
    normfile=Path(a.checkpoint)/'normalization.json'
    if normfile.exists():normalization={k:np.asarray(v) for k,v in json.loads(normfile.read_text()).items()}
    if a.policy=='act':
        from lerobot.policies.act.modeling_act import ACTPolicy
        model=ACTPolicy.from_pretrained(a.checkpoint);model.config.n_action_steps=a.action_steps;model.reset();model.eval()
    else:
        model=Policy();model.load_state_dict(torch.load(OUT/('ppo_warm_start.pt' if a.policy=='warm' else 'ppo.pt'),weights_only=True));model.eval()
    try:
        for episode in range(a.episodes):
            env.render_observations=True
            try:obs,info=env.reset(seed=a.seed+episode,options={'spawn_x_range':[.22,.34],'spawn_y_range':[-.065,.065]} if a.workspace else None)
            except RuntimeError as error:
                results.append({'seed':a.seed+episode,'success':False,'error':str(error)});continue
            if not env.visible:
                results.append({'seed':a.seed+episode,'success':False,'error':'Target not detected at reset'});print('LEARNED RESULT',results[-1],flush=True);continue
            initial_position=env.data.body('pickup_box_1').xpos.copy()
            camera_error=float(np.linalg.norm(env.target_estimate-initial_position));closest_distance=float('inf');max_lift=-float('inf')
            if a.initial_camera_only:env.render_observations=False
            if a.policy=='act':model.reset()
            for step in range(200):
                if a.policy=='act':
                    policy_obs=((obs-normalization['observation_mean'])/normalization['observation_std']).astype(np.float32) if normalization else obs
                    with torch.no_grad():normalized=model.select_action({'observation.state':torch.tensor(policy_obs[:6])[None],'observation.environment_state':torch.tensor(policy_obs[6:])[None]})[0].numpy()
                    action=normalized*normalization['action_std']+normalization['action_mean'] if normalization else env.action_space.low+(np.clip(normalized,-1,1)+1)/2*(env.action_space.high-env.action_space.low)
                    action=np.clip(action,env.action_space.low,env.action_space.high);action[6:]=0
                else:
                    with torch.no_grad():dist,_=model(torch.tensor(obs))
                    action=np.r_[env.joints()+np.tanh(dist.mean.numpy())*[2,2,2,2,2,5],0,0,0]
                obs,reward,done,truncated,info=env.step(action)
                closest_distance=min(closest_distance,float(np.linalg.norm(env.ee()-env.data.body('pickup_box_1').xpos)));max_lift=max(max_lift,info['lift_m'])
                if step%25==0:print('LEARNED',a.policy,episode,step,info,flush=True)
                if done or truncated:break
            info.update(camera_initial_error_m=camera_error,closest_grasp_center_distance_m=closest_distance,max_lift_m=max_lift,checkpoint=str(a.checkpoint),action_steps=a.action_steps,cube_size_m=a.size,seed=a.seed+episode,policy=a.policy,initial_camera_only=a.initial_camera_only);results.append(info)
            (OUT/(a.result_name or f'{a.policy}_{round(a.size*1000)}mm_evaluation.json')).write_text(json.dumps(results,indent=2)+'\n');print('LEARNED RESULT',info,flush=True)
        (OUT/(a.result_name or f'{a.policy}_{round(a.size*1000)}mm_evaluation.json')).write_text(json.dumps(results,indent=2)+'\n')
    finally:env.close()
if __name__=='__main__':main()
