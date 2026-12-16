"""Validate physical contact lift before collecting pickup demonstrations."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
from box_policy.pickup.env import PickupEnv,ROOT


def rollout(seed=1,size=.03,render=True,dataset=None,reset_options=None):
    env=PickupEnv(size,True);obs,info=env.reset(seed=seed,options=reset_options)
    if not env.visible:env.close();raise RuntimeError('Target marker not detected at reset')
    target=env.target_estimate.copy();q=env.joints();logs=[];frames=[];states=[];actions=[]
    if not render:env.render_observations=False
    down,error=env.ik(target,q)
    if error>.008:env.close();return {'seed':seed,'size':size,'ik_error_m':error,'success':False},[],[]
    closed=down.copy();closed[5]=0
    lift,error=env.ik(target+[0,0,.08],closed);lift[5]=0
    for stage,goal,steps in [('descend',down,50),('close',closed,35),('lift',lift,55),('hold',lift,12)]:
        start=env.joints()
        for i in range(steps):
            f=min(1.,(i+1)/max(1,steps-10));command=start+(goal-start)*f
            states.append(obs.copy());actions.append(np.r_[command,0,0,0])
            obs,reward,done,trunc,info=env.step(actions[-1])
            logs.append({'stage':stage,'joints':env.joints().tolist(),**info})
            if render and i%10==0:
                frames.append(env.render('pickup_overview').copy())
            if done or trunc:break
        print(stage,info,'position',env.ee(),flush=True)
        if done or trunc:break
    result={'seed':seed,'cube_size_m':size,'camera_target_m':target.tolist(),**info}
    if info['success']:
        import torch
        out=ROOT/'box_policy/runs/pickup';out.mkdir(parents=True,exist_ok=True)
        file=Path(dataset) if dataset else out/'demos.pt';demos=torch.load(file,weights_only=False) if file.exists() else []
        demos.append({'obs':np.asarray(states),'actions':np.asarray(actions),'success':True,'info':result})
        torch.save(demos,file)
    env.close();return result,logs,frames


def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=1);p.add_argument('--size',type=float,default=.03);p.add_argument('--fast',action='store_true');args=p.parse_args()
    result,logs,frames=rollout(args.seed,args.size,render=not args.fast)
    out=ROOT/'box_policy/runs/pickup';out.mkdir(parents=True,exist_ok=True)
    (out/'contact_validation.json').write_text(json.dumps(result,indent=2)+'\n');(out/'contact_trace.json').write_text(json.dumps(logs,indent=2))
    for i,frame in enumerate(frames):cv2.imwrite(str(out/f'contact_{i:02}.png'),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
