"""Official LeRobot SAC, per-tick Cartesian ACT residuals, causal memory and replay."""
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,json,time,multiprocessing as mp
from pathlib import Path
import numpy as np,torch
from box_policy.pickup.env import ROOT
from box_policy.pickup.sac_factory import make
from box_policy.pickup.sac_replay import Replay,NStep
from box_policy.pickup.sac_worker import worker
from box_policy.pickup.cartesian_residual_data import build
OUT=ROOT/'box_policy/runs/pickup/sac_cartesian'

def batch_mix(online,demo,n,rng):
 if not len(demo):return online.sample(n,rng)
 if not len(online):return demo.sample(n,rng)
 a=online.sample(n//2,rng);b=demo.sample(n-n//2,rng)
 return {k:({sk:torch.cat([a[k][sk],b[k][sk]]) for sk in a[k]} if isinstance(a[k],dict) else torch.cat([a[k],b[k]])) for k in a}

def collect_replay(act,online,demo,attempts=12):
 """Event-driven training teacher; never available to the deployed policy."""
 import mujoco
 from box_policy.pickup.cartesian_loop import CartesianLoop
 records=[];loops=[CartesianLoop(act,size) for size in [.025,.03,.035]]
 try:
  for i in range(attempts):
   size=[.025,.03,.035][i%3];loop=loops[i%3]
   try:state=loop.reset(30000+i,True)
   except RuntimeError as error:records.append({'seed':30000+i,'success':False,'error':str(error)});continue
   env=loop.env;target=env.target_estimate.copy();down,error=env.ik(target,env.joints());closed=down.copy();closed[5]=0;lift,error=env.ik(target+[0,0,.08],closed);lift[5]=0;positions=[]
   for goal in [down,closed,lift]:
    saved=env.data.qpos.copy();env.data.qpos[env.qadr]=env.to_model(goal);mujoco.mj_forward(env.model,env.data);position=env.ee();position[:2]=env.planar_R.T@position[:2];positions.append(position);env.data.qpos[:]=saved;mujoco.mj_forward(env.model,env.data)
   transitions=[];phase=0
   for t in range(200):
    if phase==0 and np.linalg.norm(loop.obs[-3:]-positions[0])<.006:phase=1
    if phase==1 and env._contacts():phase=2
    goal=[down,closed,lift][phase];action=loop.residual_for(positions[phase],goal[4],goal[5]);nxt,reward,done,info=loop.step(action);transitions.append((state,action,reward*.1,nxt,done));state=nxt
    if done:break
   writer=NStep(demo if info['success'] else online)
   for transition in transitions:writer.push(*transition)
   records.append({'seed':30000+i,'size':size,**info});print('SAC BOOTSTRAP REPLAY',records[-1],flush=True)
 finally:
  for loop in loops:loop.close()
 (OUT/'bootstrap_episodes.json').write_text(json.dumps(records,indent=2))

def main():
 global OUT
 p=argparse.ArgumentParser();p.add_argument('--assistance',type=float,default=.15);p.add_argument('--refinement-steps',type=int,default=3000);p.add_argument('--out',default=str(OUT));p.add_argument('--fresh-replay',action='store_true');p.add_argument('--act',default=str(ROOT/'box_policy/runs/pickup/cartesian_act'));p.add_argument('--steps',type=int,default=6000);p.add_argument('--workers',type=int,default=2);p.add_argument('--seed',type=int,default=40000);p.add_argument('--bootstrap',type=int,default=6);p.add_argument('--resume');a=p.parse_args();OUT=Path(a.out);OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
 policy,algorithm=make();data=build(a.act,OUT);states=torch.tensor(data['state']);labels=torch.tensor(data['action']);bcopt=torch.optim.Adam(policy.actor.parameters(),lr=2e-4)
 if a.resume:
  checkpoint=torch.load(a.resume,weights_only=False);policy.load_state_dict(checkpoint['policy']);algorithm.load_state_dict(checkpoint['algorithm']);algorithm._optimization_step=checkpoint['optimization_step'];torch.set_rng_state(checkpoint['torch_rng']);rng.bit_generator.state=checkpoint['numpy_rng']
  for key,value in checkpoint['optimizers'].items():algorithm.optimizers[key].load_state_dict(value)
 else:
  for step in range(1500):
   indices=torch.randint(len(states),(128,));_,_,mean=policy.actor({'observation.state':states[indices]});loss=((torch.tanh(mean)-labels[indices])*torch.tensor([4,4,4,1,1])).square().mean();bcopt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.actor.parameters(),1);bcopt.step()
   if step%100==0:print('SAC DEMONSTRATION INITIALIZATION',step,float(loss.detach()),flush=True)
 def save(name,steps):
  bundle={'policy':policy.state_dict(),'algorithm':algorithm.state_dict(),'optimizers':{k:o.state_dict() for k,o in algorithm.optimizers.items()},'optimization_step':algorithm._optimization_step,'environment_steps':steps,'torch_rng':torch.get_rng_state(),'numpy_rng':rng.bit_generator.state,'act_checkpoint':str(Path(a.act).resolve()),'action_representation':'ACT object-relative end-effector goals + per-tick residual + IK','state_dim':states.shape[1],'history_frames':8,'scripted_runtime_fallback':False}
  temp=OUT/'checkpoint.tmp';torch.save(bundle,temp);temp.replace(OUT/name)
 save('initialization.pt',0);online=Replay(30000);demo=Replay(10000)
 if a.resume and not a.fresh_replay and (OUT/'replay.pt').exists():
  replay=torch.load(OUT/'replay.pt',weights_only=False);online.items=replay['online'];demo.items=replay['demo']
 else:collect_replay(a.act,online,demo,a.bootstrap)
 if len(demo):
  for refresh in range(a.refinement_steps):
   batch=demo.sample(96,rng);_,_,mean=policy.actor(batch['state']);loss=((torch.tanh(mean)-batch['action'])*torch.tensor([4,4,4,1,1])).square().mean();bcopt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.actor.parameters(),1);bcopt.step()
  print('SUCCESSFUL CARTESIAN DEMO REFINEMENT',float(loss.detach()),'transitions',len(demo),flush=True)
  save('demonstration_refined.pt',0)
 context=mp.get_context('spawn');connections=[];processes=[];history=[];steps=0;updates=0;start=time.monotonic()
 config={'algorithm':'installed LeRobot SAC','act':str(Path(a.act).resolve()),'workers':a.workers,'training_seed':a.seed,'sizes_m':[.025,.03,.035],'actor_history_frames':8,'ACT_history_frames':4,'control_hz':10,'ACT_chunk_size':10,'n_step_return':3,'reward_scale':.1,'replay_mix':'50 percent successful demonstration transitions when available, 50 percent online','actor_initialization_episodes':data['episodes'],'runtime_scripted_fallback':False,'camera':'ArUco initial detection retained; live joint feedback','base_parked':True,'physical_deployment_validated':False,'training_assistance_probability':a.assistance,'corrective_labels':'training only; all interventions logged; autonomous evaluator has no teacher'};(OUT/'config.json').write_text(json.dumps(config,indent=2))
 def receive(c):
  if not c.poll(180):raise RuntimeError('Simulation worker timeout')
  result=c.recv()
  if 'error' in result:raise RuntimeError(result['error'])
  return result
 try:
  for rank in range(a.workers):
   parent,child=context.Pipe();process=context.Process(target=worker,args=(child,rank,a.act,[.025,.03,.035],a.seed));process.start();child.close();connections.append(parent);processes.append(process)
  corrections=Replay(20000);interventions=0
  obs=np.stack([receive(c)['state'] for c in connections]);writers=[NStep(online) for _ in connections];print('SAC PARALLEL WORKERS READY',a.workers,flush=True)
  while steps<a.steps:
   with torch.no_grad():actions,_,_=policy.actor({'observation.state':torch.tensor(obs,dtype=torch.float32)});actions=actions.numpy()
   for c,action in zip(connections,actions):c.send({'command':'step','action':action,'assistance_probability':a.assistance})
   results=[receive(c) for c in connections]
   for i,result in enumerate(results):
    writers[i].push(obs[i],result['executed_action'],result['reward']*.1,result['terminal_state'],result['done'])
    corrections.add(obs[i],result['expert_label'],0.,obs[i],False);interventions+=int(result['intervened'])
    if result['completed']:history.append(result['completed']);print('SAC EPISODE',result['completed'],flush=True)
   obs=np.stack([r['state'] for r in results]);steps+=len(connections)
   if len(online)+len(demo)>=128 and steps%8==0:
    for _ in range(2):
     stats=algorithm.update(iter([batch_mix(online,demo,128,rng)]));updates+=1
     # Demonstration regularization keeps early critic errors from erasing the prior.
     index=torch.randint(len(states),(64,));anchor_states={'observation.state':states[index]};anchor_actions=labels[index]
     if len(demo):
      sampled=demo.sample(32,rng);fresh=corrections.sample(32,rng);anchor_states={'observation.state':torch.cat([sampled['state']['observation.state'],fresh['state']['observation.state']])};anchor_actions=torch.cat([sampled['action'],fresh['action']])
     _,_,mean=policy.actor(anchor_states);anchor=(1. if steps<3000 else .3)*((torch.tanh(mean)-anchor_actions)*torch.tensor([4,4,4,1,1])).square().mean();algorithm.optimizers['actor'].zero_grad();anchor.backward();torch.nn.utils.clip_grad_norm_(policy.actor.parameters(),1);algorithm.optimizers['actor'].step()
   if steps%200==0:
    status={'environment_steps':steps,'total_steps':a.steps,'SAC_updates':updates,'training_interventions':interventions,'corrective_examples':len(corrections),'episodes':len(history),'successes':sum(r['success'] for r in history),'online_replay':len(online),'demo_replay':len(demo),'reset_rejections':sum(r['rejected'] for r in results),'elapsed_s':time.monotonic()-start,'losses':stats.losses if updates else {},'success_by_size':{str(size):{'successes':sum(r['success'] for r in history if r['size']==size),'episodes':sum(r['size']==size for r in history)} for size in [.025,.03,.035]}};print('OFFICIAL SAC',status,flush=True);(OUT/'status.json').write_text(json.dumps(status,indent=2));save('latest.pt',steps);(OUT/'episodes.json').write_text(json.dumps(history,indent=2))
   if steps%1000==0:save(f'checkpoint_{steps}.pt',steps);torch.save({'online':online.items,'demo':demo.items},OUT/'replay.pt');torch.save(corrections.items,OUT/'corrective_examples.pt')
 finally:
  for c in connections:
   try:c.send({'command':'close'})
   except (BrokenPipeError,EOFError):pass
  for process in processes:
   process.join(timeout=10)
   if process.is_alive():process.terminate();process.join(timeout=5)
  for c in connections:c.close()
if __name__=='__main__':main()
