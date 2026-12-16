"""Synchronous multi-process ACT–RL–IK PPO with independent randomized worlds."""
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,json,time,multiprocessing as mp
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'box_policy/runs/pickup/parallel_hybrid'

def worker(connection,rank,act,sizes,seed,limit):
 import torch,numpy as np,traceback
 from box_policy.pickup.act_rl_ik import SequenceLoop
 torch.set_num_threads(1);loops=[];episode=0;rejections=0
 try:
  loops=[SequenceLoop(act,size,cartesian_limit=limit) for size in sizes]
  def reset():
   nonlocal rejections
   env=loops[(episode+rank)%len(loops)]
   for attempt in range(50):
    try:return env,env.reset(seed+rank*100000+episode*53+attempt,True)
    except RuntimeError:rejections+=1
   raise RuntimeError('No camera-visible reachable reset after 50 attempts')
  loop,state=reset();connection.send({'state':state,'ready':True,'rank':rank})
  while True:
   message=connection.recv()
   if message['command']=='close':break
   state,reward,done,info,discount,trace=loop.step(message['action']);completed=None
   if done:
    completed={**info,'cube_size_m':loop.env.size,'rank':rank,'episode':episode};episode+=1;loop,state=reset()
   connection.send({'state':state,'reward':reward,'done':done,'discount':discount,'steps':len(trace),'completed':completed,'rejections':rejections,'trace':trace,'rank':rank})
 except BaseException as error:
  try:connection.send({'error':str(error),'traceback':traceback.format_exc(),'rank':rank})
  except (BrokenPipeError,EOFError):pass
 finally:
  for loop in loops:loop.close()
  connection.close()

def main():
 import numpy as np,torch
 from torch import nn
 from box_policy.pickup.act_rl_ik import SequencePolicy
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);p.add_argument('--updates',type=int,default=40);p.add_argument('--resume');p.add_argument('--act',default=str(ROOT/'box_policy/runs/pickup/act_selected'));p.add_argument('--seed',type=int,default=20000);p.add_argument('--sizes',nargs='+',type=float,default=[.025,.03,.035]);p.add_argument('--cartesian-limit',type=float,default=.04);a=p.parse_args()
 torch.set_num_threads(1);torch.manual_seed(a.seed);OUT.mkdir(parents=True,exist_ok=True);model=SequencePolicy()
 if a.resume:model.load_state_dict(torch.load(a.resume,weights_only=True))
 model.logstd.data.clamp_(min=-1.5)
 opt=torch.optim.Adam(model.parameters(),lr=1e-4);ctx=mp.get_context('spawn');connections=[];processes=[];history=[];total_steps=0;began=time.monotonic()
 def receive(c):
  if not c.poll(180):raise RuntimeError('Simulation worker timed out')
  result=c.recv()
  if 'error' in result:raise RuntimeError(result['traceback'])
  return result
 try:
  for rank in range(a.workers):
   parent,child=ctx.Pipe();process=ctx.Process(target=worker,args=(child,rank,a.act,a.sizes,a.seed,a.cartesian_limit));process.start();child.close();connections.append(parent);processes.append(process)
  states=np.stack([receive(c)['state'] for c in connections]);print('PARALLEL WORLDS READY',a.workers,flush=True)
  stats=json.loads((ROOT/'box_policy/runs/pickup/act_precision/checkpoint_500/normalization.json').read_text())
  config={'workers':a.workers,'cube_sizes_m':a.sizes,'cartesian_limit_m':a.cartesian_limit,'act_checkpoint':str(Path(a.act).resolve()),'resume_weights':a.resume,'state_normalization':{'mean':stats['observation_mean'],'std':stats['observation_std']},'workspace':{'x':[.22,.34],'y':[-.065,.065]},'runtime_scripted_fallback':False,'physical_deployment_validated':False,'reward_credit':'discounted sequence rewards, semi-Markov PPO with gamma**executed_steps','training_seed':a.seed,'reward_scale':.1,'learning_rate':1e-4,'initial_min_logstd':-1.5}
  (OUT/'config.json').write_text(json.dumps(config,indent=2))
  for update in range(a.updates):
   buffer=[];sequence_logs=[]
   for t in range(16):
    st=torch.tensor(states,dtype=torch.float32)
    with torch.no_grad():dist,values=model(st);raw=dist.sample();lp=dist.log_prob(raw).sum(-1)
    corrections=np.tanh(raw.numpy())
    for c,action in zip(connections,corrections):c.send({'command':'step','action':action})
    results=[receive(c) for c in connections];rewards=torch.tensor([r['reward']*.1 for r in results],dtype=torch.float32);done=torch.tensor([r['done'] for r in results],dtype=torch.float32);discount=torch.tensor([r['discount'] for r in results],dtype=torch.float32)
    buffer.append((st,raw,lp,values,rewards,done,discount));states=np.stack([r['state'] for r in results]);total_steps+=sum(r['steps'] for r in results)
    for r,action in zip(results,corrections):
     if r['completed']:history.append(r['completed'])
     sequence_logs.append({'rank':r['rank'],'reward':r['reward'],'discount':r['discount'],'correction':action.tolist(),'trace':r['trace']})
   with torch.no_grad():_,nv=model(torch.tensor(states,dtype=torch.float32))
   gae=torch.zeros(a.workers);advantages=[]
   for r in reversed(buffer):
    mask=1-r[5];delta=r[4]+r[6]*nv*mask-r[3];gae=delta+r[6]*.95*mask*gae;advantages.insert(0,gae);nv=r[3]
   st=torch.cat([r[0] for r in buffer]);ac=torch.cat([r[1] for r in buffer]);old=torch.cat([r[2] for r in buffer]);adv=torch.cat(advantages);returns=adv+torch.cat([r[3] for r in buffer]);adv=(adv-adv.mean())/(adv.std()+1e-8)
   for _ in range(4):
    dist,values=model(st);ratio=(dist.log_prob(ac).sum(-1)-old).exp();loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+.5*(values-returns).square().mean()-.001*dist.entropy().sum(-1).mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step()
   status={'update':update+1,'total_updates':a.updates,'workers':a.workers,'environment_steps':total_steps,'episodes':len(history),'successes':sum(r['success'] for r in history),'reset_rejections':sum(r['rejections'] for r in results),'elapsed_s':time.monotonic()-began,'loss':float(loss.detach()),'success_by_size':{str(size):{'success':sum(r['success'] for r in history if r['cube_size_m']==size),'episodes':sum(r['cube_size_m']==size for r in history)} for size in a.sizes}}
   print('PARALLEL PPO',status,flush=True);(OUT/'status.json').write_text(json.dumps(status,indent=2));temp=OUT/'weights.tmp';torch.save(model.state_dict(),temp);temp.replace(OUT/'latest.pt');torch.save(model.state_dict(),OUT/f'checkpoint_{update+1}.pt');(OUT/'episodes.json').write_text(json.dumps(history,indent=2))
   with (OUT/'sequence_rewards.jsonl').open('a') as file:
    for log in sequence_logs:file.write(json.dumps(log)+'\n')
 finally:
  for c in connections:
   try:c.send({'command':'close'})
   except (BrokenPipeError,EOFError):pass
  for process in processes:
   process.join(timeout=10)
   if process.is_alive():process.terminate();process.join(timeout=5)
  for c in connections:c.close()
if __name__=='__main__':main()
