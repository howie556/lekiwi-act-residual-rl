"""Watch the active learned pickup controller from synchronized simulation views."""
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,json,time,threading,queue,gc
import tkinter as tk
from tkinter import ttk
import numpy as np,cv2,torch,mujoco
from PIL import Image,ImageTk
from box_policy.pickup.cartesian_loop import CartesianLoop
from box_policy.pickup.env import ROOT
OUT=ROOT/'box_policy/runs/pickup/cartesian_act_success'

def main():
 p=argparse.ArgumentParser();p.add_argument('--random-sizes',action='store_true');p.add_argument('--size-min',type=float,default=.025);p.add_argument('--size-max',type=float,default=.035);p.add_argument('--playback-speed',type=float,default=1.);p.add_argument('--between-episodes',type=float,default=2.);p.add_argument('--episodes',type=int,default=10);p.add_argument('--seed',type=int,default=64000);p.add_argument('--checkpoint',default=str(ROOT/'box_policy/runs/pickup/cartesian_act_selected'));a=p.parse_args();torch.set_num_threads(1)
 if a.episodes<1 or not(0<a.size_min<=a.size_max) or a.playback_speed<=0:p.error('Invalid episode count, size range or playback speed')
 root=tk.Tk();root.title('Trained SO-101 cube pickup | ACT + IK | simulation only');root.geometry('1310x670+15+25')
 ttk.Label(root,text='TRAINED CUBE PICKUP · ACT + IK · ArUco ID 1 · Simulation only',font=('Sans',15,'bold')).pack(pady=8)
 ttk.Label(root,text='Initial calibrated-camera localization + live joint feedback | Base parked | No scripted motion fallback').pack()
 panels=ttk.Frame(root);panels.pack(pady=8);labels=[]
 for title in ['THIRD PERSON','CALIBRATED CAMERA VIEW']:
  panel=ttk.Frame(panels);panel.pack(side='left',padx=5);ttk.Label(panel,text=title,font=('Sans',12,'bold')).pack();label=ttk.Label(panel);label.pack();labels.append(label)
 status=tk.StringVar(value='Loading trained checkpoint and simulation…');ttk.Label(root,textvariable=status,font=('Sans',12)).pack(pady=8)
 controls=ttk.Frame(root);controls.pack();paused=threading.Event();stop=threading.Event();next_scene=threading.Event();updates=queue.Queue(maxsize=2);references=[]
 def pause():
  if paused.is_set():paused.clear();pause_button.configure(text='Pause')
  else:paused.set();pause_button.configure(text='Resume')
 pause_button=ttk.Button(controls,text='Pause',command=pause);pause_button.pack(side='left',padx=6)
 ttk.Button(controls,text='Next cube / pose',command=next_scene.set).pack(side='left',padx=6)
 def close():stop.set();root.destroy()
 ttk.Button(controls,text='Close simulation',command=close).pack(side='left',padx=6);root.protocol('WM_DELETE_WINDOW',close)
 def publish(message):
  try:updates.put_nowait(message)
  except queue.Full:
   try:updates.get_nowait()
   except queue.Empty:pass
   updates.put_nowait(message)
 def worker():
  loops={};previews={};successes=0;seed=a.seed;episode=0;rng=np.random.default_rng(a.seed);sizes=rng.uniform(a.size_min,a.size_max,a.episodes) if a.random_sizes else np.resize([.025,.03,.035],a.episodes);records=[];rejections=[];began_run=time.monotonic();report_path=OUT/f'pickup_random_{a.episodes}_{a.seed}.json';finished=False
  def save_report():
   report={'requested_episodes':a.episodes,'started_episodes':episode,'recorded_episodes':len(records),'successful_pickups':successes,'completed':finished,'random_sizes':a.random_sizes,'cube_size_range_m':[a.size_min,a.size_max],'seed':a.seed,'checkpoint':a.checkpoint,'position_sampling_base_frame_m':{'x':[.23,.33],'y':[-.055,.055]},'random_cube_yaw':True,'random_global_approach_heading':True,'reset_rejections':rejections,'episodes':records,'elapsed_s':time.monotonic()-began_run,'physical_hardware_controlled':False};temp=report_path.with_suffix('.tmp');temp.write_text(json.dumps(report,indent=2));temp.replace(report_path)
  save_report()
  try:
   while episode<a.episodes and not stop.is_set():
    size=float(sizes[episode])
    if a.random_sizes:
     for old_renderer in previews.values():old_renderer.close()
     previews.clear()
     for old_loop in loops.values():old_loop.close()
     loops.clear();gc.collect()
    if size not in loops:loops[size]=CartesianLoop(a.checkpoint,size)
    loop=loops[size];env=loop.env
    try:loop.reset(seed,True)
    except RuntimeError as error:
     print('SCENE NOT STARTED',seed,str(error),flush=True);rejections.append({'seed':seed,'cube_size_m':size,'reason':str(error)});save_report();publish({'status':f'Pose {seed}: {error}; sampling another pose'});seed+=1;continue
    initial_position=env.data.body('pickup_box_1').xpos.copy().tolist()
    episode+=1;next_scene.clear();info={'lift_m':0.,'success':False};print('PICKUP VIEW EPISODE',episode,'seed',seed,'size',size,flush=True)
    if size not in previews:previews[size]=mujoco.Renderer(env.model,240,320)
    renderer=previews[size]
    def frame():
     images=[]
     for camera in ['pickup_overview','pickup_front']:
      renderer.update_scene(env.data,camera=camera);rgb=renderer.render().copy()
      if camera=='pickup_front':
       mx=cv2.resize(env.mapx,(320,240))/2;my=cv2.resize(env.mapy,(320,240))/2;rgb=cv2.remap(rgb,mx,my,cv2.INTER_LINEAR,borderValue=(100,100,100))
      images.append(cv2.resize(rgb,(640,480),interpolation=cv2.INTER_LINEAR))
     label=f'Episode {episode}/{a.episodes} | Cube {size*1000:.2f} mm | Lift {info.get("lift_m",0)*100:.1f} cm | Completed pickups: {successes}'
     if info.get('success'):label+=' | SUCCESS'
     packet={'images':images,'status':label};publish(packet)
     cv2.imwrite(str(OUT/'pickup_live.png'),cv2.cvtColor(np.concatenate(images,axis=1),cv2.COLOR_RGB2BGR))
     (OUT/'pickup_live_status.json').write_text(json.dumps({'episode':episode,'seed':seed,'cube_size_m':size,'successes':successes,'checkpoint':a.checkpoint,**info},indent=2))
    frame()
    for step in range(200):
     while paused.is_set() and not stop.is_set() and not next_scene.is_set():time.sleep(.05)
     if stop.is_set() or next_scene.is_set():break
     began=time.monotonic();_,reward,done,info=loop.step(np.zeros(5))
     if done and info['success']:successes+=1
     if step%2==0 or done:frame()
     if done:print('PICKUP VIEW RESULT',json.dumps(info),flush=True);break
     stop.wait(max(0,.1/a.playback_speed-(time.monotonic()-began)))
    records.append({'episode':episode,'seed':seed,'cube_size_m':size,'initial_target_position_world_m':initial_position,'manually_skipped':next_scene.is_set(),'interrupted':stop.is_set(),**info});save_report()
    until=time.monotonic()+a.between_episodes
    while time.monotonic()<until and not(stop.is_set() or next_scene.is_set()):stop.wait(.05)
    seed+=1
   if not stop.is_set():
    finished=True;save_report();publish({'status':f'Finished {episode} episodes | {successes} successful pickups. Views remain open.'});print('BATCH COMPLETE',str(report_path),'successes',successes,'/',episode,flush=True)
  except Exception as error:
   import traceback
   traceback.print_exc();publish({'status':f'Simulation stopped: {error}'})
  finally:
   save_report()
   for renderer in previews.values():renderer.close()
   for loop in loops.values():loop.close()
 thread=threading.Thread(target=worker,daemon=True);thread.start()
 def poll():
  nonlocal references
  try:
   while True:
    packet=updates.get_nowait();status.set(packet['status'])
    if 'images' in packet:
     references=[ImageTk.PhotoImage(Image.fromarray(rgb)) for rgb in packet['images']]
     for label,photo in zip(labels,references):label.configure(image=photo)
  except queue.Empty:pass
  if not stop.is_set():root.after(50,poll)
 root.after(50,poll)
 try:root.mainloop()
 finally:stop.set();thread.join(timeout=5)
if __name__=='__main__':main()
