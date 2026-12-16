import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
"""Offline only. Run with the GPU virtualenv python -B paired.py SPEC.json."""
import os,sys,json,hashlib,time,random,datetime,collections,traceback
from pathlib import Path
ROOT=REPO
D=Path(__file__).resolve().parent
A=ROOT/'runs/stage08-act'
S=ROOT.parent/'multi_agent_robotics/stacking_20261215'
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TORCH_HOME=str(ROOT.parent/'runs/act_stacking_20261215/torch-cache'))
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def save(f,v):
    p=Path(f);tmp=p.with_suffix('.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf8');os.replace(tmp,p)
def now():return datetime.datetime.now().astimezone().isoformat()
def lock(path):
    import msvcrt
    f=open(path,'ab');f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);return f
def digest(arr):
    return hashlib.sha256(np.asarray(arr,dtype='<f8').tobytes()).hexdigest()
def run(spec):
    global np
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    dest=Path(sys.argv[1]).resolve().parent;dest.mkdir(exist_ok=True)
    mutex=lock(dest/'running.lock')
    for key in list(os.environ):
        if key.startswith('STAGE08_'):os.environ.pop(key)
    os.environ.update(spec['environment'])
    sys.path[:0]=[str(dest/'src'),str(ROOT)]
    import torch,numpy as np,cv2
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    def guard_cpu():
        assert not torch.cuda.is_initialized()
        if os.name=='nt':
            import ctypes
            handle=ctypes.c_void_p()
            result=ctypes.WinDLL("nvcuda.dll").cuCtxGetCurrent(ctypes.byref(handle))
            assert result in [0,3] and not handle.value,("Unexpected CUDA context",result)
    guard_cpu()
    from stage08.residual import ResidualStackEnv
    from stage08 import stack_env
    assert not torch.cuda.is_initialized() and Path(stack_env.__file__).parent==dest/'src/stage08'
    log=dest/'episodes.jsonl'
    done={(r['seed'],r['arm']) for r in map(json.loads,log.read_text().splitlines())} if log.exists() else set()
    spec_hash=sha(dest/'spec.json')
    for k,v in spec['hashes'].items():
        if sha(dest/k)!=v:raise ValueError('input changed: '+k)
    wrappers={};models={}
    started=now()
    save(dest/'runtime.json',dict(time=started,python=sys.version,torch=torch.__version__,numpy=np.__version__,cv=cv2.__version__,mujoco=stack_env.mujoco.__version__,pid=os.getpid()))
    from stage08 import policies as pol
    import gc
    # Share a single immutable network for the same ACT to avoid redundant CPU storage.
    init=pol.ACTCheckpoint.__init__
    def init_shared(self,*args,**kwargs):
        init(self,*args,**kwargs)
        for old in wrappers.values():
            if getattr(old.base,'model_sha256',None)==self.model_sha256:
                self.policy=old.base.policy;gc.collect();break
    pol.ACTCheckpoint.__init__=init_shared
    if spec.get('demo_seed') is not None:assert len(spec['seeds'])==1

    for seed in spec['seeds']:
        for arm,opts in spec['arms'].items():
            if (seed,arm) in done:continue
            if (dest/'STOP').exists() or time.time()>spec['deadline']:return
            for attempt in range(90):
                if psutil.virtual_memory().available>900*2**20 and psutil.disk_usage(str(D)).free>8*2**30 and not (dest/'PAUSE').exists():break
                time.sleep(10)
            else:raise RuntimeError('host resource pause')
            key=opts['base'];start=time.time()
            if key not in wrappers:
                if wrappers:
                    for past in wrappers.values():
                        if past.env.renderer is not None:past.env.renderer.close();past.env.renderer=None
                w=ResidualStackEnv(base=key,mode='cart',base_kwargs={'device':'cpu'} if key.startswith('act') else {},env_kwargs=dict(randomize=True,max_steps=900))
                w.obs_v2=spec.get('obs_v2',True);w.phase_bounds=True;w.alpha=1.
                if spec['skill']:
                    original=w._carry_start
                    def checked(obs,w=w,original=original):
                        result=original(obs)
                        w.valid_start=result is not None and bool(w.env._contacts()[0]) and w.env.was_lifted
                        return result
                    w._carry_start=checked;w.carry_start_p=1.
                wrappers[key]=w
            w=wrappers[key]
            for other in wrappers.values():
                if other!=w and other.env.renderer is not None:other.env.renderer.close();other.env.renderer=None
            if not hasattr(w,'_sensor_fn'):w._sensor_fn=w._wrist_rel
            w._wrist_rel=(lambda *args: np.zeros(3)) if opts.get('blind') else w._sensor_fn

            if opts.get('ppo') and arm not in models:
                from stable_baselines3 import PPO
                models[arm]=PPO.load(str(dest/opts['ppo']),device='cpu')
                assert models[arm].observation_space.shape==((2,) if opts.get('event') else w.observation_space.shape)
            w.gate_phases=set(opts['gate']) if opts.get('ppo') else None
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            w.g_nom=w.t_nom=w.prev_mode=None
            w.prev_pot=None;w.prev_grip=0.;w.valid_start=not spec['skill']
            obs,info=w.reset(seed=seed)
            row=dict(seed=seed,arm=arm,kind='place_skill' if spec['skill'] else 'full',spec=spec_hash,valid=bool(w.valid_start),
                act_sha=getattr(w.base,'model_sha256',None),start_hash=digest(np.r_[w.env.data.qpos,w.env.data.qvel,w.env.data.ctrl]),
                param_hash=hashlib.sha256(json.dumps(info['params'],sort_keys=True,default=str).encode()).hexdigest())
            if row['valid']:
                flags={k:False for k in ['grasp','lifted','placed','released','retreated','success','drop','collision','target_hit','target_knocked','cube_lost']}
                first={};counts=collections.Counter();stable=0;cmd=[];phase_counts=collections.Counter()
                uv=[];u=np.zeros(6);ev=opts.get("event")
                for t in range(900):
                    phase=int(getattr(w.base,'phase',0));phase_counts[phase]+=1
                    mode=getattr(w.base,'mode',None)
                    if ev:
                        # No environment truth for the gate. Sensor is simulated with state-dependent occlusion.
                        wait=getattr(w.base,'dw_n',0)
                        if mode=='align':
                            # Re-express measured marker displacement in the calibrated placement sensor convention.
                            # This linear change of observation axes cannot select an action. The same frozen PPO does both.
                            if wait<=0:uv=[];u=np.zeros(6)
                            if obs[-1]>0 and 7<=wait<=16:
                                ax=w.env.fk_data.site_xmat[w.env.site].reshape(3,3)[:2,1].copy()
                                ax=ax/max(np.linalg.norm(ax),1e-8)
                                dmm=ax*obs[-3]*33.-np.array([-ax[1],ax[0]])*obs[-2]*37.5
                                uv.append(5*w.WR_M@dmm);counts['grasp_samples']+=1
                            if wait==16 and len(uv)>=2:
                                sensor=(2*np.median(uv,axis=0)).astype('f')
                                u[:2]=ev['grasp_gain']*models[arm].predict(sensor,deterministic=True)[0]
                                counts['grasp_decisions']+=1
                                counts['gx_um']=int(u[0]*20000);counts['gy_um']=int(u[1]*20000)
                        elif mode!='p_align':uv=[];u=np.zeros(6)
                        elif wait>0:
                            counts['place_dwell']+=1
                            if obs[-1]>0 and ev['when']-ev['window']<wait<=ev['when']:
                                uv.append(obs[-3:-1].copy());counts['visible_samples']+=1
                            if wait==ev['when'] and len(uv)>=2:
                                sensor=(2*np.median(uv,axis=0)).astype('f')
                                u[:2]=np.clip(ev['gain']*models[arm].predict(sensor,deterministic=True)[0],-1.,1.)
                                counts['decisions']+=1
                                counts['dx_um']=int(u[0]*20000);counts['dy_um']=int(u[1]*20000)
                        act=u.copy()
                    else:act=models[arm].predict(obs,deterministic=True)[0] if arm in models else np.zeros(6)
                    if spec.get('demo_seed') is not None and t%3==0:
                        env=w.env
                        a=env.render_camera('pickup_front')
                        b=env.render_camera(env.wrist_cam)
                        cv2.imshow('ACT simulation '+arm,np.hstack([a,b])[:,:,::-1]);cv2.waitKey(1)
                    obs,r,te,tr,info=w.step(act)
                    ph=info['phase'];q=info['executed_action']
                    assert np.isfinite(obs).all() and np.isfinite(q).all()
                    for k in flags:
                        if ph[k]:flags[k]=True;first.setdefault(k,t)
                    stable=max(stable,int(w.env.stable))
                    active=float(np.max(abs(info['a_final']-info['a_base'])))>1e-6
                    if getattr(w,'skill_res',False):
                        active=bool(info.get('rl_active',False) and np.any(np.abs(info['delta'][:2])>1e-6))
                        gated=mode in getattr(w,'SKILL_MODES',())
                    else:gated=arm in models and phase in w.gate_phases
                    if active:assert arm in models
                    if active:counts['active_phase_'+str(phase)]+=1
                    if active and phase not in w.gate_phases:counts['outside_requested_phase']+=1
                    counts['ik_'+str(mode)]+=1
                    counts['oscillations']+=int(len(cmd)>1 and np.any(((q[:5]-cmd[-1][:5])*(cmd[-1][:5]-cmd[-2][:5])<-.25)))
                    counts['active']+=int(active);counts['gate']+=int(arm in models and gated)
                    counts['assist']+=int(mode is not None);counts['collision_frames']+=int(ph['collision']>0)
                    if ph['collision']:
                        env=w.env;types=set()
                        counts['collision_mode_'+str(mode)]+=1
                        for cc in env.data.contact[:env.data.ncon]:
                            u,v=env.model.geom_bodyid[cc.geom1],env.model.geom_bodyid[cc.geom2]
                            for b1,b2 in [(u,v),(v,u)]:
                                if b1==0 and b2 in env.arm_links:types.add('floor')
                                if b1 in (env.box_body[stack_env.SOURCE],env.box_body[stack_env.TARGET]) and b2 in env.robot and b2 not in env.fingers:
                                    types.add('source_link' if b1==env.box_body[stack_env.SOURCE] else 'target_link')
                        for key in types:counts['hit_'+key]+=1
                    if mode=='close' and not counts['closing']:
                        counts['closing']=1
                        counts['close_z_um']=int(w.obs['ee_fk'][2]*1e6)
                        counts['close_grip']=round(float(w.obs['state'][5]),2)
                    if ph['released']:counts['release_frames']+=1
                    cmd.append(q.copy())
                    if te or tr:break
                x=np.asarray(cmd);assert flags['success']==bool(info['success'])
                row.update(flags,first=first,steps=len(cmd),max_stable=stable,phases=dict(phase_counts),counts=dict(counts),
                    activation=counts['active']/len(cmd),ik_mode=counts['assist']/len(cmd),
                    jitter_deg=float(abs(np.diff(x[:,:5],n=2,axis=0)).mean()) if len(x)>2 else 0.,
                    jaw_jitter=float(abs(np.diff(x[:,5],n=2)).mean()) if len(x)>2 else 0.,
                    xy_end_mm=1000*float(ph['stack_xy_err_m']),end_z_mm=1000*float(ph['stack_z_err_m']))
            row.update(seconds=round(time.time()-start,2),at=now())
            guard_cpu()
            with log.open('a',encoding='utf8') as f:f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
            print(seed,arm,row.get('success'),row['seconds'],flush=True)
    for w in wrappers.values():w.close()
    save(dest/'done.json',dict(time=now(),spec=spec_hash,cuda_initialized=torch.cuda.is_initialized()))
if __name__=='__main__':run(read(sys.argv[1]))
