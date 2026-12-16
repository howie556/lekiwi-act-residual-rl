from paired import *
import shutil
sys.path.insert(0,str(S/'tools'))
from detached_runner import launch_detached
def freeze(name,seeds,skill,arms,env=None,obs_v2=True):
    dest=D/name;dest.mkdir(exist_ok=False)
    src=dest/'src/stage08';src.mkdir(parents=True)
    for f in (ROOT/'stage08').iterdir():
        if f.suffix in ('.py','.json'):shutil.copyfile(f,src/f.name)
    cfg=dict(STAGE08_ADAPT='pose,gripper,visual,camera,servo,jaw,recorder,estimator',STAGE08_ACT_QUERY='50',
        STAGE08_LEFT_SOURCE='1',STAGE08_SPEED_SCALE='0.5',STAGE08_ACT_LATENCY_STEPS='13',STAGE08_WRIST_SENSOR='1')
    cfg.update(env or {})
    variants={}
    for arm,(prefix,base,step,model,gates) in arms.items():
        if prefix=='demo_expert_v8':key=prefix
        else:
            local=dest/(base+'_'+str(step));ck=local/'checkpoints'/('%06d'%step)
            if not ck.exists():
                ck.mkdir(parents=True)
                shutil.copyfile(A/base/'joint_train_stats.json',local/'joint_train_stats.json')
                for n in ['model.safetensors','config.json']:shutil.copyfile(A/base/'checkpoints'/ck.name/n,ck/n)
            key=prefix+':'+local.as_posix()+'@'+str(step)
        if model:shutil.copyfile(A/model,dest/(arm+'.zip'))
        variants[arm]=dict(base=key,ppo=arm+'.zip' if model else None,gate=gates)
    shutil.copyfile(D/'paired.py',dest/'paired.py')
    hashes={f.relative_to(dest).as_posix():sha(f) for f in dest.rglob('*') if f.is_file()}
    spec=dict(name=name,arms=variants,seeds=list(seeds),skill=skill,environment=cfg,obs_v2=obs_v2,hashes=hashes,
        deadline=datetime.datetime.fromisoformat('2026-12-16T20:07:00+08:00').timestamp())
    save(dest/'spec.json',spec)
    return dest
def start(dest):
    pid=launch_detached([sys.executable,'-B','-u',str(dest/'paired.py'),str(dest/'spec.json')],dest/'worker.log',ROOT)
    print(pid,flush=True)
    save(dest/'pid.json',dict(pid=pid,time=now()))
gc=('act_assist','act_gc_r1',4000,None,[])
ft=('act_assist','act_place_ft1',3000,None,[])
if __name__=='__main__':
    start(freeze('place01',range(860000,860030),True,dict(B=gc,C=(*gc[:3],'planW2/w2-grasp-place/best.zip',[1,2,4,5,6]),FT=ft)))
