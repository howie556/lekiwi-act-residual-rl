from candidate import *
from assets import audit
def build(name,origin='s3_8k',act='act_gc_r1',step=4000,when=16,gain=1.,window=10,n=20):
    audit()
    assert not (D/'sealed.json').exists()
    s=D/origin
    src=verify(s)
    model=('act_assist',act,step,None,[])
    d=freeze(name,range(810000,810000+n),False,dict(B=model,C=model,A=('act_ckpt',*model[1:]),D=('demo_expert_v8',None,None,None,[])),src['environment'])
    cfg=read(d/'spec.json')
    for f in (s/'src/stage08').iterdir():
        if f.is_file():shutil.copyfile(f,d/'src/stage08'/f.name)
    assert cfg['environment']['STAGE08_SKILL_DWELL']=='40'
    p=D/'wrist_bandit'
    shutil.copyfile(p/'best.zip',d/'C.zip')
    cfg['arms']['C'].update(ppo='C.zip',gate=[4,5,6],event=dict(when=when,gain=gain,window=window))
    code=(d/'paired.py').read_text(encoding='utf-8-sig')
    code=code.replace('==w.observation_space.shape',"==((2,) if opts.get('event') else w.observation_space.shape)")
    code=code.replace('for t in range(900):','uv=[];u=np.zeros(6);ev=opts.get("event")\n                for t in range(900):')
    old='act=models[arm].predict(obs,deterministic=True)[0] if arm in models else np.zeros(6)'
    assert old in code
    code=code.replace(old,"""if ev:
                        # No environment truth for the gate. Sensor is simulated with state-dependent occlusion.
                        wait=getattr(w.base,'dw_n',0)
                        if mode!='p_align':uv=[];u=np.zeros(6)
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
                    else:"""+old)
    compile(code,'paired.py','exec')
    (d/'paired.py').write_text(code,encoding='utf8')
    t=d/'training';t.mkdir()
    for f in ['run.json','eval_dev.jsonl','best.json']:shutil.copyfile(p/f,t/f.replace('run','rl'))
    shutil.copyfile(D/'probe.py',t/'probe.py')
    shutil.copyfile(A/act/'train_config.json',t/'act.json')
    shutil.copyfile(s/'training/versions.json',t/'versions.json')
    assert sha(d/'C.zip')==read(p/'best.json')['sha'] and sha(t/'probe.py')==read(t/'rl.json')['sha']
    save(t/'record.json',dict(time=now(),act=act,rl='wrist_bandit',hypothesis='Apply PPO only once after settling with valid measurements, hold the corrected target across occlusion. Reduced-order training, full MuJoCo evaluation.',sha={f.name:sha(f) for f in t.iterdir()}))
    cfg['hashes']={f.relative_to(d).as_posix():sha(f) for f in d.rglob('*') if f.is_file() and f.name!='spec.json'}
    save(d/'spec.json',cfg)
    verify(d)
    (d/'eligible').write_text('event controller, simulated sensor; require complete matched evaluation.')
    authorize(d)
    print(name,sha(d/'spec.json'))
if __name__=='__main__':build('event16')
