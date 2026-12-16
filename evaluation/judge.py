"""Bounded independent pre-registration, score only paired development cases. No access to holdout until freeze."""
from service import *
from confirm import combined
def assess(names):
    eligible=[]
    for name in names:
        d=D/name;e=D/(name+'_more')
        if not (e/'done.json').exists():continue
        r=qualify(d)
        v=verify(e);s=verify(d)
        assert v['seeds']==list(range(810020,810080)) and s['seeds']==list(range(810000,810020))
        assert all({**v['arms'][k],'base':v['arms'][k]['base'].replace(e.as_posix(),d.as_posix())}==s['arms'][k] for k in 'BC')
        assert read(e/'done.json')['spec']==sha(e/'spec.json') and not read(e/'done.json')['cuda_initialized']
        assert paired_result(e,False)['n']==60
        combined(name);m=read(e/'combined.json');assert m['n']==80
        a=r['arms']['A']['wins'];b=m['B'];c=m['C']
        rank=[c['success'],-c['collision']-c['target_knocked']-c['drop'],a,c['success']-b['success']]
        eligible.append(dict(name=name,rank=rank,dev20_spec=sha(d/'spec.json'),dev60_spec=sha(e/'spec.json'),A20=a,**m))
    eligible.sort(key=lambda v:v['rank'],reverse=True)
    return eligible
def register():
    assert not (D/'sealed.json').exists()
    plan=read(D/'protocol.json')
    eligible=assess(plan['eligible'])
    assert eligible
    decision=eligible[0]
    d=D/decision['name']
    assets.audit()
    save(D/'decision.json',dict(time=now(),protocol_sha=sha(D/'protocol.json'),candidates=eligible,selected=d.name))
    count=plan['test_n']
    seal(d,n=count)
    announce('locked-model',f"Locked {d.name} on 80 paired development scenes, {decision['C']['success']}/80 vs {decision['B']['success']}/80. Independent test now reserved for {count} scenes. No tuning. Please leave resources free until completion; final status in {D}.")
if __name__=='__main__':
    if '--detach' in sys.argv:
        print(launch_detached([sys.executable,'-B','-u',str(D/'judge.py'),'--wait'],D/'judge.log',ROOT))
    elif '--wait' in sys.argv:
        g=lock(D/'judge.lock')
        for _ in range(240):
            if (D/'sealed.json').exists():break
            if time.time()>=at('17:00'):
                register();break
            time.sleep(60)
    elif '--register' in sys.argv:register()
    else:print([v['name'] for v in assess(read(D/'protocol.json')['eligible'])])
