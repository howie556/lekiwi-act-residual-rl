from preserve import *
def enqueue():
    assert not (D/'sealed.json').exists()
    for name in ['r1h22','v5h22','v7h22']:
        d=clone(D/name,D/(name+'_raw'),range(810020,810080),'AD' if name=='r1h22' else 'A')
        (d/'excluded').write_text('Independent descriptive ACT metric only. Does not affect locked joint policy choice.')
        authorize(d)
def table():
    output=[];expert=rows(D/'r1h22_raw/episodes.jsonl')
    for name in ['r1h22','v5h22','v7h22']:
        f=D/name;s=verify(f);data={}
        for d in [f,D/(name+'_more'),D/(name+'_raw')]:
            cfg=verify(d)
            assert cfg['environment']==s['environment'] and cfg['hashes']==s['hashes']
            assert (d/'done.json').exists() and read(d/'done.json')['spec']==sha(d/'spec.json')
            for x in rows(d/'episodes.jsonl'):
                assert x['spec']==sha(d/'spec.json')
                if x['arm'] in 'ABCD':
                    z=data.setdefault(x['seed'],{});assert x['arm'] not in z
                    z[x['arm']]=x
        if name!='r1h22':
            for x in expert:
                if x['arm']=='D':data[x['seed']]['D']=x
        assert set(data)==set(range(810000,810080))
        for z in data.values():
            assert set(z)==set('ABCD') and all(x['kind']=='full' and x['valid'] for x in z.values())
            assert all(len({x[key] for x in z.values()})==1 for key in ['start_hash','param_hash'])
            assert len({z[k]['act_sha'] for k in 'ABC'})==1
        for k in 'ABCD':
            a=[z[k] for z in data.values()]
            record=dict(id=name,arm=k,n=len(a),wins=sum(x['success'] for x in a),act_sha=a[0]['act_sha'],ppo_sha=s['hashes']['C.zip'] if k=='C' else '',spec=sha(f/'spec.json'))
            record.update({m:mean(float(x[m]) for x in a) for m in METRICS})
            record['rl_fraction_steps']=sum(x['counts']['active'] for x in a)/sum(x['steps'] for x in a)
            output.append(record)
        print(name,[x['wins'] for x in output[-4:]])
    with (D/'dev80.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
    save(D/'dev80.json',output)
    return output
if __name__=='__main__':
    if '--start' in sys.argv:enqueue()
    else:table()
