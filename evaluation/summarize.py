from paired import *
from math import comb,sqrt
import csv
from statistics import mean
from io import StringIO
METRICS=['grasp','lifted','placed','released','retreated','success','drop','collision','target_hit','target_knocked','cube_lost','activation','ik_mode','jitter_deg','jaw_jitter','xy_end_mm','steps','seconds']
def rows(f):
    lines=f.read_bytes().splitlines(keepends=True)
    return [json.loads(x) for x in lines if x.endswith(b'\n')]
def paired_result(folder,write=True):
    spec=read(folder/'spec.json');h=sha(folder/'spec.json')
    data=rows(folder/'episodes.jsonl')
    by={}
    for r in data:
        assert r['spec']==h and r['seed'] in spec['seeds']
        ks=by.setdefault(r['seed'],{})
        assert r['arm'] not in ks
        ks[r['arm']]=r
    arms=list(spec['arms'])
    pool=[v for k,v in sorted(by.items()) if set(v)==set(arms)]
    for g in pool:
        assert len({r['start_hash'] for r in g.values()})==1 and len({r['param_hash'] for r in g.values()})==1,'scene mismatch'
        assert len({r['act_sha'] for k,r in g.items() if k in ('A','B','C','N')})<=1,'different ACT'
        assert all(r['kind']==('place_skill' if spec['skill'] else 'full') for r in g.values())
    valid=[g for g in pool if all(r['valid'] for r in g.values())]
    n=len(valid)
    result=dict(id=spec['name'],time=now(),n=n,paired=len(pool),planned=len(spec['seeds']),invalid=[g[arms[0]]['seed'] for g in pool if not all(x['valid'] for x in g.values())],
          scope='place_skill' if spec['skill'] else 'full',seeds=[g[arms[0]]['seed'] for g in valid],spec_sha=h,arms={})
    if not n:return result
    for k in arms:
        rs=[g[k] for g in valid]
        m={key:mean(float(r[key]) for r in rs) for key in METRICS}
        m['wins']=sum(r['success'] for r in rs)
        m['rl_fraction_steps']=sum(r['counts']['active'] for r in rs)/sum(r['steps'] for r in rs)
        m['oscillations_per_100']=100*sum(r['counts'].get('oscillations',0) for r in rs)/sum(r['steps'] for r in rs)
        m['failures']=dict(collections.Counter(next((s for s in ['grasp','lifted','placed','released','retreated','success'] if not r[s]),'pass') for r in rs))
        m.update(model=rs[0]['act_sha'],ppo=spec['hashes'].get(k+'.zip'))
        result['arms'][k]=m
    if 'C' in arms and 'B' in arms:
        plus=sum(g['C']['success'] and not g['B']['success'] for g in valid)
        minus=sum(g['B']['success'] and not g['C']['success'] for g in valid)
        discord=plus+minus
        pt=min(1.,2*sum(comb(discord,k) for k in range(min(plus,minus)+1))/2**discord)
        result['paired_effect']=dict(wins=plus,losses=minus,ties=n-discord,delta=(plus-minus)/n,exact_two_sided_p=pt)
    if write:
        save(folder/'results.json',result)
        out=StringIO();writer=csv.writer(out,lineterminator='\n')
        writer.writerow(['arm','n','wins',*METRICS,'rl_fraction_steps','oscillations_per_100'])
        for k,m in result['arms'].items():writer.writerow([k,n,m['wins']]+[round(m[x],6) for x in METRICS+['rl_fraction_steps','oscillations_per_100']])
        (folder/'results.csv').write_text(out.getvalue(),encoding='utf8')
    return result
def summary(path):
    r=paired_result(path)
    print(r['id'],r['paired'],r['n'],{a:[round(x[v],3) for v in ['placed','released','retreated','success','drop','collision','activation']] for a,x in r['arms'].items()},r.get('paired_effect'))
if __name__=='__main__':
    for name in sys.argv[1:]:summary(D/name)
