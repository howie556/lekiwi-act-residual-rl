from preserve import *
def batch(name,base='dual45',arms='C',start=810000,n=80,gain=.85,env=None,hypothesis='',candidate=False):
    from assets import audit
    assert hypothesis and not (D/'sealed.json').exists()
    audit()
    d=clone(D/base,D/name,range(start,start+n),arms)
    s=read(d/'spec.json');s['hypothesis']=hypothesis
    if gain:s['arms']['C']['event']['grasp_gain']=gain
    s['environment'].update(env or {})
    save(d/'spec.json',s)
    if candidate:
        assert arms=='ABCD' and start==810000
        (d/'eligible').write_text(hypothesis)
    else:(d/'excluded').write_text('Development confirmation only.')
    authorize(d)
def paired_extra(name):
    d=D/name;spec=verify(d)
    ref={}
    for base,key in [('dual45','C'),('dev60','G')]:
        d0=D/base;s0=verify(d0)
        assert s0['environment']==spec['environment']
        for x in rows(d0/'episodes.jsonl'):
            if x['arm'] in ('B',key):ref.setdefault(x['seed'],{})['B' if x['arm']=='B' else 'G']=x
    new=[x for x in rows(d/'episodes.jsonl') if x['arm']=='C']
    assert len(new)==len(set(x['seed'] for x in new))
    for x in new:
        for a in 'BG':
            y=ref[x['seed']][a]
            assert all(x[k]==y[k] for k in ['param_hash','start_hash','act_sha','kind','valid']) and x['valid']
    res=dict(n=len(new))
    for a in 'BG':
        plus=sum(x['success'] and not ref[x['seed']][a]['success'] for x in new)
        minus=sum(not x['success'] and ref[x['seed']][a]['success'] for x in new)
        res[a]=dict(plus=plus,minus=minus,ref_wins=sum(ref[x['seed']][a]['success'] for x in new))
    res.update({k:sum(x[k] for x in new) for k in ['grasp','lifted','success','collision','drop','target_knocked']})
    print(res);save(d/'comparison.json',res)
if __name__=='__main__':
    if len(sys.argv)==1:batch('gain85',hypothesis='Test whether a stronger wrist-based grasp correction improves lift failures, holding placement and IK fixed. Reuse matched B and G with verified start state, ACT and scene hashes.')
    else:paired_extra(sys.argv[1])
