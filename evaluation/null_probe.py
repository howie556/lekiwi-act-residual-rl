"""Negative control: replace only ACT's proposed chunk by holding the observed joints."""
from preserve import *
def build():
    src=D/'r1h22'
    d=clone(src,D/'noact20',range(810000,810020),'C')
    s=read(d/'spec.json')
    s['arms']['H']=s['arms'].pop('C')
    s['hypothesis']='Does the assisted stacker work without ACT approach? Replace ACT chunk with 50 copies of the measured state, retaining identical IK gates, guards and PPO.'
    p=d/'paired.py';code=p.read_text(encoding='utf8')
    k='pol.ACTCheckpoint.__init__=init_shared'
    assert code.count(k)==1
    code=code.replace(k,k+"""
    def hold(self,front,wrist,state):
        self.null_calls=getattr(self,'null_calls',0)+1
        return np.tile(np.asarray(state,float),(50,1))
    pol.ACTCheckpoint._predict=hold""")
    code=code.replace("obs,info=w.reset(seed=seed)","w.base.null_calls=0\n            obs,info=w.reset(seed=seed)")
    code=code.replace("x=np.asarray(cmd);assert","counts['hold_calls']=w.base.null_calls\n                assert counts['hold_calls']>0\n                x=np.asarray(cmd);assert")
    compile(code,'paired.py','exec')
    p.write_text(code,encoding='utf8');s['hashes']['paired.py']=sha(p)
    save(d/'spec.json',s);(d/'excluded').write_text('Not a candidate. ACT module loaded but unused. H is a negative control.')
    authorize(d)
def analyze():
    d=D/'noact20'
    z=rows(d/'episodes.jsonl');ref={x['seed']:x for x in rows(D/'r1h22/episodes.jsonl') if x['arm']=='C'}
    assert (d/'done.json').exists() and len(z)==len(ref)
    assert all(all(y[t]==ref[y['seed']][t] for t in ['start_hash','param_hash','act_sha']) for y in z)
    a=dict(n=len(z),normal=sum(x['success'] for x in ref.values()),hold_only=sum(x['success'] for x in z),assist_reached=sum(x['counts']['assist']>0 for x in z),hold_queries=sum(x['counts']['hold_calls'] for x in z))
    print(a);save(d/'ablation.json',a)
if __name__=='__main__':
    if len(sys.argv)>1:build()
    else:analyze()
