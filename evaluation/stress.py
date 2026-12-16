"""Out-of-distribution check, fixed independent of final seed choice. No parameter selection."""
from preserve import *
def build(origin,n=32):
    d=clone(D/origin,D/'robust_wrist',range(810080,810080+n),'BC')
    s=read(d/'spec.json')
    s['hypothesis']='Does gain survive discarding 50% visible frames and a 3mm calibration bias on a separate development cohort? Not used for model selection.'
    s['arms']['T']=dict(s['arms']['C'],stress=True)
    p=d/'paired.py';code=p.read_text(encoding='utf8')
    anchor="if opts.get('ppo') and arm not in models:"
    assert anchor in code
    code=code.replace(anchor,"""if opts.get('stress'):
                models[arm]=models['C']
                # Same visibility and noise RNG as control, then apply independent dropout and a fixed 3mm vector per episode.
                stress_rng=np.random.default_rng(seed+300000)
                ang=stress_rng.uniform(0,2*np.pi)
                bias=3*np.array([np.cos(ang),np.sin(ang)])
                def disturbed(ph,held,ee):
                    v=w._sensor_fn(ph,held,ee)
                    if v[2]==0:return v
                    if stress_rng.random()<.5:return np.zeros(3)
                    if ph<=2:v[:2]+=bias/[33.,37.5]
                    else:v[:2]+=5*w.WR_M@bias
                    return v
                w._wrist_rel=disturbed
            """+anchor)
    compile(code,'paired.py','exec');p.write_text(code,encoding='utf8')
    s['hashes']['paired.py']=sha(p);save(d/'spec.json',s)
    (d/'excluded').write_text('Not for model selection or training. Controlled sensor stress.')
    authorize(d)
def analyze():
    d=D/'robust_wrist'
    r=paired_result(d,False);s=verify(d)
    zs=rows(d/'episodes.jsonl')
    assert len(set(x['act_sha'] for x in zs))==1
    print(r['n'],{k:m['wins'] for k,m in r['arms'].items()},r['paired_effect'])
    assert (d/'done.json').exists()
    out=dict(n=r['n'],arm_wins={k:m['wins'] for k,m in r['arms'].items()},spec=sha(d/'spec.json'),hypothesis=s['hypothesis'])
    save(d/'sensitivity.json',out)
if __name__=='__main__':
    if len(sys.argv)>1:build(sys.argv[1])
    else:analyze()
