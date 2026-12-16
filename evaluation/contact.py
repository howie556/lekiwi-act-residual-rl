from preserve import *
def check(name='height22',fromdir='dual45',gain=.45,z=.022,n=20,start=810000,arms='ABCD'):
    assert not (D/'sealed.json').exists()
    d=clone(D/fromdir,D/name,range(start,start+n),arms)
    s=read(d/'spec.json')
    s['environment']['STAGE08_GRASP_Z']=str(z)
    s['arms']['C']['event']['grasp_gain']=gain
    s['hypothesis']='Reduce link/floor and non-finger contacts by earlier grasp closure, same grasp height in B and C. Measure subsequent lift/drop tradeoff and PPO gain.'
    p=d/'paired.py';code=p.read_text(encoding='utf8')
    marker="if ph['released']:counts['release_frames']+=1"
    assert marker in code
    code=code.replace(marker,"""if ph['collision']:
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
                    """+marker)
    compile(code,'paired.py','exec');p.write_text(code,encoding='utf8')
    s['hashes']['paired.py']=sha(p)
    save(d/'spec.json',s)
    marker='eligible' if arms=='ABCD' and start==810000 else 'excluded'
    (d/marker).write_text(s['hypothesis']);authorize(d)
def contacts(name):
    d=D/name;r=paired_result(d,False)
    for k in ('B','C'):
        z=[x for x in rows(d/'episodes.jsonl') if x['seed'] in r['seeds'] and x['arm']==k]
        c=collections.Counter()
        for x in z:c.update(x['counts'])
        print(k,len(z),r['arms'][k]['wins'],{j:v for j,v in c.items() if j.startswith(('collision_','hit_'))},r['arms'][k]['failures'])
if __name__=='__main__':
    if len(sys.argv)>1:contacts(sys.argv[1])
    else:check()
