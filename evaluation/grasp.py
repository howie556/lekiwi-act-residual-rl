from event import *
def grasp(name='dual45',source='event16',gain=.45):
    original=D/source
    src=verify(original)
    from preserve import clone
    d=clone(original,D/name,src['seeds'])
    s=read(d/'spec.json')
    c=s['arms']['C'];c['gate']=[0,1,2,3,4,5,6]
    c['event']['grasp_gain']=gain
    p=d/'paired.py';code=p.read_text(encoding='utf-8-sig')
    old="if mode!='p_align':uv=[];u=np.zeros(6)"
    assert old in code
    code=code.replace(old,"""if mode=='align':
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
                        elif mode!='p_align':uv=[];u=np.zeros(6)""")
    compile(code,'paired.py','exec')
    p.write_text(code,encoding='utf8')
    s['hashes']['paired.py']=sha(p)
    note=d/'training/record.json';m=read(note)
    m['hypothesis']='Add a single conservative grasp correction to event16. Use calibrated axis conversion, identical PPO weights, no expert commands.'
    save(note,m);s['hashes']['training/record.json']=sha(note)
    save(d/'spec.json',s);verify(d)
    (d/'eligible').write_text('dual use of wrist policy; check C-B and C-event16')
    authorize(d)
    print(name,sha(d/'C.zip'))
if __name__=='__main__':grasp()
