"""Generate independent, contact-validated demonstrations; reserve seeds 10-99 for tests."""
import json
from box_policy.pickup.validate import rollout
from box_policy.pickup.env import ROOT

def main():
    out=ROOT/'box_policy/runs/pickup';dataset=out/'expanded_demos.pt';results=[]
    if dataset.exists():raise RuntimeError('Refusing to append duplicate training seeds')
    for i in range(36):
        seed=100+i;size=[.025,.03,.035][i%3]
        try:result,_,_=rollout(seed,size,render=False,dataset=dataset)
        except RuntimeError as e:result={'seed':seed,'size':size,'success':False,'error':str(e)}
        results.append(result);(out/'expanded_collection.json').write_text(json.dumps(results,indent=2))
        print('COLLECTION',i+1,'successes',sum(r['success'] for r in results),flush=True)
if __name__=='__main__':main()
