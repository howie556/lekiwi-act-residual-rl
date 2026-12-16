"""Collect randomized reachable workspace examples, recording failed attempts too."""
import json
from box_policy.pickup.validate import rollout
from box_policy.pickup.env import ROOT

def main():
 out=ROOT/'box_policy/runs/pickup';dataset=out/'workspace_demos.pt';log=out/'workspace_collection.json';results=json.loads(log.read_text()) if log.exists() else []
 completed={r['seed'] for r in results}
 for seed in range(200,280):
  if seed in completed:continue
  size=[.025,.03,.035][(seed-200)%3]
  try:r,_,_=rollout(seed,size,render=False,dataset=dataset,reset_options={'spawn_x_range':[.22,.34],'spawn_y_range':[-.065,.065],'hover_xy_jitter':.015,'hover_height':.075+((seed*17)%31)/1000})
  except (RuntimeError,ValueError) as error:r={'seed':seed,'cube_size_m':size,'success':False,'error':str(error)}
  results.append(r);log.write_text(json.dumps(results,indent=2));print('WORKSPACE',len(results),'success',sum(r['success'] for r in results),flush=True)
if __name__=='__main__':main()
