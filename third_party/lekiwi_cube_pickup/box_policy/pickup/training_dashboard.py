"""Read-only consolidated experiment status; no robot connection."""
import json
from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'runs/pickup'
def main():
 result={'physical_robot_commands':False,'scripted_runtime_fallback':False}
 for directory in ['act_rl_ik','parallel_hybrid']:
  result[directory]={}
  for name in ['status','selection','report','config']:
   path=OUT/directory/(name+'.json')
   if path.exists():result[directory][name]=json.loads(path.read_text())
  result[directory]['evaluations']={}
  for path in sorted((OUT/directory).glob('*validation*.json'))+sorted((OUT/directory).glob('test_*.json')):
   rows=json.loads(path.read_text());result[directory]['evaluations'][path.stem]={'success':sum(r['success'] for r in rows),'total':len(rows),'unreachable':sum('not reachable' in r.get('error','') for r in rows)}
 (OUT/'hybrid_dashboard.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
