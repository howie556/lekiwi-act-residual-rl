"""Report running experiments and failure categories without hiding excluded cases."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'runs/pickup'
def main():
 report={'hardware_commands_issued':False,'runtime_scripted_fallback':False}
 for name in ['act_precision','act_workspace']:
  f=ROOT/name/'training_status.json'
  if f.exists():report[name]=json.loads(f.read_text())
 f=ROOT/'workspace_collection.json'
 if f.exists():
  r=json.loads(f.read_text());report['collection']={'attempts':len(r),'success':sum(x['success'] for x in r),'reset_unreachable':sum('not reachable' in x.get('error','') for x in r),'marker_not_detected':sum('not detected' in x.get('error','') for x in r),'other_failure':sum(not x['success'] and not x.get('error') for x in r)}
 for prefix in ['precision_validation','workspace_validation','workspace_test']:
  report[prefix]={}
  for f in sorted(ROOT.glob(prefix+'_*.json')):
   r=json.loads(f.read_text());report[prefix][f.stem]={'success':sum(x['success'] for x in r),'trials':len(r),'unreachable':sum('not reachable' in x.get('error','') for x in r)}
 (ROOT/'workspace_status.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
