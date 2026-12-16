"""Summarize measured pickup results without treating incomplete runs as successes."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'runs/pickup'
def main():
    report={'algorithm':'official LeRobot ACT, imitation learning','real_robot_validated':False,'base_parked':True,'perception':'ArUco ID 1, initial camera detection and retained pose','validation':{},'tests':{}}
    collection=ROOT/'expanded_collection.json'
    if collection.exists():
        data=json.loads(collection.read_text());report['demonstrations']={'attempts':len(data),'successful':sum(r['success'] for r in data)}
    for f in sorted(ROOT.glob('expanded_validation_*.json')):
        data=json.loads(f.read_text());report['validation'][f.stem]={'successes':sum(r['success'] for r in data),'episodes':len(data)}
    for name in ['baseline_30mm_test','expanded_30mm_test','expanded_25mm_test']:
        f=ROOT/(name+'.json')
        if f.exists():
            data=json.loads(f.read_text());report['tests'][name]={'successes':sum(r['success'] for r in data),'episodes':len(data),'wrong_object_moved':sum(r.get('wrong_object_moved',False) for r in data)}
    selection=ROOT/'expanded_selection.json'
    if selection.exists():report['selection']=json.loads(selection.read_text())
    report['complete']=all(report['tests'].get(k,{}).get('episodes')==n for k,n in [('expanded_30mm_test',6),('expanded_25mm_test',3)]) and selection.exists()
    (ROOT/'training_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
