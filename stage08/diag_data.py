"""Stage08 sim-adaptation diagnostics, read-only on data: training first-frame poses, gripper ranges,
and Codex's failed ACT-only screen traces. Output runs/stage08-adapt/diag_data.json."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import json, numpy as np
from pathlib import Path

DATA = (WS(r"so101_real_datasets"))
SPLIT = (REPO / "data_splits" / "SPLIT_MANIFEST.json")
ACT = (WS(r"runs/act_stacking_20261215"))
OUT = Path(__file__).resolve().parents[1]/'runs'/'stage08-adapt'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sp = json.loads(SPLIT.read_text(encoding='utf-8-sig'))
    first = []; g_open = []; g_close = []
    for idx in sp['split_episode_indices']['train']:
        it = sp['episodes'][idx]
        rows = [json.loads(l) for l in open(DATA/it['source_dataset']/'raw'/it['episode_id']/'samples.jsonl', encoding='utf-8-sig')]
        s = np.array([r['follower_state'] for r in rows]); a = np.array([r['sent_action'] for r in rows])
        first.append(s[0]); g_open.append(a[:900, 5].max()); g_close.append(np.percentile(s[:, 5], 5))
    first = np.stack(first)
    r = dict(n_train=len(first), first_frames=first.round(2).tolist(),
             first_median=np.median(first, 0).round(2).tolist(),
             first_p05=np.percentile(first, 5, 0).round(2).tolist(), first_p95=np.percentile(first, 95, 0).round(2).tolist(),
             gripper_cmd_max_first900_p10_p50_p90=np.percentile(g_open, [10, 50, 90]).round(1).tolist(),
             gripper_state_p05_per_ep_median=float(np.median(g_close)))
    screens = {}
    for f in sorted(ACT.glob('*81201*.npz')) + sorted(ACT.glob('screen_*.npz')):
        z = np.load(f); k = z.files[0]; x = z[k]
        screens[f.name] = dict(key=k, shape=list(x.shape), first=x[0].round(1).tolist(), last=x[-1].round(1).tolist(),
                               req_min=x[:, :6].min(0).round(1).tolist(), req_max=x[:, :6].max(0).round(1).tolist())
    r['codex_screens'] = screens
    (OUT/'diag_data.json').write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k not in ('first_frames',)}, indent=None)[:3000])


if __name__ == '__main__':
    main()

