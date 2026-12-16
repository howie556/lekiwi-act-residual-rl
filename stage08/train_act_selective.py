"""ACT base for ACT + Selective Residual RL. Warm start V3-Retreat-001500.
Data: 41 real TRAIN (LeRobot, split manifest) + 19 T4 + 13 inc20 (raw) + DemoExpertV8 sim demos (real-estimator sim).
Per-frame weights: grasp window [close-10, close+40] x3, release+retreat window x3 (real) / x2 (sim). Sim group = sim_frac of samples.
GPU via the shared GPU lock (owner 'claude'). val/test untouched. Writes nothing outside --output-dir."""
from __future__ import annotations
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np, torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

TOOLS = (REPO / "tools")
GROUP_DIR = TOOLS.parent
for p in ((REPO / "capture"), TOOLS):
    sys.path.insert(0, str(p))
import win_runtime  # noqa: F401,E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: E402
from gpu_lock import acquire_gpu_lock, query_gpu_health  # noqa: E402
from train_act_v3_joint import REAL_LEROBOT, SPLIT_MANIFEST, _ProjectRealKeys  # noqa: E402

DATA = (WS(r"so101_real_datasets"))
RAW_REAL = [DATA/"real_calib_20261215"/"T4_release_retreat"/"raw", DATA/"stacking_20261215_inc20"/"raw", DATA/"shadow_teleop_20261216"/"raw"]
ROOT_W = {str(DATA/"shadow_teleop_20261216"/"raw"): 3.}   # operator shadow-teleop left-pick demos (target behaviour), up-weighted
RAW_SIM = DATA/"stacking_sim_stage08_v8"/"raw"
BASE = (WS(r"runs/act_stacking_v3_retreat"))


def phase_weights(states, actions, w_grasp, w_rel):
    n = len(actions); w = np.ones(n)
    closed = np.where(actions[:, 5] < 15)[0]
    if len(closed):
        k = closed[0]; w[max(0, k - 10):k + 40] = w_grasp
        later = np.where((np.arange(n) > k + 40) & (actions[:, 5] > 30))[0]
        if len(later):
            r = later[0]; w[max(0, r - PLACE_PRE):r + 120] = np.maximum(w[max(0, r - PLACE_PRE):r + 120], w_rel)
    return w


_FK = None
PLACE_PRE = 40   # frames before the release that get the release weight (--place-pre; lowering phase)
LEFT_ONLY = False
RELATIVE = False   # --relative-goal: env_state = [src - ee_xy(t), tgt - ee_xy(t)] (goal-conditioned servo signal)


def ee_xy(states):
    global _FK
    if _FK is None:
        from stage08.stack_env import StackEnv
        _FK = StackEnv(randomize=False); _FK.reset(seed=0)
    return np.stack([_FK.fk(q.astype(float))[:2] for q in states]).astype(np.float32)   # --left-only: keep demos that picked the robot-left cube (y larger by > 2 cm)


def cube_labels(states, actions):
    """Hindsight cube xy [src_x, src_y, tgt_x, tgt_y] (m) from encoder FK: grasp = first commanded close, target = ee at
    release minus nothing (ee is centred over the target when the gripper opens). At deployment the same 4 numbers come
    from the front-camera ArUco estimate at t=0 (stage08/real_cube_pose.py); training adds noise of that size."""
    global _FK
    if _FK is None:
        from stage08.stack_env import StackEnv
        _FK = StackEnv(randomize=False); _FK.reset(seed=0)
    blk = np.r_[(actions[:, 5] < states[:, 5] - 3.) & (states[:, 5] > 3.), False]   # jaws squeezing the cube
    runs, b0 = [], None
    for i, b in enumerate(blk):
        if b and b0 is None: b0 = i
        if not b and b0 is not None: runs.append((b0, i)); b0 = None
    runs = [r for r in runs if r[1] - r[0] >= 30]
    if not runs:
        return None
    g0, g1 = max(runs, key=lambda r: r[1] - r[0])
    src = _FK.fk(states[min(g0 + 5, g1 - 1)].astype(float))[:2]; tgt = _FK.fk(states[g1 - 1].astype(float))[:2]
    return np.r_[src, tgt].astype(np.float32)


class RawPhaseDataset(Dataset):
    def __init__(self, roots, pattern, chunk, w_grasp, w_rel, sim=False):
        self.chunk, self.episodes, self.index, self.weights = chunk, [], [], []
        for root in roots:
            for d in sorted(Path(root).glob(pattern)):
                ej, sj = d/"episode.json", d/"samples.jsonl"
                if not (ej.exists() and sj.exists()):
                    continue
                meta = json.loads(ej.read_text(encoding="utf-8"))
                if meta.get("outcome") != "success" or bool(meta.get("simulated")) != sim:
                    continue
                rows = [json.loads(l) for l in sj.read_text(encoding="utf-8").splitlines() if l.strip()]
                s = np.asarray([r["follower_state"] for r in rows], np.float32); a = np.asarray([r["sent_action"] for r in rows], np.float32)
                if len(rows) < 10 or s.shape[1] != 6 or not (np.isfinite(s).all() and np.isfinite(a).all()):
                    continue
                if not ((d/"front"/f"{len(rows)-1:06d}.jpg").exists() and (d/"wrist"/f"{len(rows)-1:06d}.jpg").exists()):
                    continue
                lab = cube_labels(s, a)
                if lab is None or (LEFT_ONLY and lab[1] - lab[3] < .02):
                    continue
                e = len(self.episodes); self.episodes.append(dict(dir=d, s=s, a=a, n=len(rows), lab=lab, ee=ee_xy(s) if RELATIVE else None))
                self.index += [(e, t) for t in range(len(rows))]; self.weights += (phase_weights(s, a, w_grasp, w_rel)*ROOT_W.get(str(root), 1.)).tolist()

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        e, t = self.index[i]; ep = self.episodes[e]; n = ep["n"]
        a = ep["a"][t:t + self.chunk]; pad = self.chunk - len(a)
        if pad:
            a = np.concatenate([a, np.repeat(ep["a"][-1:], pad, 0)])
        img = lambda v: torch.from_numpy(np.transpose(cv2.cvtColor(cv2.imread(str(ep["dir"]/v/f"{t:06d}.jpg")), cv2.COLOR_BGR2RGB).astype(np.float32)/255., (2, 0, 1)).copy())
        return {"observation.state": torch.from_numpy(ep["s"][t].copy()), "action": torch.from_numpy(a.copy()),
                "action_is_pad": torch.from_numpy(np.r_[np.zeros(self.chunk - pad, bool), np.ones(pad, bool)]),
                "observation.images.front": img("front"), "observation.images.wrist": img("wrist"), "observation.environment_state": torch.from_numpy(ep["lab"] - np.tile(ep["ee"][t], 2) if RELATIVE else ep["lab"])}


class RealWithLabels(Dataset):
    def __init__(self, lr, real):
        self.real = real; hf = lr.hf_dataset; ep = np.asarray(hf["episode_index"]); st = np.stack([np.asarray(x) for x in hf["observation.state"]])
        ac = np.stack([np.asarray(x) for x in hf["action"]]); self.ep = ep; self.lab = {}
        for e in np.unique(ep):
            m = ep == e; l = cube_labels(st[m], ac[m])
            self.lab[int(e)] = l if l is not None else np.zeros(4, np.float32)
        self.bad = [e for e, l in self.lab.items() if not l.any() or (LEFT_ONLY and l[1] - l[3] < .02)]
        self.ee = ee_xy(st) if RELATIVE else None

    def __len__(self):
        return len(self.real)

    def __getitem__(self, i):
        x = self.real[i]; l = self.lab[int(self.ep[i])]
        x["observation.environment_state"] = torch.from_numpy(l - np.tile(self.ee[i], 2) if RELATIVE else l); return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", type=Path, default=BASE/"checkpoints"/"001500"); p.add_argument("--stats", type=Path, default=BASE/"joint_train_stats.json")
    p.add_argument("--sim-raw", type=Path, default=RAW_SIM); p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=3000); p.add_argument("--batch-size", type=int, default=8); p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--sim-frac", type=float, default=.35); p.add_argument("--seed", type=int, default=0); p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--aux-noise", type=float, default=.008); p.add_argument("--left-only", action="store_true"); p.add_argument("--relative-goal", action="store_true"); p.add_argument("--right-weight", type=float, default=1.); p.add_argument("--place-pre", type=int, default=40); p.add_argument("--w-place-sim", type=float, default=2.); p.add_argument("--clean-stats", action="store_true")
    a = p.parse_args(); chunk = 50
    global LEFT_ONLY, RELATIVE, PLACE_PRE; LEFT_ONLY = a.left_only; RELATIVE = a.relative_goal; PLACE_PRE = a.place_pre
    split = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8")); train_eps = split["split_episode_indices"]["train"]
    real = _ProjectRealKeys(LeRobotDataset("local/so101_stacking_success", root=REAL_LEROBOT, episodes=train_eps,
                                           delta_timestamps={"action": [i/30. for i in range(chunk)]}, video_backend="pyav"))
    real = RealWithLabels(real.ds, real); print("real episodes without labels:", real.bad, flush=True)
    raw = RawPhaseDataset(RAW_REAL, "episode_*", chunk, 3., 3.); sim = RawPhaseDataset([a.sim_raw], "sim_episode_*", chunk, 3., a.w_place_sim, sim=True)
    print(f"real_train={len(train_eps)}ep/{len(real)}f raw_real={len(raw.episodes)}ep/{len(raw)}f sim={len(sim.episodes)}ep/{len(sim)}f", flush=True)
    side = lambda l: a.right_weight if l[1] < l[3] else 1.   # up-weight demos that picked the robot-right cube (goal coords must disambiguate)
    rw = [0. if int(e) in real.bad else side(real.lab[int(e)]) for e in real.ep]
    raw_w = [w_*side(raw.episodes[e]['lab']) for (e, _), w_ in zip(raw.index, raw.weights)]
    sim.weights = [w_*side(sim.episodes[e]['lab']) for (e, _), w_ in zip(sim.index, sim.weights)]
    wr = torch.cat([torch.tensor(rw, dtype=torch.double), torch.tensor(raw_w, dtype=torch.double)])
    ws = torch.tensor(sim.weights, dtype=torch.double)
    if len(ws):
        ws = ws*(a.sim_frac/(1 - a.sim_frac))*wr.sum()/ws.sum()
    weights = torch.cat([wr, ws])
    if a.prepare_only:
        x = raw[0]; assert x["action"].shape == (chunk, 6); y = real[0]; print("lab", y["observation.environment_state"], x["observation.environment_state"]); print("prepare-only OK"); return 0
    a.output_dir.mkdir(parents=True, exist_ok=True)
    stats = json.loads(a.stats.read_text(encoding="utf-8")); (a.output_dir/"joint_train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (a.output_dir/"train_config.json").write_text(json.dumps(dict(vars(a), base_ckpt=str(a.base_ckpt), stats=str(a.stats), sim_raw=str(a.sim_raw), output_dir=str(a.output_dir),
        real_train_eps=len(train_eps), raw_real_eps=len(raw.episodes), sim_eps=len(sim.episodes), raw_real_roots=[str(r) for r in RAW_REAL]), indent=1), encoding="utf-8")
    loader = DataLoader(ConcatDataset([real, raw, sim]), batch_size=a.batch_size, sampler=WeightedRandomSampler(weights, len(weights), replacement=True),
                        num_workers=0, drop_last=True)
    torch.manual_seed(a.seed)
    T = lambda v: torch.tensor(v, device="cuda", dtype=torch.float32)
    from safetensors.torch import load_file
    from lerobot.configs.types import FeatureType, PolicyFeature
    cfg = ACTPolicy.from_pretrained(str(a.base_ckpt)).config
    cfg.input_features["observation.environment_state"] = PolicyFeature(type=FeatureType.ENV, shape=(4,))
    policy = ACTPolicy(cfg); sd0 = load_file(str(a.base_ckpt/"model.safetensors")); sd = policy.state_dict(); n = 0
    for k, v in sd0.items():
        if k in sd and sd[k].shape == v.shape:
            sd[k] = v; n += 1
        elif k in sd and v.ndim == 2 and sd[k].shape[1] == v.shape[1] and "pos_embed" in k:   # 1-d token positions: keep old rows
            sd[k][:v.shape[0]] = v; n += 1
    policy.load_state_dict(sd); print(f"warm-start tensors {n}/{len(sd)}", flush=True)
    policy = policy.to("cuda").train()
    if RELATIVE:
        if a.clean_stats:
            good_m = np.array([int(e) not in real.bad for e in real.ep], bool)
            real_rel = np.stack([real.lab[int(e)] for e in real.ep[good_m]]) - np.tile(real.ee[good_m], 2)
            ep_list = ([e for e in raw.episodes if a.sim_frac < 1.0] if len(raw.episodes) else []) + ([e for e in sim.episodes if a.sim_frac > 0.0] if len(sim.episodes) else [])
            labs = np.concatenate(([real_rel] if (a.sim_frac < 1.0 and len(real_rel)) else []) + [e["lab"] - np.tile(e["ee"], 2) for e in ep_list])
        else:
            labs = np.concatenate([np.stack([real.lab[int(e)] for e in real.ep]) - np.tile(real.ee, 2)] + [e["lab"] - np.tile(e["ee"], 2) for e in raw.episodes + sim.episodes])
    else:
        labs = np.stack([l for l in real.lab.values() if l.any()] + [e["lab"] for e in raw.episodes + sim.episodes])
    em, es = T(labs.mean(0)), T(labs.std(0) + 1e-6)
    stats["observation.environment_state"] = dict(mean=labs.mean(0).tolist(), std=(labs.std(0) + 1e-6).tolist(), aux_noise_m=a.aux_noise, relative=RELATIVE)
    (a.output_dir/"joint_train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8"); opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=1e-4)
    sm, ss, am, ast = T(stats["observation.state"]["mean"]), T(stats["observation.state"]["std"]), T(stats["action"]["mean"]), T(stats["action"]["std"])
    im, isd = T([0.485, 0.456, 0.406]).view(1, 3, 1, 1), T([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with acquire_gpu_lock("claude", f"ACT-selective-{a.output_dir.name}-{a.steps}", lock_dir=GROUP_DIR):
        it = iter(loader)
        for step in range(1, a.steps + 1):
            if step % 50 == 0:
                while (GROUP_DIR/"REAL_TRIAL_LOCK.json").exists() or __import__("stage08.residual", fromlist=["x"]).real_trial_running():   # shared resource lock with Antigravity real trials
                    time.sleep(10)
                h = query_gpu_health()
                while h.get("available") and h.get("temp_c", 0) >= 85:
                    time.sleep(10.); h = query_gpu_health()
            try:
                b = next(it)
            except StopIteration:
                it = iter(loader); b = next(it)
            nb = {"observation.state": (b["observation.state"].cuda() - sm)/ss, "action": (b["action"].cuda() - am)/ast, "action_is_pad": b["action_is_pad"].cuda(),
                  "observation.images.front": (b["observation.images.front"].cuda() - im)/isd, "observation.images.wrist": (b["observation.images.wrist"].cuda() - im)/isd,
                  "observation.environment_state": (b["observation.environment_state"].cuda() + a.aux_noise*torch.randn_like(b["observation.environment_state"].cuda()) - em)/es}
            loss, ld = policy.forward(nb); opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.); opt.step()
            if step % 100 == 0:
                print(f"step {step}/{a.steps} loss={loss.item():.4f} l1={float(ld.get('l1_loss', 0)):.4f}", flush=True)
            if step % 1000 == 0 or step == a.steps:
                ck = a.output_dir/"checkpoints"/f"{step:06d}"; ck.mkdir(parents=True, exist_ok=True); policy.save_pretrained(ck)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
