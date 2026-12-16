"""Plan C: ACT-EE Real+Sim trainer (6D joint state + dual RGB -> 5D EE [x, y, z, yaw_deg, gripper_pct])."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

CAPTURE_DIR = (REPO / "capture")
RESEARCH_DIR = (REPO)
GROUP_DIR = (WS(r"multi_agent_robotics/stacking_20261215"))
TOOLS_DIR = GROUP_DIR / "tools"
for p in (CAPTURE_DIR, RESEARCH_DIR, TOOLS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import win_runtime  # noqa: F401
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from gpu_lock import acquire_gpu_lock, query_gpu_health
from stage08.stack_env import StackEnv

REAL_LEROBOT = (WS(r"so101_real_datasets/stacking_20261215_v2_lerobot/act_success"))
SIM_RAW_DEFAULT = (WS(r"so101_real_datasets/stacking_sim_stage08/raw"))
SPLIT_MANIFEST = GROUP_DIR / "SPLIT_MANIFEST.json"
STATS_JSON = (WS(r"so101_real_datasets/stacking_20261215_v2_lerobot/TRAIN_ONLY_STATS.json"))


def q_to_ee_batch(env: StackEnv, q_arr: np.ndarray) -> np.ndarray:
    """Convert (N, 6) joint targets (deg x5, gripper pct) to (N, 5) [x, y, z, yaw_deg, gripper_pct]."""
    out = np.empty((len(q_arr), 5), dtype=np.float32)
    for i, q in enumerate(q_arr):
        xyz = env.fk(q)
        out[i, 0:3] = xyz
        out[i, 3] = float(env.fk_yaw(q))
        out[i, 4] = float(q[5])
    return out


class RealEEDataset(Dataset):
    """Wraps LeRobotDataset (real TRAIN episodes) and replaces 6D joint action chunks with 5D EE action chunks."""

    def __init__(self, lerobot_ds: LeRobotDataset, env: StackEnv, cache_npz: Path, chunk_size: int = 50):
        self.ds = lerobot_ds
        self.chunk_size = chunk_size
        hf = lerobot_ds.hf_dataset
        ep_col = np.asarray(hf["episode_index"], dtype=np.int64)
        fr_col = np.asarray(hf["frame_index"], dtype=np.int64)

        if cache_npz.exists():
            data = np.load(cache_npz)
            self.ee_actions = data["ee_actions"].astype(np.float32)
        else:
            q_col = np.asarray(hf["action"], dtype=np.float32)
            self.ee_actions = q_to_ee_batch(env, q_col)
            cache_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_npz, ee_actions=self.ee_actions)

        # Build episode bounds in hf_dataset order
        self.ep_bounds: dict[int, tuple[int, int]] = {}
        start = 0
        n = len(ep_col)
        while start < n:
            ep = int(ep_col[start])
            end = start + 1
            while end < n and int(ep_col[end]) == ep:
                end += 1
            self.ep_bounds[ep] = (start, end)
            start = end
        self.ep_col = ep_col
        self.fr_col = fr_col

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict:
        item = self.ds[idx]
        ep = int(self.ep_col[idx])
        t = int(self.fr_col[idx])
        s, e = self.ep_bounds[ep]
        ep_ee = self.ee_actions[s:e]
        n = len(ep_ee)
        end = min(n, t + self.chunk_size)
        act_slice = ep_ee[t:end]
        pad_len = self.chunk_size - len(act_slice)
        if pad_len > 0:
            last_act = np.repeat(ep_ee[n - 1 : n], pad_len, axis=0)
            act_chunk = np.concatenate([act_slice, last_act], axis=0)
            is_pad = np.concatenate([np.zeros(len(act_slice), dtype=bool), np.ones(pad_len, dtype=bool)])
        else:
            act_chunk = act_slice
            is_pad = np.zeros(self.chunk_size, dtype=bool)
        return {
            "observation.state": item["observation.state"],
            "action": torch.from_numpy(act_chunk.copy()),
            "action_is_pad": torch.from_numpy(is_pad),
            "observation.images.front": item["observation.images.front"],
            "observation.images.wrist": item["observation.images.wrist"],
        }


class RawSimEEDataset(Dataset):
    """Reads Stage08 raw sim episodes and converts 6D joint actions to 5D EE actions."""

    def __init__(self, sim_raw_root: Path, env: StackEnv, chunk_size: int = 50):
        self.chunk_size = chunk_size
        self.episodes: list[dict] = []
        self.index_map: list[tuple[int, int]] = []
        for ep_dir in sorted(sim_raw_root.glob("sim_episode_*")):
            ej = ep_dir / "episode.json"
            sj = ep_dir / "samples.jsonl"
            if not ej.exists() or not sj.exists():
                continue
            meta = json.loads(ej.read_text(encoding="utf-8"))
            if meta.get("outcome") != "success" or not meta.get("simulated"):
                continue
            rows = [json.loads(l) for l in sj.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(rows) != int(meta.get("frames", 0)) or len(rows) < 10:
                continue
            states = np.asarray([r["follower_state"] for r in rows], dtype=np.float32)
            q_actions = np.asarray([r["sent_action"] for r in rows], dtype=np.float32)
            if states.shape[1] != 6 or q_actions.shape[1] != 6:
                continue
            ee_actions = q_to_ee_batch(env, q_actions)
            if not (np.isfinite(states).all() and np.isfinite(ee_actions).all()):
                continue
            ep_idx = len(self.episodes)
            self.episodes.append({"dir": ep_dir, "states": states, "actions": ee_actions, "len": len(rows)})
            for t in range(len(rows)):
                self.index_map.append((ep_idx, t))

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> dict:
        ep_idx, t = self.index_map[idx]
        ep = self.episodes[ep_idx]
        n = ep["len"]
        end = min(n, t + self.chunk_size)
        act_slice = ep["actions"][t:end]
        pad_len = self.chunk_size - len(act_slice)
        if pad_len > 0:
            last_act = np.repeat(ep["actions"][n - 1 : n], pad_len, axis=0)
            act_chunk = np.concatenate([act_slice, last_act], axis=0)
            is_pad = np.concatenate([np.zeros(len(act_slice), dtype=bool), np.ones(pad_len, dtype=bool)])
        else:
            act_chunk = act_slice
            is_pad = np.zeros(self.chunk_size, dtype=bool)

        def _load_rgb(view: str) -> torch.Tensor:
            bgr = cv2.imread(str(ep["dir"] / view / f"{t:06d}.jpg"))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            return torch.from_numpy(np.transpose(rgb, (2, 0, 1)).copy())

        return {
            "observation.state": torch.from_numpy(ep["states"][t].copy()),
            "action": torch.from_numpy(act_chunk.copy()),
            "action_is_pad": torch.from_numpy(is_pad),
            "observation.images.front": _load_rgb("front"),
            "observation.images.wrist": _load_rgb("wrist"),
        }


def compute_ee_train_stats(real_ee: RealEEDataset, sim_ee: RawSimEEDataset, real_weight: float) -> dict:
    base = json.loads(STATS_JSON.read_text(encoding="utf-8"))
    r_a = real_ee.ee_actions.astype(np.float64)
    r_m_a, r_v_a = r_a.mean(axis=0), r_a.var(axis=0)
    r_min_a, r_max_a = r_a.min(axis=0), r_a.max(axis=0)

    if len(sim_ee.episodes) == 0:
        base["action"] = {
            "mean": r_m_a.tolist(),
            "std": np.maximum(np.sqrt(r_v_a), 1e-6).tolist(),
            "min": r_min_a.tolist(),
            "max": r_max_a.tolist(),
        }
        return base

    w_r = float(real_weight)
    w_s = 1.0 - w_r
    s_states = np.concatenate([ep["states"] for ep in sim_ee.episodes], axis=0).astype(np.float64)
    s_actions = np.concatenate([ep["actions"] for ep in sim_ee.episodes], axis=0).astype(np.float64)

    r_m_s, r_v_s = np.asarray(base["observation.state"]["mean"]), np.asarray(base["observation.state"]["std"]) ** 2
    m_s = w_r * r_m_s + w_s * s_states.mean(axis=0)
    v_s = w_r * (r_v_s + (r_m_s - m_s) ** 2) + w_s * (s_states.var(axis=0) + (s_states.mean(axis=0) - m_s) ** 2)

    s_m_a, s_v_a = s_actions.mean(axis=0), s_actions.var(axis=0)
    m_a = w_r * r_m_a + w_s * s_m_a
    v_a = w_r * (r_v_a + (r_m_a - m_a) ** 2) + w_s * (s_v_a + (s_m_a - m_a) ** 2)

    base["observation.state"]["mean"] = m_s.tolist()
    base["observation.state"]["std"] = np.maximum(np.sqrt(v_s), 1e-6).tolist()
    base["action"] = {
        "mean": m_a.tolist(),
        "std": np.maximum(np.sqrt(v_a), 1e-6).tolist(),
        "min": np.minimum(r_min_a, s_actions.min(axis=0)).tolist(),
        "max": np.maximum(r_max_a, s_actions.max(axis=0)).tolist(),
    }
    base["action_space"] = "ee_5d"
    base["action_dims"] = ["x_m", "y_m", "z_m", "yaw_deg", "gripper_pct"]
    base["real_weight"] = w_r
    return base


def build_balanced_sampler(real_len: int, sim_len: int, real_weight: float) -> WeightedRandomSampler:
    total = real_len + sim_len
    if sim_len == 0:
        return WeightedRandomSampler(torch.ones(real_len, dtype=torch.double), num_samples=real_len, replacement=True)
    w_real = real_weight / max(1, real_len)
    w_sim = (1.0 - real_weight) / max(1, sim_len)
    weights = torch.cat([torch.full((real_len,), w_real), torch.full((sim_len,), w_sim)]).double()
    return WeightedRandomSampler(weights, num_samples=total, replacement=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-raw", type=Path, default=SIM_RAW_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=(WS(r"runs/act_stacking_ee")))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--n-action-steps", type=int, default=15)
    parser.add_argument("--real-weight", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    split = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    train_eps = split["split_episode_indices"]["train"]

    env = StackEnv(randomize=False)
    env.reset(seed=0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    real_lerobot = LeRobotDataset("local/so101_stacking_success", root=REAL_LEROBOT, episodes=train_eps, video_backend="pyav")
    real_ee = RealEEDataset(real_lerobot, env, args.output_dir / "real_train_ee_actions.npz", chunk_size=args.chunk_size)
    sim_ee = RawSimEEDataset(args.sim_raw, env, chunk_size=args.chunk_size)
    ee_stats = compute_ee_train_stats(real_ee, sim_ee, real_weight=args.real_weight)
    (args.output_dir / "ee_train_stats.json").write_text(json.dumps(ee_stats, indent=2), encoding="utf-8")

    print(
        f"[ACT-EE] real_train={len(train_eps)} ep ({len(real_ee)} frames), "
        f"sim={len(sim_ee.episodes)} ep ({len(sim_ee)} frames), real_weight={args.real_weight}",
        flush=True,
    )
    print(f"[ACT-EE] action mean={np.round(ee_stats['action']['mean'], 4).tolist()}", flush=True)
    print(f"[ACT-EE] action std ={np.round(ee_stats['action']['std'], 4).tolist()}", flush=True)
    if args.prepare_only:
        s0 = real_ee[0]
        assert s0["action"].shape == (args.chunk_size, 5)
        assert s0["observation.state"].shape == (6,)
        print("[ACT-EE] prepare-only OK (zero GPU used)", flush=True)
        return 0

    combo = ConcatDataset([real_ee, sim_ee])
    sampler = build_balanced_sampler(len(real_ee), len(sim_ee), real_weight=args.real_weight)
    loader = DataLoader(combo, batch_size=args.batch_size, sampler=sampler, num_workers=0, drop_last=True)

    torch.manual_seed(args.seed)
    cfg = ACTConfig(
        chunk_size=args.chunk_size,
        n_action_steps=args.n_action_steps,
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
            "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(5,))},
        device="cuda",
    )
    policy = ACTPolicy(cfg).to("cuda").train()
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-5, weight_decay=1e-4)

    sm = torch.tensor(ee_stats["observation.state"]["mean"], device="cuda", dtype=torch.float32)
    ss = torch.tensor(ee_stats["observation.state"]["std"], device="cuda", dtype=torch.float32)
    am = torch.tensor(ee_stats["action"]["mean"], device="cuda", dtype=torch.float32)
    ast = torch.tensor(ee_stats["action"]["std"], device="cuda", dtype=torch.float32)
    im = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    isd = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)

    with acquire_gpu_lock("antigravity", f"ACT-EE-{args.steps}", lock_dir=GROUP_DIR):
        it = iter(loader)
        for step in range(1, args.steps + 1):
            if step % 100 == 0:
                h = query_gpu_health()
                if h.get("available") and h.get("temp_c", 0) >= 84:
                    time.sleep(5.0)
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            norm_batch = {
                "observation.state": (batch["observation.state"].to("cuda") - sm) / ss,
                "action": (batch["action"].to("cuda") - am) / ast,
                "action_is_pad": batch["action_is_pad"].to("cuda"),
                "observation.images.front": (batch["observation.images.front"].to("cuda") - im) / isd,
                "observation.images.wrist": (batch["observation.images.wrist"].to("cuda") - im) / isd,
            }
            loss, loss_dict = policy.forward(norm_batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            opt.step()
            if step % 100 == 0 or step == args.steps:
                print(f"[ACT-EE step {step}/{args.steps}] loss={loss.item():.4f} l1={loss_dict.get('l1_loss', 0):.4f}", flush=True)
            if step % 1000 == 0 or step == args.steps:
                ckpt = args.output_dir / "checkpoints" / f"{step:06d}"
                ckpt.mkdir(parents=True, exist_ok=True)
                policy.save_pretrained(ckpt)
                torch.save({"step": step, "optimizer": opt.state_dict()}, ckpt / "trainer_state.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
