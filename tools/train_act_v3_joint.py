"""ACT V3 Real+Sim balanced joint trainer (41 real train + Stage08 raw sim demos, train-only stats)."""
from __future__ import annotations
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402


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
GROUP_DIR = (WS(r"multi_agent_robotics/stacking_20261215"))
TOOLS_DIR = GROUP_DIR / "tools"
sys.path.insert(0, str(CAPTURE_DIR))
sys.path.insert(0, str(TOOLS_DIR))

import win_runtime  # noqa: F401
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from gpu_lock import acquire_gpu_lock, query_gpu_health


REAL_LEROBOT = (WS(r"so101_real_datasets/stacking_20261215_v2_lerobot/act_success"))
SIM_RAW_DEFAULT = (WS(r"so101_real_datasets/stacking_sim_stage08/raw"))
SPLIT_MANIFEST = GROUP_DIR / "SPLIT_MANIFEST.json"
STATS_JSON = (WS(r"so101_real_datasets/stacking_20261215_v2_lerobot/TRAIN_ONLY_STATS.json"))


class RawSimEpisodeDataset(Dataset):
    """Reads Stage08 raw sim episodes directly (zero MP4 re-encode) with exact LeRobot ACT tensor schema."""

    def __init__(self, sim_raw_root: Path, chunk_size: int = 50, expected_cal_sha: str | None = None):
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
            if expected_cal_sha and meta.get("env", {}).get("calibration_sha") != expected_cal_sha:
                continue
            rows = [json.loads(l) for l in sj.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(rows) != int(meta.get("frames", 0)) or len(rows) < 10:
                continue
            states = np.asarray([r["follower_state"] for r in rows], dtype=np.float32)
            actions = np.asarray([r["sent_action"] for r in rows], dtype=np.float32)
            if states.shape[1] != 6 or actions.shape[1] != 6 or not (np.isfinite(states).all() and np.isfinite(actions).all()):
                continue
            ep_idx = len(self.episodes)
            self.episodes.append({"dir": ep_dir, "states": states, "actions": actions, "len": len(rows)})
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


def build_balanced_sampler(real_len: int, sim_len: int, real_weight: float = 0.5) -> WeightedRandomSampler:
    total = real_len + sim_len
    if sim_len == 0:
        return WeightedRandomSampler(torch.ones(real_len, dtype=torch.double), num_samples=real_len, replacement=True)
    w_real = real_weight / max(1, real_len)
    w_sim = (1.0 - real_weight) / max(1, sim_len)
    weights = torch.cat([torch.full((real_len,), w_real), torch.full((sim_len,), w_sim)]).double()
    return WeightedRandomSampler(weights, num_samples=total, replacement=True)


def compute_joint_train_stats(sim_ds: RawSimEpisodeDataset) -> dict:
    base = json.loads(STATS_JSON.read_text(encoding="utf-8"))
    if len(sim_ds.episodes) == 0:
        return base
    s_states = np.concatenate([ep["states"] for ep in sim_ds.episodes], axis=0).astype(np.float64)
    s_actions = np.concatenate([ep["actions"] for ep in sim_ds.episodes], axis=0).astype(np.float64)
    r_m_s, r_v_s = np.asarray(base["observation.state"]["mean"]), np.asarray(base["observation.state"]["std"]) ** 2
    r_m_a, r_v_a = np.asarray(base["action"]["mean"]), np.asarray(base["action"]["std"]) ** 2
    m_s = 0.5 * r_m_s + 0.5 * s_states.mean(axis=0)
    v_s = 0.5 * (r_v_s + (r_m_s - m_s) ** 2) + 0.5 * (s_states.var(axis=0) + (s_states.mean(axis=0) - m_s) ** 2)
    m_a = 0.5 * r_m_a + 0.5 * s_actions.mean(axis=0)
    v_a = 0.5 * (r_v_a + (r_m_a - m_a) ** 2) + 0.5 * (s_actions.var(axis=0) + (s_actions.mean(axis=0) - m_a) ** 2)
    base["observation.state"]["mean"] = m_s.tolist()
    base["observation.state"]["std"] = np.maximum(np.sqrt(v_s), 1e-6).tolist()
    base["action"]["mean"] = m_a.tolist()
    base["action"]["std"] = np.maximum(np.sqrt(v_a), 1e-6).tolist()
    return base


class _ProjectRealKeys(Dataset):
    """Align LeRobotDataset item keys to match RawSimEpisodeDataset exactly for DataLoader collation."""

    KEYS = ("observation.state", "action", "action_is_pad", "observation.images.front", "observation.images.wrist")

    def __init__(self, ds: Dataset):
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict:
        item = self.ds[idx]
        return {k: item[k] for k in self.KEYS}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-raw", type=Path, default=SIM_RAW_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=(WS(r"runs/act_stacking_v3_joint")))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--n-action-steps", type=int, default=15)
    parser.add_argument("--real-weight", type=float, default=0.5)
    parser.add_argument("--min-sim-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    train_eps = split["split_episode_indices"]["train"]
    delta_ts = {"action": [i / 30.0 for i in range(args.chunk_size)]}

    sim_ds = RawSimEpisodeDataset(args.sim_raw, chunk_size=args.chunk_size)
    assert len(sim_ds.episodes) >= args.min_sim_episodes, f"Need >= {args.min_sim_episodes} sim episodes, found {len(sim_ds.episodes)}"

    real_ds = _ProjectRealKeys(
        LeRobotDataset(
            "local/so101_stacking_success",
            root=REAL_LEROBOT,
            episodes=train_eps,
            delta_timestamps=delta_ts,
            video_backend="pyav",
        )
    )
    joint_stats = compute_joint_train_stats(sim_ds)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "joint_train_stats.json").write_text(json.dumps(joint_stats, indent=2), encoding="utf-8")
    print(f"[V3] Loaded real_train={len(train_eps)} ep ({len(real_ds)} frames), sim={len(sim_ds.episodes)} ep ({len(sim_ds)} frames)", flush=True)

    combo = ConcatDataset([real_ds, sim_ds])
    sampler = build_balanced_sampler(len(real_ds), len(sim_ds), real_weight=args.real_weight)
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
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        device="cuda",
    )
    policy = ACTPolicy(cfg).to("cuda").train()
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-5, weight_decay=1e-4)

    sm = torch.tensor(joint_stats["observation.state"]["mean"], device="cuda", dtype=torch.float32)
    ss = torch.tensor(joint_stats["observation.state"]["std"], device="cuda", dtype=torch.float32)
    am = torch.tensor(joint_stats["action"]["mean"], device="cuda", dtype=torch.float32)
    ast = torch.tensor(joint_stats["action"]["std"], device="cuda", dtype=torch.float32)
    im = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    isd = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)

    with acquire_gpu_lock("antigravity", f"ACT-V3-{args.steps}", lock_dir=GROUP_DIR):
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
                print(f"[V3 step {step}/{args.steps}] loss={loss.item():.4f} l1={loss_dict.get('l1_loss', 0):.4f}", flush=True)
            if step % 1000 == 0 or step == args.steps:
                ckpt = args.output_dir / "checkpoints" / f"{step:06d}"
                ckpt.mkdir(parents=True, exist_ok=True)
                policy.save_pretrained(ckpt)
                torch.save({"step": step, "optimizer": opt.state_dict()}, ckpt / "trainer_state.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
