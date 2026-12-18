"""Fine-tune ACT V3-003000 on 41 real TRAIN + 19 T4 release/retreat + Stage08 sim demos with retreat oversampling."""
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
for p in (CAPTURE_DIR, TOOLS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import win_runtime  # noqa: F401
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from gpu_lock import acquire_gpu_lock, query_gpu_health
from train_act_v3_joint import REAL_LEROBOT, SIM_RAW_DEFAULT, SPLIT_MANIFEST, RawSimEpisodeDataset, _ProjectRealKeys

T4_RAW_DEFAULT = (WS(r"so101_real_datasets/real_calib_20261215/T4_release_retreat/raw"))
BASE_CKPT_DEFAULT = (WS(r"runs/act_stacking_v3_joint/checkpoints/003000"))
BASE_STATS_DEFAULT = (WS(r"runs/act_stacking_v3_joint/joint_train_stats.json"))
STANDARD_T4_IDS = {"2f7663aa", "dc85e0f5", "cb925288", "831d65d2"}
GOOD_LIFT_T4_IDS = {"70cd94d9", "e020ee1a", "c8a84529", "91c7b84f", "a21601a9", "6cab40e1", "a42bd1af", "81525786"}


class RawT4RetreatDataset(Dataset):
    """Reads T4 success episodes directly and computes per-frame retreat weights."""

    def __init__(self, t4_raw_root: Path, chunk_size: int = 50):
        self.chunk_size = chunk_size
        self.episodes: list[dict] = []
        self.index_map: list[tuple[int, int]] = []
        self.frame_weights: list[float] = []

        for ep_dir in sorted(t4_raw_root.glob("episode_*")):
            ej = ep_dir / "episode.json"
            sj = ep_dir / "samples.jsonl"
            if not ej.exists() or not sj.exists():
                continue
            meta = json.loads(ej.read_text(encoding="utf-8"))
            if meta.get("outcome") != "success":
                continue
            rows = [json.loads(l) for l in sj.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(rows) < 10:
                continue
            states = np.asarray([r["follower_state"] for r in rows], dtype=np.float32)
            actions = np.asarray([r["sent_action"] for r in rows], dtype=np.float32)
            if states.shape[1] != 6 or actions.shape[1] != 6 or not (np.isfinite(states).all() and np.isfinite(actions).all()):
                continue

            # Detect release/retreat window (same hold-run heuristic as stage08/t4_check.py)
            blk = (actions[:, 5] < states[:, 5] - 3.0) & (states[:, 5] > 10.0) & (states[:, 5] < 22.0)
            runs, s = [], None
            for i, b in enumerate(np.r_[blk, False]):
                if b and s is None:
                    s = i
                if not b and s is not None:
                    runs.append((s, i))
                    s = None
            retreat_lo, retreat_hi = -1, -1
            if runs:
                _, b = max(runs, key=lambda r: r[1] - r[0])
                retreat_lo = max(0, b - 15)
                retreat_hi = min(len(rows), b + 150)

            short_id = ep_dir.name[-8:]
            if short_id in STANDARD_T4_IDS:
                retreat_mult = 4.0
            elif short_id in GOOD_LIFT_T4_IDS:
                retreat_mult = 2.5
            else:
                retreat_mult = 1.5

            ep_idx = len(self.episodes)
            self.episodes.append({"dir": ep_dir, "states": states, "actions": actions, "len": len(rows), "short_id": short_id})
            for t in range(len(rows)):
                self.index_map.append((ep_idx, t))
                w = retreat_mult if (retreat_lo <= t < retreat_hi) else 1.0
                self.frame_weights.append(w)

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


def build_three_way_sampler(
    real_len: int,
    t4_weights: list[float],
    sim_len: int,
    w_real: float = 0.55,
    w_t4: float = 0.25,
    w_sim: float = 0.20,
) -> WeightedRandomSampler:
    t4_w = torch.tensor(t4_weights, dtype=torch.double)
    t4_w = t4_w * (w_t4 / max(1e-9, float(t4_w.sum())))
    real_w = torch.full((real_len,), w_real / max(1, real_len), dtype=torch.double)
    sim_w = torch.full((sim_len,), w_sim / max(1, sim_len), dtype=torch.double)
    weights = torch.cat([real_w, t4_w, sim_w])
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-ckpt", type=Path, default=BASE_CKPT_DEFAULT)
    parser.add_argument("--stats", type=Path, default=BASE_STATS_DEFAULT)
    parser.add_argument("--t4-raw", type=Path, default=T4_RAW_DEFAULT)
    parser.add_argument("--sim-raw", type=Path, default=SIM_RAW_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=(WS(r"runs/act_stacking_v3_retreat")))
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    split = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    train_eps = split["split_episode_indices"]["train"]
    delta_ts = {"action": [i / 30.0 for i in range(args.chunk_size)]}

    real_ds = _ProjectRealKeys(
        LeRobotDataset("local/so101_stacking_success", root=REAL_LEROBOT, episodes=train_eps, delta_timestamps=delta_ts, video_backend="pyav")
    )
    t4_ds = RawT4RetreatDataset(args.t4_raw, chunk_size=args.chunk_size)
    sim_ds = RawSimEpisodeDataset(args.sim_raw, chunk_size=args.chunk_size)
    stats = json.loads(args.stats.read_text(encoding="utf-8"))

    print(
        f"[V3-Retreat] real_train={len(train_eps)} ep ({len(real_ds)}f), "
        f"t4={len(t4_ds.episodes)} ep ({len(t4_ds)}f, boosted={sum(w > 1.0 for w in t4_ds.frame_weights)}f), "
        f"sim={len(sim_ds.episodes)} ep ({len(sim_ds)}f)",
        flush=True,
    )
    if args.prepare_only:
        s0 = t4_ds[0]
        assert s0["action"].shape == (args.chunk_size, 6)
        assert s0["observation.state"].shape == (6,)
        print("[V3-Retreat] prepare-only OK (zero GPU used)", flush=True)
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "joint_train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    combo = ConcatDataset([real_ds, t4_ds, sim_ds])
    sampler = build_three_way_sampler(len(real_ds), t4_ds.frame_weights, len(sim_ds))
    loader = DataLoader(combo, batch_size=args.batch_size, sampler=sampler, num_workers=0, drop_last=True)

    torch.manual_seed(args.seed)
    policy = ACTPolicy.from_pretrained(str(args.base_ckpt)).to("cuda").train()
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)

    sm = torch.tensor(stats["observation.state"]["mean"], device="cuda", dtype=torch.float32)
    ss = torch.tensor(stats["observation.state"]["std"], device="cuda", dtype=torch.float32)
    am = torch.tensor(stats["action"]["mean"], device="cuda", dtype=torch.float32)
    ast = torch.tensor(stats["action"]["std"], device="cuda", dtype=torch.float32)
    im = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    isd = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)

    with acquire_gpu_lock("antigravity", f"ACT-V3-Retreat-{args.steps}", lock_dir=GROUP_DIR):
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
                print(f"[V3-Retreat step {step}/{args.steps}] loss={loss.item():.4f} l1={loss_dict.get('l1_loss', 0):.4f}", flush=True)
            if step % 500 == 0 or step == args.steps:
                ckpt = args.output_dir / "checkpoints" / f"{step:06d}"
                ckpt.mkdir(parents=True, exist_ok=True)
                policy.save_pretrained(ckpt)
                torch.save({"step": step, "optimizer": opt.state_dict()}, ckpt / "trainer_state.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
