"""Continued ACT V3 training on 73 real demos (41 train + 19 T4 + 13 inc20) + sim with real_segments phase weighting."""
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
from lerobot.policies.act.modeling_act import ACTPolicy
from gpu_lock import acquire_gpu_lock, query_gpu_health
from train_act_v3_joint import SIM_RAW_DEFAULT, RawSimEpisodeDataset

SEGMENTS_JSON = (REPO / r"runs/stage08-adapt/real_segments.json")
BASE_CKPT_DEFAULT = (WS(r"runs/act_stacking_v3_retreat/checkpoints/001500"))
BASE_STATS_DEFAULT = (WS(r"runs/act_stacking_v3_retreat/joint_train_stats.json"))


class RawSegmentedRealDataset(Dataset):
    """Reads all segmented real episodes directly with per-frame grasp/place/release/retreat weights + light color jitter."""

    def __init__(self, segments_json: Path, chunk_size: int = 50, augment: bool = True):
        self.chunk_size = chunk_size
        self.augment = augment
        self.episodes: list[dict] = []
        self.index_map: list[tuple[int, int]] = []
        self.frame_weights: list[float] = []

        doc = json.loads(segments_json.read_text(encoding="utf-8"))
        for seg in doc["episodes"]:
            ep_dir = Path(seg["episode"])
            sj = ep_dir / "samples.jsonl"
            if not sj.exists():
                continue
            rows = [json.loads(l) for l in sj.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(rows) < 10:
                continue
            states = np.asarray([r["follower_state"] for r in rows], dtype=np.float32)
            actions = np.asarray([r["sent_action"] for r in rows], dtype=np.float32)
            if states.shape[1] != 6 or actions.shape[1] != 6 or not (np.isfinite(states).all() and np.isfinite(actions).all()):
                continue

            w_arr = np.ones(len(rows), dtype=np.float64)
            gs, ge = seg.get("grasp", [0, 0])
            ps, pe = seg.get("place", [0, 0])
            rs, re = seg.get("release", [0, 0])
            ts, te = seg.get("retreat", [0, 0])
            w_arr[max(0, gs) : min(len(rows), ge)] = np.maximum(w_arr[max(0, gs) : min(len(rows), ge)], 3.0)
            w_arr[max(0, ps) : min(len(rows), re)] = np.maximum(w_arr[max(0, ps) : min(len(rows), re)], 3.0)
            ret_mult = 4.0 if seg.get("standard_retreat") else 2.0
            w_arr[max(0, ts) : min(len(rows), te)] = np.maximum(w_arr[max(0, ts) : min(len(rows), te)], ret_mult)

            ep_idx = len(self.episodes)
            self.episodes.append({"dir": ep_dir, "states": states, "actions": actions, "len": len(rows)})
            for t in range(len(rows)):
                self.index_map.append((ep_idx, t))
                self.frame_weights.append(float(w_arr[t]))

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

        gain = float(np.random.uniform(0.90, 1.10)) if self.augment else 1.0
        bias = float(np.random.uniform(-0.04, 0.04)) if self.augment else 0.0

        def _load_rgb(view: str) -> torch.Tensor:
            bgr = cv2.imread(str(ep["dir"] / view / f"{t:06d}.jpg"))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            if self.augment:
                rgb = np.clip(rgb * gain + bias, 0.0, 1.0)
            return torch.from_numpy(np.transpose(rgb, (2, 0, 1)).copy())

        return {
            "observation.state": torch.from_numpy(ep["states"][t].copy()),
            "action": torch.from_numpy(act_chunk.copy()),
            "action_is_pad": torch.from_numpy(is_pad),
            "observation.images.front": _load_rgb("front"),
            "observation.images.wrist": _load_rgb("wrist"),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-ckpt", type=Path, default=BASE_CKPT_DEFAULT)
    parser.add_argument("--stats", type=Path, default=BASE_STATS_DEFAULT)
    parser.add_argument("--segments", type=Path, default=SEGMENTS_JSON)
    parser.add_argument("--sim-raw", type=Path, default=SIM_RAW_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=(WS(r"runs/act_stacking_v3_73")))
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--real-weight", type=float, default=0.80)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    real_ds = RawSegmentedRealDataset(args.segments, chunk_size=args.chunk_size, augment=not args.prepare_only)
    sim_ds = RawSimEpisodeDataset(args.sim_raw, chunk_size=args.chunk_size)
    stats = json.loads(args.stats.read_text(encoding="utf-8"))
    boosted = sum(1 for w in real_ds.frame_weights if w > 1.0)
    print(f"[ACT-V3-73] real={len(real_ds.episodes)} ep ({len(real_ds)}f, boosted={boosted}f), sim={len(sim_ds.episodes)} ep ({len(sim_ds)}f)", flush=True)
    if args.prepare_only:
        s0 = real_ds[0]
        assert s0["action"].shape == (args.chunk_size, 6)
        assert s0["observation.state"].shape == (6,)
        print("[ACT-V3-73] prepare-only OK (zero GPU used)", flush=True)
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "joint_train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    rw = torch.tensor(real_ds.frame_weights, dtype=torch.double)
    rw = rw * (args.real_weight / max(1e-9, float(rw.sum())))
    sw = torch.full((len(sim_ds),), (1.0 - args.real_weight) / max(1, len(sim_ds)), dtype=torch.double)
    weights = torch.cat([rw, sw])
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    loader = DataLoader(ConcatDataset([real_ds, sim_ds]), batch_size=args.batch_size, sampler=sampler, num_workers=0, drop_last=True)

    torch.manual_seed(args.seed)
    policy = ACTPolicy.from_pretrained(str(args.base_ckpt)).to("cuda").train()
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)

    sm = torch.tensor(stats["observation.state"]["mean"], device="cuda", dtype=torch.float32)
    ss = torch.tensor(stats["observation.state"]["std"], device="cuda", dtype=torch.float32)
    am = torch.tensor(stats["action"]["mean"], device="cuda", dtype=torch.float32)
    ast = torch.tensor(stats["action"]["std"], device="cuda", dtype=torch.float32)
    im = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    isd = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)

    with acquire_gpu_lock("antigravity", f"ACT-V3-73-{args.steps}", lock_dir=GROUP_DIR):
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
                print(f"[ACT-V3-73 step {step}/{args.steps}] loss={loss.item():.4f} l1={loss_dict.get('l1_loss', 0):.4f}", flush=True)
            if step % 500 == 0 or step == args.steps:
                ckpt = args.output_dir / "checkpoints" / f"{step:06d}"
                ckpt.mkdir(parents=True, exist_ok=True)
                policy.save_pretrained(ckpt)
                torch.save({"step": step, "optimizer": opt.state_dict()}, ckpt / "trainer_state.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
