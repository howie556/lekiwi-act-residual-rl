"""Unattended V3 Real+Sim auto-trigger, 3000-step training, val+sim checkpoint selection, and Claude handoff."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

CAPTURE_DIR = (REPO / "capture")
RL_ROOT = (REPO)
GROUP_DIR = (WS(r"multi_agent_robotics/stacking_20261215"))
TOOLS_DIR = GROUP_DIR / "tools"
sys.path.insert(0, str(CAPTURE_DIR))
sys.path.insert(0, str(RL_ROOT))
sys.path.insert(0, str(TOOLS_DIR))

import win_runtime  # noqa: F401
from lerobot.policies.act.modeling_act import ACTPolicy
from stage08.stack_env import StackEnv

PYTHON_GPU = (REPO / r".venv_gpu/Scripts/python.exe")
SIM_RAW = (WS(r"so101_real_datasets/stacking_sim_stage08/raw"))
OUT_DIR = (WS(r"runs/act_stacking_v3_joint"))
REAL_RAW = (WS(r"so101_real_datasets/stacking_20261215_v2/raw"))
SPLIT_MANIFEST = GROUP_DIR / "SPLIT_MANIFEST.json"


def _sim_count() -> int:
    return sum(1 for p in SIM_RAW.glob("sim_episode_*") if (p / "episode.json").is_file())


def _workers_alive() -> int:
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'gen_sim_demos' } | Measure-Object).Count"],
        capture_output=True,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        return int(proc.stdout.strip())
    except Exception:
        return 1


def wait_for_sim_ready() -> int:
    while True:
        cnt = _sim_count()
        alive = _workers_alive()
        print(f"[V3 Watcher] sim_episodes={cnt}, active_workers={alive}", flush=True)
        if cnt >= 42:
            return cnt
        if alive == 0 and cnt >= 30:
            return cnt
        time.sleep(15)


def eval_checkpoint(ckpt_dir: Path, stats: dict, val_records: list[dict]) -> dict:
    policy = ACTPolicy.from_pretrained(ckpt_dir).to("cuda").eval()
    sm = torch.tensor(stats["observation.state"]["mean"], device="cuda", dtype=torch.float32)
    ss = torch.tensor(stats["observation.state"]["std"], device="cuda", dtype=torch.float32)
    am = torch.tensor(stats["action"]["mean"], device="cuda", dtype=torch.float32)
    ast = torch.tensor(stats["action"]["std"], device="cuda", dtype=torch.float32)
    im = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    isd = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)

    def _predict(front_rgb: np.ndarray, wrist_rgb: np.ndarray, state: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            f_t = torch.from_numpy(np.transpose(front_rgb.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to("cuda")
            w_t = torch.from_numpy(np.transpose(wrist_rgb.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to("cuda")
            s_t = (torch.as_tensor(state, device="cuda", dtype=torch.float32).unsqueeze(0) - sm) / ss
            chunk = policy.predict_action_chunk({
                "observation.state": s_t,
                "observation.images.front": (f_t - im) / isd,
                "observation.images.wrist": (w_t - im) / isd,
            })[0]
            return (chunk * ast + am).cpu().numpy()

    # 1. Real val(5) MAE (stride 10 frames for fast eval)
    errs = []
    for rec in val_records:
        ep_dir = REAL_RAW / rec["episode_id"]
        rows = [json.loads(l) for l in (ep_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for i in range(0, len(rows), 10):
            r = rows[i]
            fr = cv2.cvtColor(cv2.imread(str(ep_dir / "front" / f"{i:06d}.jpg")), cv2.COLOR_BGR2RGB)
            wr = cv2.cvtColor(cv2.imread(str(ep_dir / "wrist" / f"{i:06d}.jpg")), cv2.COLOR_BGR2RGB)
            pred = _predict(fr, wr, np.asarray(r["follower_state"], dtype=np.float32))[0]
            errs.append(np.abs(pred - np.asarray(r["sent_action"], dtype=np.float32)))
    val_mae = float(np.mean(errs))

    # 2. Adapted StackEnv closed-loop eval on 3 screen seeds
    env = StackEnv(randomize=False, render_images=True, max_steps=900, adapt=["pose", "gripper", "visual"])
    sim_results = []
    for seed in (81201, 81202, 81203):
        obs, info = env.reset(seed=seed)
        chunk, idx = None, 0
        for _ in range(900):
            if chunk is None or idx >= 15:
                chunk = _predict(obs["front"], obs["wrist"], obs["state"])
                idx = 0
            obs, _, term, trunc, info = env.step(chunk[idx])
            idx += 1
            if term or trunc:
                break
        sim_results.append({
            "seed": seed,
            "success": bool(info.get("success")),
            "grasp": bool(info["phase"]["grasp"]),
            "lifted": bool(info["phase"]["lifted"]),
            "placed": bool(info["phase"]["placed"]),
        })
    env.close()
    sim_succ = sum(1 for r in sim_results if r["success"])
    return {"checkpoint": str(ckpt_dir), "val_mae": round(val_mae, 3), "sim_success": sim_succ, "sim_results": sim_results}


def main() -> int:
    cnt = wait_for_sim_ready()
    print(f"[V3 Pipeline] Sim demos ready ({cnt}), launching 3000-step ACT V3 joint training...", flush=True)
    cmd = [
        str(PYTHON_GPU), "-B", str(TOOLS_DIR / "train_act_v3_joint.py"),
        "--steps", "3000", "--output-dir", str(OUT_DIR), "--min-sim-episodes", "30",
    ]
    res = subprocess.run(cmd)
    if res.returncode != 0:
        print(f"[V3 Pipeline] Training failed with exit {res.returncode}", file=sys.stderr)
        return res.returncode

    stats = json.loads((OUT_DIR / "joint_train_stats.json").read_text(encoding="utf-8"))
    split = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    val_recs = [r for r in split["episodes"] if r["split"] == "val"]

    evals = []
    for step_dir in ("001000", "002000", "003000"):
        ckpt = OUT_DIR / "checkpoints" / step_dir
        if ckpt.exists():
            ev = eval_checkpoint(ckpt, stats, val_recs)
            evals.append(ev)
            print("[V3 Eval]", json.dumps(ev), flush=True)

    # Select best by (sim_success desc, -val_mae desc)
    evals.sort(key=lambda e: (e["sim_success"], -e["val_mae"]), reverse=True)
    best = evals[0]
    passed = best["sim_success"] >= 1
    summary = {"best": best, "all_evals": evals, "feasibility_passed": passed, "sim_episodes_used": cnt}
    (OUT_DIR / "ACT_V3_BEST.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    st_p = GROUP_DIR / "PROJECT_STATE.json"
    st = json.loads(st_p.read_text(encoding="utf-8"))
    st["stages"]["act_training"] = {
        "owner": "antigravity",
        "status": "DONE" if passed else "EVAL_FAILED",
        "output_dir": str(OUT_DIR),
        "best_checkpoint": best["checkpoint"],
        "sim_success": f"{best['sim_success']}/3",
        "val_mae": best["val_mae"],
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
    }
    st_p.write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    msg_path = (WS(r"multi_agent_robotics/inbox/claude/20261215T1830-antigravity-v3-ready.md"))
    msg_path.write_text(
        f"# Antigravity → Claude：ACT V3 Real+Sim 联合训练完成\n\n"
        f"- 最优权重：`{best['checkpoint']}`\n"
        f"- 仿真闭环：`{best['sim_success']}/3`（feasibility_passed=`{passed}`）\n"
        f"- 真实域 val(5) MAE：`{best['val_mae']}`\n"
        f"- 归一化统计：`{OUT_DIR / 'joint_train_stats.json'}`\n"
        f"- GPU 已释放，请接管 Residual PPO！\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
