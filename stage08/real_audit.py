"""T-R02: Real-to-Sim audit from recorded teleop stacking data (read-only, no serial access).

Reads raw samples.jsonl / episode.json / metadata of the Windows capture sessions and the
register-verified calibration files, and writes measured statistics plus an explicit list of
parameters that remain UNKNOWN (and the randomisation interval used for each in simulation).
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from lekiwi_ws import REPO, WS, setup_sys_path  # noqa: E402
import argparse
import json
from pathlib import Path

import numpy as np

DATA = (WS(r"so101_real_datasets"))
CAL = (REPO / r"calibration")
SESSIONS = ('stacking_20261215_v2', 'stacking_20261215', 'stacking_recovered_candidates')
JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
DEG_PER_COUNT = 360 / 4095


def load_episode(ep):
    meta = json.loads((ep/'episode.json').read_text(encoding='utf8'))
    rows = [json.loads(l) for l in (ep/'samples.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
    return meta, rows


def best_lag(cmd, meas, max_lag=20):
    """Frames k minimising |cmd[t] - meas[t+k]| (command -> measured response delay)."""
    errs = []
    for k in range(max_lag + 1):
        a, b = cmd[:len(cmd)-k], meas[k:]
        errs.append(float(np.mean(np.abs(a - b))))
    return int(np.argmin(errs)), errs


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(Path(__file__).resolve().parents[1]/'runs'/'stage08-real2sim'/'audit.json'))
    a = ap.parse_args()

    outcomes, frames, lags, track_err, period_ms = {}, [], {j: [] for j in JOINTS}, {j: [] for j in JOINTS}, []
    skew_fw, skew_ff, base_nonzero, ranges = [], [], 0, {j: [np.inf, -np.inf] for j in JOINTS}
    grip_block, grip_cmd_closed, success_eps = [], [], 0
    per_session = {}
    for s in SESSIONS:
        raw = DATA/s/'raw'
        if not raw.exists():
            continue
        n = 0
        for ep in sorted(raw.iterdir()):
            if not (ep/'episode.json').exists() or not (ep/'samples.jsonl').exists():
                continue
            try:
                meta, rows = load_episode(ep)
            except Exception:
                continue
            if len(rows) < 30:
                continue
            n += 1
            outcomes[meta.get('outcome')] = outcomes.get(meta.get('outcome'), 0) + 1
            frames.append(len(rows))
            cmd = np.array([r['sent_action'] for r in rows], float)
            fol = np.array([r['follower_state'] for r in rows], float)
            t = np.array([r['follower_ns'] for r in rows], float)
            period_ms += list(np.diff(t) / 1e6)
            skew_fw += [abs(r['front_ns'] - r['wrist_ns']) / 1e6 for r in rows]
            skew_ff += [abs(r['front_ns'] - r['follower_ns']) / 1e6 for r in rows]
            base_nonzero += sum(any(v != 0 for v in r['base_velocity_counts'].values()) for r in rows)
            for i, j in enumerate(JOINTS):
                ranges[j][0] = min(ranges[j][0], float(fol[:, i].min()))
                ranges[j][1] = max(ranges[j][1], float(fol[:, i].max()))
                if np.ptp(cmd[:, i]) > (5 if i < 5 else 10):  # only joints that actually moved
                    k, errs = best_lag(cmd[:, i], fol[:, i])
                    lags[j].append(k)
                    track_err[j].append(errs[k])
            if meta.get('outcome') == 'success':
                success_eps += 1
                # Grasp contact: commanded gripper well closed while measured jaw is blocked open.
                closed = cmd[:, 5] < 15
                if closed.sum() > 15:
                    block = fol[closed, 5] - cmd[closed, 5]
                    grip_block.append(float(np.median(fol[closed, 5])))
                    grip_cmd_closed.append(float(np.median(cmd[closed, 5])))
        per_session[s] = n

    # Initial cube pixel positions from Antigravity's enriched ArUco metadata (front camera).
    src_px, tgt_px, src_area, tgt_area, stable = [], [], [], [], 0
    for s in SESSIONS:
        md = DATA/s/'metadata'
        if not md.exists():
            continue
        for f in md.glob('*.json'):
            m = json.loads(f.read_text(encoding='utf8'))
            if not isinstance(m, dict):
                continue
            if m.get('stable_stack_completed'):
                stable += 1
            for key, px, ar in (('grasp_source_cube', src_px, src_area), ('stack_target_cube', tgt_px, tgt_area)):
                c = m.get(key)
                if c and c.get('view') == 'front':
                    px.append(c['center_px']); ar.append(c['area_px'])

    def cal_summary(path, prefix=''):
        c = json.loads(path.read_text())
        out = {}
        for j in JOINTS:
            e = c[prefix + j]
            half = (e['range_max'] - e['range_min']) * DEG_PER_COUNT / 2
            out[j] = dict(range_counts=[e['range_min'], e['range_max']],
                          scaled_limits=[0, 100] if j == 'gripper' else [round(-half, 2), round(half, 2)],
                          unit='% open' if j == 'gripper' else 'deg about calibrated range mid')
        return out

    fps = 1000 / np.median(period_ms) if period_ms else None
    lag_frames = {j: (float(np.median(v)) if v else None) for j, v in lags.items()}
    report = dict(
        sources=dict(sessions=per_session, calibration_root=str(CAL)),
        episodes=dict(count=len(frames), outcomes=outcomes, success=success_eps,
                      frames_p50=pct(frames, 50), frames_p90=pct(frames, 90),
                      stable_stack_flag_true=stable),
        joint_units=dict(
            definition='win_record_episode.scaled(): joints 1-5 deg = (counts - mid(range))*360/4095; gripper % = (counts-min)*100/ptp',
            follower=cal_summary(CAL/'robots/lekiwi/my_lekiwi_ext_20261215.json', 'arm_'),
            leader=cal_summary(CAL/'teleoperators/so_leader/my_leader_arm_5B79014681.json'),
            observed_follower_range={j: [round(v[0], 2), round(v[1], 2)] for j, v in ranges.items()},
            sim_mapping='box_policy PickupEnv.to_model: radians(deg) for joints 1-5, gripper radians(-10+1.1*pct); zero offsets and gripper mapping UNVERIFIED (mount.json)'),
        timing=dict(control_hz_measured=fps, period_ms_p50=pct(period_ms, 50), period_ms_p99=pct(period_ms, 99),
                    camera_skew_front_wrist_ms_p50=pct(skew_fw, 50), camera_skew_front_wrist_ms_p95=pct(skew_fw, 95),
                    front_vs_follower_read_ms_p95=pct(skew_ff, 95),
                    command_to_measured_lag_frames_median=lag_frames,
                    command_to_measured_lag_ms_median={j: (None if v is None or fps is None else round(v*1000/fps, 1)) for j, v in lag_frames.items()},
                    tracking_mae_at_best_lag={j: (round(float(np.median(v)), 2) if v else None) for j, v in track_err.items()},
                    note='host-side timestamps only; not exposure-synchronised. Lag includes servo P-loop response, not only transport.'),
        gripper=dict(success_episodes_with_closed_command=len(grip_block),
                     measured_pct_when_commanded_closed_p50=pct(grip_block, 50),
                     measured_pct_when_commanded_closed_p10_p90=[pct(grip_block, 10), pct(grip_block, 90)],
                     commanded_pct_closed_p50=pct(grip_cmd_closed, 50),
                     interpretation='jaw blocked open by the cube while commanded closed -> contact width in % travel; the % -> mm map is UNKNOWN'),
        base=dict(nonzero_wheel_velocity_samples=base_nonzero, policy='base kept static'),
        cubes=dict(
            aruco='DICT_4X4_50, both cubes carry ID 1 -> source/target must be told apart by position, not ID',
            front_px_source_p10_p50_p90=[np.percentile(src_px, q, axis=0).round(1).tolist() for q in (10, 50, 90)] if src_px else None,
            front_px_target_p10_p50_p90=[np.percentile(tgt_px, q, axis=0).round(1).tolist() for q in (10, 50, 90)] if tgt_px else None,
            front_area_px_source_p50=pct(src_area, 50), front_area_px_target_p50=pct(tgt_area, 50),
            metadata_episodes=len(src_px)),
    )
    report['unknown_parameters'] = UNKNOWN
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')
    print(json.dumps({k: report[k] for k in ('episodes', 'timing', 'gripper', 'base')}, indent=1, ensure_ascii=False))
    print('written', out)


# Not measured anywhere in the project: simulated with documented ranges, never presented as calibrated.
UNKNOWN = {
    'cube_edge_m': dict(status='UNKNOWN for the stacking cubes', sim_range=[0.028, 0.036],
                        basis='historical tasks used 30 mm ArUco cubes (Stage 06) and 35 mm model default'),
    'cube_mass_kg': dict(status='UNKNOWN', sim_range=[0.015, 0.045], basis='model default 25 g; PLA/wood 30 mm cube 10-30 g'),
    'cube_friction': dict(status='UNKNOWN', sim_range=[0.5, 1.4], basis='model 1.2; Stage 07 used 0.55x-1.0x stress'),
    'cube_initial_metric_positions': dict(status='UNKNOWN (only front-camera pixel centres)',
                                          sim_range='source x 0.24-0.32 m, y -0.10..0.10; target >=0.06 m from source',
                                          basis='front pixel spread in metadata, Stage 06 280-320 mm workspace'),
    'arm_zero_offsets_deg': dict(status='UNVERIFIED (mount.json zero_offsets_verified=false)', sim_range=[-3, 3]),
    'gripper_pct_to_hinge_map': dict(status='UNVERIFIED', sim='radians(-10 + 1.1*pct)', sim_range='scale 1.0-1.2'),
    'front_camera_extrinsic': dict(status='UNVERIFIED (translation CAD, pitch 10.92 deg from marker fits)', sim_range='+-10 mm, +-3 deg'),
    'wrist_camera_intrinsic_extrinsic': dict(status='UNKNOWN for current lens', sim='rendered from gripper body, randomised +-5 deg'),
    'arm_mount_transform': dict(status='UNVERIFIED (front-edge assumption)', sim_range='+-5 mm'),
    'servo_response': dict(status='PARTIAL: command->measured lag measured from teleop logs (see timing)',
                           sim='1-3 control-step action delay + first-order lag randomised'),
}

if __name__ == '__main__':
    main()
