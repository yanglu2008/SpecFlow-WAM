#!/usr/bin/env python3
"""Aggregate LIBERO evaluation results, wandb training curves, and failure-video motion stats for v1 vs v2_notext vs v2_s1text."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from wandb.proto import wandb_internal_pb2
from wandb.sdk.internal.datastore import DataStore

ROOT = Path("/home/ylu/world-model/SpecFlow-WAM/EasyWAM")
OUT_DIR = ROOT / "specflow_tests/analysis_libero_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EVAL_DIRS = {
    "v1": ROOT / "evaluate_results/libero/libero_specflow_wam_mot_joint_wan22/20261210_073438",
    "v2_notext": ROOT / "evaluate_results/libero/libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22/20261212_084010",
    "v2_s1text": ROOT / "evaluate_results/libero/libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22_s1text/20261212_113036",
}

WANDB_FILES = {
    "v1": ROOT / "runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06/wandb/offline-run-20261208_182116-9dm2mizz/run-9dm2mizz.wandb",
    "v2": ROOT / "runs/libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22/2026-12-11_10-12-44/wandb/offline-run-20261211_101606-oer3mq89/run-oer3mq89.wandb",
}

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def read_wandb(path: Path) -> list[dict]:
    ds = DataStore()
    ds.open_for_scan(str(path))
    rows = []
    while True:
        data = ds.scan_data()
        if data is None:
            break
        rec = wandb_internal_pb2.Record()
        rec.ParseFromString(data)
        if rec.WhichOneof("record_type") == "history":
            d = {}
            for item in rec.history.item:
                k = item.key or (item.nested_key[0] if item.nested_key else "")
                try:
                    d[k] = json.loads(item.value_json)
                except Exception:
                    d[k] = item.value_json
            rows.append(d)
    return rows


def extract_curves(rows: list[dict]) -> dict:
    train_pts, val_pts = [], []
    for r in rows:
        step = r.get("_step")
        if step is None:
            continue
        if "train/loss_action_avg" in r:
            train_pts.append({
                "step": int(step),
                "loss_avg": float(r["train/loss_avg"]),
                "loss_action": float(r["train/loss_action_avg"]),
                "loss_video": float(r["train/loss_video_avg"]),
                "grad_norm": float(r.get("train/grad_norm", 0.0)),
            })
        if "eval/action_l1" in r:
            val_pts.append({
                "step": int(step),
                "val_loss": float(r.get("eval/val_loss", 0.0)),
                "action_l1": float(r["eval/action_l1"]),
                "action_l2": float(r["eval/action_l2"]),
                "psnr_rg": float(r.get("eval/psnr_rg", 0.0)),
                "ssim_rg": float(r.get("eval/ssim_rg", 0.0)),
            })
    return {"train": train_pts, "val": val_pts}


def load_eval_tasks(base: Path) -> dict[str, dict[int, dict]]:
    out = {}
    for s in SUITES:
        out[s] = {}
        for p in sorted((base / s).glob("*_task*_results.json")):
            d = json.loads(p.read_text())
            out[s][int(d["task_id"])] = d
    return out


def analyze_video_motion(vp: Path) -> dict:
    cmd = [
        "ffmpeg", "-loglevel", "error", "-i", str(vp),
        "-vf", "select='not(mod(n,10))',scale=64:32", "-vsync", "0",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 32, 64, 3).astype(np.float32)
    diffs = np.abs(frames[1:] - frames[:-1]).mean(axis=(1, 2, 3))
    frozen_tail = 0
    for d in diffs[::-1]:
        if d < 0.8:
            frozen_tail += 1
        else:
            break
    # Also compute longest contiguous low-motion streak anywhere in second half
    half = diffs[len(diffs) // 2 :]
    max_streak = cur = 0
    for d in half:
        if d < 0.8:
            cur += 1
            max_streak = max(max_streak, cur)
        else:
            cur = 0
    return {
        "file": vp.name,
        "frames": int(len(frames) * 10),
        "frozen_tail_frames": int(frozen_tail * 10),
        "max_second_half_freeze_frames": int(max_streak * 10),
        "mean_tail_diff": float(diffs[-10:].mean()) if len(diffs) >= 10 else float(diffs.mean()),
    }


def main():
    # 1. Training curves
    curves = {k: extract_curves(read_wandb(p)) for k, p in WANDB_FILES.items()}

    # 2. Eval task comparison & failure episode overlap
    eval_data = {k: load_eval_tasks(p) for k, p in EVAL_DIRS.items()}
    task_rows = []
    suite_summary = {}
    for s in SUITES:
        suite_summary[s] = {}
        for k in EVAL_DIRS:
            sc = sum(x["successes"] for x in eval_data[k][s].values())
            tc = sum(x["total_episodes"] for x in eval_data[k][s].values())
            suite_summary[s][k] = {"successes": sc, "total": tc, "rate": sc / tc * 100.0}
        for tid in range(10):
            r = {
                "suite": s,
                "task_id": tid,
                "task_tag": f"{s.replace('libero_', '')}_{tid}",
                "description": eval_data["v1"][s][tid].get("task_description", ""),
            }
            fsets = {}
            for k in EVAL_DIRS:
                d = eval_data[k][s][tid]
                r[f"{k}_rate"] = d["successes"] / d["total_episodes"] * 100.0
                r[f"{k}_fails"] = len(d["failure_episodes"])
                fsets[k] = set(d["failure_episodes"])
            r["delta_v2no_v1"] = r["v2_notext_rate"] - r["v1_rate"]
            r["delta_v2s1_v2no"] = r["v2_s1text_rate"] - r["v2_notext_rate"]
            r["overlap_v2no_v2s1"] = len(fsets["v2_notext"] & fsets["v2_s1text"])
            r["overlap_v1_v2no"] = len(fsets["v1"] & fsets["v2_notext"])
            task_rows.append(r)

    # 3. Spectral perturbation math audit (6D v1 vs 7D v2 stats)
    s6 = json.loads((ROOT / "data/spectral_stats/libero_H32_m2.json").read_text())
    s7 = json.loads((ROOT / "data/spectral_stats/libero_H32_m2_7d.json").read_text())
    c6 = np.array(s6["coarse_std"])  # [2, 6]
    f6 = np.array(s6["fine_std"])    # [7]
    c7 = np.array(s7["coarse_std"])  # [2, 7]
    f7 = np.array(s7["fine_std"])    # [7]
    # Perturbing f_c_norm[k=0] by sigma_pert=0.25 shifts a_lp by 0.25 * coarse_std[0] / sqrt(32)
    # In units of fine_std, that residual noise injected into Stage 2 target delta_f_norm is:
    amp_6d_k0 = (0.25 * c6[0] / np.sqrt(32.0)) / f6[:6]
    amp_7d_k0 = (0.25 * c7[0] / np.sqrt(32.0)) / f7
    amp_7d_k1 = (0.25 * c7[1] * np.sqrt(2.0 / 32.0)) / f7  # max cosine amplitude

    # 4. Motion / freeze audit across all failure videos for libero_10 (and goal)
    video_audit = {}
    for k, base in EVAL_DIRS.items():
        video_audit[k] = {}
        for s in ["libero_spatial", "libero_goal", "libero_10"]:
            vdir = base / s / "videos"
            vids = sorted(vdir.glob("*.mp4")) if vdir.exists() else []
            video_audit[k][s] = [analyze_video_motion(vp) for vp in vids]

    payload = {
        "suite_summary": suite_summary,
        "task_rows": task_rows,
        "curves": curves,
        "spectral_pert_amplification": {
            "v1_k0_ratio_6d": amp_6d_k0.tolist(),
            "v2_k0_ratio_7d": amp_7d_k0.tolist(),
            "v2_k1_max_ratio_7d": amp_7d_k1.tolist(),
            "v2_coarse_std_k0": c7[0].tolist(),
            "v2_fine_std": f7.tolist(),
        },
        "video_audit": video_audit,
    }
    out_path = OUT_DIR / "v1_vs_v2_aggregate.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_path}")
    print("Spectral perturbation (sigma_pert=0.25) residual target shift in units of fine_std:")
    print("  7D k=0:", np.round(amp_7d_k0, 3))
    print("  7D k=1 max:", np.round(amp_7d_k1, 3))
    print("  Total RMS shift per dim (in fine_std):", np.round(np.sqrt(amp_7d_k0**2 + 0.5 * amp_7d_k1**2), 3))


if __name__ == "__main__":
    main()
