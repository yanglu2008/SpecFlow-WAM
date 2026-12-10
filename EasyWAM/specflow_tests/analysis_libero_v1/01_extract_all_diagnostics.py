#!/usr/bin/env python3
"""Comprehensive LIBERO failure & training diagnostics for SpecFlow-WAM (Wan2.2 step 20k)."""

from __future__ import annotations

import csv
import glob
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("/home/ylu/world-model/SpecFlow-WAM/EasyWAM/specflow_tests/analysis_libero_v1")
EVAL_DIR = Path(
    "/home/ylu/world-model/SpecFlow-WAM/EasyWAM/evaluate_results/libero/"
    "libero_specflow_wam_mot_joint_wan22/20261210_073438"
)
WANDB_FILE = Path(
    "/home/ylu/world-model/SpecFlow-WAM/EasyWAM/runs/"
    "libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06/wandb/"
    "offline-run-20261208_182116-9dm2mizz/run-9dm2mizz.wandb"
)

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def parse_wandb_offline(wandb_path: Path) -> dict[str, list[tuple[int, float]]]:
    """Read history records directly from an offline .wandb datastore."""
    from wandb.proto import wandb_internal_pb2
    from wandb.sdk.internal import datastore

    ds = datastore.DataStore()
    ds.open_for_scan(str(wandb_path))
    series: dict[str, list[tuple[int, float]]] = defaultdict(list)

    while True:
        data = ds.scan_data()
        if data is None:
            break
        rec = wandb_internal_pb2.Record()
        rec.ParseFromString(data)
        if rec.WhichOneof("record_type") != "history":
            continue
        row = {}
        for item in rec.history.item:
            key = item.key or "/".join(item.nested_key)
            try:
                val = json.loads(item.value_json)
            except Exception:
                continue
            if isinstance(val, (int, float)) and math.isfinite(val):
                row[key] = float(val)
        step = int(row.get("_step", row.get("train/step", row.get("step", -1))))
        if step < 0:
            continue
        for k, v in row.items():
            if not k.startswith("_"):
                series[k].append((step, v))

    # Deduplicate / sort by step
    cleaned = {}
    for k, pts in series.items():
        pts.sort(key=lambda x: x[0])
        cleaned[k] = pts
    return cleaned


def smooth(values: np.ndarray, window: int = 101) -> np.ndarray:
    if len(values) < 5:
        return values
    w = min(window, len(values) if len(values) % 2 == 1 else len(values) - 1)
    if w < 3:
        return values
    kernel = np.ones(w) / w
    pad = w // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def plot_training_curves(series: dict[str, list[tuple[int, float]]]) -> dict:
    keys = sorted(series.keys())
    print("WandB keys found:", keys)

    summary = {}
    for k in keys:
        pts = series[k]
        if not pts:
            continue
        vals = np.array([v for _, v in pts])
        steps = np.array([s for s, _ in pts])
        summary[k] = {
            "count": len(pts),
            "first_step": int(steps[0]),
            "last_step": int(steps[-1]),
            "start_mean": float(vals[: min(50, len(vals))].mean()),
            "mid_10k_mean": float(vals[(steps >= 9500) & (steps <= 10500)].mean())
            if np.any((steps >= 9500) & (steps <= 10500))
            else None,
            "late_15k_mean": float(vals[(steps >= 14500) & (steps <= 15500)].mean())
            if np.any((steps >= 14500) & (steps <= 15500))
            else None,
            "end_mean": float(vals[-min(200, len(vals)) :].mean()),
            "end_std": float(vals[-min(200, len(vals)) :].std()),
        }

    # Find relevant loss keys robustly
    def pick(*candidates):
        for c in candidates:
            if c in series and len(series[c]) > 10:
                return c
        for c in candidates:
            for k in keys:
                if c in k and len(series[k]) > 10:
                    return k
        return None

    k_total = pick("train/loss", "loss")
    k_video = pick("train/loss_video", "loss_video")
    k_coarse = pick("train/loss_coarse", "loss_coarse")
    k_fine = pick("train/loss_fine", "loss_fine")
    k_grad = pick("train/grad_norm", "grad_norm")
    k_lr = pick("train/lr", "lr")
    k_vsr = pick("train/specflow_valid_sigma_ratio", "valid_sigma_ratio")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(
        "SpecFlow-WAM (Wan2.2-5B, M3b) — 20,000-Step Training Dynamics",
        fontsize=14,
        fontweight="bold",
    )

    def plot_key(ax, key, title, color, logy=False, zoom_start=None):
        if key is None or key not in series:
            ax.set_title(f"{title} (not logged)")
            ax.axis("off")
            return
        steps = np.array([s for s, _ in series[key]])
        vals = np.array([v for _, v in series[key]])
        if zoom_start is not None:
            mask = steps >= zoom_start
            steps, vals = steps[mask], vals[mask]
        ax.plot(steps, vals, color=color, alpha=0.18, lw=0.7)
        sm = smooth(vals, window=151 if zoom_start is None else 101)
        ax.plot(steps, sm, color=color, lw=2.0, label=f"MA (end={vals[-min(200, len(vals)):].mean():.4f})")
        ax.set_title(title)
        ax.set_xlabel("Step")
        if logy:
            ax.set_yscale("log")
        ax.legend(loc="upper right", fontsize=9)

    plot_key(axes[0, 0], k_total, "Total Loss (0–20k)", "#1f77b4")
    plot_key(axes[0, 1], k_video, "Video Loss (Stage 1 V+)", "#ff7f0e")
    plot_key(axes[0, 2], k_coarse, "Coarse DCT Loss (Stage 1, m=2)", "#2ca02c")
    plot_key(axes[1, 0], k_fine, "Fine Residual+Gripper Loss (Stage 2)", "#d62728")

    # Zoomed comparison of coarse vs fine from 5k to 20k (convergence check!)
    ax = axes[1, 1]
    for key, label, color in [
        (k_video, "loss_video", "#ff7f0e"),
        (k_coarse, "loss_coarse", "#2ca02c"),
        (k_fine, "loss_fine", "#d62728"),
    ]:
        if key and key in series:
            steps = np.array([s for s, _ in series[key]])
            vals = np.array([v for _, v in series[key]])
            mask = steps >= 4000
            if np.any(mask):
                sm = smooth(vals[mask], window=151)
                # Normalize to value at step 4000 to compare relative decay slope
                rel = sm / max(sm[0], 1e-8)
                ax.plot(steps[mask], rel, lw=2.0, color=color, label=f"{label} (4k→20k: {rel[-1]:.2f}x)")
    ax.set_title("Relative Loss Decay (Step 4k → 20k)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss / Loss@4k")
    ax.legend(loc="upper right", fontsize=9)

    # Grad norm & LR
    ax = axes[1, 2]
    plot_key(ax, k_grad, "Gradient Norm (0–20k)", "#9467bd")
    if k_lr and k_lr in series:
        ax2 = ax.twinx()
        s_lr = np.array([s for s, _ in series[k_lr]])
        v_lr = np.array([v for _, v in series[k_lr]])
        ax2.plot(s_lr, v_lr, color="#17becf", lw=1.4, ls="--", alpha=0.8, label="LR")
        ax2.set_ylabel("LR", color="#17becf")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "fig1_training_curves.png")
    plt.close(fig)
    return summary


def load_eval_tasks() -> list[dict]:
    rows = []
    with (EVAL_DIR / "task_success_rates.csv").open() as f:
        for row in csv.DictReader(f):
            task_key = row["Task"]
            m = re.match(r"^(libero_(?:spatial|object|goal|10))_(\d+)$", task_key)
            suite, tid = m.group(1), int(m.group(2))
            sr = float(row["Success Rate (%)"])
            # Find matching JSON for failure_episodes
            jfiles = list((EVAL_DIR / suite).glob(f"*_task{tid}_results.json"))
            jdata = json.load(open(jfiles[0])) if jfiles else {}
            rows.append({
                "task_key": task_key,
                "suite": suite,
                "task_id": tid,
                "description": row["Description"],
                "success_rate": sr,
                "failures": int(round(50 * (1.0 - sr / 100.0))),
                "failure_episodes": jdata.get("failure_episodes", []),
                "duration": jdata.get("duration", None),
            })
    return rows


def plot_libero_breakdown(tasks: list[dict]) -> None:
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.35], width_ratios=[1.15, 1.0])
    fig.suptitle(
        "SpecFlow-WAM (Wan2.2-5B, M3b) — LIBERO Performance & Failure Concentration",
        fontsize=14,
        fontweight="bold",
    )

    # Panel A: Suite comparison vs EasyWAM Wan2.2 official baselines
    ax1 = fig.add_subplot(gs[0, 0])
    suites = ["Spatial", "Object", "Goal", "LIBERO-10", "Overall"]
    models = {
        "EasyWAM-MoT (Official)": [97.0, 99.2, 96.6, 94.0, 96.7],
        "EasyWAM-MoT-Joint (Official)": [98.2, 98.0, 97.6, 96.8, 97.7],
        "SpecFlow-WAM (Ours, M3b)": [97.6, 100.0, 96.4, 93.4, 96.85],
        "EasyWAM-MoT-IDM (Official)": [99.0, 99.2, 98.8, 97.4, 98.6],
    }
    x = np.arange(len(suites))
    w = 0.19
    colors = ["#7f7f7f", "#1f77b4", "#d62728", "#2ca02c"]
    for i, (mname, vals) in enumerate(models.items()):
        bars = ax1.bar(x + (i - 1.5) * w, vals, width=w, label=mname, color=colors[i], alpha=0.9)
        if "Ours" in mname or "MoT-Joint" in mname:
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if "Ours" in mname else "normal")
    ax1.set_xticks(x)
    ax1.set_xticklabels(suites)
    ax1.set_ylim(88, 102)
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_title("Suite Comparison vs Official Baselines (Wan2.2-5B)", fontsize=10.5)
    ax1.legend(loc="lower left", fontsize=8.5)

    # Panel B: Failure concentration Pareto curve
    ax2 = fig.add_subplot(gs[0, 1])
    sorted_fail = sorted([t for t in tasks if t["failures"] > 0], key=lambda t: -t["failures"])
    total_f = sum(t["failures"] for t in sorted_fail)
    cum = np.cumsum([t["failures"] for t in sorted_fail]) / max(total_f, 1) * 100
    labels = [t["task_key"].replace("libero_", "") for t in sorted_fail]
    suite_colors = {
        "libero_spatial": "#1f77b4",
        "libero_object": "#2ca02c",
        "libero_goal": "#ff7f0e",
        "libero_10": "#d62728",
    }
    bar_c = [suite_colors[t["suite"]] for t in sorted_fail]
    ax2.bar(range(len(sorted_fail)), [t["failures"] for t in sorted_fail], color=bar_c, alpha=0.85)
    ax2.set_xticks(range(len(sorted_fail)))
    ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
    ax2.set_ylabel("Failure Count (out of 50 trials)")
    ax2.set_title(f"Failure Pareto ({len(sorted_fail)}/40 Tasks = All {total_f} Failures)", fontsize=10.5)
    ax2_r = ax2.twinx()
    ax2_r.plot(range(len(sorted_fail)), cum, color="black", marker="o", ms=4, lw=1.6, label="Cumulative %")
    ax2_r.axhline(80, color="gray", ls="--", lw=1, alpha=0.7)
    ax2_r.set_ylim(0, 108)
    ax2_r.set_ylabel("Cumulative Share of All Failures (%)")

    # Panel C: Detailed Top-12 Failing Tasks horizontal bar with full task description
    ax3 = fig.add_subplot(gs[1, :])
    top12 = sorted_fail[:12][::-1]
    y = np.arange(len(top12))
    ax3.barh(
        y,
        [100.0 - t["success_rate"] for t in top12],
        color=[suite_colors[t["suite"]] for t in top12],
        alpha=0.88,
    )
    ax3.set_yticks(y)
    ax3.set_yticklabels([f"{t['task_key']}  |  {t['description']}" for t in top12], fontsize=9)
    for i, t in enumerate(top12):
        err = 100.0 - t["success_rate"]
        ax3.text(err + 0.3, i, f"{err:.0f}% ({t['failures']}/50 fail, SR={t['success_rate']:.0f}%)", va="center", fontsize=9, fontweight="bold")
    ax3.set_xlim(0, 26)
    ax3.set_xlabel("Error Rate (%)")
    ax3.set_title("Top-12 Highest-Error Tasks (Color: Orange=Goal, Red=LIBERO-10, Blue=Spatial)")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "fig2_libero_task_breakdown.png")
    plt.close(fig)


def analyze_failure_videos(tasks: list[dict]) -> list[dict]:
    """Quantify pixel-motion dynamics of all 63 failure videos & save contact sheets for top tasks."""
    cs_dir = OUT_DIR / "contact_sheets"
    cs_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(EVAL_DIR.glob("libero_*/videos/*.mp4"))
    print(f"Found {len(videos)} failure videos.")

    # Map top tasks for contact sheet export
    top_task_keys = {
        t["task_key"]
        for t in sorted(tasks, key=lambda x: -x["failures"])[:9]
    }
    saved_per_task: dict[str, int] = defaultdict(int)

    video_stats = []
    for vpath in videos:
        suite = vpath.parents[1].name
        m = re.search(r"episode=task(\d+)_trial(\d+)", vpath.name)
        tid = int(m.group(1)) if m else -1
        trial = int(m.group(2)) if m else -1
        tkey = f"{suite}_{tid}"

        cap = cv2.VideoCapture(str(vpath))
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        cap.release()
        if len(frames) < 4:
            continue

        arr = np.stack(frames, axis=0).astype(np.float32)  # [T, H, W, 3]
        T = arr.shape[0]
        # Frame-to-frame L1 pixel motion
        diffs = np.abs(arr[1:] - arr[:-1]).mean(axis=(1, 2, 3))  # [T-1]
        early_m = float(diffs[: T // 3].mean())
        mid_m = float(diffs[T // 3 : 2 * T // 3].mean())
        late_m = float(diffs[2 * T // 3 :].mean())
        last20_m = float(diffs[int(0.8 * (T - 1)) :].mean())
        # Detect static/frozen tail: fraction of last 30% frames with very low pixel motion (<0.5/255)
        tail = diffs[int(0.7 * (T - 1)) :]
        freeze_frac = float((tail < 0.6).mean())
        # Detect oscillation: high diff variance or alternating sign? Approximate by diff of frame t vs t-10
        stride = min(10, T // 4)
        long_diff_late = float(np.abs(arr[int(0.7 * T) + stride :] - arr[int(0.7 * T) : -stride]).mean()) if T > 30 else late_m

        if last20_m < 0.7 or freeze_frac > 0.6:
            motion_type = "Stall/Freeze"
        elif long_diff_late < 1.8 and late_m > 1.0:
            motion_type = "Local Oscillation/Retry"
        else:
            motion_type = "Active Motion to Timeout"

        video_stats.append({
            "suite": suite,
            "task_key": tkey,
            "task_id": tid,
            "trial": trial,
            "video": str(vpath),
            "num_frames": T,
            "early_motion": early_m,
            "mid_motion": mid_m,
            "late_motion": late_m,
            "last20_motion": last20_m,
            "freeze_frac_tail30": freeze_frac,
            "long_diff_late": long_diff_late,
            "motion_type": motion_type,
        })

        # Save contact sheet for up to 3 trials per top-9 failing task
        if tkey in top_task_keys and saved_per_task[tkey] < 3:
            saved_per_task[tkey] += 1
            idxs = np.linspace(0, T - 1, 6).astype(int)
            fig, axs = plt.subplots(1, 6, figsize=(15, 2.9))
            fig.suptitle(
                f"{tkey} | trial={trial} | T={T}f | type={motion_type} (late_m={late_m:.2f}, tail_freeze={freeze_frac*100:.0f}%)",
                fontsize=10,
                fontweight="bold",
            )
            for ax, idx in zip(axs, idxs):
                ax.imshow(frames[idx])
                ax.set_title(f"f={idx}/{T}", fontsize=8.5)
                ax.axis("off")
            fig.tight_layout(rect=[0, 0, 1, 0.90])
            fig.savefig(cs_dir / f"{tkey}_trial{trial:02d}.png", dpi=110)
            plt.close(fig)

    # Also build ONE composite visual sheet showing 1 representative failure for each of the Top-9 failing tasks
    rep_rows = []
    seen = set()
    for t in sorted(tasks, key=lambda x: -x["failures"])[:9]:
        match = next((v for v in video_stats if v["task_key"] == t["task_key"]), None)
        if match and t["task_key"] not in seen:
            seen.add(t["task_key"])
            rep_rows.append((t, match))

    if rep_rows:
        fig, axs = plt.subplots(len(rep_rows), 6, figsize=(15, 2.35 * len(rep_rows)))
        fig.suptitle(
            "Visual Failure Forensics — Representative Failures Across Top-9 Highest-Error Tasks",
            fontsize=13,
            fontweight="bold",
        )
        for r, (tinfo, vinfo) in enumerate(rep_rows):
            cap = cv2.VideoCapture(vinfo["video"])
            frames = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            cap.release()
            T = len(frames)
            idxs = np.linspace(0, T - 1, 6).astype(int)
            for c, idx in enumerate(idxs):
                ax = axs[r, c]
                ax.imshow(frames[idx])
                ax.axis("off")
                if c == 0:
                    ax.set_title(
                        f"{tinfo['task_key']} ({tinfo['failures']}/50 fail)\nf={idx}/{T} [{vinfo['motion_type']}]",
                        fontsize=7.8,
                        loc="left",
                    )
                else:
                    ax.set_title(f"f={idx}/{T}", fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(OUT_DIR / "fig3_top9_failure_keyframes.png", dpi=110)
        plt.close(fig)

    # Plot motion-type breakdown across all 63 failures
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"Quantitative Motion Forensics Across All {len(video_stats)} Failure Videos",
        fontsize=13,
        fontweight="bold",
    )
    types = ["Stall/Freeze", "Local Oscillation/Retry", "Active Motion to Timeout"]
    t_colors = ["#d62728", "#ff7f0e", "#1f77b4"]
    counts = [sum(1 for v in video_stats if v["motion_type"] == tp) for tp in types]
    axes[0].bar(types, counts, color=t_colors, alpha=0.88)
    for i, c in enumerate(counts):
        axes[0].text(i, c + 0.5, f"{c} ({100*c/max(len(video_stats),1):.1f}%)", ha="center", fontweight="bold")
    axes[0].set_ylabel("Number of Failure Episodes")
    axes[0].set_title("Failure Motion Regime Classification")

    for tp, col in zip(types, t_colors):
        sub = [v for v in video_stats if v["motion_type"] == tp]
        if sub:
            axes[1].scatter(
                [v["early_motion"] for v in sub],
                [v["last20_motion"] for v in sub],
                c=col,
                label=f"{tp} (n={len(sub)})",
                alpha=0.8,
                s=45,
                edgecolors="k",
                linewidths=0.4,
            )
    axes[1].axhline(0.7, color="#d62728", ls="--", lw=1, alpha=0.6, label="Freeze threshold (0.7)")
    axes[1].set_xlabel("Early-Episode Mean Pixel Motion (first 33%)")
    axes[1].set_ylabel("Late-Episode Mean Pixel Motion (last 20%)")
    axes[1].set_title("Early vs Late Motion Across All Failures")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "fig4_failure_motion_forensics.png")
    plt.close(fig)

    return video_stats


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Parsing offline wandb training log...")
    series = parse_wandb_offline(WANDB_FILE)
    train_summary = plot_training_curves(series)
    with (OUT_DIR / "train_summary.json").open("w") as f:
        json.dump(train_summary, f, indent=2)

    print("2. Parsing LIBERO evaluation tasks...")
    tasks = load_eval_tasks()
    plot_libero_breakdown(tasks)

    print("3. Analyzing all failure videos...")
    vstats = analyze_failure_videos(tasks)
    with (OUT_DIR / "failure_video_stats.json").open("w") as f:
        json.dump(vstats, f, indent=2)

    print("DONE. Summary of motion types:")
    by_type = defaultdict(int)
    by_task_type = defaultdict(lambda: defaultdict(int))
    for v in vstats:
        by_type[v["motion_type"]] += 1
        by_task_type[v["task_key"]][v["motion_type"]] += 1
    for k, c in by_type.items():
        print(f"  {k}: {c}/{len(vstats)}")
    print("Top failing tasks by motion type:")
    for t in sorted(tasks, key=lambda x: -x["failures"])[:10]:
        print(f"  {t['task_key']} ({t['failures']}/50): {dict(by_task_type[t['task_key']])}")


if __name__ == "__main__":
    main()
