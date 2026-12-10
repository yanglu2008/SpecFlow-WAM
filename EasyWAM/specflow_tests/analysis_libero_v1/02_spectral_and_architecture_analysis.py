#!/usr/bin/env python3
"""Part 2: Training convergence plots + 40-task spectral/kinematic correlation with LIBERO error rates."""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from scipy import stats
import torch

PROJECT_ROOT = Path("/home/ylu/world-model/SpecFlow-WAM/EasyWAM")
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.lerobot.utils.normalizer import SingleFieldLinearNormalizer
from model.component.spectral_decomposer import SpectralDecomposer

OUT_DIR = PROJECT_ROOT / "specflow_tests/analysis_libero_v1"
EVAL_DIR = PROJECT_ROOT / "evaluate_results/libero/libero_specflow_wam_mot_joint_wan22/20261210_073438"
DATA_ROOT = Path("/home/ylu/world-model/SpecFlow-WAM/data/libero-lerobot-v3.0")
STATS_JSON = PROJECT_ROOT / "runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06/dataset_stats.json"
WANDB_FILE = PROJECT_ROOT / (
    "runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06/wandb/"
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
        step = int(row.get("_step", -1))
        if step < 0:
            continue
        for k, v in row.items():
            if not k.startswith("_"):
                series[k].append((step, v))
    return {k: sorted(pts, key=lambda x: x[0]) for k, pts in series.items()}


def plot_clean_training_curves(series: dict[str, list[tuple[int, float]]]) -> dict:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(
        "SpecFlow-WAM (Wan2.2-5B, M3b) — Training & Validation Curves (Steps 0 → 20,000)",
        fontsize=14,
        fontweight="bold",
    )

    def _xy(k):
        pts = series.get(k, [])
        return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])

    # 1. Total, Action, Video train losses
    ax = axes[0, 0]
    for k, lbl, col in [
        ("train/loss_avg", "Total Loss", "#1f77b4"),
        ("train/loss_action_avg", "Action Loss (Coarse + Fine)", "#d62728"),
        ("train/loss_video_avg", "Video Loss (V+)", "#ff7f0e"),
    ]:
        s, v = _xy(k)
        ax.plot(s, v, lw=2.0, color=col, label=f"{lbl} (end={v[-1]:.4f})")
    ax.axvline(2000, color="gray", ls=":", lw=1.2, label="p_pred warmup end (2k)")
    ax.set_title("Training Losses (Logged every 100 steps)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8.5)

    # 2. Zoomed late-stage training losses (10k -> 20k)
    ax = axes[0, 1]
    for k, lbl, col in [
        ("train/loss_action_avg", "Action Loss (Coarse+Fine)", "#d62728"),
        ("train/loss_video_avg", "Video Loss", "#ff7f0e"),
    ]:
        s, v = _xy(k)
        m = s >= 8000
        ax.plot(s[m], v[m], lw=2.0, color=col, marker=".", ms=3, label=f"{lbl}: {v[m][0]:.3f}→{v[m][-1]:.3f}")
    ax.set_title("Late-Stage Convergence Check (Steps 8k → 20k)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8.5)

    # 3. Validation Action L1 & L2 (every 1000 steps)
    ax = axes[0, 2]
    s1, v1 = _xy("eval/action_l1")
    s2, v2 = _xy("eval/action_l2")
    ax.plot(s1, v1, "o-", color="#2ca02c", lw=2.0, label=f"eval/action_l1 (end={v1[-1]:.4f}, min={v1.min():.4f}@{s1[v1.argmin()]})")
    ax.plot(s2, v2, "s--", color="#9467bd", lw=2.0, label=f"eval/action_l2 (end={v2[-1]:.4f}, min={v2.min():.4f}@{s2[v2.argmin()]})")
    ax.set_title("Validation Action Reconstruction Error (1k–20k)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Error (normalized)")
    ax.legend(fontsize=8)

    # 4. Validation Loss
    ax = axes[1, 0]
    sv, vv = _xy("eval/val_loss")
    ax.plot(sv, vv, "o-", color="#1f77b4", lw=2.0, label=f"eval/val_loss (end={vv[-1]:.4f}, min={vv.min():.4f}@{sv[vv.argmin()]})")
    ax.set_title("Validation Loss (1k–20k)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Val Loss")
    ax.legend(fontsize=8.5)

    # 5. Video Generation PSNR
    ax = axes[1, 1]
    for k, lbl, col in [
        ("eval/psnr_dg", "PSNR (denoised vs gt)", "#1f77b4"),
        ("eval/psnr_rd", "PSNR (recon vs denoised)", "#ff7f0e"),
        ("eval/psnr_rg", "PSNR (recon vs gt)", "#2ca02c"),
    ]:
        s, v = _xy(k)
        ax.plot(s, v, "o-", lw=1.8, ms=4, color=col, label=f"{lbl} (end={v[-1]:.2f})")
    ax.set_title("Validation Video World-Model Quality (PSNR)")
    ax.set_xlabel("Step")
    ax.set_ylabel("PSNR (dB)")
    ax.legend(fontsize=8)

    # 6. Grad norm & LR
    ax = axes[1, 2]
    sg, vg = _xy("train/grad_norm")
    sl, vl = _xy("train/lr")
    ax.plot(sg, vg, color="#9467bd", lw=1.8, label=f"grad_norm (end={vg[-1]:.3f})")
    ax.set_title("Gradient Norm & Learning Rate Schedule")
    ax.set_xlabel("Step")
    ax.set_ylabel("Grad Norm", color="#9467bd")
    ax2 = ax.twinx()
    ax2.plot(sl, vl * 1e5, color="#17becf", lw=2.0, ls="--", label="LR (×1e-5)")
    ax2.set_ylabel("LR (×1e-5)", color="#17becf")
    ax.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "fig1_training_curves.png")
    plt.close(fig)

    # Return exact step-level milestones for report
    milestones = {}
    for k in ["train/loss_avg", "train/loss_action_avg", "train/loss_video_avg", "eval/val_loss", "eval/action_l1", "eval/action_l2", "eval/psnr_rg"]:
        s, v = _xy(k)
        milestones[k] = {
            "at_2k": float(v[np.argmin(np.abs(s - 2000))]) if len(s) else None,
            "at_10k": float(v[np.argmin(np.abs(s - 10000))]) if len(s) else None,
            "at_16k": float(v[np.argmin(np.abs(s - 16000))]) if len(s) else None,
            "at_18k": float(v[np.argmin(np.abs(s - 18000))]) if len(s) else None,
            "at_20k": float(v[-1]) if len(s) else None,
            "min_val": float(v.min()) if len(s) else None,
            "min_step": int(s[v.argmin()]) if len(s) else None,
        }
    return milestones


def load_normalizer() -> SingleFieldLinearNormalizer:
    raw_stats = json.load(open(STATS_JSON))
    action_stats = raw_stats["action"]["default"]
    cur = {
        k.removeprefix("global_"): torch.tensor(v, dtype=torch.float32)
        for k, v in action_stats.items()
        if k.startswith("global_")
    }
    return SingleFieldLinearNormalizer(stats=cur, mode="min/max")


def normalize_desc(s: str) -> str:
    return " ".join(s.strip().lower().split())


def compute_per_task_spectral_metrics() -> list[dict]:
    # 1. Load LIBERO eval results keyed by (suite, normalized_description)
    eval_map = {}
    with (EVAL_DIR / "task_success_rates.csv").open() as f:
        for row in csv.DictReader(f):
            tk = row["Task"]
            m = re.match(r"^(libero_(?:spatial|object|goal|10))_(\d+)$", tk)
            suite, tid = m.group(1), int(m.group(2))
            eval_map[(suite, normalize_desc(row["Description"]))] = {
                "task_key": tk,
                "suite": suite,
                "eval_task_id": tid,
                "description": row["Description"],
                "success_rate": float(row["Success Rate (%)"]),
                "error_rate": 100.0 - float(row["Success Rate (%)"]),
            }

    normalizer = load_normalizer()
    decomposer = SpectralDecomposer(
        horizon=32, action_dim=7, num_low_freq=2, cont_idx=[0, 1, 2, 3, 4, 5], grip_idx=[6]
    )
    delta_mask = np.array([True, True, True, True, True, True, False], dtype=bool)
    H = 32

    per_task_rows = []
    for suite in ["libero_spatial", "libero_object", "libero_goal", "libero_10"]:
        ds_dir = DATA_ROOT / suite
        t_tbl = pq.read_table(ds_dir / "meta/tasks.parquet").to_pydict()
        idx_to_desc = {int(i): str(d) for i, d in zip(t_tbl["task_index"], t_tbl["task"])}

        # Collect episodes per task_index
        task_episodes: dict[int, list[np.ndarray]] = defaultdict(list)
        for pf in sorted((ds_dir / "data").glob("chunk-*/file-*.parquet")):
            tbl = pq.read_table(pf, columns=["action", "episode_index", "task_index"])
            actions = np.stack(tbl["action"].to_numpy(zero_copy_only=False)).astype(np.float32)
            ep_ids = tbl["episode_index"].to_numpy(zero_copy_only=False)
            t_ids = tbl["task_index"].to_numpy(zero_copy_only=False)
            split_pts = np.flatnonzero(np.diff(ep_ids) != 0) + 1
            for a_ep, t_ep in zip(np.split(actions, split_pts), np.split(t_ids, split_pts)):
                if len(a_ep) > 0:
                    task_episodes[int(t_ep[0])].append(a_ep)

        for tidx, eps in sorted(task_episodes.items()):
            desc = idx_to_desc[tidx]
            ev = eval_map.get((suite, normalize_desc(desc)))
            if ev is None:
                print(f"WARNING: could not match {suite} task {tidx}: {desc}")
                continue

            ep_lens = [len(e) for e in eps]
            # Count gripper transitions per episode (sign changes on dim 6)
            grip_switches = []
            chunks = []
            for e in eps:
                g = (e[:, 6] > 0.5).astype(np.int32)
                grip_switches.append(int(np.sum(np.diff(g) != 0)))
                pad_tail = np.repeat(e[-1:], H - 1, axis=0)
                pad_tail[:, delta_mask] = 0.0
                ep_pad = np.concatenate([e, pad_tail], axis=0)
                win = np.lib.stride_tricks.sliding_window_view(ep_pad, H, axis=0)
                win = np.transpose(win, (0, 2, 1))[::2].copy()  # stride 2 for speed, exact stats
                chunks.append(win)

            raw = torch.from_numpy(np.concatenate(chunks, axis=0))
            norm = normalizer.forward(raw)  # [N, 32, 7]
            a_cont = norm[..., :6]
            f_c, a_lp_full, delta_fine_full = decomposer.decompose(norm)
            a_lp = a_lp_full[..., :6]  # [N, 32, 6]
            resid = delta_fine_full[..., :6]  # [N, 32, 6]

            # Spectral energy capture rho(m=2)
            tot_e = (a_cont ** 2).sum(dim=(1, 2)).clamp_min(1e-8)
            lp_e = (a_lp ** 2).sum(dim=(1, 2))
            rho_total = float((lp_e.sum() / tot_e.sum()).item())

            trans_tot = (a_cont[..., :3] ** 2).sum().clamp_min(1e-8)
            trans_lp = (a_lp[..., :3] ** 2).sum()
            rho_trans = float((trans_lp / trans_tot).item())

            rot_tot = (a_cont[..., 3:6] ** 2).sum().clamp_min(1e-8)
            rot_lp = (a_lp[..., 3:6] ** 2).sum()
            rho_rot = float((rot_lp / rot_tot).item())

            # First-10-step (executed!) residual RMSE (since replan_steps=10!)
            exec_resid_rmse = float(torch.sqrt((resid[:, :10, :] ** 2).mean()).item())
            full_resid_rmse = float(torch.sqrt((resid ** 2).mean()).item())
            rot_resid_rmse = float(torch.sqrt((resid[:, :10, 3:6] ** 2).mean()).item())
            # Action jerk / roughness (second difference on executed steps)
            d1 = a_cont[:, 1:11, :] - a_cont[:, :10, :]
            action_roughness = float(torch.sqrt((d1 ** 2).mean()).item())
            # Fraction of chunks that contain a gripper flip inside the first 10 executed steps!
            g_win = raw[:, :10, 6].numpy()
            g_flip_chunk_frac = float((np.ptp(g_win, axis=1) > 0.5).mean())

            row = dict(ev)
            row.update({
                "num_demos": len(eps),
                "mean_ep_len": float(np.mean(ep_lens)),
                "max_ep_len": int(np.max(ep_lens)),
                "mean_grip_switches": float(np.mean(grip_switches)),
                "rho_m2_total": rho_total,
                "fine_energy_frac": 1.0 - rho_total,
                "rho_m2_trans": rho_trans,
                "rho_m2_rot": rho_rot,
                "rot_fine_energy_frac": 1.0 - rho_rot,
                "exec_resid_rmse": exec_resid_rmse,
                "full_resid_rmse": full_resid_rmse,
                "rot_resid_rmse": rot_resid_rmse,
                "action_roughness": action_roughness,
                "g_flip_chunk_frac": g_flip_chunk_frac,
            })
            per_task_rows.append(row)

    per_task_rows.sort(key=lambda r: -r["error_rate"])
    return per_task_rows


def plot_spectral_correlations(rows: list[dict]) -> dict:
    err = np.array([r["error_rate"] for r in rows])
    suite_colors = {
        "libero_spatial": "#1f77b4",
        "libero_object": "#2ca02c",
        "libero_goal": "#ff7f0e",
        "libero_10": "#d62728",
    }
    colors = [suite_colors[r["suite"]] for r in rows]

    features = [
        ("mean_ep_len", "Mean Demo Length (steps)\n[Long-Horizon / Multi-Stage]"),
        ("mean_grip_switches", "Mean Gripper Switches / Episode\n[Contact & Stage Transitions]"),
        ("fine_energy_frac", "Stage-2 High-Freq Energy (1 - ρ(m=2))\n[DCT Residual Fraction]"),
        ("rot_fine_energy_frac", "Rotation High-Freq Energy (1 - ρ_rot)\n[Wrist Orientation Precision]"),
        ("exec_resid_rmse", "Stage-2 Residual RMSE (First 10 Exec Steps)\n[Fine Correction Burden]"),
        ("num_demos", "Training Demonstrations Count\n[Data Support]"),
    ]

    corr_summary = {}
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    fig.suptitle(
        "Architectural Diagnostic: Correlating 40-Task LIBERO Error Rate with Kinematic & Spectral Properties",
        fontsize=13.5,
        fontweight="bold",
    )

    for ax, (fkey, label) in zip(axes.flat, features):
        x = np.array([r[fkey] for r in rows])
        pr, pp = stats.pearsonr(x, err)
        sr, sp = stats.spearmanr(x, err)
        corr_summary[fkey] = {
            "pearson_r": float(pr),
            "pearson_p": float(pp),
            "spearman_rho": float(sr),
            "spearman_p": float(sp),
        }

        ax.scatter(x, err, c=colors, s=55, alpha=0.88, edgecolors="k", linewidths=0.5)
        # Linear trendline
        if np.std(x) > 1e-9:
            slope, intercept = np.polyfit(x, err, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, slope * xs + intercept, "k--", alpha=0.5, lw=1.3)
        # Annotate top-5 highest-error tasks
        for r in rows[:5]:
            ax.annotate(
                r["task_key"].replace("libero_", ""),
                (r[fkey], r["error_rate"]),
                fontsize=7.5,
                xytext=(4, 2),
                textcoords="offset points",
            )
        ax.set_xlabel(label, fontsize=9)
        ax.set_ylabel("Error Rate (%)")
        sig = "**" if sp < 0.01 else ("*" if sp < 0.05 else "n.s.")
        ax.set_title(f"Spearman ρ={sr:+.2f} (p={sp:.3f}, {sig}) | Pearson r={pr:+.2f}", fontsize=9.5)

    # Legend on first axis
    for sname, col in suite_colors.items():
        axes[0, 0].scatter([], [], c=col, label=sname, s=45, edgecolors="k", linewidths=0.5)
    axes[0, 0].legend(loc="upper left", fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "fig5_spectral_error_correlation.png")
    plt.close(fig)
    return corr_summary


def main() -> None:
    print("1. Re-plotting clean training & validation curves...")
    series = parse_wandb_offline(WANDB_FILE)
    milestones = plot_clean_training_curves(series)
    with (OUT_DIR / "train_milestones.json").open("w") as f:
        json.dump(milestones, f, indent=2)
    print("Training milestones:")
    for k, m in milestones.items():
        print(f"  {k}: 2k={m['at_2k']}, 10k={m['at_10k']}, 16k={m['at_16k']}, 18k={m['at_18k']}, 20k={m['at_20k']} (min={m['min_val']}@{m['min_step']})")

    print("\n2. Computing 40-task spectral & kinematic metrics...")
    rows = compute_per_task_spectral_metrics()
    corr = plot_spectral_correlations(rows)
    with (OUT_DIR / "per_task_spectral_analysis.json").open("w") as f:
        json.dump({"correlations": corr, "tasks": rows}, f, indent=2)

    print("\nCorrelations with 40-Task Error Rate:")
    for k, c in corr.items():
        print(f"  {k:24s}: Spearman rho={c['spearman_rho']:+.3f} (p={c['spearman_p']:.4f}) | Pearson r={c['pearson_r']:+.3f} (p={c['pearson_p']:.4f})")

    print("\nTop 10 failing tasks vs Bottom 10 (0% error) averages:")
    top10 = rows[:10]
    bot = [r for r in rows if r["error_rate"] == 0.0]
    for metric in ["num_demos", "mean_ep_len", "mean_grip_switches", "fine_energy_frac", "rot_fine_energy_frac", "exec_resid_rmse", "g_flip_chunk_frac"]:
        m_top = np.mean([r[metric] for r in top10])
        m_bot = np.mean([r[metric] for r in bot])
        print(f"  {metric:22s}: Top-10 Failing={m_top:.4f} vs Zero-Error({len(bot)} tasks)={m_bot:.4f} (ratio={m_top/max(m_bot,1e-9):.2f}x)")


if __name__ == "__main__":
    main()
