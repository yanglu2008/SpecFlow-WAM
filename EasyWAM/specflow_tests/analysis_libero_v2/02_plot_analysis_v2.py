#!/usr/bin/env python3
"""Generate publication-quality diagnostic figures for analysis_libero_v2."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OUT_DIR = Path("/home/ylu/world-model/SpecFlow-WAM/EasyWAM/specflow_tests/analysis_libero_v2")

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def plot_fig1(agg: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.05, 1.35]})

    # Left: Suite comparison
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "Overall"]
    labels = ["Spatial", "Object", "Goal", "LIBERO-10", "Overall"]
    official = [98.2, 98.0, 97.6, 96.8, 97.70]

    def get_rates(key):
        vals = [agg["suite_summary"][s][key]["rate"] for s in suites[:-1]]
        tot_s = sum(agg["suite_summary"][s][key]["successes"] for s in suites[:-1])
        tot_n = sum(agg["suite_summary"][s][key]["total"] for s in suites[:-1])
        vals.append(tot_s / tot_n * 100.0)
        return vals

    v1 = get_rates("v1")
    v2_no = get_rates("v2_notext")
    v2_s1 = get_rates("v2_s1text")

    x = np.arange(len(labels))
    w = 0.2
    b0 = ax1.bar(x - 1.5 * w, official, w, label="EasyWAM-MoT-Joint (Official)", color="#6b7280")
    b1 = ax1.bar(x - 0.5 * w, v1, w, label="SpecFlow v1 (M3b)", color="#2563eb")
    b2 = ax1.bar(x + 0.5 * w, v2_no, w, label="SpecFlow v2 (s1_text=False)", color="#ea580c")
    b3 = ax1.bar(x + 1.5 * w, v2_s1, w, label="SpecFlow v2 (s1_text=True)", color="#dc2626")

    for bars in (b0, b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(85, 102.5)
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_title("A. Suite-Level LIBERO Comparison (Wan2.2-5B)")
    ax1.legend(loc="lower left", fontsize=8)

    # Right: Per-task deltas (only tasks where |delta| >= 2%)
    changed = [r for r in agg["task_rows"] if abs(r["delta_v2no_v1"]) >= 2.0 or abs(r["delta_v2s1_v2no"]) >= 4.0]
    changed.sort(key=lambda r: r["delta_v2no_v1"])

    y = np.arange(len(changed))
    d_v2_v1 = [r["delta_v2no_v1"] for r in changed]
    d_s1_no = [r["delta_v2s1_v2no"] for r in changed]
    names = [r["task_tag"] for r in changed]

    colors = ["#dc2626" if v < 0 else "#16a34a" for v in d_v2_v1]
    ax2.barh(y - 0.18, d_v2_v1, height=0.35, color=colors, alpha=0.9, label="v2 (no_text) − v1")
    ax2.barh(y + 0.18, d_s1_no, height=0.35, color="#7c3aed", alpha=0.75, label="v2 (s1_text) − v2 (no_text)")
    ax2.axvline(0, color="black", lw=0.9)
    for yi, dv in enumerate(d_v2_v1):
        ha = "right" if dv < 0 else "left"
        off = -0.4 if dv < 0 else 0.4
        ax2.text(dv + off, yi - 0.18, f"{dv:+.0f}%", va="center", ha=ha, fontsize=8, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=8.5)
    ax2.set_xlim(-23, 14)
    ax2.set_xlabel("Success Rate Change (%)")
    ax2.set_title("B. Per-Task Shift: 18/19 Lost Episodes Come From 10_4 & 10_6")
    ax2.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig1_v1_vs_v2_suite_and_task_delta.png")
    plt.close(fig)


def plot_fig2(agg: dict, probe: dict):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8))
    ax1, ax2, ax3, ax4 = axes.flat

    c1, c2 = agg["curves"]["v1"], agg["curves"]["v2"]
    s1 = [p["step"] for p in c1["train"]]
    s2 = [p["step"] for p in c2["train"]]

    # (a) Video loss
    ax1.plot(s1, [p["loss_video"] for p in c1["train"]], label="v1 (M3b)", color="#2563eb", lw=1.8)
    ax1.plot(s2, [p["loss_video"] for p in c2["train"]], label="v2 (GripIn+TextDrop+BridgeProp)", color="#ea580c", lw=1.8)
    ax1.set_title("A. Training Video Loss (v2 stays +5.5% higher!)")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("train/loss_video_avg")
    ax1.legend()

    # (b) Action loss
    ax2.plot(s1, [p["loss_action"] for p in c1["train"]], label="v1 (M3b)", color="#2563eb", lw=1.8)
    ax2.plot(s2, [p["loss_action"] for p in c2["train"]], label="v2 (GripIn+TextDrop+BridgeProp)", color="#ea580c", lw=1.8)
    ax2.set_title("B. Training Total Action Loss (Coarse + Fine)")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("train/loss_action_avg")
    ax2.legend()

    # (c) Open-loop Val Action L1 (paradox!)
    vs1 = [p["step"] for p in c1["val"]]
    vs2 = [p["step"] for p in c2["val"]]
    ax3.plot(vs1, [p["action_l1"] for p in c1["val"]], "-o", ms=3.5, label="v1 eval/action_l1 (final 0.0165)", color="#2563eb")
    ax3.plot(vs2, [p["action_l1"] for p in c2["val"]], "-s", ms=3.5, label="v2 eval/action_l1 (final 0.0139)", color="#ea580c")
    ax3.set_title("C. Open-Loop Validation Action L1 (Better Open-Loop, Worse Closed-Loop!)")
    ax3.set_xlabel("Step")
    ax3.set_ylabel("eval/action_l1")
    ax3.legend()

    # (d) Live train-mode sub-loss breakdown on identical 71-sample stratified set
    keys = ["loss_video", "loss_coarse", "loss_fine", "loss_fine_tf", "loss_fine_pert", "loss_fine_pred"]
    klabels = ["Video", "Coarse\n(Stage 1)", "Fine\n(Total)", "Fine\n(TF 20%)", "Fine\n(Pert 30%)", "Fine\n(Pred 50%)"]
    l1 = [probe["v1"]["loss_summary"].get(k, 0.0) for k in keys]
    l2 = [probe["v2_notext"]["loss_summary"].get(k, 0.0) for k in keys]
    x = np.arange(len(keys))
    w = 0.35
    b1 = ax4.bar(x - w / 2, l1, w, label="v1", color="#2563eb")
    b2 = ax4.bar(x + w / 2, l2, w, label="v2", color="#ea580c")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax4.set_xticks(x)
    ax4.set_xticklabels(klabels, fontsize=8.5)
    ax4.set_ylabel("Batch Flow-Matching Loss (step 20k)")
    ax4.set_title("D. Sub-Loss Audit on Identical Batches (M3b 3-Strategy Loss)")
    ax4.legend()

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig2_training_dynamics_v1_vs_v2.png")
    plt.close(fig)


def plot_fig3(agg: dict, probe: dict):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    ax1, ax2, ax3, ax4 = axes.flat

    variants = [("v1", "v1", "#2563eb"), ("v2_notext", "v2 (s1_text=F)", "#ea580c"), ("v2_s1text", "v2 (s1_text=T)", "#dc2626")]

    # (a) 6-DoF L1 Pred vs Oracle across groups
    groups = [("ALL", lambda r: True), ("Regressed\n(10_4,10_6,sp1)", lambda r: r["group"] == "regressed"), ("Improved\n(g3,10_8,10_2)", lambda r: r["group"] == "improved"), ("Near-Static\nChunks", lambda r: r["bucket"] == "near_static")]
    x = np.arange(len(groups))
    w = 0.25
    for idx, (vk, vl, col) in enumerate(variants):
        recs = probe[vk]["records"]
        pred_vals = [np.mean([r["pred"]["l1_6d"] for r in recs if fn(r)]) for _, fn in groups]
        ora_vals = [np.mean([r["oracle"]["l1_6d"] for r in recs if fn(r)]) for _, fn in groups]
        pos = x + (idx - 1) * w
        ax1.bar(pos, pred_vals, w, label=f"{vl} (Pred)", color=col, alpha=0.9)
        ax1.bar(pos, ora_vals, w, color="none", edgecolor="black", hatch="//", lw=0.8)
        for p, pv in zip(pos, pred_vals):
            ax1.text(p, pv + 0.0005, f"{pv:.3f}", ha="center", va="bottom", fontsize=7)
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=8.5)
    ax1.set_ylim(0, 0.0295)
    ax1.set_ylabel("First-10-Step 6-DoF Action L1")
    ax1.set_title("A. 6-DoF Action L1: Pred (solid) vs Oracle Coarse (hatched)")
    ax1.legend(loc="upper center", ncol=3, fontsize=7.5)

    # (b) Gripper Binary Error by Bucket (Pred vs Oracle)
    buckets = [("All", lambda r: True), ("Transition", lambda r: r["bucket"] == "trans"), ("Near-Static", lambda r: r["bucket"] == "near_static"), ("Active", lambda r: r["bucket"] == "active")]
    x = np.arange(len(buckets))
    for idx, (vk, vl, col) in enumerate(variants):
        recs = probe[vk]["records"]
        pg = [np.mean([r["pred"]["grip_err"] for r in recs if fn(r)]) * 100 for _, fn in buckets]
        og = [np.mean([r["oracle"]["grip_err"] for r in recs if fn(r)]) * 100 for _, fn in buckets]
        pos = x + (idx - 1) * w
        ax2.bar(pos, pg, w, label=f"{vl} (Pred)", color=col, alpha=0.9)
        ax2.bar(pos, og, w, color="none", edgecolor="black", hatch="//", lw=0.8)
        for p, pv in zip(pos, pg):
            ax2.text(p, pv + 0.15, f"{pv:.1f}%", ha="center", va="bottom", fontsize=7)
    ax2.set_xticks(x)
    ax2.set_xticklabels([b[0] for b in buckets], fontsize=8.5)
    ax2.set_ylabel("First-10-Step Gripper Binary Error (%)")
    ax2.set_title("B. Gripper Binary Error: Pred (solid) vs Oracle Coarse (hatched)")
    ax2.legend(fontsize=8)

    # (c) Mechanistic causal probes: Stage-1 fc_6d, Proprio Sensitivity, V0 Text-Leakage, BridgeProprio Delta
    mech_labels = ["Stage-1\nCoarse L1 (6D)", "Proprio +0.05\nAction Shift", "V0 Wrong-Text\nLeak into S2", "Speed Ratio\n(Near-Static)"]
    x = np.arange(len(mech_labels))
    for idx, (vk, vl, col) in enumerate(variants):
        recs = probe[vk]["records"]
        ns = [r for r in recs if r["bucket"] == "near_static"]
        vals = [
            np.mean([r["fc_l1_6d"] for r in recs]) * 0.1,  # scaled x0.1 to fit cleanly? Better: plot raw with clear annotations!
            np.mean([r["prop_pert_shift_6d"] for r in recs]),
            np.mean([r["v0_text_leak_shift_6d"] for r in recs]),
            np.mean([r["pred"]["pred_speed"] for r in ns]) / max(np.mean([r["pred"]["gt_speed"] for r in ns]), 1e-6) * 0.05,
        ]
        # Actually plot raw values cleanly in a 3-metric bar (same units: L1 shift!)
    ax3.clear()
    m3_labels = ["Pred 6D L1\n(Regressed)", "Proprio +0.05\nShift (6D)", "V0 Wrong-Text\nLeak to S2 (6D)", "BridgeProp Off\nDelta (v2 only)"]
    x3 = np.arange(len(m3_labels))
    for idx, (vk, vl, col) in enumerate(variants):
        recs = probe[vk]["records"]
        reg = [r for r in recs if r["group"] == "regressed"]
        v_list = [
            np.mean([r["pred"]["l1_6d"] for r in reg]),
            np.mean([r["prop_pert_shift_6d"] for r in recs]),
            np.mean([r["v0_text_leak_shift_6d"] for r in recs]),
            np.mean([r.get("bridge_prop_delta_6d", 0.0) for r in recs]),
        ]
        pos = x3 + (idx - 1) * w
        ax3.bar(pos, v_list, w, label=vl, color=col, alpha=0.9)
        for p, pv in zip(pos, v_list):
            if pv > 0:
                ax3.text(p, pv + 0.0005, f"{pv:.4f}", ha="center", va="bottom", fontsize=7)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(m3_labels, fontsize=8.2)
    ax3.set_ylabel("6-DoF Action L1 / Perturbation Shift")
    ax3.set_title("C. Mechanistic Probes: Proprio Sensitivity & V0_kv Text Leakage")
    ax3.legend(fontsize=8)

    # (d) Spectral Perturbation Amplification (sigma_pert=0.25 -> residual shift in units of fine_std)
    spa = agg["spectral_pert_amplification"]
    dims = ["dx", "dy", "dz", "dRx", "dRy", "dRz", "Gripper\n(dim 6)"]
    k0 = np.array(spa["v2_k0_ratio_7d"])
    k1 = np.array(spa["v2_k1_max_ratio_7d"])
    rms = np.sqrt(k0 ** 2 + 0.5 * k1 ** 2)
    x4 = np.arange(len(dims))
    ax4.bar(x4 - 0.18, k0, 0.35, label="k=0 DC pert shift / fine_std", color="#0284c7")
    ax4.bar(x4 + 0.18, rms, 0.35, label="Total (k=0,1) RMS shift / fine_std", color="#f59e0b")
    ax4.axhline(0.5, color="#dc2626", ls="--", lw=1.0, label="0.5σ residual noise threshold")
    for xi, rv in enumerate(rms):
        ax4.text(xi + 0.18, rv + 0.02, f"{rv:.2f}σ", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax4.set_xticks(x4)
    ax4.set_xticklabels(dims, fontsize=8.5)
    ax4.set_ylabel("Injected Target Shift in Stage-2 (× fine_std)")
    ax4.set_title("D. M3b Perturbation (σ_pert=0.25) Amplification in 7D GripIn")
    ax4.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig3_causal_probe_v1_vs_v2.png")
    plt.close(fig)


def plot_fig4(agg: dict):
    fig = plt.figure(figsize=(14, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15])

    # Top-left: Tail-freeze (>=200f & >=100f) rate on libero_10
    ax1 = fig.add_subplot(gs[0, 0])
    keys = ["v1", "v2_notext", "v2_s1text"]
    klab = ["v1\n(33 fails)", "v2 no_text\n(47 fails)", "v2 s1_text\n(52 fails)"]
    f100, f200 = [], []
    for k in keys:
        vids = agg["video_audit"][k]["libero_10"]
        n = max(len(vids), 1)
        f100.append(sum(1 for v in vids if v["frozen_tail_frames"] >= 100) / n * 100)
        f200.append(sum(1 for v in vids if v["frozen_tail_frames"] >= 200) / n * 100)
    x = np.arange(3)
    ax1.bar(x - 0.18, f100, 0.35, label="Tail-Frozen ≥ 100 frames", color="#f59e0b")
    ax1.bar(x + 0.18, f200, 0.35, label="Tail-Frozen ≥ 200 frames", color="#dc2626")
    for xi, (a, b) in enumerate(zip(f100, f200)):
        ax1.text(xi - 0.18, a + 0.4, f"{a:.1f}%", ha="center", va="bottom", fontsize=8)
        ax1.text(xi + 0.18, b + 0.4, f"{b:.1f}%", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(klab)
    ax1.set_ylabel("% of LIBERO-10 Failures")
    ax1.set_title("A. LIBERO-10 Severe Tail-Freeze Jumps 5× in v2 (3% → 15%)")
    ax1.legend(fontsize=8)

    # Top-right: Episode failure overlap (proving s1_text=True shares the SAME v2 failures!)
    ax2 = fig.add_subplot(gs[0, 1])
    focus = [r for r in agg["task_rows"] if r["task_tag"] in ("10_4", "10_6", "goal_2", "spatial_4", "goal_3", "10_8")]
    xf = np.arange(len(focus))
    ov_s1 = [r["overlap_v2no_v2s1"] / max(r["v2_notext_fails"], 1) * 100 for r in focus]
    ov_v1 = [r["overlap_v1_v2no"] / max(r["v2_notext_fails"], 1) * 100 for r in focus]
    ax2.bar(xf - 0.18, ov_s1, 0.35, label="Shared with v2 (s1_text=T)", color="#7c3aed")
    ax2.bar(xf + 0.18, ov_v1, 0.35, label="Shared with v1", color="#2563eb")
    for xi, (a, b) in enumerate(zip(ov_s1, ov_v1)):
        ax2.text(xi - 0.18, a + 1.5, f"{a:.0f}%", ha="center", va="bottom", fontsize=8)
        ax2.text(xi + 0.18, b + 1.5, f"{b:.0f}%", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(xf)
    ax2.set_xticklabels([r["task_tag"] for r in focus])
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("% of v2 (no_text) Failures")
    ax2.set_title("B. Failure Episode Overlap: v2 Regressions Are Weight-Level, Not Infer Toggle")
    ax2.legend(fontsize=8)

    # Bottom: Representative contact sheets for 10_4 and 10_6
    cs_dir = OUT_DIR / "contact_sheets"
    for col_i, (fname, title) in enumerate([
        ("libero_10_task4_trial0.png", "C. 10_4 Fail: Both Mugs on Plates → Freezes 300+ Frames Slightly Off-Center"),
        ("libero_10_task6_trial16.png", "D. 10_6 Fail: White Mug Placed → Pudding Placed Near Edge → Freezes 350+ Frames"),
    ]):
        ax = fig.add_subplot(gs[1, col_i])
        p = cs_dir / fname
        if p.exists():
            ax.imshow(Image.open(p))
        ax.axis("off")
        ax.set_title(title, fontsize=9.5)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig4_failure_forensics_task4_task6.png")
    plt.close(fig)


def main():
    agg = json.loads((OUT_DIR / "v1_vs_v2_aggregate.json").read_text())
    probe = json.loads((OUT_DIR / "causal_probe_v1_vs_v2.json").read_text())
    plot_fig1(agg, )
    plot_fig2(agg, probe)
    plot_fig3(agg, probe)
    plot_fig4(agg)
    print("Generated all 4 figures in", OUT_DIR)


if __name__ == "__main__":
    main()
