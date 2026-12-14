#!/usr/bin/env python3
"""Generate 4 publication-grade diagnostic figures for SpecFlow-WAM v3 (3-Expert) LIBERO analysis."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OUT_DIR = Path("/home/ylu/world-model/SpecFlow-WAM/EasyWAM/specflow_tests/analysis_libero_v3")
AGG = json.loads((OUT_DIR / "v1_v2_v3_aggregate.json").read_text())
PROBE = json.loads((OUT_DIR / "causal_probe_v1_vs_v3.json").read_text())

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
})

C_V1 = "#2563EB"   # Blue
C_V2 = "#D97706"   # Amber
C_V3 = "#DC2626"   # Red
C_V3O = "#059669"  # Emerald (Oracle)
C_GRAY = "#6B7280"


def plot_fig1():
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))

    # Panel A: Suite Success Rates
    ax = axes[0, 0]
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "overall"]
    labels = ["Spatial", "Object", "Goal", "LIBERO-10", "Overall"]
    x = np.arange(len(suites))
    w = 0.26
    v1_r = [AGG["suite_summary"]["v1"][s]["rate"] for s in suites]
    v2_r = [AGG["suite_summary"]["v2_notext"][s]["rate"] for s in suites]
    v3_r = [AGG["suite_summary"]["v3_3expert"][s]["rate"] for s in suites]

    b1 = ax.bar(x - w, v1_r, w, label="v1 (Shared, 6D, seq, M3b)", color=C_V1, alpha=0.9)
    b2 = ax.bar(x, v2_r, w, label="v2 (Shared, 7D, TextDrop)", color=C_V2, alpha=0.9)
    b3 = ax.bar(x + w, v3_r, w, label="v3 (3-Expert, 7D, ctx, gentle M3b)", color=C_V3, alpha=0.9)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(86, 102.5)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("A. Standard LIBERO Success Rate (v1 vs v2 vs v3)")
    ax.legend(fontsize=8.5, loc="lower left")

    # Panel B: Top Regressed & Improved Tasks (v3 - v1)
    ax = axes[0, 1]
    rows = sorted(AGG["task_rows"], key=lambda r: r["delta_v3_v1"])
    sel = rows[:7] + rows[-5:]
    tlabels = [r["task_key"].replace("libero_", "") for r in sel]
    deltas = [r["delta_v3_v1"] for r in sel]
    colors = [C_V3 if d < 0 else C_V3O for d in deltas]
    y = np.arange(len(sel))
    ax.barh(y, deltas, color=colors, alpha=0.88)
    ax.axvline(0, color="black", lw=0.9)
    for i, r in enumerate(sel):
        d = r["delta_v3_v1"]
        txt = f"{d:+.0f}% ({r['v1_rate']:.0f}→{r['v3_3expert_rate']:.0f})"
        ax.text(d + (0.4 if d >= 0 else -0.4), i, txt, va="center", ha="left" if d >= 0 else "right", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(tlabels)
    ax.set_xlim(-24, 21)
    ax.set_xlabel("Success Rate Delta: v3 − v1 (%)")
    ax.set_title("B. Largest Per-Task Regressions & Gains (v3 vs v1)")

    # Panel C: The Val-Loss vs Inference-Action-L2 Paradox
    ax = axes[1, 0]
    for name, col, ls, lbl in [
        ("v1", C_V1, "-", "v1 action_l2"),
        ("v2", C_V2, "--", "v2 action_l2"),
        ("v3", C_V3, "-", "v3 action_l2 (2.08x worse @13k-20k!)"),
    ]:
        ev = [p for p in AGG["curves"][name]["eval"] if p["step"] >= 8000]
        ax.plot([p["step"] / 1000 for p in ev], [p["action_l2"] for p in ev],
                marker="o", ms=4, lw=2.0, ls=ls, color=col, label=lbl)
    ax.set_xlabel("Training Step (k)")
    ax.set_ylabel("Eval Rollout Action L2 (lower = better)")
    ax.set_title("C. Training-Eval Paradox: Lower val_loss, 2.08x Worse Action L2")
    ax.legend(fontsize=8.5, loc="upper right")
    # Inset text summarizing val_loss & psnr
    ax.text(
        0.03, 0.06,
        "Mean @ step 13k–20k:\n"
        "  v1: val_loss=0.435 | PSNR=27.54 | L2=0.00264\n"
        "  v2: val_loss=0.480 | PSNR=27.43 | L2=0.00422\n"
        "  v3: val_loss=0.407 | PSNR=27.53 | L2=0.00549",
        transform=ax.transAxes, fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor=C_V3, alpha=0.92),
    )

    # Panel D: Gradient Norm & 72% Clipping Starvation
    ax = axes[1, 1]
    for name, col, lbl in [
        ("v1", C_V1, "v1 (clipped 11.0%, mean=0.82)"),
        ("v2", C_V2, "v2 (clipped 13.5%, mean=0.84)"),
        ("v3", C_V3, "v3 (clipped 72.0%!, mean=1.66)"),
    ]:
        tr = AGG["curves"][name]["train"]
        ax.plot([p["step"] / 1000 for p in tr], [p["grad_norm"] for p in tr],
                lw=1.8, color=col, alpha=0.9, label=lbl)
    ax.axhline(1.0, color="black", ls="--", lw=1.4, label="max_grad_norm = 1.0 clip threshold")
    ax.axvspan(0, 14.4, color=C_V3, alpha=0.07)
    ax.text(7.2, 3.15, "v3 continuously clipped\nfor first 14.4k steps (72%!)", ha="center", color=C_V3, fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Training Step (k)")
    ax.set_ylabel("Pre-Clip Global Grad Norm")
    ax.set_ylim(0, 3.8)
    ax.set_title("D. Global Grad Norm: 72% Gradient-Clipping Starvation in v3")
    ax.legend(fontsize=8.5, loc="upper right")

    fig.suptitle("SpecFlow-WAM v3 (3-Expert) LIBERO Forensic Overview", fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out = OUT_DIR / "fig1_eval_and_training_paradox.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Saved", out)


def plot_fig2():
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))

    # Panel A: Oracle vs Actual Pred Chasm across buckets
    ax = axes[0, 0]
    buckets = [
        ("ALL (n=60)", lambda r: True),
        ("Regressed", lambda r: r["group"] == "regressed"),
        ("trans", lambda r: r["bucket"] == "trans"),
        ("near_static", lambda r: r["bucket"] == "near_static"),
        ("active", lambda r: r["bucket"] == "active"),
    ]
    x = np.arange(len(buckets))
    w = 0.2
    v1_o, v1_p, v3_o, v3_p = [], [], [], []
    for _, fn in buckets:
        s1 = [r for r in PROBE["v1"]["records"] if fn(r)]
        s3 = [r for r in PROBE["v3_3expert"]["records"] if fn(r)]
        v1_o.append(np.mean([r["oracle_32"]["l2_all"] for r in s1]) * 1000)
        v1_p.append(np.mean([r["pred_32"]["l2_all"] for r in s1]) * 1000)
        v3_o.append(np.mean([r["oracle_32"]["l2_all"] for r in s3]) * 1000)
        v3_p.append(np.mean([r["pred_32"]["l2_all"] for r in s3]) * 1000)

    ax.bar(x - 1.5 * w, v1_o, w, label="v1 Oracle Coarse", color="#93C5FD")
    ax.bar(x - 0.5 * w, v1_p, w, label="v1 Pred Coarse (1.5x)", color=C_V1)
    ax.bar(x + 0.5 * w, v3_o, w, label="v3 Oracle Coarse (2.9x BETTER!)", color=C_V3O)
    ax.bar(x + 1.5 * w, v3_p, w, label="v3 Pred Coarse (13.5x COLLAPSE!)", color=C_V3)
    for i in range(len(buckets)):
        ax.text(x[i] + 0.5 * w, v3_o[i] + 0.4, f"{v3_o[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color=C_V3O, fontweight="bold")
        ax.text(x[i] + 1.5 * w, v3_p[i] + 0.4, f"{v3_p[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color=C_V3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in buckets])
    ax.set_ylim(0, 38)
    ax.set_ylabel("Action L2 (×10⁻³, H=32)")
    ax.set_title("A. The 13.5x Oracle-vs-Pred Chasm (3-Expert Wins Oracle, Crashes on Pred)")
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: Exposure Bias Perturbation Stress Curve
    ax = axes[0, 1]
    sigs = ["0.00", "0.12", "0.25", "0.50"]
    sx = [float(s) for s in sigs]
    v1_l2 = [PROBE["v1"]["pert_curve"][s]["l2_all_32"] * 1000 for s in sigs]
    v3_l2 = [PROBE["v3_3expert"]["pert_curve"][s]["l2_all_32"] * 1000 for s in sigs]
    v1_ge = [PROBE["v1"]["pert_curve"][s]["grip_err_10"] * 100 for s in sigs]
    v3_ge = [PROBE["v3_3expert"]["pert_curve"][s]["grip_err_10"] * 100 for s in sigs]

    ax.plot(sx, v1_l2, marker="o", lw=2.3, color=C_V1, label="v1 L2 (×10⁻³): 2.1x growth")
    ax.plot(sx, v3_l2, marker="s", lw=2.3, color=C_V3, label="v3 L2 (×10⁻³): 17.8x EXPLOSION!")
    ax.set_xlabel("Injected Gaussian Coarse Perturbation σ (normalized DCT space)")
    ax.set_ylabel("Stage-2 Output Action L2 (×10⁻³, H=32)")
    ax2 = ax.twinx()
    ax2.plot(sx, v1_ge, marker="^", lw=1.6, ls="--", color="#1D4ED8", alpha=0.8, label="v1 Grip Err (%)")
    ax2.plot(sx, v3_ge, marker="v", lw=1.6, ls="--", color="#991B1B", alpha=0.8, label="v3 Grip Err (%)")
    ax2.set_ylabel("Stage-2 Gripper Binary Error (%, H=10)")
    ax2.grid(False)
    for xi, y1, y3 in zip(sx, v1_l2, v3_l2):
        ax.annotate(f"{y3:.1f}", (xi, y3), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=C_V3, fontweight="bold")
        ax.annotate(f"{y1:.1f}", (xi, y1), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color=C_V1)
    ax.set_title("B. Exposure-Bias Stress Test: Stage-2 Error vs Coarse Noise σ")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")

    # Panel C: Blind Pass-Through Scatter (v3 fc_l1_grip vs grip_l2_32)
    ax = axes[1, 0]
    r3 = PROBE["v3_3expert"]["records"]
    fg = np.array([r["fc_l1_grip"] for r in r3])
    gl2 = np.array([r["pred_32"]["grip_l2"] for r in r3])
    reg_mask = np.array([r["group"] == "regressed" for r in r3])
    ax.scatter(fg[~reg_mask], gl2[~reg_mask], c=C_V1, alpha=0.75, s=42, label="Improved / Ctrl tasks")
    ax.scatter(fg[reg_mask], gl2[reg_mask], c=C_V3, alpha=0.85, s=52, marker="D", label="Regressed tasks (10_4, 10_6, ...)")
    # Linear fit
    m, b = np.polyfit(fg, gl2, 1)
    xs = np.linspace(0, fg.max(), 50)
    ax.plot(xs, m * xs + b, color="black", ls="--", lw=1.4, label=f"Linear fit (Pearson r = {np.corrcoef(fg, gl2)[0,1]:.4f}!!)")
    for r in r3:
        if r["fc_l1_grip"] > 0.4:
            ax.annotate(r["tag"], (r["fc_l1_grip"], r["pred_32"]["grip_l2"]), textcoords="offset points", xytext=(4, 2), fontsize=7.5)
    ax.set_xlabel("Stage-1 Coarse Gripper Error |f_c_pred[6] − f_c_gt[6]| (σ)")
    ax.set_ylabel("Final Stage-2 Gripper L2 (H=32)")
    ax.set_title("C. Blind Pass-Through Proof: Stage-1 Gripper Error → Stage-2 Output (r=0.954)")
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel D: Training-Mode Batch Loss Breakdown (v1 vs v3)
    ax = axes[1, 1]
    lkeys = ["loss_video", "loss_coarse", "loss_fine_tf", "loss_fine_pert", "loss_fine_pred"]
    llbls = ["loss_video", "loss_coarse", "loss_fine_tf\n(clean GT)", "loss_fine_pert\n(Gaussian)", "loss_fine_pred\n(Stage-1 1-step)"]
    x = np.arange(len(lkeys))
    w = 0.34
    v1_ls = [PROBE["v1"]["loss_summary"][k] for k in lkeys]
    v3_ls = [PROBE["v3_3expert"]["loss_summary"][k] for k in lkeys]
    b1 = ax.bar(x - w / 2, v1_ls, w, label="v1 (p_tf=0.2, p_pred=0.5, σ=0.25)", color=C_V1)
    b3 = ax.bar(x + w / 2, v3_ls, w, label="v3 (p_tf=0.5, p_pred=0.2, σ=0.12)", color=C_V3)
    for bar in list(b1) + list(b3):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    ax.annotate("+87% TF→Pred\nExposure Gap!", xy=(4 + w / 2, v3_ls[4]), xytext=(2.8, 0.21),
                arrowprops=dict(arrowstyle="->", color=C_V3, lw=1.5), color=C_V3, fontweight="bold", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(llbls)
    ax.set_ylim(0, 0.24)
    ax.set_ylabel("Mean Batch Flow-Matching Loss")
    ax.set_title("D. Identical-Batch Loss Breakdown: Clean TF Wins, Pred Explodes")
    ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle("Root Cause #1: Gentle M3b (p_tf=0.5) + 7D GripIn Caused 13.5x Exposure-Bias Collapse", fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out = OUT_DIR / "fig2_exposure_bias_and_oracle_chasm.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Saved", out)


def plot_fig3():
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))

    # Panel A: Stage 1 fc_l1_6d regression across all 10 tasks + v3 fc_l1_grip
    ax = axes[0, 0]
    tags = ["10_6", "spatial_5", "10_4", "10_7", "goal_9", "goal_3", "10_8", "10_2", "10_0", "object_0"]
    x = np.arange(len(tags))
    w = 0.28
    fc1 = [np.mean([r["fc_l1_6d"] for r in PROBE["v1"]["records"] if r["tag"] == t]) for t in tags]
    fc3 = [np.mean([r["fc_l1_6d"] for r in PROBE["v3_3expert"]["records"] if r["tag"] == t]) for t in tags]
    fg3 = [np.mean([r["fc_l1_grip"] for r in PROBE["v3_3expert"]["records"] if r["tag"] == t]) for t in tags]
    ax.bar(x - w, fc1, w, label="v1 Stage-1 fc_6D (mean=0.089)", color=C_V1)
    ax.bar(x, fc3, w, label="v3 Stage-1 fc_6D (mean=0.109, +23%!)", color=C_V3)
    ax.bar(x + w, fg3, w, label="v3 Stage-1 fc_Grip (spikes on 10_4 & 10_6!)", color=C_V2)
    ax.set_xticks(x)
    ax.set_xticklabels(tags, rotation=25)
    ax.set_ylabel("Stage-1 Coarse L1 Error (normalized σ)")
    ax.set_title("A. Root Cause #2: Stage-1 Coarse Expert Regressed on 9/10 Tasks")
    ax.legend(fontsize=8, loc="upper right")

    # Panel B: state_position=context Cross-Attention Mass across layers
    ax = axes[0, 1]
    csd = PROBE["v3_3expert"]["ctx_state_diag"]["experts"]
    layers = [0, 5, 10, 15, 20, 25, 29]
    for ename, col, mk, lbl in [
        ("video", C_GRAY, "^", "Video Expert (mean=0.20%, 15x below uniform)"),
        ("coarse", C_V2, "o", "Coarse Expert (mean=1.04%, 3x below uniform)"),
        ("fine", C_V3, "s", "Fine Expert (mean=0.71%, <0.2% in 5/7 layers!)"),
    ]:
        vals = [csd[ename]["state_attn_mass_by_layer"][str(l)]["mean"] * 100 for l in layers]
        ax.plot(layers, vals, marker=mk, lw=2.0, color=col, label=lbl)
    ax.axhline(3.125, color="black", ls="--", lw=1.4, label="Uniform baseline (1 / 32 tokens = 3.125%)")
    ax.set_xlabel("DiT Layer Index")
    ax.set_ylabel("Softmax Cross-Attention Mass on state_token (%)")
    ax.set_title("B. Root Cause #3: state_position=context Starves Proprio Attention")
    ax.legend(fontsize=8, loc="upper right")

    # Panel C: Conditioning Sensitivity Shift (v1 vs v3)
    ax = axes[1, 0]
    r1 = PROBE["v1"]["records"]
    r3 = PROBE["v3_3expert"]["records"]
    b1 = PROBE["v1"]["bridge_ablation"]
    b3 = PROBE["v3_3expert"]["bridge_ablation"]

    metrics = [
        ("S1 Proprio\n(fc_6D)", np.mean([r["s1_prop_shuf_shift_fc6d"] for r in r1 if r["s1_prop_shuf_shift_fc6d"] is not None]),
         np.mean([r["s1_prop_shuf_shift_fc6d"] for r in r3 if r["s1_prop_shuf_shift_fc6d"] is not None])),
        ("S2 Proprio\n(6D shift)", np.mean([r["s2_prop_shuf_shift_6d"] for r in r1]),
         np.mean([r["s2_prop_shuf_shift_6d"] for r in r3])),
        ("S2 Text\n(6D shift)", np.mean([r["s2_txt_shuf_shift_6d"] for r in r1 if r["s2_txt_shuf_shift_6d"] is not None]),
         np.mean([r["s2_txt_shuf_shift_6d"] for r in r3 if r["s2_txt_shuf_shift_6d"] is not None])),
        ("Bridge KV_2\n(grip shift)", b1["roll_kv2_shift_grip"], b3["roll_kv2_shift_grip"]),
        ("Direct a_lp\n(grip shift)", b1["roll_alp_shift_grip"], b3["roll_alp_shift_grip"]),
    ]
    # Normalize as % change v3 vs v1 so all fit cleanly on one chart!
    labels = [m[0] for m in metrics]
    pct_chg = [(m[2] - m[1]) / max(m[1], 1e-6) * 100 for m in metrics]
    cols = [C_V3O if (i == 0) else (C_V3 if p < 0 or i == 4 else C_V1) for i, p in enumerate(pct_chg)]
    y = np.arange(len(metrics))
    ax.barh(y, pct_chg, color=cols, alpha=0.88)
    ax.axvline(0, color="black", lw=1.0)
    for i, (lbl, m1, m3) in enumerate(metrics):
        p = pct_chg[i]
        ax.text(p + (2.5 if p >= 0 else -2.5), i, f"{p:+.0f}% ({m1:.3f}→{m3:.3f})",
                va="center", ha="left" if p >= 0 else "right", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(-155, 115)
    ax.set_xlabel("Relative Sensitivity Change: v3 vs v1 (%)")
    ax.set_title("C. Stage-2 Stopped Reading Proprio/Text/KV_2, Relies Blindly on a_lp")

    # Panel D: Action L2 Decomposition (6D vs Gripper) + Tail Freeze
    ax = axes[1, 1]
    v1_6 = np.mean([r["pred_32"]["l2_6d"] for r in r1]) * 6 / 7 * 1000
    v1_g = np.mean([r["pred_32"]["grip_l2"] for r in r1]) / 7 * 1000
    v3_6 = np.mean([r["pred_32"]["l2_6d"] for r in r3]) * 6 / 7 * 1000
    v3_g = np.mean([r["pred_32"]["grip_l2"] for r in r3]) / 7 * 1000
    v3o_6 = np.mean([r["oracle_32"]["l2_6d"] for r in r3]) * 6 / 7 * 1000
    v3o_g = np.mean([r["oracle_32"]["grip_l2"] for r in r3]) / 7 * 1000

    cats = ["v1 Actual\n(L2=7.45)", "v3 Actual\n(L2=23.79)", "v3 Oracle\n(L2=1.76)"]
    p6 = [v1_6, v3_6, v3o_6]
    pg = [v1_g, v3_g, v3o_g]
    xc = np.arange(len(cats))
    ax.bar(xc, p6, 0.5, label="6D Pose contribution (dims 0..5)", color=C_V1)
    ax.bar(xc, pg, 0.5, bottom=p6, label="Gripper contribution (dim 6)", color=C_V3)
    for i in range(3):
        tot = p6[i] + pg[i]
        ax.text(i, tot + 0.5, f"Total={tot:.2f}\n(Grip {100*pg[i]/tot:.0f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 29)
    ax.set_ylabel("Weighted Contribution to Action L2 (×10⁻³, H=32)")
    ax.set_title("D. 90.1% of v3's Action L2 Blow-Up Comes from Dim-6 Gripper")
    ax.legend(fontsize=8.5, loc="upper right")

    fig.suptitle("Root Causes #2 & #3: Stage-1 Starvation, Context-State Dilution, and Gripper Dominance", fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out = OUT_DIR / "fig3_stage1_context_and_bridge_diagnostics.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Saved", out)


def plot_fig4():
    cs_dir = OUT_DIR / "contact_sheets"
    items = [
        ("libero_10_task6_fail1.png", "10_6 (90%→74%, -16%): Mug placed, then GRIPPER LOCKS on pudding box until timeout (29.2s)"),
        ("libero_spatial_task5_fail0.png", "spatial_5 (92%→80%, -12%): Bowl placed on plate, then GRIPPER HOOKS ON RIM / fails to release (16.7s)"),
        ("libero_10_task4_fail0.png", "10_4 (90%→80%, -10%): Smooth execution but SWAPPED LEFT/RIGHT PLATES (Stage-1/language error)"),
        ("libero_10_task7_fail0.png", "10_7 (98%→88%, -10%): Approaches soup can, then HOVERS WITH OPEN GRIPPER frozen until timeout (29.2s)"),
        ("libero_goal_task3_fail1.png", "goal_3 (80%→76%, -4%): Skips drawer completely, GRASPS WRONG OBJECT (cream cheese box) (16.7s)"),
    ]
    fig, axes = plt.subplots(len(items), 1, figsize=(15, 16.5))
    for ax, (fname, title) in zip(axes, items):
        img = Image.open(cs_dir / fname)
        ax.imshow(img)
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left", pad=4)
        ax.axis("off")
    fig.suptitle("Representative v3 (3-Expert) Failure Contact Sheets (8 Full-Episode Frames, Top: Early→Mid, Bottom: Mid→End)", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out = OUT_DIR / "fig4_failure_visual_gallery.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
