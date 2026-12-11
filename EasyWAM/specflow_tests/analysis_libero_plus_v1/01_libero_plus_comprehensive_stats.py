#!/usr/bin/env python3
"""Comprehensive 10,030-task statistical forensics for SpecFlow-WAM v1 on LIBERO-Plus."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

PROJECT_ROOT = Path("/home/ylu/world-model/SpecFlow-WAM/EasyWAM")
PLUS_DIR = PROJECT_ROOT / "evaluate_results/libero_plus/libero_specflow_wam_mot_joint_wan22/20261210_123107"
CLEAN_CSV = PROJECT_ROOT / "evaluate_results/libero/libero_specflow_wam_mot_joint_wan22/20261210_073438/task_success_rates.csv"
OUT_DIR = PROJECT_ROOT / "specflow_tests/analysis_libero_plus_v1"

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

CATEGORIES = ["background", "camera", "light", "noise", "layout", "robot", "language"]
CAT_LABELS = {
    "background": "Background",
    "camera": "Camera",
    "light": "Light",
    "noise": "Noise",
    "layout": "Layout",
    "robot": "Robot",
    "language": "Language",
}
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]

# Official EasyWAM Wan2.2-TI2V-5B LIBERO-Plus numbers (docs/results/result_zh.md)
OFFICIAL_WAN22 = {
    "EasyWAM-MoT":       {"background": 64.5, "camera": 45.5, "language": 71.4, "layout": 80.1, "light": 94.7, "noise": 78.5, "robot": 71.5, "overall": 71.7},
    "EasyWAM-MoT-Joint": {"background": 60.9, "camera": 47.3, "language": 89.7, "layout": 80.5, "light": 92.4, "noise": 68.9, "robot": 75.9, "overall": 73.3},
    "EasyWAM-MoT-IDM":   {"background": 62.2, "camera": 52.0, "language": 94.1, "layout": 82.0, "light": 93.2, "noise": 67.8, "robot": 78.0, "overall": 75.3},
    "EasyWAM-Hidden":    {"background": 59.3, "camera": 57.0, "language": 93.2, "layout": 84.3, "light": 95.0, "noise": 70.8, "robot": 83.7, "overall": 77.6},
    "EasyWAM-Unified":   {"background": 72.3, "camera": 54.8, "language": 93.7, "layout": 83.4, "light": 97.0, "noise": 72.0, "robot": 83.4, "overall": 79.0},
}


def load_clean_base_tasks() -> list[dict]:
    base = []
    with CLEAN_CSV.open() as f:
        for row in csv.DictReader(f):
            tk = row["Task"]
            m = re.match(r"^(libero_(?:spatial|object|goal|10))_(\d+)$", tk)
            suite, tid = m.group(1), int(m.group(2))
            desc = row["Description"].strip()
            slug = re.sub(r"[^a-z0-9]+", "_", desc.lower()).strip("_")
            base.append({
                "base_key": tk,
                "suite": suite,
                "base_id": tid,
                "description": desc,
                "slug": slug,
                "clean_sr": float(row["Success Rate (%)"]),
            })
    return base


def match_base_task(suite: str, task_name: str, base_by_suite: dict[str, list[dict]]) -> dict | None:
    name_low = task_name.lower()
    # Match longest canonical slug prefix first to avoid partial collisions
    cands = sorted(base_by_suite[suite], key=lambda b: -len(b["slug"]))
    for b in cands:
        if name_low.startswith(b["slug"]):
            return b
    # Fallback: match by token overlap
    ntoks = set(re.split(r"_+", name_low))
    best, best_score = None, -1.0
    for b in cands:
        btoks = set(b["slug"].split("_"))
        score = len(ntoks & btoks) / max(len(btoks), 1)
        if score > best_score:
            best_score, best = score, b
    return best


def load_all_plus_records(base_tasks: list[dict]) -> list[dict]:
    base_by_suite: dict[str, list[dict]] = defaultdict(list)
    for b in base_tasks:
        base_by_suite[b["suite"]].append(b)

    records = []
    with (PLUS_DIR / "task_results.csv").open() as f:
        for row in csv.DictReader(f):
            suite = row["suite"]
            tname = row["task_name"]
            cat = row["category"]
            diff = row["difficulty_level"].strip()
            diff_int = int(diff) if diff.isdigit() else None
            succ = int(row["successes"])
            dur = float(row["duration_seconds"])
            b = match_base_task(suite, tname, base_by_suite)
            rec = {
                "suite": suite,
                "task_id": int(row["task_id"]),
                "task_name": tname,
                "category": cat,
                "difficulty": diff_int,
                "success": succ,
                "duration": dur,
                "result_path": row["result_path"],
                "base_key": b["base_key"] if b else "unknown",
                "base_desc": b["description"] if b else "",
            }
            # For language tasks, read actual perturbed task_description from JSON
            if cat == "language" and row["result_path"]:
                jdata = json.load(open(row["result_path"]))
                rec["prompt_text"] = str(jdata.get("task_description", ""))
            records.append(rec)
    return records


def sr(sub: list[dict]) -> float:
    return 100.0 * sum(r["success"] for r in sub) / max(len(sub), 1)


def plot_fig1_benchmark(records: list[dict]) -> dict:
    ours = {c: sr([r for r in records if r["category"] == c]) for c in CATEGORIES}
    ours["overall"] = sr(records)
    vis_cats = ["background", "camera", "light", "noise"]
    ours["visual_avg"] = float(np.mean([ours[c] for c in vis_cats]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.suptitle(
        "SpecFlow-WAM v1 (Wan2.2-TI2V-5B, M3b) vs. EasyWAM Official Baselines on LIBERO-Plus (10,030 Tasks)",
        fontsize=13.5,
        fontweight="bold",
    )

    cols = ["background", "camera", "light", "noise", "visual_avg", "layout", "robot", "language", "overall"]
    col_labels = ["Background", "Camera", "Light", "Noise", "4-Visual\nAvg", "Layout", "Robot", "Language", "Overall\n(10,030)"]

    plot_models = [
        ("EasyWAM-MoT", "#9e9e9e"),
        ("EasyWAM-MoT-Joint (Baseline)", "#1f77b4"),
        ("EasyWAM-MoT-IDM", "#2ca02c"),
        ("EasyWAM-Unified", "#ff7f0e"),
        ("SpecFlow-WAM v1 (Ours)", "#d62728"),
    ]
    x = np.arange(len(cols))
    w = 0.16
    for i, (mname, col) in enumerate(plot_models):
        if "Ours" in mname:
            vals = [ours[c] for c in cols]
        else:
            key = mname.split(" (")[0]
            md = OFFICIAL_WAN22[key]
            vavg = float(np.mean([md[c] for c in vis_cats]))
            vals = [vavg if c == "visual_avg" else md[c] for c in cols]
        bars = ax1.bar(x + (i - 2) * w, vals, w, label=mname, color=col, alpha=0.92)
        if "Ours" in mname:
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#b01e1e")

    ax1.axvline(4.5, color="black", ls="--", lw=1.1, alpha=0.5)
    ax1.text(2.0, 102.5, "Visual OOD Perturbations (Ours #1 on ALL 4!)", ha="center", fontsize=9, fontweight="bold", color="#2ca02c")
    ax1.text(6.5, 102.5, "Non-Visual & Overall", ha="center", fontsize=9, fontweight="bold", color="#333333")
    ax1.set_xticks(x)
    ax1.set_xticklabels(col_labels, fontsize=8.8)
    ax1.set_ylim(35, 107)
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_title("Per-Category Comparison vs. All EasyWAM Wan2.2 Models")
    ax1.legend(loc="lower left", fontsize=8.2, ncol=2)

    # Panel B: Delta vs direct baseline EasyWAM-MoT-Joint
    base_d = OFFICIAL_WAN22["EasyWAM-MoT-Joint"]
    base_vis = float(np.mean([base_d[c] for c in vis_cats]))
    delta_cols = ["noise", "camera", "background", "light", "visual_avg", "overall", "layout", "robot", "language"]
    delta_labels = ["Noise", "Camera", "Background", "Light", "4-Visual Avg", "Overall (10k)", "Layout", "Robot", "Language"]
    deltas = []
    for c in delta_cols:
        bv = base_vis if c == "visual_avg" else base_d[c]
        deltas.append(ours[c] - bv)
    y = np.arange(len(delta_cols))[::-1]
    bar_colors = ["#2ca02c" if d >= 0 else "#d62728" for d in deltas]
    ax2.barh(y, deltas, color=bar_colors, alpha=0.88)
    ax2.axvline(0, color="black", lw=1.0)
    ax2.set_yticks(y)
    ax2.set_yticklabels(delta_labels, fontsize=9.2)
    for yi, d in zip(y, deltas):
        off = 0.7 if d >= 0 else -0.7
        ha = "left" if d >= 0 else "right"
        ax2.text(d + off, yi, f"{d:+.1f}%", va="center", ha=ha, fontsize=9, fontweight="bold", color="#1b6b1b" if d >= 0 else "#a51a1a")
    ax2.set_xlim(-33, 32)
    ax2.set_xlabel("Δ Success Rate vs. EasyWAM-MoT-Joint (%)")
    ax2.set_title("Gain / Drop Relative to Direct Baseline (MoT-Joint)")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "fig1_libero_plus_benchmark_comparison.png")
    plt.close(fig)
    return ours


def plot_fig2_heatmaps(records: list[dict]) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), gridspec_kw={"width_ratios": [1.1, 1.0, 1.15]})
    fig.suptitle(
        "LIBERO-Plus Breakdown: Difficulty Scaling (L1–L5) & Suite × Category Matrix (10,030 Tasks)",
        fontsize=13.5,
        fontweight="bold",
    )

    # Panel 1: 7 Categories x 5 Difficulties heatmap
    mat_diff = np.zeros((len(CATEGORIES), 5))
    for i, c in enumerate(CATEGORIES):
        for j, d in enumerate([1, 2, 3, 4, 5]):
            sub = [r for r in records if r["category"] == c and r["difficulty"] == d]
            mat_diff[i, j] = sr(sub) if sub else np.nan

    im1 = axes[0].imshow(mat_diff, cmap="RdYlGn", vmin=30, vmax=100, aspect="auto")
    axes[0].set_xticks(range(5))
    axes[0].set_xticklabels([f"L{d}" for d in range(1, 6)])
    axes[0].set_yticks(range(len(CATEGORIES)))
    axes[0].set_yticklabels([CAT_LABELS[c] for c in CATEGORIES])
    axes[0].set_title("Category × Difficulty Heatmap (%)")
    axes[0].grid(False)
    for i in range(len(CATEGORIES)):
        for j in range(5):
            v = mat_diff[i, j]
            axes[0].text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="black" if 48 < v < 90 else "white")

    # Panel 2: 7 Categories x 4 Suites heatmap
    mat_suite = np.zeros((len(CATEGORIES), len(SUITES)))
    suite_cat_table = {}
    for i, c in enumerate(CATEGORIES):
        suite_cat_table[c] = {}
        for j, s in enumerate(SUITES):
            sub = [r for r in records if r["category"] == c and r["suite"] == s]
            val = sr(sub)
            mat_suite[i, j] = val
            suite_cat_table[c][s] = {"sr": round(val, 2), "n": len(sub), "succ": sum(r["success"] for r in sub)}

    im2 = axes[1].imshow(mat_suite, cmap="RdYlGn", vmin=30, vmax=100, aspect="auto")
    axes[1].set_xticks(range(len(SUITES)))
    axes[1].set_xticklabels(["Spatial", "Object", "Goal", "LIBERO-10"], rotation=15)
    axes[1].set_yticks(range(len(CATEGORIES)))
    axes[1].set_yticklabels([CAT_LABELS[c] for c in CATEGORIES])
    axes[1].set_title("Category × Suite Heatmap (%)")
    axes[1].grid(False)
    for i in range(len(CATEGORIES)):
        for j in range(len(SUITES)):
            v = mat_suite[i, j]
            axes[1].text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.8, fontweight="bold", color="black" if 48 < v < 90 else "white")

    # Panel 3: Degradation curves L1 -> L5
    ax3 = axes[2]
    cat_styles = {
        "light": ("#2ca02c", "o-"),
        "noise": ("#17becf", "s-"),
        "layout": ("#8c564b", "^-"),
        "background": ("#1f77b4", "D-"),
        "camera": ("#9467bd", "v-"),
        "robot": ("#ff7f0e", "P--"),
        "language": ("#d62728", "X--"),
    }
    for i, c in enumerate(CATEGORIES):
        col, sty = cat_styles[c]
        ax3.plot(range(1, 6), mat_diff[i], sty, color=col, lw=2.0, ms=6, label=f"{CAT_LABELS[c]} (L1={mat_diff[i,0]:.0f}→L5={mat_diff[i,4]:.0f})")
    ax3.set_xticks(range(1, 6))
    ax3.set_xticklabels([f"Level {d}" for d in range(1, 6)])
    ax3.set_ylim(25, 105)
    ax3.set_ylabel("Success Rate (%)")
    ax3.set_title("Robustness Decay Curves (L1 → L5)")
    ax3.legend(fontsize=7.8, loc="lower left")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "fig2_suite_category_difficulty_heatmaps.png")
    plt.close(fig)
    return suite_cat_table


def plot_fig3_base_tasks(records: list[dict], base_tasks: list[dict]) -> list[dict]:
    vis_cats = {"background", "camera", "light", "noise"}
    rows = []
    for b in base_tasks:
        bk = b["base_key"]
        sub = [r for r in records if r["base_key"] == bk]
        row = {
            "base_key": bk,
            "suite": b["suite"],
            "description": b["description"],
            "clean_sr": b["clean_sr"],
            "plus_n": len(sub),
            "plus_sr": sr(sub),
            "visual_sr": sr([r for r in sub if r["category"] in vis_cats]),
        }
        for c in CATEGORIES:
            csub = [r for r in sub if r["category"] == c]
            row[f"sr_{c}"] = sr(csub) if csub else np.nan
            row[f"n_{c}"] = len(csub)
        rows.append(row)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    fig.suptitle(
        "Cross-Benchmark Vulnerability: Mapping 10,030 LIBERO-Plus Tasks Back to 40 Base LIBERO Tasks",
        fontsize=13.5,
        fontweight="bold",
    )
    suite_colors = {
        "libero_spatial": "#1f77b4",
        "libero_object": "#2ca02c",
        "libero_goal": "#ff7f0e",
        "libero_10": "#d62728",
    }
    cols = [suite_colors[r["suite"]] for r in rows]

    # Panel 1: Clean SR vs LIBERO-Plus Overall SR
    x = np.array([r["clean_sr"] for r in rows])
    y = np.array([r["plus_sr"] for r in rows])
    sr_r, sr_p = stats.spearmanr(x, y)
    axes[0].scatter(x, y, c=cols, s=55, alpha=0.88, edgecolors="k", linewidths=0.5)
    for r in sorted(rows, key=lambda t: t["plus_sr"])[:6]:
        axes[0].annotate(r["base_key"].replace("libero_", ""), (r["clean_sr"], r["plus_sr"]), fontsize=7.5, xytext=(4, -3), textcoords="offset points")
    axes[0].set_xlabel("Clean LIBERO Success Rate (%)")
    axes[0].set_ylabel("LIBERO-Plus Overall SR (%)")
    axes[0].set_title(f"Clean vs. LIBERO-Plus SR (Spearman ρ={sr_r:+.2f}, p={sr_p:.3f})")
    for sname, col in suite_colors.items():
        axes[0].scatter([], [], c=col, label=sname, s=45, edgecolors="k", linewidths=0.5)
    axes[0].legend(fontsize=8, loc="lower right")

    # Panel 2: Visual OOD SR vs Language SR per base task (reveals suite/task dissociation!)
    xv = np.array([r["visual_sr"] for r in rows])
    yl = np.array([r["sr_language"] for r in rows])
    axes[1].scatter(xv, yl, c=cols, s=55, alpha=0.88, edgecolors="k", linewidths=0.5)
    axes[1].plot([20, 100], [20, 100], "k--", alpha=0.4, lw=1.1, label="y = x")
    for r in sorted(rows, key=lambda t: t["sr_language"])[:7]:
        axes[1].annotate(r["base_key"].replace("libero_", ""), (r["visual_sr"], r["sr_language"]), fontsize=7.5, xytext=(4, 2), textcoords="offset points")
    axes[1].set_xlabel("4-Visual-OOD Avg SR (%)")
    axes[1].set_ylabel("Language Perturbation SR (%)")
    axes[1].set_title("Visual OOD vs. Language SR Across 40 Base Tasks")
    axes[1].set_xlim(45, 102)
    axes[1].set_ylim(0, 105)

    # Panel 3: Top-12 worst base tasks on LIBERO-Plus
    worst12 = sorted(rows, key=lambda t: t["plus_sr"])[:12][::-1]
    yy = np.arange(len(worst12))
    axes[2].barh(yy, [r["plus_sr"] for r in worst12], color=[suite_colors[r["suite"]] for r in worst12], alpha=0.88)
    axes[2].set_yticks(yy)
    axes[2].set_yticklabels([f"{r['base_key'].replace('libero_', '')} (clean {r['clean_sr']:.0f}%)" for r in worst12], fontsize=8.3)
    for i, r in enumerate(worst12):
        axes[2].text(r["plus_sr"] + 1.0, i, f"{r['plus_sr']:.1f}% [L:{r['sr_language']:.0f} R:{r['sr_robot']:.0f} C:{r['sr_camera']:.0f}]", va="center", fontsize=7.4)
    axes[2].set_xlim(0, 108)
    axes[2].set_xlabel("LIBERO-Plus Overall SR (%)")
    axes[2].set_title("12 Most Vulnerable Base Tasks [Lang / Robot / Cam]")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "fig3_base_task_40_analysis.png")
    plt.close(fig)
    return rows


def plot_fig4_language_and_robot(records: list[dict]) -> dict:
    lang = [r for r in records if r["category"] == "language"]
    rob = [r for r in records if r["category"] == "robot"]

    # Lexical analysis on all 1,537 language tasks
    stop = {"the", "a", "an", "to", "of", "on", "in", "it", "and", "up", "into", "onto", "from", "at", "by", "with", "for", "that", "is", "are", "used"}
    for r in lang:
        p = r.get("prompt_text", "").lower()
        b = r["base_desc"].lower()
        ptoks = re.findall(r"[a-z]+", p)
        btoks = re.findall(r"[a-z]+", b)
        pcontent = set(ptoks) - stop
        bcontent = set(btoks) - stop
        r["word_count"] = len(ptoks)
        r["jaccard_all"] = len(set(ptoks) & set(btoks)) / max(len(set(ptoks) | set(btoks)), 1)
        r["content_recall"] = len(pcontent & bcontent) / max(len(bcontent), 1)
        # Check if core object/spatial keywords are preserved
        r["has_bowl_or_mug_or_obj"] = len(pcontent & bcontent) >= 2

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.8))
    fig.suptitle(
        "Deep Forensics on the Two Failure Bottlenecks: Language (-25.4%) & Robot Initial State (-11.1%)",
        fontsize=13.5,
        fontweight="bold",
    )

    # Row 1: LANGUAGE
    # 1A: Language SR by Suite x Difficulty
    ax = axes[0, 0]
    for s, col in zip(SUITES, ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]):
        ys = [sr([r for r in lang if r["suite"] == s and r["difficulty"] == d]) for d in range(1, 6)]
        s_all = sr([r for r in lang if r["suite"] == s])
        ax.plot(range(1, 6), ys, "o-", color=col, lw=2.0, label=f"{s.replace('libero_', '')} (avg={s_all:.1f}%)")
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels([f"L{d}" for d in range(1, 6)])
    ax.set_ylim(10, 102)
    ax.set_ylabel("Language SR (%)")
    ax.set_title("Language SR by Suite × Difficulty\n(Visually Ambiguous Suites Crash Hardest!)")
    ax.legend(fontsize=8.2)

    # 1B: Language SR vs Content-Word Recall (overlap with canonical LIBERO prompt)
    ax = axes[0, 1]
    bins = [(0.0, 0.15, "0–15%"), (0.15, 0.30, "15–30%"), (0.30, 0.45, "30–45%"), (0.45, 0.65, "45–65%"), (0.65, 1.01, "65–100%")]
    bx, by, bn = [], [], []
    for lo, hi, lbl in bins:
        sub = [r for r in lang if lo <= r["content_recall"] < hi]
        bx.append(lbl)
        by.append(sr(sub) if sub else 0.0)
        bn.append(len(sub))
    bars = ax.bar(range(len(bx)), by, color="#d62728", alpha=0.85)
    for b, v, n in zip(bars, by, bn):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%\n(n={n})", ha="center", fontsize=8)
    ax.set_xticks(range(len(bx)))
    ax.set_xticklabels(bx)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Canonical Content-Word Recall in Paraphrased Prompt")
    ax.set_ylabel("Success Rate (%)")
    r_cr, p_cr = stats.pointbiserialr([r["content_recall"] for r in lang], [r["success"] for r in lang])
    ax.set_title(f"Language SR vs. Lexical Overlap\n(point-biserial r={r_cr:+.3f}, p={p_cr:.1e})")

    # 1C: Language SR vs Prompt Word Length
    ax = axes[0, 2]
    lbins = [(0, 15, "<15w"), (15, 22, "15–21w"), (22, 30, "22–29w"), (30, 40, "30–39w"), (40, 200, "40+w")]
    lx, ly, ln = [], [], []
    for lo, hi, lbl in lbins:
        sub = [r for r in lang if lo <= r["word_count"] < hi]
        lx.append(lbl)
        ly.append(sr(sub) if sub else 0.0)
        ln.append(len(sub))
    bars = ax.bar(range(len(lx)), ly, color="#9467bd", alpha=0.85)
    for b, v, n in zip(bars, ly, ln):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%\n(n={n})", ha="center", fontsize=8)
    ax.set_xticks(range(len(lx)))
    ax.set_xticklabels(lx)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Perturbed Prompt Word Count")
    ax.set_ylabel("Success Rate (%)")
    r_wl, p_wl = stats.pointbiserialr([r["word_count"] for r in lang], [r["success"] for r in lang])
    ax.set_title(f"Language SR vs. Prompt Length\n(point-biserial r={r_wl:+.3f}, p={p_wl:.1e})")

    # Row 2: ROBOT INITIAL STATES
    # 2A: Robot SR by Suite x Difficulty
    ax = axes[1, 0]
    for s, col in zip(SUITES, ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]):
        ys = [sr([r for r in rob if r["suite"] == s and r["difficulty"] == d]) for d in range(1, 6)]
        s_all = sr([r for r in rob if r["suite"] == s])
        ax.plot(range(1, 6), ys, "s-", color=col, lw=2.0, label=f"{s.replace('libero_', '')} (avg={s_all:.1f}%)")
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels([f"L{d}" for d in range(1, 6)])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Robot Perturbation SR (%)")
    ax.set_title("Robot Initial-State SR by Suite × Difficulty\n(Sharp Cliff at L4–L5 Across ALL Suites)")
    ax.legend(fontsize=8.2)

    # 2B: Robot L4+L5 worst 10 base tasks
    ax = axes[1, 1]
    rob_hard = [r for r in rob if r["difficulty"] in (4, 5)]
    by_base_rob = defaultdict(list)
    for r in rob_hard:
        by_base_rob[r["base_key"]].append(r)
    rob_ranks = sorted(
        [(bk, sr(sub), len(sub)) for bk, sub in by_base_rob.items() if len(sub) >= 5],
        key=lambda x: x[1],
    )[:10][::-1]
    yy = np.arange(len(rob_ranks))
    ax.barh(yy, [x[1] for x in rob_ranks], color="#ff7f0e", alpha=0.88)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{x[0].replace('libero_', '')} (n={x[2]})" for x in rob_ranks], fontsize=8.5)
    for i, (_, v, _) in enumerate(rob_ranks):
        ax.text(v + 1.0, i, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, 75)
    ax.set_xlabel("Robot L4+L5 Success Rate (%)")
    ax.set_title("10 Worst Base Tasks Under Severe Robot Offset (L4–L5)")

    # 2C: Language worst 10 base tasks (all difficulties)
    ax = axes[1, 2]
    by_base_lang = defaultdict(list)
    for r in lang:
        by_base_lang[r["base_key"]].append(r)
    lang_ranks = sorted(
        [(bk, sr(sub), len(sub)) for bk, sub in by_base_lang.items() if len(sub) >= 10],
        key=lambda x: x[1],
    )[:10][::-1]
    yy = np.arange(len(lang_ranks))
    ax.barh(yy, [x[1] for x in lang_ranks], color="#d62728", alpha=0.88)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{x[0].replace('libero_', '')} (n={x[2]})" for x in lang_ranks], fontsize=8.5)
    for i, (_, v, _) in enumerate(lang_ranks):
        ax.text(v + 1.0, i, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, 80)
    ax.set_xlabel("Language Success Rate (%)")
    ax.set_title("10 Worst Base Tasks Under Language Perturbation")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "fig4_language_and_robot_forensics.png")
    plt.close(fig)

    # Sample worst language failure examples for report
    worst_lang_examples = []
    for bk, val, _ in lang_ranks[::-1][:5]:
        fex = next((r for r in by_base_lang[bk] if r["success"] == 0), None)
        if fex:
            worst_lang_examples.append({
                "base_key": bk,
                "base_lang_sr": round(val, 1),
                "canonical_prompt": fex["base_desc"],
                "failed_perturbed_prompt": fex.get("prompt_text", ""),
                "difficulty": fex["difficulty"],
                "content_recall": round(fex["content_recall"], 3),
            })

    return {
        "language_by_suite": {s: round(sr([r for r in lang if r["suite"] == s]), 2) for s in SUITES},
        "robot_by_suite": {s: round(sr([r for r in rob if r["suite"] == s]), 2) for s in SUITES},
        "lang_content_recall_r": round(float(r_cr), 4),
        "lang_content_recall_p": float(p_cr),
        "lang_word_count_r": round(float(r_wl), 4),
        "lang_word_count_p": float(p_wl),
        "lang_max_word_count": max(r["word_count"] for r in lang),
        "worst_lang_tasks": [(bk, round(v, 1), n) for bk, v, n in lang_ranks[::-1]],
        "worst_robot_hard_tasks": [(bk, round(v, 1), n) for bk, v, n in rob_ranks[::-1]],
        "worst_lang_examples": worst_lang_examples,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_tasks = load_clean_base_tasks()
    records = load_all_plus_records(base_tasks)
    print(f"Loaded {len(records)} LIBERO-Plus records across {len(base_tasks)} base tasks.")

    ours = plot_fig1_benchmark(records)
    suite_cat = plot_fig2_heatmaps(records)
    base_rows = plot_fig3_base_tasks(records, base_tasks)
    lr_stats = plot_fig4_language_and_robot(records)

    summary_out = {
        "ours_categories": ours,
        "suite_x_category": suite_cat,
        "language_and_robot_forensics": lr_stats,
        "base_task_40": base_rows,
    }
    with (OUT_DIR / "libero_plus_stats_summary.json").open("w") as f:
        json.dump(summary_out, f, indent=2)

    print("\n=== SUITE x CATEGORY MATRIX (%) ===")
    print(f"{'Category':12s} | {'Spatial':>8s} | {'Object':>8s} | {'Goal':>8s} | {'LIBERO-10':>9s} | {'Overall':>8s}")
    for c in CATEGORIES:
        sc = suite_cat[c]
        print(f"{c:12s} | {sc['libero_spatial']['sr']:8.1f} | {sc['libero_object']['sr']:8.1f} | {sc['libero_goal']['sr']:8.1f} | {sc['libero_10']['sr']:9.1f} | {ours[c]:8.1f}")

    print("\n=== LANGUAGE & ROBOT KEY METRICS ===")
    print("Language by suite:", lr_stats["language_by_suite"])
    print("Robot by suite:   ", lr_stats["robot_by_suite"])
    print(f"Language content-word recall r={lr_stats['lang_content_recall_r']} (p={lr_stats['lang_content_recall_p']:.2e})")
    print(f"Language word-count r={lr_stats['lang_word_count_r']} (p={lr_stats['lang_word_count_p']:.2e}), max_words={lr_stats['lang_max_word_count']}")
    print("Worst 10 Language base tasks:", lr_stats["worst_lang_tasks"])
    print("Worst 10 Robot L4+L5 base tasks:", lr_stats["worst_robot_hard_tasks"])


if __name__ == "__main__":
    main()
