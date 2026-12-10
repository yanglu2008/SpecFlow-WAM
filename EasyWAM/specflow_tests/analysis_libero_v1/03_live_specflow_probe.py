#!/usr/bin/env python3
"""Part 3: Lightweight single-GPU causal probe of SpecFlow-WAM (Wan2.2 step 20k).

Loads step_020000.pt WITHOUT T5-XXL (uses cached text embeddings -> ~13 GB VRAM),
samples real LIBERO chunks stratified by:
  - High-Error tasks (goal_3, 10_8, 10_2, goal_2, spatial_4) vs Zero-Error tasks (object_0, object_4, spatial_0)
  - Gripper-Transition chunks (gripper flips inside first 10 executed steps) vs Steady chunks
Runs 4 controlled probes on identical inputs:
  1. Full SpecFlow inference (Pred Coarse -> Stage 2 Fine, 10 steps)
  2. Oracle Coarse ablation (GT Coarse -> Stage 2 Fine, 10 steps) -> isolates Stage-1 vs Stage-2 error!
  3. Zero-Coarse counterfactual (f_c = 0 -> Stage 2 Fine) -> tests stall/hover sensitivity & gripper coupling!
  4. Stage-2 Fine ODE steps ablation (5 vs 10 vs 20 steps) -> tests ODE discretization error!
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import hydra
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path("/home/ylu/world-model/SpecFlow-WAM/EasyWAM")
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT / "src"))

OUT_DIR = PROJECT_ROOT / "specflow_tests/analysis_libero_v1"
RUN_DIR = PROJECT_ROOT / "runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06"
CKPT_PATH = RUN_DIR / "checkpoints/weights/step_020000.pt"
STATS_PATH = RUN_DIR / "dataset_stats.json"

TARGET_PROMPTS = {
    # High-error tasks
    "open the top drawer and put the bowl inside": ("goal_3", "high_err"),
    "put both moka pots on the stove": ("10_8", "high_err"),
    "turn on the stove and put the moka pot on it": ("10_2", "high_err"),
    "put the wine bottle on top of the cabinet": ("goal_2", "high_err"),
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate": ("spatial_4", "high_err"),
    # Zero-error control tasks
    "pick up the alphabet soup and place it in the basket": ("object_0", "zero_err"),
    "pick up the ketchup and place it in the basket": ("object_4", "zero_err"),
    "pick up the black bowl between the plate and the ramekin and place it on the plate": ("spatial_0", "zero_err"),
}

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def load_model_and_dataset():
    cfg = OmegaConf.load(RUN_DIR / "config.yaml")
    # Disable T5-XXL (use cached text embeds) and skip redundant pretrain DiT loads
    cfg.model.backbone.load_text_encoder = False
    cfg.model.skip_dit_load_from_pretrain = True
    cfg.model.action_dit_pretrained_path = None
    cfg.model.backbone.use_gradient_checkpointing = False
    cfg.model.backbone.dit_config.use_gradient_checkpointing = False
    cfg.model.action_dit_config.use_gradient_checkpointing = False
    # Eval mode dataset (val transforms = no color jitter)
    cfg.data.train.is_training_set = False
    cfg.data.train.pretrained_norm_stats = str(STATS_PATH)

    from utils import misc
    tmp_work = OUT_DIR / "_tmp_probe_work"
    tmp_work.mkdir(parents=True, exist_ok=True)
    misc._WORK_DIR = str(tmp_work)

    print("Instantiating dataset...", flush=True)
    ds = hydra.utils.instantiate(cfg.data.train)
    samples = sample_stratified_items(ds, per_task_trans=4, per_task_steady=4)

    print("Instantiating SpecFlow-WAM model (no T5)...", flush=True)
    model = hydra.utils.instantiate(cfg.model, device="cuda", model_dtype=torch.bfloat16)
    from model.helpers.inference import configure_model_execution
    configure_model_execution(model, vae_micro_batch_size=None, inference_cross_kv_reuse=True)
    model.load_checkpoint(str(CKPT_PATH))
    model.eval()
    print(f"Loaded checkpoint. GPU allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)
    return model, samples


def sample_stratified_items(ds, per_task_trans=4, per_task_steady=4):
    """Find balanced transition vs steady chunks across high-error & zero-error tasks.

    Fast two-phase sampling: disable video decoding while scanning metadata/actions,
    then re-enable video decoding ONLY for the ~64 selected indices!
    """
    rng = np.random.default_rng(42)
    N = len(ds)
    perm = rng.permutation(N)
    selected_meta: dict[tuple[str, bool], list[tuple[int, str, str, bool]]] = defaultdict(list)

    def all_full():
        for tag, _ in TARGET_PROMPTS.values():
            if len(selected_meta[(tag, True)]) < per_task_trans:
                return False
            if len(selected_meta[(tag, False)]) < per_task_steady:
                return False
        return True

    # Phase 1: ultra-fast scan via multi_dataset with NO video decoding
    ds.lerobot_dataset._set_return_images(False)
    checked = 0
    for idx in perm:
        if checked >= 8000 or all_full():
            break
        checked += 1
        raw = ds.lerobot_dataset.multi_dataset[int(idx)]
        raw_prompt = str(raw.get("task", "")).strip().lower()
        matched = None
        for desc, info in TARGET_PROMPTS.items():
            if desc in raw_prompt:
                matched = info
                break
        if matched is None:
            continue
        tag, group = matched
        act = raw["action"]
        if isinstance(act, torch.Tensor):
            g10 = act[:10, 6].detach().cpu().numpy()
        else:
            g10 = np.asarray(act)[:10, 6]
        is_trans = bool((g10.max() - g10.min()) > 0.5)
        quota = per_task_trans if is_trans else per_task_steady
        if len(selected_meta[(tag, is_trans)]) < quota:
            selected_meta[(tag, is_trans)].append((int(idx), tag, group, is_trans))

    # Phase 2: decode videos ONLY for the exact selected indices
    ds.lerobot_dataset._set_return_images(True)
    samples = []
    for k in sorted(selected_meta.keys()):
        print(f"  Bucket {k}: {len(selected_meta[k])} samples", flush=True)
        for idx, tag, group, is_trans in selected_meta[k]:
            samples.append({
                "idx": idx,
                "tag": tag,
                "group": group,
                "is_trans": is_trans,
                "item": ds[idx],
            })
    print(f"Total stratified samples collected: {len(samples)} (scanned {checked} items metadata-only)", flush=True)
    return samples


@torch.inference_mode()
def run_probes(model, samples, batch_size=4):
    records = []
    decomposer = model.specflow.decomposer

    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        B = len(chunk)

        # Stack batch tensors matching training/eval pipeline
        video = torch.stack([s["item"]["video"] for s in chunk])  # [B, C, T, H, W] or [B, T, C, H, W]
        # Inspect video layout once
        if video.ndim == 5 and video.shape[1] != 3 and video.shape[2] == 3:
            # [B, T, C, H, W] -> [B, C, T, H, W]
            video = video.permute(0, 2, 1, 3, 4)
        input_image = video[:, :, 0].to(device=model.device, dtype=model.torch_dtype)  # [B, 3, H, W]
        num_video_frames = int(video.shape[2])

        action_gt = torch.stack([s["item"]["action"] for s in chunk]).to(
            device=model.device, dtype=torch.float32
        )  # [B, 32, 7]
        proprio = torch.stack([s["item"]["proprio"] for s in chunk]).to(
            device=model.device, dtype=model.torch_dtype
        )
        if proprio.ndim == 3:
            proprio = proprio[:, 0]

        context = torch.stack([s["item"]["context"] for s in chunk]).to(
            device=model.device, dtype=model.torch_dtype
        )
        context_mask = torch.stack([s["item"]["context_mask"] for s in chunk]).to(
            device=model.device, dtype=torch.bool
        )

        # Ground-truth spectral decomposition
        f_c_gt, a_lp_gt, delta_f_gt = decomposer.decompose(action_gt)
        f_c_gt_norm = decomposer.norm_coarse(f_c_gt).to(dtype=model.torch_dtype)

        # Prepare cross-attention context (same as infer_joint_batch)
        ctx_in, mask_in = model._append_state_to_context(
            context=context, context_mask=context_mask, state=proprio
        )
        from model.component.attention import prepare_key_padding_mask
        from model.helpers.batching import randn_per_sample
        mask_in = prepare_key_padding_mask(mask_in)
        video_context, action_context, video_cross_kv_cache, action_cross_kv_cache = (
            model._prepare_inference_cross_attention(ctx_in)
        )

        # Encode V0
        _, _, height, width = input_image.shape
        latent_t = (num_video_frames - 1) // model.vae.temporal_downsample_factor + 1
        latent_h = height // model.vae.upsampling_factor
        latent_w = width // model.vae.upsampling_factor
        first_frame_latents = model._encode_input_image_latents_tensor(input_image=input_image)
        fuse_flag = bool(model.video_expert.fuse_vae_embedding_in_latents)

        # Stage 1: Joint Video + Coarse DCT ODE (10 steps, exact eval setting)
        seeds = [42] * B
        latents_video = randn_per_sample(
            (model.vae.model.z_dim, latent_t, latent_h, latent_w),
            seeds=seeds, batch_size=B, rand_device="cpu",
        ).to(device=model.device, dtype=model.torch_dtype)
        latents_coarse = randn_per_sample(
            (model.specflow_cfg.num_low_freq, len(model.specflow_cfg.cont_idx)),
            seeds=seeds, batch_size=B, rand_device="cpu",
        ).to(device=model.device, dtype=model.torch_dtype)
        latents_video[:, :, 0:1] = first_frame_latents.clone()

        infer_t_vid, infer_d_vid = model.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=10, device=model.device, dtype=latents_video.dtype,
        )
        infer_t_coarse, infer_d_coarse = model.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=len(infer_t_vid), device=model.device, dtype=latents_coarse.dtype,
        )

        stage1_video_kv = None
        first_frame_tokens = 0
        for step_idx, (st_v, sd_v, st_c, sd_c) in enumerate(
            zip(infer_t_vid, infer_d_vid, infer_t_coarse, infer_d_coarse)
        ):
            t_vid = st_v.expand(B).to(device=model.device, dtype=latents_video.dtype)
            t_c = st_c.expand(B).to(device=model.device, dtype=latents_coarse.dtype)
            is_last = step_idx == (len(infer_t_vid) - 1)
            pred_vid, pred_c, kv_cache, first_frame_tokens = model._predict_joint_coarse_noise(
                latents_video=latents_video,
                latents_coarse=latents_coarse,
                timestep_video=t_vid,
                timestep_coarse=t_c,
                context=ctx_in,
                context_mask=mask_in,
                fuse_vae_embedding_in_latents=fuse_flag,
                video_context=video_context,
                action_context=action_context,
                video_cross_kv_cache=video_cross_kv_cache,
                action_cross_kv_cache=action_cross_kv_cache,
                state=proprio,
                return_video_kv_cache=is_last,
            )
            if is_last:
                stage1_video_kv = kv_cache
            latents_video = model.infer_video_scheduler.step(pred_vid, sd_v, latents_video)
            latents_coarse = model.infer_action_scheduler.step(pred_c, sd_c, latents_coarse)
            latents_video[:, :, 0:1] = first_frame_latents.clone()

        video_kv_stage2, video_seq_len_stage2 = model._prepare_stage2_video_kv(
            stage1_video_kv=stage1_video_kv,
            first_frame_tokens=first_frame_tokens,
            first_frame_latents=first_frame_latents,
            context=ctx_in,
            context_mask=mask_in,
            fuse_vae_embedding_in_latents=fuse_flag,
            video_context=video_context,
            video_cross_kv_cache=video_cross_kv_cache,
        )

        # Probe 1: Normal (pred coarse -> Stage 2, 10 steps)
        act_pred, a_lp_pred = model.sample_stage2_given_coarse(
            f_c_norm=latents_coarse,
            video_kv_stage2=video_kv_stage2,
            video_seq_len_stage2=video_seq_len_stage2,
            context=ctx_in, context_mask=mask_in,
            action_context=action_context, action_cross_kv_cache=action_cross_kv_cache,
            state=proprio, num_fine_steps=10, seed=seeds, rand_device="cpu",
        )
        # Probe 2: Oracle Coarse (GT coarse -> Stage 2, 10 steps)
        act_oracle, _ = model.sample_stage2_given_coarse(
            f_c_norm=f_c_gt_norm,
            video_kv_stage2=video_kv_stage2,
            video_seq_len_stage2=video_seq_len_stage2,
            context=ctx_in, context_mask=mask_in,
            action_context=action_context, action_cross_kv_cache=action_cross_kv_cache,
            state=proprio, num_fine_steps=10, seed=seeds, rand_device="cpu",
        )
        # Probe 3: Zero Coarse Counterfactual (f_c = 0 -> Stage 2, 10 steps)
        act_zero, _ = model.sample_stage2_given_coarse(
            f_c_norm=torch.zeros_like(latents_coarse),
            video_kv_stage2=video_kv_stage2,
            video_seq_len_stage2=video_seq_len_stage2,
            context=ctx_in, context_mask=mask_in,
            action_context=action_context, action_cross_kv_cache=action_cross_kv_cache,
            state=proprio, num_fine_steps=10, seed=seeds, rand_device="cpu",
        )
        # Probe 4: More Fine ODE Steps (20 steps with pred coarse)
        act_fine20, _ = model.sample_stage2_given_coarse(
            f_c_norm=latents_coarse,
            video_kv_stage2=video_kv_stage2,
            video_seq_len_stage2=video_seq_len_stage2,
            context=ctx_in, context_mask=mask_in,
            action_context=action_context, action_cross_kv_cache=action_cross_kv_cache,
            state=proprio, num_fine_steps=20, seed=seeds, rand_device="cpu",
        )

        # Metrics on first 10 executed steps (replan_steps=10)
        gt = action_gt[:, :10].float().cpu()
        p_norm = act_pred[:, :10].float().cpu()
        p_ora = act_oracle[:, :10].float().cpu()
        p_zero = act_zero[:, :10].float().cpu()
        p_f20 = act_fine20[:, :10].float().cpu()
        lp_pred = a_lp_pred[:, :10].float().cpu()
        lp_gt = a_lp_gt[:, :10].float().cpu()

        for i, s in enumerate(chunk):
            def _errs(pred_t):
                trans = float((pred_t[i, :, :3] - gt[i, :, :3]).abs().mean())
                rot = float((pred_t[i, :, 3:6] - gt[i, :, 3:6]).abs().mean())
                grip_l1 = float((pred_t[i, :, 6] - gt[i, :, 6]).abs().mean())
                grip_bin_err = float(((pred_t[i, :, 6] > 0) != (gt[i, :, 6] > 0)).float().mean())
                cont = float((pred_t[i, :, :6] - gt[i, :, :6]).abs().mean())
                return {
                    "trans_l1": trans,
                    "rot_l1": rot,
                    "cont_l1": cont,
                    "grip_l1": grip_l1,
                    "grip_bin_err": grip_bin_err,
                }

            rec = {
                "tag": s["tag"],
                "group": s["group"],
                "is_trans": s["is_trans"],
                "coarse_lp_l1": float((lp_pred[i, :, :6] - lp_gt[i, :, :6]).abs().mean()),
                "coarse_norm_l1": float((latents_coarse[i].float() - f_c_gt_norm[i].float()).abs().mean().cpu()),
                "normal": _errs(p_norm),
                "oracle_coarse": _errs(p_ora),
                "fine20": _errs(p_f20),
                # Counterfactual sensitivity: how much does Stage 2 change when f_c -> 0?
                "cf_cont_shift": float((p_norm[i, :, :6] - p_zero[i, :, :6]).abs().mean()),
                "cf_grip_shift": float((p_norm[i, :, 6] - p_zero[i, :, 6]).abs().mean()),
                "cf_grip_flip_rate": float(((p_norm[i, :, 6] > 0) != (p_zero[i, :, 6] > 0)).float().mean()),
            }
            records.append(rec)
        print(f"  Probed {min(start + batch_size, len(samples))}/{len(samples)} samples...")

    return records


def summarize_and_plot(records: list[dict]):
    def avg(sub, fn):
        return float(np.mean([fn(r) for r in sub])) if sub else 0.0

    groups = {
        "All Samples": records,
        "High-Error Tasks": [r for r in records if r["group"] == "high_err"],
        "Zero-Error Tasks": [r for r in records if r["group"] == "zero_err"],
        "Gripper-Transition": [r for r in records if r["is_trans"]],
        "Steady Motion": [r for r in records if not r["is_trans"]],
    }

    summary = {}
    print("\n=== LIVE MODEL PROBE SUMMARY (First 10 Executed Steps) ===")
    for gname, sub in groups.items():
        s = {
            "n": len(sub),
            "coarse_lp_l1": avg(sub, lambda r: r["coarse_lp_l1"]),
            "normal_cont_l1": avg(sub, lambda r: r["normal"]["cont_l1"]),
            "oracle_cont_l1": avg(sub, lambda r: r["oracle_coarse"]["cont_l1"]),
            "fine20_cont_l1": avg(sub, lambda r: r["fine20"]["cont_l1"]),
            "normal_grip_l1": avg(sub, lambda r: r["normal"]["grip_l1"]),
            "oracle_grip_l1": avg(sub, lambda r: r["oracle_coarse"]["grip_l1"]),
            "normal_grip_bin_err_pct": 100.0 * avg(sub, lambda r: r["normal"]["grip_bin_err"]),
            "oracle_grip_bin_err_pct": 100.0 * avg(sub, lambda r: r["oracle_coarse"]["grip_bin_err"]),
            "fine20_grip_bin_err_pct": 100.0 * avg(sub, lambda r: r["fine20"]["grip_bin_err"]),
            "cf_cont_shift": avg(sub, lambda r: r["cf_cont_shift"]),
            "cf_grip_shift": avg(sub, lambda r: r["cf_grip_shift"]),
            "cf_grip_flip_pct": 100.0 * avg(sub, lambda r: r["cf_grip_flip_rate"]),
        }
        summary[gname] = s
        print(
            f"  {gname:18s} (n={s['n']:2d}) | 6DoF L1: Norm={s['normal_cont_l1']:.4f} vs OracleCoarse={s['oracle_cont_l1']:.4f} vs Fine20={s['fine20_cont_l1']:.4f} | "
            f"GripBinErr: Norm={s['normal_grip_bin_err_pct']:.1f}% vs Oracle={s['oracle_grip_bin_err_pct']:.1f}% | "
            f"CF(f_c→0): dCont={s['cf_cont_shift']:.3f}, dGrip={s['cf_grip_shift']:.3f} (flip={s['cf_grip_flip_pct']:.1f}%)"
        )

    # Plot Fig 6
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    fig.suptitle(
        "Live Single-GPU Causal Probe of SpecFlow-WAM (step_020000): Stage-1 vs Stage-2 Error Decomposition",
        fontsize=13,
        fontweight="bold",
    )

    cats = ["High-Error Tasks", "Zero-Error Tasks", "Gripper-Transition", "Steady Motion"]
    x = np.arange(len(cats))
    w = 0.25

    # Panel 1: 6-DoF Continuous Action L1 (Normal vs Oracle Coarse vs Fine-20)
    ax = axes[0]
    v_norm = [summary[c]["normal_cont_l1"] for c in cats]
    v_ora = [summary[c]["oracle_cont_l1"] for c in cats]
    v_f20 = [summary[c]["fine20_cont_l1"] for c in cats]
    ax.bar(x - w, v_norm, w, label="Normal (Pred f_c, 10 fine)", color="#1f77b4")
    ax.bar(x, v_ora, w, label="Oracle Coarse (GT f_c, 10 fine)", color="#2ca02c")
    ax.bar(x + w, v_f20, w, label="Fine 20 ODE steps (Pred f_c)", color="#ff7f0e")
    for i in range(len(cats)):
        drop = (1 - v_ora[i] / max(v_norm[i], 1e-8)) * 100
        ax.text(x[i], max(v_norm[i], v_ora[i]) + 0.004, f"Oracle\n-{drop:.0f}%", ha="center", fontsize=8, fontweight="bold", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("6-DoF Action L1 (First 10 Exec Steps)")
    ax.set_title("6-DoF Error: Stage-1 Coarse vs Stage-2 Fine")
    ax.legend(fontsize=8)

    # Panel 2: Gripper Binary Error (%)
    ax = axes[1]
    g_norm = [summary[c]["normal_grip_bin_err_pct"] for c in cats]
    g_ora = [summary[c]["oracle_grip_bin_err_pct"] for c in cats]
    g_f20 = [summary[c]["fine20_grip_bin_err_pct"] for c in cats]
    ax.bar(x - w, g_norm, w, label="Normal (Pred f_c)", color="#d62728")
    ax.bar(x, g_ora, w, label="Oracle Coarse (GT f_c)", color="#2ca02c")
    ax.bar(x + w, g_f20, w, label="Fine 20 ODE steps", color="#ff7f0e")
    for i in range(len(cats)):
        ax.text(x[i] - w, g_norm[i] + 0.4, f"{g_norm[i]:.1f}%", ha="center", fontsize=7.5)
        ax.text(x[i], g_ora[i] + 0.4, f"{g_ora[i]:.1f}%", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("Gripper Binary Error (%)")
    ax.set_title("Gripper Error (Dim 6 — Excluded from Stage 1!)")
    ax.legend(fontsize=8)

    # Panel 3: Per-task breakdown of Stage-1 Coarse Error vs Stage-2 Residual Error
    ax = axes[2]
    task_order = ["goal_3", "10_8", "10_2", "goal_2", "spatial_4", "object_0", "object_4", "spatial_0"]
    present = [t for t in task_order if any(r["tag"] == t for r in records)]
    tx = np.arange(len(present))
    t_norm = [avg([r for r in records if r["tag"] == t], lambda r: r["normal"]["cont_l1"]) for t in present]
    t_ora = [avg([r for r in records if r["tag"] == t], lambda r: r["oracle_coarse"]["cont_l1"]) for t in present]
    t_stage1_gap = [max(0.0, n - o) for n, o in zip(t_norm, t_ora)]
    ax.bar(tx, t_ora, label="Stage-2 Irreducible Fine Error (given GT f_c)", color="#2ca02c", alpha=0.85)
    ax.bar(tx, t_stage1_gap, bottom=t_ora, label="Stage-1 Coarse Error Contribution", color="#d62728", alpha=0.85)
    ax.axvline(4.5, color="black", ls="--", lw=1.2, alpha=0.6)
    ax.text(2.0, max(t_norm) * 1.03, "High-Error Tasks", ha="center", fontsize=8.5, fontweight="bold", color="#d62728")
    ax.text(6.0, max(t_norm) * 1.03, "Zero-Error", ha="center", fontsize=8.5, fontweight="bold", color="#1f77b4")
    ax.set_xticks(tx)
    ax.set_xticklabels(present, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("6-DoF Action L1 (Stacked)")
    ax.set_title("Per-Task Error Attribution: Stage 1 vs Stage 2")
    ax.legend(fontsize=7.8, loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "fig6_stage1_vs_stage2_probe.png")
    plt.close(fig)

    with (OUT_DIR / "live_probe_results.json").open("w") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)


def main():
    model, samples = load_model_and_dataset()
    records = run_probes(model, samples, batch_size=4)
    summarize_and_plot(records)
    import shutil
    shutil.rmtree(OUT_DIR / "_tmp_probe_work", ignore_errors=True)
    print("DONE. Saved fig6_stage1_vs_stage2_probe.png and live_probe_results.json")


if __name__ == "__main__":
    main()
