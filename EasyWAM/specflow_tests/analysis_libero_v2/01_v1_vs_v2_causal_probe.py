#!/usr/bin/env python3
"""Causal GPU probe comparing SpecFlow-WAM v1 vs v2 (GripIn + TextDrop + BridgeProprio).

Runs on a single GPU WITHOUT loading T5-XXL (~13 GB VRAM) on identical stratified real LIBERO
chunks (specifically including the two regressed tasks `10_4` and `10_6`, the improved tasks
`goal_3` and `10_8`, plus `spatial_1`, `goal_2`, `object_0`, `spatial_0`).

Directly measures:
  1. Stage-1 vs Stage-2 error attribution (Pred vs Oracle Coarse) for v1, v2(s1_text=False), v2(s1_text=True)
  2. Gripper binary error split by Steady / Transition / Near-Static-End frames
  3. ActionDiT cross-attention dominance of null_action_context vs real text (explaining s1_text=True drop)
  4. BridgeProprio sensitivity & V0_kv text-leakage probe (when V0 text is swapped, does S2 move?)
  5. Training loss breakdown (loss_video, loss_coarse, loss_fine_{tf,pert,pred}) on identical batches
"""

from __future__ import annotations

import gc
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path("/home/ylu/world-model/SpecFlow-WAM/EasyWAM")
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT / "src"))

OUT_DIR = PROJECT_ROOT / "specflow_tests/analysis_libero_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

V1_RUN = PROJECT_ROOT / "runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06"
V2_RUN = PROJECT_ROOT / "runs/libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22/2026-12-11_10-12-44"

TARGET_PROMPTS = {
    # Regressed tasks in v2 (-18%, -18%, -6%)
    "put the white mug on the left plate and put the yellow and white mug on the right plate": ("10_4", "regressed"),
    "put the white mug on the plate and put the chocolate pudding to the right of the plate": ("10_6", "regressed"),
    "pick up the black bowl next to the ramekin and place it on the plate": ("spatial_1", "regressed"),
    # Improved tasks in v2 (+10%, +8%, +4%)
    "open the top drawer and put the bowl inside": ("goal_3", "improved"),
    "put both moka pots on the stove": ("10_8", "improved"),
    "turn on the stove and put the moka pot on it": ("10_2", "improved"),
    # Stable / control tasks
    "put the wine bottle on top of the cabinet": ("goal_2", "hard_stable"),
    "pick up the alphabet soup and place it in the basket": ("object_0", "easy_ctrl"),
}


def collect_samples(stats_path: Path, cfg_path: Path, per_bucket: int = 3):
    cfg = OmegaConf.load(cfg_path)
    cfg.data.train.is_training_set = False
    cfg.data.train.pretrained_norm_stats = str(stats_path)

    from utils import misc
    tmp_work = OUT_DIR / "_tmp_work"
    tmp_work.mkdir(parents=True, exist_ok=True)
    misc._WORK_DIR = str(tmp_work)

    ds = hydra.utils.instantiate(cfg.data.train)
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(ds))

    # 3 buckets per task: "trans" (gripper flips in first 10 steps), "near_static" (low 6D speed), "active" (high 6D speed, steady grip)
    selected = defaultdict(list)

    def all_full():
        for tag, _ in TARGET_PROMPTS.values():
            for b in ("trans", "near_static", "active"):
                if len(selected[(tag, b)]) < per_bucket:
                    return False
        return True

    ds.lerobot_dataset._set_return_images(False)
    checked = 0
    for idx in perm:
        if checked >= 15000 or all_full():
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
        arr = act.detach().cpu().numpy() if isinstance(act, torch.Tensor) else np.asarray(act)
        g10 = arr[:10, 6]
        speed10 = float(np.abs(arr[:10, :6]).mean())
        if (g10.max() - g10.min()) > 0.5:
            bucket = "trans"
        elif speed10 < 0.06:
            bucket = "near_static"
        else:
            bucket = "active"
        if len(selected[(tag, bucket)]) < per_bucket:
            selected[(tag, bucket)].append((int(idx), tag, group, bucket))

    ds.lerobot_dataset._set_return_images(True)
    samples = []
    for key in sorted(selected.keys()):
        for idx, tag, group, bucket in selected[key]:
            samples.append({
                "idx": idx,
                "tag": tag,
                "group": group,
                "bucket": bucket,
                "item": ds[idx],
            })
    print(f"Collected {len(samples)} stratified samples (scanned {checked} metadata entries).", flush=True)
    return samples


def load_specflow_model(run_dir: Path):
    cfg = OmegaConf.load(run_dir / "config.yaml")
    cfg.model.backbone.load_text_encoder = False
    cfg.model.skip_dit_load_from_pretrain = True
    cfg.model.action_dit_pretrained_path = None
    cfg.model.backbone.use_gradient_checkpointing = False
    cfg.model.backbone.dit_config.use_gradient_checkpointing = False
    cfg.model.action_dit_config.use_gradient_checkpointing = False

    model = hydra.utils.instantiate(cfg.model, device="cuda", model_dtype=torch.bfloat16)
    from model.helpers.inference import configure_model_execution
    configure_model_execution(model, vae_micro_batch_size=None, inference_cross_kv_reuse=True)
    model.load_checkpoint(str(run_dir / "checkpoints/weights/step_020000.pt"))
    model.eval()
    print(f"Loaded {run_dir.parent.name} ckpt. VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
    return model


def unpack_batch(chunk, device, dtype):
    video = torch.stack([s["item"]["video"] for s in chunk])
    if video.ndim == 5 and video.shape[1] != 3 and video.shape[2] == 3:
        video = video.permute(0, 2, 1, 3, 4)
    input_image = video[:, :, 0].to(device=device, dtype=dtype)
    video_full = video.to(device=device, dtype=dtype)
    action_gt = torch.stack([s["item"]["action"] for s in chunk]).to(device=device, dtype=torch.float32)
    proprio = torch.stack([s["item"]["proprio"] for s in chunk]).to(device=device, dtype=dtype)
    if proprio.ndim == 3:
        proprio = proprio[:, 0]
    context = torch.stack([s["item"]["context"] for s in chunk]).to(device=device, dtype=dtype)
    context_mask = torch.stack([s["item"]["context_mask"] for s in chunk]).to(device=device, dtype=torch.bool)
    action_is_pad = torch.stack([s["item"]["action_is_pad"] for s in chunk]).to(device=device, dtype=torch.bool) if "action_is_pad" in chunk[0]["item"] else None
    return video_full, input_image, action_gt, proprio, context, context_mask, action_is_pad


def metrics_from_pred(pred: torch.Tensor, gt: torch.Tensor, horizon: int = 10) -> dict[str, float]:
    p = pred[:horizon].float().cpu().numpy()
    g = gt[:horizon].float().cpu().numpy()
    l1_6d = float(np.abs(p[:, :6] - g[:, :6]).mean())
    l2_6d = float(((p[:, :6] - g[:, :6]) ** 2).mean())
    grip_err = float(((p[:, 6] > 0) != (g[:, 6] > 0)).mean())
    grip_l1 = float(np.abs(p[:, 6] - g[:, 6]).mean())
    pred_speed = float(np.abs(p[:, :6]).mean())
    gt_speed = float(np.abs(g[:, :6]).mean())
    return {
        "l1_6d": l1_6d,
        "l2_6d": l2_6d,
        "grip_err": grip_err,
        "grip_l1": grip_l1,
        "pred_speed": pred_speed,
        "gt_speed": gt_speed,
    }


@torch.inference_mode()
def probe_model(model, samples, variant_name: str, is_v2: bool, s1_use_text: bool = False, batch_size: int = 4):
    from model.component.attention import prepare_key_padding_mask
    from model.helpers.batching import randn_per_sample

    decomposer = model.specflow.decomposer
    if is_v2:
        model.variant_cfg.s1_action_use_text_at_infer = bool(s1_use_text)
        model.variant_cfg.s2_use_text_at_infer = False

    records = []
    loss_buckets = defaultdict(list)

    # Also measure action_expert cross-attention token norm / cosine between real text vs null_action_context
    xattn_diag = {}
    if is_v2:
        sample_ctx = torch.stack([s["item"]["context"] for s in samples[:8]]).to(device=model.device, dtype=model.torch_dtype)
        sample_mask = torch.stack([s["item"]["context_mask"] for s in samples[:8]]).to(device=model.device, dtype=torch.bool)
        proj_real = model.action_expert.project_context(sample_ctx)  # [8, L, C]
        null_ctx, _ = model._build_null_action_context(8, model.device, model.torch_dtype)
        proj_null = model.action_expert.project_context(null_ctx)  # [8, 1, C]
        valid_lens = sample_mask.sum(dim=1)
        real_mean = torch.stack([proj_real[i, :valid_lens[i]].mean(dim=0) for i in range(8)])
        cos = torch.nn.functional.cosine_similarity(real_mean.float(), proj_null[:, 0].float(), dim=-1)
        xattn_diag = {
            "null_raw_norm": float(model.specflow.null_action_context.float().norm().item()),
            "proj_null_norm": float(proj_null.float().norm(dim=-1).mean().item()),
            "proj_real_valid_norm": float(torch.cat([proj_real[i, :valid_lens[i]] for i in range(8)], dim=0).float().norm(dim=-1).mean().item()),
            "cos_real_vs_null_proj": float(cos.mean().item()),
            "real_token_std_across_prompts": float(real_mean.float().std(dim=0).mean().item()),
        }

    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        B = len(chunk)
        video_full, input_image, action_gt, proprio, context, context_mask, action_is_pad = unpack_batch(
            chunk, model.device, model.torch_dtype
        )
        num_video_frames = int(video_full.shape[2])

        # 1. Exact training loss breakdown on same batch (deterministic seed)
        torch.manual_seed(1000 + start)
        input_latents = model._encode_video_latents(video_full)
        first_frame_latents = input_latents[:, :, 0:1].clone()
        train_inputs = {
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "context": context,
            "context_mask": context_mask,
            "action": action_gt.to(dtype=model.torch_dtype),
            "action_is_pad": action_is_pad,
            "image_is_pad": None,
            "state": proprio,
            "fuse_vae_embedding_in_latents": bool(model.video_expert.fuse_vae_embedding_in_latents),
        }
        # Run training_loss_from_inputs in eval-mode? Wait: we want the exact training dropout behavior!
        model.train()
        _, ldict = model._training_loss_from_inputs(train_inputs, global_step=20000)
        model.eval()
        for k in ("loss_video", "loss_action", "loss_coarse", "loss_fine", "loss_fine_tf", "loss_fine_pert", "loss_fine_pred"):
            if k in ldict:
                loss_buckets[k].append(float(ldict[k].item()))

        # 2. Full Stage 1 -> Stage 2 inference + Oracle Coarse + Proprio Perturbation + V0 Text-Swap Probe!
        f_c_gt, _, _ = decomposer.decompose(action_gt)
        f_c_gt_norm = decomposer.norm_coarse(f_c_gt).to(dtype=model.torch_dtype)

        _, _, height, width = input_image.shape
        latent_t = (num_video_frames - 1) // model.vae.temporal_downsample_factor + 1
        latent_h = height // model.vae.upsampling_factor
        latent_w = width // model.vae.upsampling_factor
        first_frame_lat = model._encode_input_image_latents_tensor(input_image=input_image)
        fuse_flag = bool(model.video_expert.fuse_vae_embedding_in_latents)

        seeds = [42] * B
        latents_video = randn_per_sample(
            (model.vae.model.z_dim, latent_t, latent_h, latent_w),
            seeds=seeds, batch_size=B, rand_device="cpu",
        ).to(device=model.device, dtype=model.torch_dtype)
        latents_coarse = randn_per_sample(
            (model.specflow_cfg.num_low_freq, len(model.specflow_cfg.cont_idx)),
            seeds=seeds, batch_size=B, rand_device="cpu",
        ).to(device=model.device, dtype=model.torch_dtype)
        latents_video[:, :, 0:1] = first_frame_lat.clone()

        mask_attn = prepare_key_padding_mask(context_mask)
        video_context, full_action_context, video_cross_kv, full_action_cross_kv = (
            model._prepare_inference_cross_attention(context)
        )

        if is_v2:
            null_ctx, null_mask_attn, null_act_proj, null_act_kv = (
                model._prepare_null_action_inference_cross_attention(B, model.device, model.torch_dtype)
            )
            if s1_use_text:
                s1_raw, s1_mask, s1_proj, s1_kv = context, mask_attn, full_action_context, full_action_cross_kv
            else:
                s1_raw, s1_mask, s1_proj, s1_kv = null_ctx, null_mask_attn, null_act_proj, null_act_kv
            s2_raw, s2_mask, s2_proj, s2_kv = null_ctx, null_mask_attn, null_act_proj, null_act_kv
        else:
            s1_raw, s1_mask, s1_proj, s1_kv = context, mask_attn, full_action_context, full_action_cross_kv
            s2_raw, s2_mask, s2_proj, s2_kv = context, mask_attn, full_action_context, full_action_cross_kv

        infer_t_vid, infer_d_vid = model.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=10, device=model.device, dtype=latents_video.dtype,
        )
        infer_t_c, infer_d_c = model.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=len(infer_t_vid), device=model.device, dtype=latents_coarse.dtype,
        )

        stage1_video_kv = None
        first_frame_tokens = 0
        for step_idx, (st_v, sd_v, st_c, sd_c) in enumerate(zip(infer_t_vid, infer_d_vid, infer_t_c, infer_d_c)):
            t_vid = st_v.expand(B).to(device=model.device, dtype=latents_video.dtype)
            t_c = st_c.expand(B).to(device=model.device, dtype=latents_coarse.dtype)
            is_last = step_idx == (len(infer_t_vid) - 1)
            if is_v2:
                pred_vid, pred_c, kv_cache, first_frame_tokens = model._predict_joint_coarse_noise_asymmetric(
                    latents_video=latents_video, latents_coarse=latents_coarse,
                    timestep_video=t_vid, timestep_coarse=t_c,
                    video_context_raw=context, video_context_mask=mask_attn,
                    action_context_raw=s1_raw, action_context_mask=s1_mask,
                    fuse_vae_embedding_in_latents=fuse_flag,
                    video_context=video_context, action_context=s1_proj,
                    video_cross_kv_cache=video_cross_kv, action_cross_kv_cache=s1_kv,
                    state=proprio, return_video_kv_cache=is_last,
                )
            else:
                pred_vid, pred_c, kv_cache, first_frame_tokens = model._predict_joint_coarse_noise(
                    latents_video=latents_video, latents_coarse=latents_coarse,
                    timestep_video=t_vid, timestep_coarse=t_c,
                    context=context, context_mask=mask_attn,
                    fuse_vae_embedding_in_latents=fuse_flag,
                    video_context=video_context, action_context=full_action_context,
                    video_cross_kv_cache=video_cross_kv, action_cross_kv_cache=full_action_cross_kv,
                    state=proprio, return_video_kv_cache=is_last,
                )
            if is_last:
                stage1_video_kv = kv_cache
            latents_video = model.infer_video_scheduler.step(pred_vid, sd_v, latents_video)
            latents_coarse = model.infer_action_scheduler.step(pred_c, sd_c, latents_coarse)
            latents_video[:, :, 0:1] = first_frame_lat.clone()

        v_kv_s2, v_len_s2 = model._prepare_stage2_video_kv(
            stage1_video_kv=stage1_video_kv, first_frame_tokens=first_frame_tokens,
            first_frame_latents=first_frame_lat, context=context, context_mask=mask_attn,
            fuse_vae_embedding_in_latents=fuse_flag, video_context=video_context,
            video_cross_kv_cache=video_cross_kv,
        )

        # (A) Full prediction (Pred Coarse -> Stage 2)
        act_pred, _ = model.sample_stage2_given_coarse(
            f_c_norm=latents_coarse, video_kv_stage2=v_kv_s2, video_seq_len_stage2=v_len_s2,
            context=s2_raw, context_mask=s2_mask, action_context=s2_proj, action_cross_kv_cache=s2_kv,
            state=proprio, num_fine_steps=10, seed=seeds, rand_device="cpu",
        )

        # (B) Oracle Coarse (GT Coarse -> Stage 2)
        act_oracle, _ = model.sample_stage2_given_coarse(
            f_c_norm=f_c_gt_norm, video_kv_stage2=v_kv_s2, video_seq_len_stage2=v_len_s2,
            context=s2_raw, context_mask=s2_mask, action_context=s2_proj, action_cross_kv_cache=s2_kv,
            state=proprio, num_fine_steps=10, seed=seeds, rand_device="cpu",
        )

        # (C) Proprio perturbation sensitivity in Stage 2 (+0.05 Gaussian noise to proprio)
        torch.manual_seed(777 + start)
        proprio_pert = proprio + 0.05 * torch.randn_like(proprio)
        act_prop_pert, _ = model.sample_stage2_given_coarse(
            f_c_norm=latents_coarse, video_kv_stage2=v_kv_s2, video_seq_len_stage2=v_len_s2,
            context=s2_raw, context_mask=s2_mask, action_context=s2_proj, action_cross_kv_cache=s2_kv,
            state=proprio_pert, num_fine_steps=10, seed=seeds, rand_device="cpu",
        )

        # (D) V0_kv text-leakage check: swap prompt to a rolled/wrong task inside video_expert ONLY for V0, keep f_c_gt fixed!
        # Roll context by 1 inside batch (or invert sign if same prompt) to measure V0 text smuggling into Stage 2!
        ctx_wrong = torch.roll(context, shifts=1, dims=0)
        mask_wrong = torch.roll(context_mask, shifts=1, dims=0)
        same = (ctx_wrong - context).abs().mean(dim=(1, 2)) < 1e-4
        if same.any():
            ctx_wrong = ctx_wrong.clone()
            ctx_wrong[same] = -ctx_wrong[same]
        mask_wrong_attn = prepare_key_padding_mask(mask_wrong)
        v0_pre_w = model.video_expert.pre_dit(
            prepare_rotary_factors=False, x=first_frame_lat,
            timestep=torch.zeros(B, device=model.device, dtype=first_frame_lat.dtype),
            context=ctx_wrong, context_mask=mask_wrong_attn,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        from model.component.attention import AttentionSegment, build_structured_attention_mask
        v0_len_w = int(v0_pre_w["tokens"].shape[1])
        v0_mask_w = build_structured_attention_mask(
            query_len=v0_len_w,
            key_len=v0_len_w,
            segments=[AttentionSegment(0, v0_len_w, ((0, v0_len_w),))],
            device=v0_pre_w["tokens"].device,
        )
        v_kv_wrong = model.mot.prefill_video_cache(
            video_tokens=v0_pre_w["tokens"],
            video_freqs=v0_pre_w["freqs"],
            video_t_mod=v0_pre_w["t_mod"],
            video_context_payload={
                "context": v0_pre_w["context"],
                "mask": v0_pre_w["context_mask"],
                "kv_cache": v0_pre_w["cross_kv_cache"],
            },
            video_attention_mask=v0_mask_w,
        )
        act_v0_wrong_txt, _ = model.sample_stage2_given_coarse(
            f_c_norm=f_c_gt_norm, video_kv_stage2=v_kv_wrong, video_seq_len_stage2=v0_len_w,
            context=s2_raw, context_mask=s2_mask, action_context=s2_proj, action_cross_kv_cache=s2_kv,
            state=proprio, num_fine_steps=10, seed=seeds, rand_device="cpu",
        )

        # (E) BridgeProprio toggle ablation on v2 ONLY (keep Stage 2 state=proprio, toggle Bridge state=None)
        act_no_bridge_prop = None
        if is_v2:
            model.variant_cfg.bridge_use_proprio = False
            act_no_bridge_prop, _ = model.sample_stage2_given_coarse(
                f_c_norm=latents_coarse, video_kv_stage2=v_kv_s2, video_seq_len_stage2=v_len_s2,
                context=s2_raw, context_mask=s2_mask, action_context=s2_proj, action_cross_kv_cache=s2_kv,
                state=proprio, num_fine_steps=10, seed=seeds, rand_device="cpu",
            )
            model.variant_cfg.bridge_use_proprio = True

        # Per-sample records
        fc_err_6d = (latents_coarse[:, :, :6].float() - f_c_gt_norm[:, :, :6].float()).abs().mean(dim=(1, 2))
        fc_err_grip = (
            (latents_coarse[:, :, 6].float() - f_c_gt_norm[:, :, 6].float()).abs().mean(dim=1)
            if latents_coarse.shape[2] == 7
            else torch.zeros(B, device=model.device)
        )

        for i, s in enumerate(chunk):
            m_pred = metrics_from_pred(act_pred[i], action_gt[i], 10)
            m_ora = metrics_from_pred(act_oracle[i], action_gt[i], 10)
            prop_shift = float((act_prop_pert[i, :10, :6].float() - act_pred[i, :10, :6].float()).abs().mean().item())
            v0_txt_shift = float((act_v0_wrong_txt[i, :10, :6].float() - act_oracle[i, :10, :6].float()).abs().mean().item())
            v0_txt_grip_flip = float(((act_v0_wrong_txt[i, :10, 6] > 0) != (act_oracle[i, :10, 6] > 0)).float().mean().item())
            rec = {
                "variant": variant_name,
                "idx": s["idx"],
                "tag": s["tag"],
                "group": s["group"],
                "bucket": s["bucket"],
                "fc_l1_6d": float(fc_err_6d[i].item()),
                "fc_l1_grip": float(fc_err_grip[i].item()),
                "pred": m_pred,
                "oracle": m_ora,
                "prop_pert_shift_6d": prop_shift,
                "v0_text_leak_shift_6d": v0_txt_shift,
                "v0_text_leak_grip_flip": v0_txt_grip_flip,
            }
            if act_no_bridge_prop is not None:
                rec["no_bridge_prop"] = metrics_from_pred(act_no_bridge_prop[i], action_gt[i], 10)
                rec["bridge_prop_delta_6d"] = float(
                    (act_no_bridge_prop[i, :10, :6].float() - act_pred[i, :10, :6].float()).abs().mean().item()
                )
            records.append(rec)

    loss_summary = {k: float(np.mean(v)) for k, v in loss_buckets.items()}
    return {"records": records, "loss_summary": loss_summary, "xattn_diag": xattn_diag}


def main():
    samples = collect_samples(V1_RUN / "dataset_stats.json", V1_RUN / "config.yaml", per_bucket=3)

    results = {}
    # 1. Probe v1
    m_v1 = load_specflow_model(V1_RUN)
    results["v1"] = probe_model(m_v1, samples, "v1", is_v2=False)
    del m_v1
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Probe v2 (s1_use_text=False AND s1_use_text=True)
    m_v2 = load_specflow_model(V2_RUN)
    results["v2_notext"] = probe_model(m_v2, samples, "v2_notext", is_v2=True, s1_use_text=False)
    results["v2_s1text"] = probe_model(m_v2, samples, "v2_s1text", is_v2=True, s1_use_text=True)
    del m_v2
    gc.collect()
    torch.cuda.empty_cache()

    out_json = OUT_DIR / "causal_probe_v1_vs_v2.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_json}", flush=True)

    # Print concise executive summary right away
    for vname in ("v1", "v2_notext", "v2_s1text"):
        recs = results[vname]["records"]
        ls = results[vname]["loss_summary"]
        print(f"\n================ {vname} (n={len(recs)}) ================")
        print("  Train-mode batch losses:", {k: round(v, 4) for k, v in ls.items()})
        if results[vname]["xattn_diag"]:
            print("  ActionDiT cross-attn diag:", {k: round(v, 4) for k, v in results[vname]["xattn_diag"].items()})
        for label, filt in [
            ("ALL", lambda r: True),
            ("REGRESSED (10_4,10_6,sp1)", lambda r: r["group"] == "regressed"),
            ("IMPROVED (g3,10_8,10_2)", lambda r: r["group"] == "improved"),
            ("BUCKET: trans", lambda r: r["bucket"] == "trans"),
            ("BUCKET: near_static", lambda r: r["bucket"] == "near_static"),
            ("BUCKET: active", lambda r: r["bucket"] == "active"),
        ]:
            sub = [r for r in recs if filt(r)]
            if not sub:
                continue
            fc6 = np.mean([r["fc_l1_6d"] for r in sub])
            p6 = np.mean([r["pred"]["l1_6d"] for r in sub])
            o6 = np.mean([r["oracle"]["l1_6d"] for r in sub])
            pg = np.mean([r["pred"]["grip_err"] for r in sub]) * 100
            og = np.mean([r["oracle"]["grip_err"] for r in sub]) * 100
            sp_ratio = np.mean([r["pred"]["pred_speed"] for r in sub]) / max(np.mean([r["pred"]["gt_speed"] for r in sub]), 1e-6)
            pr_sh = np.mean([r["prop_pert_shift_6d"] for r in sub])
            v0_sh = np.mean([r["v0_text_leak_shift_6d"] for r in sub])
            print(
                f"  {label:26s}: fc_6D={fc6:.4f} | pred_6D={p6:.4f} (ora={o6:.4f}) | "
                f"grip_err={pg:4.2f}% (ora={og:4.2f}%) | spd_ratio={sp_ratio:.3f} | "
                f"prop_sens={pr_sh:.4f} | v0_txt_leak={v0_sh:.4f}"
            )


if __name__ == "__main__":
    main()
