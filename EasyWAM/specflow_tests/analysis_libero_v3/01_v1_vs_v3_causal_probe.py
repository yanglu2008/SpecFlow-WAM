#!/usr/bin/env python3
"""Causal GPU probe comparing SpecFlow-WAM v1 vs v3 (3-Expert + context state + 7D GripIn + gentle M3b).

Runs on a single GPU WITHOUT loading T5-XXL (~14-15 GB VRAM peak, one model loaded at a time).
Directly tests all 4 root-cause hypotheses on identical stratified real LIBERO chunks:
  1. Stage-1 vs Stage-2 error attribution & 6D-Pose vs Dim-6 Gripper decomposition (H=10 & H=32)
  2. Coarse perturbation robustness curve (sigma in {0.0, 0.12, 0.25, 0.50}) -> Exposure Bias test
  3. `state_position: context` vs `sequence`: proprio sensitivity (Stage 1 & Stage 2), token norms,
     and exact softmax cross-attention mass on `state_token` across Video/Coarse/Fine experts
  4. Text sensitivity (keeping proprio fixed), Bridge `KV_2` vs `a_lp` reliance, and Stage-1/2 ODE step check
  5. Exact training-mode loss breakdown (loss_video, loss_coarse, loss_fine_{tf,pert,pred}) on identical batches
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

PROJECT_ROOT = Path("/home/ylu/world-model/SpecFlow-WAM/EasyWAM")
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT / "src"))

OUT_DIR = PROJECT_ROOT / "specflow_tests/analysis_libero_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

V1_RUN = PROJECT_ROOT / "runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06"
V3_RUN = PROJECT_ROOT / "runs/libero_specflow_wam_3expert_mot_joint_wan22/2026-12-13_02-41-27"

TARGET_PROMPTS = {
    # Top regressed tasks in v3 vs v1
    "put the white mug on the plate and put the chocolate pudding to the right of the plate": ("10_6", "regressed"),
    "pick up the black bowl on the ramekin and place it on the plate": ("spatial_5", "regressed"),
    "put the white mug on the left plate and put the yellow and white mug on the right plate": ("10_4", "regressed"),
    "put both the alphabet soup and the cream cheese box in the basket": ("10_7", "regressed"),
    "put the wine bottle on the rack": ("goal_9", "regressed"),
    "open the top drawer and put the bowl inside": ("goal_3", "regressed"),
    # Top improved tasks in v3 vs v1
    "put both moka pots on the stove": ("10_8", "improved"),
    "turn on the stove and put the moka pot on it": ("10_2", "improved"),
    "put both the alphabet soup and the tomato sauce in the basket": ("10_0", "improved"),
    # Easy control
    "pick up the alphabet soup and place it in the basket": ("object_0", "ctrl"),
}


def collect_samples(stats_path: Path, cfg_path: Path, per_bucket: int = 2):
    cache_pt = OUT_DIR / "_tmp_work" / f"samples_cache_pb{per_bucket}.pt"
    if cache_pt.is_file():
        print(f"Loading cached samples from {cache_pt}", flush=True)
        return torch.load(cache_pt, map_location="cpu", weights_only=False)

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
        if checked >= 8000 or all_full():
            break
        checked += 1
        if checked % 2000 == 0:
            print(f"  scanned {checked} entries, found {sum(len(v) for v in selected.values())} samples...", flush=True)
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
    flat = [x for key in sorted(selected.keys()) for x in selected[key]]
    print(f"Decoding {len(flat)} selected samples (scanned {checked} metadata entries)...", flush=True)
    for k_i, (idx, tag, group, bucket) in enumerate(flat):
        samples.append({
            "idx": idx,
            "tag": tag,
            "group": group,
            "bucket": bucket,
            "item": ds[idx],
        })
        if (k_i + 1) % 20 == 0 or (k_i + 1) == len(flat):
            print(f"  decoded {k_i + 1}/{len(flat)} samples", flush=True)
    torch.save(samples, cache_pt)
    print(f"Saved sample cache to {cache_pt}", flush=True)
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
    action_is_pad = (
        torch.stack([s["item"]["action_is_pad"] for s in chunk]).to(device=device, dtype=torch.bool)
        if "action_is_pad" in chunk[0]["item"]
        else None
    )
    return video_full, input_image, action_gt, proprio, context, context_mask, action_is_pad


def metrics_from_pred(pred: torch.Tensor, gt: torch.Tensor, horizon: int) -> dict[str, float]:
    p = pred[:horizon].float().cpu().numpy()
    g = gt[:horizon].float().cpu().numpy()
    diff = p - g
    return {
        "l1_all": float(np.abs(diff).mean()),
        "l2_all": float((diff ** 2).mean()),
        "l1_6d": float(np.abs(diff[:, :6]).mean()),
        "l2_6d": float((diff[:, :6] ** 2).mean()),
        "grip_l1": float(np.abs(diff[:, 6]).mean()),
        "grip_l2": float((diff[:, 6] ** 2).mean()),
        "grip_err": float(((p[:, 6] > 0) != (g[:, 6] > 0)).mean()),
        "grip_abs_mean": float(np.abs(p[:, 6]).mean()),
        "pred_speed": float(np.abs(p[:, :6]).mean()),
        "gt_speed": float(np.abs(g[:, :6]).mean()),
    }


def _prepare_contexts_for_variant(model, is_v3: bool, context_raw, context_mask_raw, proprio):
    from model.component.attention import prepare_key_padding_mask

    ctx, mask = model._append_state_to_context(context_raw, context_mask_raw, proprio)
    mask_attn = prepare_key_padding_mask(mask)
    vid_ctx, coarse_ctx, vid_kv, coarse_kv = model._prepare_inference_cross_attention(ctx)
    if is_v3:
        fine_ctx, fine_kv = model._prepare_fine_inference_cross_attention(ctx)
    else:
        fine_ctx, fine_kv = coarse_ctx, coarse_kv
    return ctx, mask, mask_attn, vid_ctx, coarse_ctx, fine_ctx, vid_kv, coarse_kv, fine_kv


def _run_stage1(
    model,
    is_v3: bool,
    first_frame_lat,
    num_video_frames: int,
    ctx,
    mask_attn,
    vid_ctx,
    coarse_ctx,
    vid_kv,
    coarse_kv,
    proprio,
    seeds,
    num_steps: int = 10,
):
    from model.helpers.batching import randn_per_sample

    B = first_frame_lat.shape[0]
    _, _, _, lh, lw = first_frame_lat.shape
    latent_t = (num_video_frames - 1) // model.vae.temporal_downsample_factor + 1
    fuse_flag = bool(model.video_expert.fuse_vae_embedding_in_latents)

    latents_video = randn_per_sample(
        (model.vae.model.z_dim, latent_t, lh, lw),
        seeds=seeds,
        batch_size=B,
        rand_device="cpu",
    ).to(device=model.device, dtype=model.torch_dtype)
    latents_coarse = randn_per_sample(
        (model.specflow_cfg.num_low_freq, len(model.specflow_cfg.cont_idx)),
        seeds=seeds,
        batch_size=B,
        rand_device="cpu",
    ).to(device=model.device, dtype=model.torch_dtype)
    latents_video[:, :, 0:1] = first_frame_lat.clone()

    infer_t_vid, infer_d_vid = model.infer_video_scheduler.build_inference_schedule(
        num_inference_steps=num_steps, device=model.device, dtype=latents_video.dtype
    )
    infer_t_c, infer_d_c = model.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=len(infer_t_vid), device=model.device, dtype=latents_coarse.dtype
    )

    stage1_video_kv = None
    first_frame_tokens = 0
    for step_idx, (st_v, sd_v, st_c, sd_c) in enumerate(
        zip(infer_t_vid, infer_d_vid, infer_t_c, infer_d_c)
    ):
        t_vid = st_v.expand(B).to(device=model.device, dtype=latents_video.dtype)
        t_c = st_c.expand(B).to(device=model.device, dtype=latents_coarse.dtype)
        is_last = step_idx == (len(infer_t_vid) - 1)
        pred_vid, pred_c, kv_cache, first_frame_tokens = model._predict_joint_coarse_noise(
            latents_video=latents_video,
            latents_coarse=latents_coarse,
            timestep_video=t_vid,
            timestep_coarse=t_c,
            context=ctx,
            context_mask=mask_attn,
            fuse_vae_embedding_in_latents=fuse_flag,
            video_context=vid_ctx,
            action_context=coarse_ctx,
            video_cross_kv_cache=vid_kv,
            action_cross_kv_cache=coarse_kv,
            state=proprio,
            return_video_kv_cache=is_last,
        )
        if is_last:
            stage1_video_kv = kv_cache
        latents_video = model.infer_video_scheduler.step(pred_vid, sd_v, latents_video)
        latents_coarse = model.infer_action_scheduler.step(pred_c, sd_c, latents_coarse)
        latents_video[:, :, 0:1] = first_frame_lat.clone()

    v_kv_s2, v_len_s2 = model._prepare_stage2_video_kv(
        stage1_video_kv=stage1_video_kv,
        first_frame_tokens=first_frame_tokens,
        first_frame_latents=first_frame_lat,
        context=ctx,
        context_mask=mask_attn,
        fuse_vae_embedding_in_latents=fuse_flag,
        video_context=vid_ctx,
        video_cross_kv_cache=vid_kv,
    )
    return latents_coarse, v_kv_s2, v_len_s2


def _run_stage2(
    model,
    is_v3: bool,
    f_c_norm,
    v_kv_s2,
    v_len_s2,
    ctx,
    mask_attn,
    coarse_ctx,
    coarse_kv,
    fine_ctx,
    fine_kv,
    proprio,
    seeds,
    num_fine_steps: int = 10,
):
    if is_v3:
        act, a_lp = model.sample_stage2_given_coarse(
            f_c_norm=f_c_norm,
            video_kv_stage2=v_kv_s2,
            video_seq_len_stage2=v_len_s2,
            context=ctx,
            context_mask=mask_attn,
            coarse_context=coarse_ctx,
            coarse_cross_kv_cache=coarse_kv,
            action_context=fine_ctx,
            action_cross_kv_cache=fine_kv,
            state=proprio,
            num_fine_steps=num_fine_steps,
            seed=seeds,
            rand_device="cpu",
        )
    else:
        act, a_lp = model.sample_stage2_given_coarse(
            f_c_norm=f_c_norm,
            video_kv_stage2=v_kv_s2,
            video_seq_len_stage2=v_len_s2,
            context=ctx,
            context_mask=mask_attn,
            action_context=coarse_ctx,
            action_cross_kv_cache=coarse_kv,
            state=proprio,
            num_fine_steps=num_fine_steps,
            seed=seeds,
            rand_device="cpu",
        )
    return act, a_lp


@torch.inference_mode()
def measure_context_state_attention(model, samples_chunk):
    """Measure exact state_token norm & softmax cross-attention mass in v3 (state_position=context)."""
    video_full, input_image, action_gt, proprio, context_raw, context_mask_raw, _ = unpack_batch(
        samples_chunk, model.device, model.torch_dtype
    )
    B = proprio.shape[0]
    state_tok_raw = model.state_encoder(proprio.unsqueeze(1))  # [B, 1, 4096]
    ctx_full, mask_full = model._append_state_to_context(context_raw, context_mask_raw, proprio)
    # ctx_full: [B, L+1, 4096], state is at index -1
    valid_lens = context_mask_raw.sum(dim=1)  # [B]

    raw_text_norms = [
        context_raw[i, : valid_lens[i]].float().norm(dim=-1).mean().item() for i in range(B)
    ]
    raw_state_norms = state_tok_raw[:, 0].float().norm(dim=-1).tolist()

    diag = {
        "valid_text_len_mean": float(valid_lens.float().mean().item()),
        "raw_text_tok_norm": float(np.mean(raw_text_norms)),
        "raw_state_tok_norm": float(np.mean(raw_state_norms)),
        "raw_norm_ratio_state_over_text": float(np.mean(raw_state_norms) / max(np.mean(raw_text_norms), 1e-6)),
        "experts": {},
    }

    # Measure projected token norms + exact softmax cross-attention weight on the last (state) token
    # across layers [0, 5, 10, 15, 20, 25, 29]
    first_frame_lat = model._encode_input_image_latents_tensor(input_image=input_image)
    f_c_gt, _, _ = model.specflow.decomposer.decompose(action_gt)
    f_c_gt_norm = model.specflow.decomposer.norm_coarse(f_c_gt).to(dtype=model.torch_dtype)
    a_lp = model.specflow.decomposer.lift(model.specflow.decomposer.denorm_coarse(f_c_gt_norm))
    delta_f = model.specflow.decomposer.norm_fine(action_gt - a_lp).to(dtype=model.torch_dtype)

    # Probe each expert's cross-attention weights using forward hooks on norm3 input!
    layer_ids = [0, 5, 10, 15, 20, 25, 29]
    for ename, expert in [
        ("video", model.video_expert),
        ("coarse", model.coarse_expert),
        ("fine", model.fine_expert),
    ]:
        proj = expert.project_context(ctx_full)  # [B, L+1, C]
        pt_norms = [proj[i, : valid_lens[i]].float().norm(dim=-1).mean().item() for i in range(B)]
        ps_norms = proj[:, -1].float().norm(dim=-1).tolist()
        cos_list = []
        for i in range(B):
            tm = proj[i, : valid_lens[i]].float().mean(dim=0, keepdim=True)
            st = proj[i, -1:].float()
            cos_list.append(float(F.cosine_similarity(tm, st, dim=-1).item()))

        # Run a dummy query (actual input tokens at t=500) through expert blocks to capture cross-attn q
        attn_mass_by_layer = {}
        hooks = []

        def make_hook(li, blk, proj_ctx):
            def _hook(mod, inp, out):
                ca = blk.cross_attn
                q = ca.norm_q(out)  # out IS ca.q(x_in): [B, Q, H*Dh]
                k = ca.norm_k(ca.k(proj_ctx))  # [B, K, H*Dh]
                H = ca.num_heads
                Dh = ca.attn_head_dim
                q = q.view(B, -1, H, Dh).transpose(1, 2).float()  # [B, H, Q, Dh]
                k = k.view(B, -1, H, Dh).transpose(1, 2).float()  # [B, H, K, Dh]
                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh)  # [B, H, Q, K]
                # mask invalid keys
                m_inv = ~mask_full[:, None, None, :]  # [B, 1, 1, K]
                scores = scores.masked_fill(m_inv, -1e9)
                probs = torch.softmax(scores, dim=-1)  # [B, H, Q, K]
                state_mass = probs[:, :, :, -1]  # [B, H, Q]
                # Uniform baseline = 1 / (valid_len + 1)
                unif = (1.0 / (valid_lens.float() + 1.0)).mean().item()
                attn_mass_by_layer[li] = {
                    "mean": float(state_mass.mean().item()),
                    "max_head": float(state_mass.mean(dim=(0, 2)).max().item()),
                    "uniform_baseline": float(unif),
                }
            return _hook

        for li in layer_ids:
            blk = expert.blocks[li]
            hooks.append(blk.cross_attn.q.register_forward_hook(make_hook(li, blk, proj)))

        # Trigger one forward pass of each expert
        t500 = torch.full((B,), 500.0, device=model.device, dtype=model.torch_dtype)
        from model.component.attention import prepare_key_padding_mask
        m_attn = prepare_key_padding_mask(mask_full)
        try:
            if ename == "video":
                vpre = model.video_expert.pre_dit(
                    prepare_rotary_factors=False,
                    x=first_frame_lat,
                    timestep=torch.zeros(B, device=model.device, dtype=model.torch_dtype),
                    context=ctx_full,
                    context_mask=m_attn,
                    fuse_vae_embedding_in_latents=bool(model.video_expert.fuse_vae_embedding_in_latents),
                )
                from model.component.attention import AttentionSegment, build_structured_attention_mask
                vlen = int(vpre["tokens"].shape[1])
                vmask = build_structured_attention_mask(vlen, vlen, [AttentionSegment(0, vlen, ((0, vlen),))], vpre["tokens"].device)
                model.mot.prefill_video_cache(
                    video_tokens=vpre["tokens"], video_freqs=vpre["freqs"], video_t_mod=vpre["t_mod"],
                    video_context_payload={"context": vpre["context"], "mask": vpre["context_mask"]},
                    video_attention_mask=vmask,
                )
            elif ename == "coarse":
                vpre = model.video_expert.pre_dit(
                    prepare_rotary_factors=False,
                    x=first_frame_lat,
                    timestep=torch.zeros(B, device=model.device, dtype=model.torch_dtype),
                    context=ctx_full,
                    context_mask=m_attn,
                    fuse_vae_embedding_in_latents=bool(model.video_expert.fuse_vae_embedding_in_latents),
                )
                from model.component.attention import AttentionSegment, build_structured_attention_mask
                vlen = int(vpre["tokens"].shape[1])
                vmask = build_structured_attention_mask(vlen, vlen, [AttentionSegment(0, vlen, ((0, vlen),))], vpre["tokens"].device)
                vkv = model.mot.prefill_video_cache(
                    video_tokens=vpre["tokens"], video_freqs=vpre["freqs"], video_t_mod=vpre["t_mod"],
                    video_context_payload={"context": vpre["context"], "mask": vpre["context_mask"]},
                    video_attention_mask=vmask,
                )
                model.encode_coarse_kv(f_c_gt_norm, vkv, vlen, ctx_full, m_attn)
            elif ename == "fine":
                vpre = model.video_expert.pre_dit(
                    prepare_rotary_factors=False,
                    x=first_frame_lat,
                    timestep=torch.zeros(B, device=model.device, dtype=model.torch_dtype),
                    context=ctx_full,
                    context_mask=m_attn,
                    fuse_vae_embedding_in_latents=bool(model.video_expert.fuse_vae_embedding_in_latents),
                )
                from model.component.attention import AttentionSegment, build_structured_attention_mask
                vlen = int(vpre["tokens"].shape[1])
                vmask = build_structured_attention_mask(vlen, vlen, [AttentionSegment(0, vlen, ((0, vlen),))], vpre["tokens"].device)
                vkv = model.mot.prefill_video_cache(
                    video_tokens=vpre["tokens"], video_freqs=vpre["freqs"], video_t_mod=vpre["t_mod"],
                    video_context_payload={"context": vpre["context"], "mask": vpre["context_mask"]},
                    video_attention_mask=vmask,
                )
                ckv = model.encode_coarse_kv(f_c_gt_norm, vkv, vlen, ctx_full, m_attn)
                pkv, plen = model._concat_prefix_kv(vkv, ckv)
                model._forward_stage2_fine(delta_f, t500, a_lp, pkv, plen, ctx_full, m_attn, state=proprio)
        finally:
            for h in hooks:
                h.remove()

        diag["experts"][ename] = {
            "proj_text_norm": float(np.mean(pt_norms)),
            "proj_state_norm": float(np.mean(ps_norms)),
            "proj_ratio_state_over_text": float(np.mean(ps_norms) / max(np.mean(pt_norms), 1e-6)),
            "cos_proj_text_vs_state": float(np.mean(cos_list)),
            "state_attn_mass_by_layer": attn_mass_by_layer,
            "state_attn_mass_mean": float(np.mean([v["mean"] for v in attn_mass_by_layer.values()])) if attn_mass_by_layer else 0.0,
        }
    return diag


@torch.inference_mode()
def probe_model(model, samples, variant_name: str, is_v3: bool, batch_size: int = 4):
    decomposer = model.specflow.decomposer
    records = []
    loss_buckets = defaultdict(list)
    pert_curve = defaultdict(lambda: defaultdict(list))
    step_ablation = defaultdict(lambda: defaultdict(list))
    bridge_ablation = defaultdict(list)

    ctx_state_diag = None
    if is_v3:
        ctx_state_diag = measure_context_state_attention(model, samples[:4])
        print(f"  [v3] state_position=context diag: raw_ratio={ctx_state_diag['raw_norm_ratio_state_over_text']:.3f}, "
              f"attn_mass={{k: round(v['state_attn_mass_mean'],4) for k,v in ctx_state_diag['experts'].items()}}", flush=True)

    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        B = len(chunk)
        video_full, input_image, action_gt, proprio, context_raw, context_mask_raw, action_is_pad = unpack_batch(
            chunk, model.device, model.torch_dtype
        )
        num_video_frames = int(video_full.shape[2])
        seeds = [42] * B

        # 1. Exact training loss breakdown on identical batch
        torch.manual_seed(1000 + start)
        input_latents = model._encode_video_latents(video_full)
        first_frame_lat_train = input_latents[:, :, 0:1].clone()
        ctx_tr, mask_tr = model._append_state_to_context(context_raw, context_mask_raw, proprio)
        train_inputs = {
            "input_latents": input_latents,
            "first_frame_latents": first_frame_lat_train,
            "context": ctx_tr,
            "context_mask": mask_tr,
            "action": action_gt.to(dtype=model.torch_dtype),
            "action_is_pad": action_is_pad,
            "image_is_pad": None,
            "state": proprio,
            "fuse_vae_embedding_in_latents": bool(model.video_expert.fuse_vae_embedding_in_latents),
        }
        model.train()
        _, ldict = model._training_loss_from_inputs(train_inputs, global_step=20000)
        model.eval()
        for k in ("loss_video", "loss_action", "loss_coarse", "loss_fine", "loss_fine_tf", "loss_fine_pert", "loss_fine_pred"):
            if k in ldict:
                loss_buckets[k].append(float(ldict[k].item()))

        # 2. Inference setup
        f_c_gt, _, _ = decomposer.decompose(action_gt)
        f_c_gt_norm = decomposer.norm_coarse(f_c_gt).to(dtype=model.torch_dtype)
        first_frame_lat = model._encode_input_image_latents_tensor(input_image=input_image)

        ctx, mask, mask_attn, vid_ctx, coarse_ctx, fine_ctx, vid_kv, coarse_kv, fine_kv = (
            _prepare_contexts_for_variant(model, is_v3, context_raw, context_mask_raw, proprio)
        )

        # (A) Standard 10-step Stage 1 -> 10-step Stage 2
        latents_coarse, v_kv_s2, v_len_s2 = _run_stage1(
            model, is_v3, first_frame_lat, num_video_frames,
            ctx, mask_attn, vid_ctx, coarse_ctx, vid_kv, coarse_kv, proprio, seeds, num_steps=10,
        )
        act_pred, a_lp_pred = _run_stage2(
            model, is_v3, latents_coarse, v_kv_s2, v_len_s2,
            ctx, mask_attn, coarse_ctx, coarse_kv, fine_ctx, fine_kv, proprio, seeds, num_fine_steps=10,
        )

        # (B) Oracle GT Coarse -> Stage 2
        act_oracle, _ = _run_stage2(
            model, is_v3, f_c_gt_norm, v_kv_s2, v_len_s2,
            ctx, mask_attn, coarse_ctx, coarse_kv, fine_ctx, fine_kv, proprio, seeds, num_fine_steps=10,
        )

        # (C) Exposure Bias stress test on first 32 samples (8 batches): perturb f_c_gt_norm by sigma in {0.12, 0.25, 0.50}
        if start < 32:
            for sig_str, sig in [("0.00", 0.0), ("0.12", 0.12), ("0.25", 0.25), ("0.50", 0.50)]:
                if sig == 0.0:
                    act_p = act_oracle
                else:
                    torch.manual_seed(555 + start)
                    eps = torch.randn_like(f_c_gt_norm) * sig
                    act_p, _ = _run_stage2(
                        model, is_v3, f_c_gt_norm + eps, v_kv_s2, v_len_s2,
                        ctx, mask_attn, coarse_ctx, coarse_kv, fine_ctx, fine_kv, proprio, seeds, num_fine_steps=10,
                    )
                for i in range(B):
                    m10 = metrics_from_pred(act_p[i], action_gt[i], 10)
                    m32 = metrics_from_pred(act_p[i], action_gt[i], 32)
                    pert_curve[sig_str]["l2_all_32"].append(m32["l2_all"])
                    pert_curve[sig_str]["l1_6d_10"].append(m10["l1_6d"])
                    pert_curve[sig_str]["l2_6d_10"].append(m10["l2_6d"])
                    pert_curve[sig_str]["grip_err_10"].append(m10["grip_err"])
                    pert_curve[sig_str]["grip_l2_32"].append(m32["grip_l2"])

        # (D) Proprio sensitivity (SHUFFLE proprio within batch + small +0.10 noise) for BOTH Stage 1 and Stage 2!
        # CRITICAL: re-prepare context for state_position="context" so proprio actually changes!
        prop_shuf = torch.roll(proprio, shifts=1, dims=0)
        ctx_ps, _, mask_ps, vid_ctx_ps, coarse_ctx_ps, fine_ctx_ps, vid_kv_ps, coarse_kv_ps, fine_kv_ps = (
            _prepare_contexts_for_variant(model, is_v3, context_raw, context_mask_raw, prop_shuf)
        )
        # Stage 2 proprio shift (fixed f_c_gt & v_kv_s2)
        act_s2_prop_shuf, _ = _run_stage2(
            model, is_v3, f_c_gt_norm, v_kv_s2, v_len_s2,
            ctx_ps, mask_ps, coarse_ctx_ps, coarse_kv_ps, fine_ctx_ps, fine_kv_ps, prop_shuf, seeds, num_fine_steps=10,
        )
        # Stage 1 proprio shift (first 24 samples to save time)
        fc_prop_shuf_shift = torch.zeros(B, device=model.device)
        if start < 24:
            fc_ps, _, _ = _run_stage1(
                model, is_v3, first_frame_lat, num_video_frames,
                ctx_ps, mask_ps, vid_ctx_ps, coarse_ctx_ps, vid_kv_ps, coarse_kv_ps, prop_shuf, seeds, num_steps=10,
            )
            fc_prop_shuf_shift = (fc_ps[:, :, :6].float() - latents_coarse[:, :, :6].float()).abs().mean(dim=(1, 2))

        # (E) Text sensitivity (roll T5 text ONLY, keep true proprio!) on first 24 samples
        fc_txt_shuf_shift = torch.zeros(B, device=model.device)
        act_s2_txt_shuf = None
        if start < 24:
            ctx_raw_shuf = torch.roll(context_raw, shifts=1, dims=0)
            mask_raw_shuf = torch.roll(context_mask_raw, shifts=1, dims=0)
            same = (ctx_raw_shuf - context_raw).abs().mean(dim=(1, 2)) < 1e-4
            if same.any():
                ctx_raw_shuf = ctx_raw_shuf.clone()
                ctx_raw_shuf[same] = -ctx_raw_shuf[same]
            ctx_ts, _, mask_ts, vid_ctx_ts, coarse_ctx_ts, fine_ctx_ts, vid_kv_ts, coarse_kv_ts, fine_kv_ts = (
                _prepare_contexts_for_variant(model, is_v3, ctx_raw_shuf, mask_raw_shuf, proprio)
            )
            fc_ts, _, _ = _run_stage1(
                model, is_v3, first_frame_lat, num_video_frames,
                ctx_ts, mask_ts, vid_ctx_ts, coarse_ctx_ts, vid_kv_ts, coarse_kv_ts, proprio, seeds, num_steps=10,
            )
            fc_txt_shuf_shift = (fc_ts[:, :, :6].float() - latents_coarse[:, :, :6].float()).abs().mean(dim=(1, 2))
            act_s2_txt_shuf, _ = _run_stage2(
                model, is_v3, f_c_gt_norm, v_kv_s2, v_len_s2,
                ctx_ts, mask_ts, coarse_ctx_ts, coarse_kv_ts, fine_ctx_ts, fine_kv_ts, proprio, seeds, num_fine_steps=10,
            )

        # (F) Bridge KV_2 vs a_lp reliance ablation (first 24 samples): roll KV_2 vs roll a_lp inside Stage 2
        if start < 24:
            a_lp_gt = decomposer.lift(decomposer.denorm_coarse(f_c_gt_norm))
            ckv_gt = model.encode_coarse_kv(
                f_c_cond_norm=f_c_gt_norm,
                video_kv_stage2=v_kv_s2,
                video_seq_len_stage2=v_len_s2,
                context=ctx,
                context_mask=mask_attn,
                action_context=coarse_ctx,
                action_cross_kv_cache=coarse_kv,
            )
            ckv_roll = [{"k": torch.roll(d["k"], 1, dims=0), "v": torch.roll(d["v"], 1, dims=0)} for d in ckv_gt]
            pkv_roll_kv, plen_rk = model._concat_prefix_kv(v_kv_s2, ckv_roll)
            pkv_gt, plen_gt = model._concat_prefix_kv(v_kv_s2, ckv_gt)

            from model.helpers.batching import randn_per_sample
            infer_t_f, infer_d_f = model.infer_action_scheduler.build_inference_schedule(
                num_inference_steps=10, device=model.device, dtype=f_c_gt_norm.dtype
            )
            # Helper to run Stage 2 ODE with custom prefix_kv and custom a_lp_cond
            def _s2_custom(pkv, plen, a_lp_in):
                lf = randn_per_sample((model.specflow_cfg.horizon, model.specflow_cfg.action_dim), seeds=seeds, batch_size=B, rand_device="cpu").to(device=model.device, dtype=f_c_gt_norm.dtype)
                for stf, sdf in zip(infer_t_f, infer_d_f):
                    tf = stf.expand(B).to(device=model.device, dtype=f_c_gt_norm.dtype)
                    pf = model._forward_stage2_fine(
                        delta_f_t=lf, timestep_fine=tf, a_lp_cond=a_lp_in,
                        prefix_kv=pkv, prefix_len=plen, context=ctx, context_mask=mask_attn,
                        action_context=fine_ctx, action_cross_kv_cache=fine_kv, state=proprio,
                    )
                    lf = model.infer_action_scheduler.step(pf, sdf, lf)
                return decomposer.reconstruct(f_c_gt_norm, lf)

            act_roll_kv2 = _s2_custom(pkv_roll_kv, plen_rk, a_lp_gt)
            act_roll_alp = _s2_custom(pkv_gt, plen_gt, torch.roll(a_lp_gt, 1, dims=0))
            bridge_ablation["roll_kv2_shift_6d"].append(float((act_roll_kv2[:, :10, :6] - act_oracle[:, :10, :6]).abs().mean().item()))
            bridge_ablation["roll_alp_shift_6d"].append(float((act_roll_alp[:, :10, :6] - act_oracle[:, :10, :6]).abs().mean().item()))
            bridge_ablation["roll_kv2_shift_grip"].append(float((act_roll_kv2[:, :10, 6] - act_oracle[:, :10, 6]).abs().mean().item()))
            bridge_ablation["roll_alp_shift_grip"].append(float((act_roll_alp[:, :10, 6] - act_oracle[:, :10, 6]).abs().mean().item()))

        # (G) ODE inference step ablation on first 24 samples for v3
        if is_v3 and start < 24:
            act_s2_20, _ = _run_stage2(
                model, is_v3, latents_coarse, v_kv_s2, v_len_s2,
                ctx, mask_attn, coarse_ctx, coarse_kv, fine_ctx, fine_kv, proprio, seeds, num_fine_steps=20,
            )
            fc_20, v_kv_20, v_len_20 = _run_stage1(
                model, is_v3, first_frame_lat, num_video_frames,
                ctx, mask_attn, vid_ctx, coarse_ctx, vid_kv, coarse_kv, proprio, seeds, num_steps=20,
            )
            act_s1_20, _ = _run_stage2(
                model, is_v3, fc_20, v_kv_20, v_len_20,
                ctx, mask_attn, coarse_ctx, coarse_kv, fine_ctx, fine_kv, proprio, seeds, num_fine_steps=10,
            )
            for i in range(B):
                step_ablation["s1_10_s2_10"]["l2_32"].append(metrics_from_pred(act_pred[i], action_gt[i], 32)["l2_all"])
                step_ablation["s1_10_s2_20"]["l2_32"].append(metrics_from_pred(act_s2_20[i], action_gt[i], 32)["l2_all"])
                step_ablation["s1_20_s2_10"]["l2_32"].append(metrics_from_pred(act_s1_20[i], action_gt[i], 32)["l2_all"])
                step_ablation["s1_10_s2_10"]["fc_l1_6d"].append(float((latents_coarse[i, :, :6].float() - f_c_gt_norm[i, :, :6].float()).abs().mean().item()))
                step_ablation["s1_20_s2_10"]["fc_l1_6d"].append(float((fc_20[i, :, :6].float() - f_c_gt_norm[i, :, :6].float()).abs().mean().item()))

        # Per-sample records
        fc_err_6d = (latents_coarse[:, :, :6].float() - f_c_gt_norm[:, :, :6].float()).abs().mean(dim=(1, 2))
        fc_l2_6d = ((latents_coarse[:, :, :6].float() - f_c_gt_norm[:, :, :6].float()) ** 2).mean(dim=(1, 2))
        fc_err_grip = (
            (latents_coarse[:, :, 6].float() - f_c_gt_norm[:, :, 6].float()).abs().mean(dim=1)
            if latents_coarse.shape[2] == 7
            else torch.zeros(B, device=model.device)
        )
        fc_l2_grip = (
            ((latents_coarse[:, :, 6].float() - f_c_gt_norm[:, :, 6].float()) ** 2).mean(dim=1)
            if latents_coarse.shape[2] == 7
            else torch.zeros(B, device=model.device)
        )

        for i, s in enumerate(chunk):
            rec = {
                "variant": variant_name,
                "idx": s["idx"],
                "tag": s["tag"],
                "group": s["group"],
                "bucket": s["bucket"],
                "fc_l1_6d": float(fc_err_6d[i].item()),
                "fc_l2_6d": float(fc_l2_6d[i].item()),
                "fc_l1_grip": float(fc_err_grip[i].item()),
                "fc_l2_grip": float(fc_l2_grip[i].item()),
                "pred_10": metrics_from_pred(act_pred[i], action_gt[i], 10),
                "pred_32": metrics_from_pred(act_pred[i], action_gt[i], 32),
                "oracle_10": metrics_from_pred(act_oracle[i], action_gt[i], 10),
                "oracle_32": metrics_from_pred(act_oracle[i], action_gt[i], 32),
                "alp_pred_10": metrics_from_pred(a_lp_pred[i], action_gt[i], 10),
                "s2_prop_shuf_shift_6d": float((act_s2_prop_shuf[i, :10, :6].float() - act_oracle[i, :10, :6].float()).abs().mean().item()),
                "s2_prop_shuf_shift_grip": float((act_s2_prop_shuf[i, :10, 6].float() - act_oracle[i, :10, 6].float()).abs().mean().item()),
                "s1_prop_shuf_shift_fc6d": float(fc_prop_shuf_shift[i].item()) if start < 24 else None,
                "s1_txt_shuf_shift_fc6d": float(fc_txt_shuf_shift[i].item()) if start < 24 else None,
                "s2_txt_shuf_shift_6d": (
                    float((act_s2_txt_shuf[i, :10, :6].float() - act_oracle[i, :10, :6].float()).abs().mean().item())
                    if act_s2_txt_shuf is not None
                    else None
                ),
            }
            records.append(rec)

    return {
        "records": records,
        "loss_summary": {k: float(np.mean(v)) for k, v in loss_buckets.items()},
        "pert_curve": {s: {k: float(np.mean(v)) for k, v in d.items()} for s, d in pert_curve.items()},
        "bridge_ablation": {k: float(np.mean(v)) for k, v in bridge_ablation.items()},
        "step_ablation": {s: {k: float(np.mean(v)) for k, v in d.items()} for s, d in step_ablation.items()},
        "ctx_state_diag": ctx_state_diag,
    }


def main():
    samples = collect_samples(V1_RUN / "dataset_stats.json", V1_RUN / "config.yaml", per_bucket=2)

    results = {}
    for name, run_dir, is_v3 in [("v1", V1_RUN, False), ("v3_3expert", V3_RUN, True)]:
        print(f"\n>>> Probing {name} ...", flush=True)
        model = load_specflow_model(run_dir)
        results[name] = probe_model(model, samples, name, is_v3=is_v3, batch_size=4)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    out_json = OUT_DIR / "causal_probe_v1_vs_v3.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_json}", flush=True)

    # Print executive summary
    for vname in ("v1", "v3_3expert"):
        res = results[vname]
        recs = res["records"]
        print(f"\n==================== {vname} (n={len(recs)}) ====================")
        print("  Batch train-mode losses:", {k: round(v, 4) for k, v in res["loss_summary"].items()})
        print("  Bridge ablation:", {k: round(v, 4) for k, v in res["bridge_ablation"].items()})
        if res["step_ablation"]:
            print("  Step ablation:", {s: {k: round(v, 5) for k, v in d.items()} for s, d in res["step_ablation"].items()})
        print("  Exposure-Bias Pert Curve (sigma -> l2_all_32 / l1_6d_10 / grip_err_10% / grip_l2_32):")
        for sig, d in sorted(res["pert_curve"].items()):
            print(f"    sigma={sig}: l2_all_32={d['l2_all_32']:.5f} | l1_6d_10={d['l1_6d_10']:.4f} | grip_err={100*d['grip_err_10']:4.2f}% | grip_l2_32={d['grip_l2_32']:.5f}")

        for label, filt in [
            ("ALL", lambda r: True),
            ("REGRESSED (10_6,sp5,10_4,10_7,g9,g3)", lambda r: r["group"] == "regressed"),
            ("IMPROVED (10_8,10_2,10_0)", lambda r: r["group"] == "improved"),
            ("BUCKET: trans", lambda r: r["bucket"] == "trans"),
            ("BUCKET: near_static", lambda r: r["bucket"] == "near_static"),
            ("BUCKET: active", lambda r: r["bucket"] == "active"),
        ]:
            sub = [r for r in recs if filt(r)]
            if not sub:
                continue
            fc6 = np.mean([r["fc_l1_6d"] for r in sub])
            p32 = np.mean([r["pred_32"]["l2_all"] for r in sub])
            o32 = np.mean([r["oracle_32"]["l2_all"] for r in sub])
            p6_10 = np.mean([r["pred_10"]["l1_6d"] for r in sub])
            o6_10 = np.mean([r["oracle_10"]["l1_6d"] for r in sub])
            p6_l2 = np.mean([r["pred_32"]["l2_6d"] for r in sub])
            pg_l2 = np.mean([r["pred_32"]["grip_l2"] for r in sub])
            og_l2 = np.mean([r["oracle_32"]["grip_l2"] for r in sub])
            pg_err = np.mean([r["pred_10"]["grip_err"] for r in sub]) * 100
            og_err = np.mean([r["oracle_10"]["grip_err"] for r in sub]) * 100
            s2_ps = np.mean([r["s2_prop_shuf_shift_6d"] for r in sub])
            s1_ps_vals = [r["s1_prop_shuf_shift_fc6d"] for r in sub if r["s1_prop_shuf_shift_fc6d"] is not None]
            s1_ts_vals = [r["s1_txt_shuf_shift_fc6d"] for r in sub if r["s1_txt_shuf_shift_fc6d"] is not None]
            s2_ts_vals = [r["s2_txt_shuf_shift_6d"] for r in sub if r["s2_txt_shuf_shift_6d"] is not None]
            print(
                f"  {label:36s}: fc6={fc6:.4f} | l2_32={p32:.5f}(ora={o32:.5f}) | "
                f"6D_l2={p6_l2:.5f} grip_l2={pg_l2:.5f}(ora={og_l2:.5f}) | "
                f"p6_10={p6_10:.4f}(ora={o6_10:.4f}) | gErr={pg_err:4.2f}%(ora={og_err:4.2f}%) | "
                f"S1_p={np.mean(s1_ps_vals) if s1_ps_vals else 0:.4f} S2_p={s2_ps:.4f} | "
                f"S1_t={np.mean(s1_ts_vals) if s1_ts_vals else 0:.4f} S2_t={np.mean(s2_ts_vals) if s2_ts_vals else 0:.4f}"
            )


if __name__ == "__main__":
    main()
