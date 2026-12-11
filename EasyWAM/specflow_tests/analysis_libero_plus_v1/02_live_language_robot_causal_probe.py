#!/usr/bin/env python3
"""Part 2: Single-GPU Causal Swap Probe on LIBERO-Plus Language (-25.4%) & Robot (-11.1%) failures.

Experiment A — Language Causal Swap (24 failed Language tasks across goal_7, goal_0, goal_1, goal_3, spatial_4, spatial_1):
  On identical initial (V0, proprio, seed=42), compare 6 controlled prompt-routing conditions:
    1. canon_all:           Video=canon, S1-Act=canon, S2-Act=canon   (reference)
    2. pert_all:            Video=pert,  S1-Act=pert,  S2-Act=pert    (actual LIBERO-Plus failure)
    3. s1_canon_s2_pert:    Video=canon, S1-Act=canon, S2-Act=pert    (isolates Stage-2 text corruption!)
    4. s1_pert_s2_canon:    Video=pert,  S1-Act=pert,  S2-Act=canon   (isolates Stage-1 corruption!)
    5. vid_canon_act_pert:  Video=canon, S1-Act=pert,  S2-Act=pert    (does Wan2.2 V+ alone rescue ActionDiT?)
    6. vid_pert_act_canon:  Video=pert,  S1-Act=canon, S2-Act=canon   (does ActionDiT alone ignore V+?)

Experiment B — Robot Initial-State OOD Forensics (24 Robot tasks: 12 L1 successes vs 12 L4/L5 failures):
  Measure:
    - Normalized proprio OOD excursion max(|proprio_norm|) & L2 norm
    - Stage-1 ||f_c_norm||, ||a_lp||, Stage-2 ||delta_fine||, ratio ||delta_fine|| / ||a_lp||
    - Cosine similarity cos(a_lp, delta_fine) (does Stage 2 fight/cancel Stage 1 at L4/L5?)
    - Compare L1 successes vs L4/L5 failures across object_0, spatial_5, goal_7, 10_9.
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
from hydra import compose, initialize_config_dir

PROJECT_ROOT = Path("/home/ylu/world-model/SpecFlow-WAM/EasyWAM")
os.chdir(PROJECT_ROOT)
for p in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from data.lerobot.prompts import DEFAULT_PROMPT
from experiments.libero.eval_libero_single import (
    _obs_to_model_input,
    build_eval_runtime,
    get_libero_dummy_action,
)
from experiments.libero_plus.libero_plus_utils import (
    instantiate_suite,
    load_libero_plus_catalog,
)
from libero.libero.envs import OffScreenRenderEnv
from model.component.attention import prepare_key_padding_mask
from model.helpers.batching import randn_per_sample

OUT_DIR = PROJECT_ROOT / "specflow_tests/analysis_libero_plus_v1"
STATS_SUMMARY = OUT_DIR / "libero_plus_stats_summary.json"
PLUS_DIR = PROJECT_ROOT / "evaluate_results/libero_plus/libero_specflow_wam_mot_joint_wan22/20261210_123107"
RUN_DIR = PROJECT_ROOT / "runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06"

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def load_eval_cfg():
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "configs")):
        cfg = compose(
            config_name="benchmark/sim_libero_plus.yaml",
            overrides=[
                "task=libero_specflow_wam_mot_joint_wan22",
                f"ckpt={RUN_DIR / 'checkpoints/weights/step_020000.pt'}",
                f"EVALUATION.dataset_stats_path={RUN_DIR / 'dataset_stats.json'}",
                "gpu_id=0",
            ],
        )
    return cfg


def get_initial_obs(suite_obj, get_libero_path, task_id: int, num_steps_wait: int = 30):
    task = suite_obj.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    init_states = suite_obj.get_task_init_states(task_id)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(0)
    env.reset()
    obs = env.set_init_state(init_states[0])
    dummy = get_libero_dummy_action()
    for _ in range(num_steps_wait):
        obs, _, _, _ = env.step(dummy)
    env.close()
    return obs, task


@torch.inference_mode()
def run_custom_prompt_routing(
    model,
    input_image: torch.Tensor,  # [1, 3, H, W]
    proprio: torch.Tensor,      # [1, 8]
    ctx_vid: tuple[torch.Tensor, torch.Tensor],
    ctx_s1_act: tuple[torch.Tensor, torch.Tensor],
    ctx_s2_act: tuple[torch.Tensor, torch.Tensor],
    num_video_frames: int = 9,
    num_steps: int = 10,
    seed: int = 42,
):
    """Run SpecFlow Stage 1 + Bridge + Stage 2 with independent text contexts for (Video, S1-Action, S2-Action)."""
    B = 1
    device, dtype = model.device, model.torch_dtype
    input_image = input_image.to(device=device, dtype=dtype)
    proprio = proprio.to(device=device, dtype=dtype)

    def _prep_ctx(c_pair):
        c, m = c_pair
        c = c.to(device=device, dtype=dtype)
        m = prepare_key_padding_mask(m.to(device=device, dtype=torch.bool))
        vc, ac, vkv, akv = model._prepare_inference_cross_attention(c)
        return c, m, vc, ac, vkv, akv

    c_v, m_v, vc_v, _, vkv_v, _ = _prep_ctx(ctx_vid)
    c_a1, m_a1, _, ac_1, _, akv_1 = _prep_ctx(ctx_s1_act)
    c_a2, m_a2, _, ac_2, _, akv_2 = _prep_ctx(ctx_s2_act)

    _, _, height, width = input_image.shape
    latent_t = (num_video_frames - 1) // model.vae.temporal_downsample_factor + 1
    latent_h = height // model.vae.upsampling_factor
    latent_w = width // model.vae.upsampling_factor
    first_frame_latents = model._encode_input_image_latents_tensor(input_image=input_image)
    fuse_flag = bool(model.video_expert.fuse_vae_embedding_in_latents)

    seeds = [seed]
    latents_video = randn_per_sample(
        (model.vae.model.z_dim, latent_t, latent_h, latent_w),
        seeds=seeds, batch_size=B, rand_device="cpu",
    ).to(device=device, dtype=dtype)
    latents_coarse = randn_per_sample(
        (model.specflow_cfg.num_low_freq, len(model.specflow_cfg.cont_idx)),
        seeds=seeds, batch_size=B, rand_device="cpu",
    ).to(device=device, dtype=dtype)
    latents_video[:, :, 0:1] = first_frame_latents.clone()

    infer_t_vid, infer_d_vid = model.infer_video_scheduler.build_inference_schedule(
        num_inference_steps=num_steps, device=device, dtype=dtype,
    )
    infer_t_c, infer_d_c = model.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=len(infer_t_vid), device=device, dtype=dtype,
    )

    stage1_video_kv = None
    first_frame_tokens = 0
    for step_idx, (st_v, sd_v, st_c, sd_c) in enumerate(zip(infer_t_vid, infer_d_vid, infer_t_c, infer_d_c)):
        t_vid = st_v.expand(B).to(device=device, dtype=dtype)
        t_c = st_c.expand(B).to(device=device, dtype=dtype)
        is_last = step_idx == (len(infer_t_vid) - 1)

        video_pre = model.video_expert.pre_dit(
            prepare_rotary_factors=False,
            x=latents_video,
            timestep=t_vid,
            context=vc_v,
            context_mask=m_v,
            fuse_vae_embedding_in_latents=fuse_flag,
            context_is_projected=True,
            cross_kv_cache=vkv_v,
        )
        x_c = model.specflow.coarse_in(latents_coarse) + model.specflow.coarse_pos.to(dtype=dtype)
        coarse_pre = model._build_action_pre_from_embeds(
            tokens=x_c,
            timestep=t_c,
            freqs=model._identity_rope_freqs(model.specflow_cfg.num_low_freq, device),
            context=ac_1,
            context_mask=m_a1,
            context_is_projected=True,
            cross_kv_cache=akv_1,
            state=proprio,
            state_use_identity_rope=True,
        )
        v_seq = int(video_pre["tokens"].shape[1])
        v_tpf = int(video_pre["meta"]["tokens_per_frame"])
        first_frame_tokens = min(v_tpf, v_seq)
        s1_mask = model._build_stage1_mot_mask(
            video_seq_len=v_seq,
            coarse_seq_len=int(coarse_pre["tokens"].shape[1]),
            video_tokens_per_frame=v_tpf,
            device=device,
        )
        cache_len = first_frame_tokens if is_last else None
        mot_out = model.mot(
            embeds_all={"video": video_pre["tokens"], "action": coarse_pre["tokens"]},
            attention_mask=s1_mask,
            freqs_all={"video": video_pre["freqs"], "action": coarse_pre["freqs"]},
            context_all={
                "video": {"context": video_pre["context"], "mask": video_pre["context_mask"], "kv_cache": video_pre["cross_kv_cache"]},
                "action": {"context": coarse_pre["context"], "mask": coarse_pre["context_mask"], "kv_cache": coarse_pre["cross_kv_cache"]},
            },
            t_mod_all={"video": video_pre["t_mod"], "action": coarse_pre["t_mod"]},
            return_video_kv_cache=is_last,
            video_cache_len=cache_len,
        )
        if is_last:
            tokens_out, stage1_video_kv = mot_out
        else:
            tokens_out = mot_out
        pred_vid = model.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_c = model.specflow.coarse_out(tokens_out["action"][:, : model.specflow_cfg.num_low_freq])
        latents_video = model.infer_video_scheduler.step(pred_vid, sd_v, latents_video)
        latents_coarse = model.infer_action_scheduler.step(pred_c, sd_c, latents_coarse)
        latents_video[:, :, 0:1] = first_frame_latents.clone()

    video_kv_stage2, video_seq_len_stage2 = model._prepare_stage2_video_kv(
        stage1_video_kv=stage1_video_kv,
        first_frame_tokens=first_frame_tokens,
        first_frame_latents=first_frame_latents,
        context=c_v,
        context_mask=m_v,
        fuse_vae_embedding_in_latents=fuse_flag,
        video_context=vc_v,
        video_cross_kv_cache=vkv_v,
    )
    action_pred, a_lp = model.sample_stage2_given_coarse(
        f_c_norm=latents_coarse,
        video_kv_stage2=video_kv_stage2,
        video_seq_len_stage2=video_seq_len_stage2,
        context=c_a2,
        context_mask=m_a2,
        action_context=ac_2,
        action_cross_kv_cache=akv_2,
        state=proprio,
        num_fine_steps=10,
        seed=seeds,
        rand_device="cpu",
    )
    delta_fine = action_pred - a_lp
    return {
        "f_c_norm": latents_coarse[0].float().cpu(),       # [2, 6]
        "a_lp": a_lp[0].float().cpu(),                     # [32, 7]
        "delta_fine": delta_fine[0].float().cpu(),         # [32, 7]
        "action": action_pred[0].float().cpu(),            # [32, 7]
        "video_latents": latents_video[0, :, 1:].float().cpu(),  # future latent frames
    }


def main():
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    cfg = load_eval_cfg()
    print("Loading SpecFlow-WAM + UMT5-XXL on GPU 0...", flush=True)
    runtime = build_eval_runtime(cfg)
    model = runtime.model
    processor = runtime.processor
    num_video_frames = int(cfg.data.train.num_frames - 1) // int(cfg.data.train.action_video_freq_ratio) + 1
    print(f"Loaded! num_video_frames={num_video_frames}, VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Load LIBERO-Plus catalog + task_results.csv
    catalog = load_libero_plus_catalog(["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    suites = {s: instantiate_suite(catalog.benchmark, s) for s in ["libero_spatial", "libero_object", "libero_goal", "libero_10"]}

    import csv
    rows = list(csv.DictReader(open(PLUS_DIR / "task_results.csv")))
    stats_meta = json.load(open(STATS_SUMMARY))
    base_desc_map = {b["base_key"]: b["description"] for b in stats_meta["base_task_40"]}

    # Helper to find base_key from task_name
    import re
    def find_base_desc(suite, tname):
        nlow = tname.lower()
        cands = [(bk, d) for bk, d in base_desc_map.items() if bk.startswith(suite + "_")]
        cands.sort(key=lambda x: -len(x[1]))
        for bk, d in cands:
            slug = re.sub(r"[^a-z0-9]+", "_", d.lower()).strip("_")
            if nlow.startswith(slug):
                return bk, d
        return "unknown", ""

    # --- EXPERIMENT A: LANGUAGE CAUSAL SWAP (24 failed tasks across worst spatial & goal tasks) ---
    target_lang_bases = ["libero_goal_7", "libero_goal_0", "libero_goal_1", "libero_goal_3", "libero_spatial_4", "libero_spatial_1"]
    lang_selected = []
    for bk in target_lang_bases:
        cnt = 0
        for r in rows:
            if r["category"] != "language" or int(r["successes"]) != 0:
                continue
            rbk, rdesc = find_base_desc(r["suite"], r["task_name"])
            if rbk == bk:
                jdata = json.load(open(r["result_path"]))
                lang_selected.append({
                    "suite": r["suite"],
                    "task_id": int(r["task_id"]),
                    "base_key": bk,
                    "canon_desc": rdesc,
                    "pert_desc": str(jdata["task_description"]),
                    "difficulty": int(r["difficulty_level"]),
                })
                cnt += 1
                if cnt >= 4:
                    break

    print(f"\n=== Experiment A: Language Causal Swap Probe ({len(lang_selected)} failed tasks) ===", flush=True)
    lang_records = []
    for idx, item in enumerate(lang_selected):
        obs, _ = get_initial_obs(suites[item["suite"]], catalog.get_libero_path, item["task_id"])
        img, prop, _ = _obs_to_model_input(
            obs, cfg=cfg, processor=processor,
            width=runtime.input_w, height=runtime.input_h,
            device=model.device, dtype=model.torch_dtype,
        )
        p_canon = DEFAULT_PROMPT.format(task=item["canon_desc"])
        p_pert = DEFAULT_PROMPT.format(task=item["pert_desc"])
        ctx_canon = runtime.prompt_cache.get(p_canon)
        ctx_pert = runtime.prompt_cache.get(p_pert)

        # Cosine similarity between UMT5-XXL embeddings of canon vs pert
        c1 = ctx_canon[0][ctx_canon[1].bool()].float().mean(dim=0)
        c2 = ctx_pert[0][ctx_pert[1].bool()].float().mean(dim=0)
        text_cos = float(torch.nn.functional.cosine_similarity(c1.unsqueeze(0), c2.unsqueeze(0)).item())

        out_canon = run_custom_prompt_routing(model, img, prop, ctx_canon, ctx_canon, ctx_canon, num_video_frames)
        out_pert = run_custom_prompt_routing(model, img, prop, ctx_pert, ctx_pert, ctx_pert, num_video_frames)
        out_s1c_s2p = run_custom_prompt_routing(model, img, prop, ctx_canon, ctx_canon, ctx_pert, num_video_frames)
        out_s1p_s2c = run_custom_prompt_routing(model, img, prop, ctx_pert, ctx_pert, ctx_canon, num_video_frames)
        out_vc_ap = run_custom_prompt_routing(model, img, prop, ctx_canon, ctx_pert, ctx_pert, num_video_frames)
        out_vp_ac = run_custom_prompt_routing(model, img, prop, ctx_pert, ctx_canon, ctx_canon, num_video_frames)

        ref_a = out_canon["action"][:10, :6]
        ref_fc = out_canon["f_c_norm"]
        ref_v = out_canon["video_latents"]

        rec = {
            "base_key": item["base_key"],
            "task_id": item["task_id"],
            "difficulty": item["difficulty"],
            "text_cos": text_cos,
            "v_shift_pert": float((out_pert["video_latents"] - ref_v).abs().mean()),
            "fc_err_pert": float((out_pert["f_c_norm"] - ref_fc).abs().mean()),
            "fc_err_vc_ap": float((out_vc_ap["f_c_norm"] - ref_fc).abs().mean()),
            "fc_err_vp_ac": float((out_vp_ac["f_c_norm"] - ref_fc).abs().mean()),
            "act_err_pert_all": float((out_pert["action"][:10, :6] - ref_a).abs().mean()),
            "act_err_s1c_s2p": float((out_s1c_s2p["action"][:10, :6] - ref_a).abs().mean()),
            "act_err_s1p_s2c": float((out_s1p_s2c["action"][:10, :6] - ref_a).abs().mean()),
            "act_err_vc_ap": float((out_vc_ap["action"][:10, :6] - ref_a).abs().mean()),
            "act_err_vp_ac": float((out_vp_ac["action"][:10, :6] - ref_a).abs().mean()),
        }
        lang_records.append(rec)
        if (idx + 1) % 6 == 0:
            print(f"  Language probed {idx+1}/{len(lang_selected)}...", flush=True)

    # --- EXPERIMENT B: ROBOT INITIAL-STATE OOD FORENSICS (12 L1 successes vs 12 L4/L5 failures) ---
    target_rob_bases = ["libero_object_0", "libero_spatial_5", "libero_goal_7", "libero_10_9"]
    rob_selected = []
    for bk in target_rob_bases:
        c_easy, c_hard = 0, 0
        for r in rows:
            if r["category"] != "robot":
                continue
            rbk, rdesc = find_base_desc(r["suite"], r["task_name"])
            if rbk != bk:
                continue
            d = int(r["difficulty_level"])
            s = int(r["successes"])
            if d == 1 and s == 1 and c_easy < 3:
                rob_selected.append({"suite": r["suite"], "task_id": int(r["task_id"]), "base_key": bk, "canon_desc": rdesc, "difficulty": d, "success": s, "bucket": "L1_Pass"})
                c_easy += 1
            elif d in (4, 5) and s == 0 and c_hard < 3:
                rob_selected.append({"suite": r["suite"], "task_id": int(r["task_id"]), "base_key": bk, "canon_desc": rdesc, "difficulty": d, "success": s, "bucket": "L45_Fail"})
                c_hard += 1
            if c_easy >= 3 and c_hard >= 3:
                break

    print(f"\n=== Experiment B: Robot Initial-State Forensics ({len(rob_selected)} tasks) ===", flush=True)
    rob_records = []
    for idx, item in enumerate(rob_selected):
        obs, _ = get_initial_obs(suites[item["suite"]], catalog.get_libero_path, item["task_id"])
        img, prop, _ = _obs_to_model_input(
            obs, cfg=cfg, processor=processor,
            width=runtime.input_w, height=runtime.input_h,
            device=model.device, dtype=model.torch_dtype,
        )
        p_canon = DEFAULT_PROMPT.format(task=item["canon_desc"])
        ctx_canon = runtime.prompt_cache.get(p_canon)
        out = run_custom_prompt_routing(model, img, prop, ctx_canon, ctx_canon, ctx_canon, num_video_frames)

        p_np = prop[0].float().cpu().numpy()
        lp10 = out["a_lp"][:10, :6]
        df10 = out["delta_fine"][:10, :6]
        act10 = out["action"][:10, :6]
        cos_lp_df = float(torch.nn.functional.cosine_similarity(lp10.reshape(1, -1), df10.reshape(1, -1)).item())

        rob_records.append({
            "base_key": item["base_key"],
            "task_id": item["task_id"],
            "difficulty": item["difficulty"],
            "bucket": item["bucket"],
            "proprio_max_abs": float(np.max(np.abs(p_np))),
            "proprio_out_of_range_dims": int(np.sum(np.abs(p_np) > 1.05)),
            "proprio_l2": float(np.linalg.norm(p_np)),
            "fc_norm_l2": float(out["f_c_norm"].norm().item()),
            "a_lp_norm": float(lp10.norm().item()),
            "delta_fine_norm": float(df10.norm().item()),
            "fine_to_coarse_ratio": float(df10.norm().item() / max(lp10.norm().item(), 1e-6)),
            "cos_lp_delta": cos_lp_df,
            "action_norm": float(act10.norm().item()),
        })
        if (idx + 1) % 6 == 0:
            print(f"  Robot probed {idx+1}/{len(rob_selected)}...", flush=True)

    # Summarize & Print
    def m(lst, k):
        return float(np.mean([x[k] for x in lst])) if lst else 0.0

    lang_sum = {
        "n": len(lang_records),
        "text_cos": m(lang_records, "text_cos"),
        "act_err_pert_all": m(lang_records, "act_err_pert_all"),
        "act_err_s1c_s2p": m(lang_records, "act_err_s1c_s2p"),
        "act_err_s1p_s2c": m(lang_records, "act_err_s1p_s2c"),
        "act_err_vc_ap": m(lang_records, "act_err_vc_ap"),
        "act_err_vp_ac": m(lang_records, "act_err_vp_ac"),
        "fc_err_pert": m(lang_records, "fc_err_pert"),
        "fc_err_vc_ap": m(lang_records, "fc_err_vc_ap"),
        "fc_err_vp_ac": m(lang_records, "fc_err_vp_ac"),
    }
    rob_easy = [r for r in rob_records if r["bucket"] == "L1_Pass"]
    rob_hard = [r for r in rob_records if r["bucket"] == "L45_Fail"]
    rob_sum = {
        bname: {
            "n": len(sub),
            "proprio_max_abs": m(sub, "proprio_max_abs"),
            "proprio_out_of_range_dims": m(sub, "proprio_out_of_range_dims"),
            "fc_norm_l2": m(sub, "fc_norm_l2"),
            "a_lp_norm": m(sub, "a_lp_norm"),
            "delta_fine_norm": m(sub, "delta_fine_norm"),
            "fine_to_coarse_ratio": m(sub, "fine_to_coarse_ratio"),
            "cos_lp_delta": m(sub, "cos_lp_delta"),
            "action_norm": m(sub, "action_norm"),
        }
        for bname, sub in [("L1_Pass", rob_easy), ("L45_Fail", rob_hard)]
    }

    print("\n=== LANGUAGE CAUSAL SWAP SUMMARY (Distance to Canonical Reference Action) ===")
    for k, v in lang_sum.items():
        print(f"  {k:22s}: {v:.4f}")
    print("\n=== ROBOT OOD INITIAL-STATE SUMMARY ===")
    for bname, d in rob_sum.items():
        print(f"  {bname}: {d}")

    # Plot Fig 5
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    fig.suptitle(
        "Single-GPU Causal Probe on LIBERO-Plus Failures: Pinpointing Language (-25.4%) & Robot (-11.1%) Root Causes",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Language 6-DoF Action Deviation across Swap Conditions
    ax = axes[0]
    conds = [
        ("All Pert\n(Baseline Fail)", lang_sum["act_err_pert_all"], "#d62728"),
        ("Vid=Canon\nAct=Pert", lang_sum["act_err_vc_ap"], "#ff7f0e"),
        ("S1=Pert\nS2=Canon", lang_sum["act_err_s1p_s2c"], "#9467bd"),
        ("S1=Canon\nS2=Pert", lang_sum["act_err_s1c_s2p"], "#1f77b4"),
        ("Vid=Pert\nAct=Canon", lang_sum["act_err_vp_ac"], "#2ca02c"),
    ]
    xs = np.arange(len(conds))
    vals = [c[1] for c in conds]
    bars = ax.bar(xs, vals, color=[c[2] for c in conds], alpha=0.88)
    for b, v in zip(bars, vals):
        pct = (1.0 - v / max(lang_sum["act_err_pert_all"], 1e-8)) * 100
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}\n({pct:+.0f}%)" if v != lang_sum["act_err_pert_all"] else f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([c[0] for c in conds], fontsize=8.2)
    ax.set_ylim(0, max(vals) * 1.28)
    ax.set_ylabel("6-DoF Action L1 Deviation from Canonical Policy")
    ax.set_title("Language Causal Swap: Which Module Causes Drift?")

    # Panel 2: Stage-1 Coarse f_c Deviation (Video=Canon vs Action=Canon inside Stage 1)
    ax = axes[1]
    fc_conds = [
        ("Both Pert\n(Vid=P, Act=P)", lang_sum["fc_err_pert"], "#d62728"),
        ("Only Vid=Canon\n(Vid=C, Act=P)", lang_sum["fc_err_vc_ap"], "#ff7f0e"),
        ("Only Act=Canon\n(Vid=P, Act=C)", lang_sum["fc_err_vp_ac"], "#2ca02c"),
    ]
    xs2 = np.arange(len(fc_conds))
    vals2 = [c[1] for c in fc_conds]
    bars2 = ax.bar(xs2, vals2, width=0.55, color=[c[2] for c in fc_conds], alpha=0.88)
    for b, v in zip(bars2, vals2):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(xs2)
    ax.set_xticklabels([c[0] for c in fc_conds], fontsize=8.8)
    ax.set_ylim(0, max(vals2) * 1.25)
    ax.set_ylabel("Stage-1 Coarse f_c L1 Deviation (Normalized)")
    ax.set_title("Inside Stage 1: Video Expert (V+) vs. ActionDiT Text")

    # Panel 3: Robot L1_Pass vs L45_Fail internal signals
    ax = axes[2]
    rmetrics = [
        ("max|proprio|\n(norm)", "proprio_max_abs"),
        ("||a_lp||\n(Stage 1)", "a_lp_norm"),
        ("||Δa_fine||\n(Stage 2)", "delta_fine_norm"),
        ("Fine/Coarse\nRatio", "fine_to_coarse_ratio"),
        ("cos(a_lp, Δf)\n(Alignment)", "cos_lp_delta"),
    ]
    rx = np.arange(len(rmetrics))
    rw = 0.35
    v_e = [rob_sum["L1_Pass"][k] for _, k in rmetrics]
    v_h = [rob_sum["L45_Fail"][k] for _, k in rmetrics]
    b1 = ax.bar(rx - rw / 2, v_e, rw, label="Robot L1 (Pass, n=12)", color="#2ca02c", alpha=0.88)
    b2 = ax.bar(rx + rw / 2, v_h, rw, label="Robot L4–L5 (Fail, n=12)", color="#d62728", alpha=0.88)
    for b, v in zip(b1, v_e):
        ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.05, f"{v:.2f}", ha="center", fontsize=7.5)
    for b, v in zip(b2, v_h):
        ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.05, f"{v:.2f}", ha="center", fontsize=7.5, fontweight="bold")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(rx)
    ax.set_xticklabels([lbl for lbl, _ in rmetrics], fontsize=8.2)
    ax.set_ylim(min(min(v_e), min(v_h), 0) - 0.3, max(max(v_e), max(v_h)) * 1.25)
    ax.set_title("Robot OOD: L1 Pass vs. L4–L5 Fail Internal Signals")
    ax.legend(fontsize=8.2, loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "fig5_language_robot_causal_probe.png")
    plt.close(fig)

    with (OUT_DIR / "causal_probe_results.json").open("w") as f:
        json.dump({
            "language_summary": lang_sum,
            "robot_summary": rob_sum,
            "language_records": lang_records,
            "robot_records": rob_records,
        }, f, indent=2)
    print("DONE. Saved fig5_language_robot_causal_probe.png and causal_probe_results.json", flush=True)


if __name__ == "__main__":
    main()
