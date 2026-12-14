"""SpecFlow-WAM variant: GripIn + Asymmetric TextDrop + BridgeProprio (MoT-Joint).

Subclasses ``SpecFlowWAMMoTJoint`` without modifying the v1 reference implementation
(``specflow_wam_mot_joint.py``). Introduces three targeted architectural upgrades
motivated by our LIBERO v1 and LIBERO-Plus v1 causal diagnostics:

1. **GripIn (7-dim unified spectral decomposition)**:
   - Default ``cont_idx = [0, 1, 2, 3, 4, 5, 6]``, ``grip_idx = []`` so Stage 1
     ``f_coarse`` (m=2 DCT-II) encodes macro gripper state (k=0) and grasp/release
     transition direction (k=1) directly from ``V+``, while Stage 2 predicts the
     exact sharp time-domain residual ``delta_fine = A - A_LP`` (identity reconstruction,
     zero Gibbs ringing).
   - Retains explicit gripper loss weighting via ``grip_loss_idx`` (default ``[6]``)
     on both Stage 2 fine loss (``grip_loss_weight``) and Stage 1 coarse loss
     (``coarse_grip_loss_weight``).

2. **Asymmetric Text Routing (TextDrop)**:
   - Wan2.2 / Cosmos Video Expert (``V+``) ALWAYS receives 100% full text context
     to leverage pretrained open-vocabulary language understanding.
   - Stage 2 & Bridge ActionDiT drop raw text (default ``p_drop_text_s2 = 1.0``)
     and attend to a learnable 1-token ``null_action_context`` (strictly NaN-free,
     zero DDP unused params), eliminating Stage-2 40-prompt overfitting that
     previously caused 51% of LIBERO-Plus Language drift.
   - Stage 1 ActionDiT applies per-sample text dropout during training (default
     ``p_drop_text_s1_action = 0.7``), forcing ``f_coarse`` to read task semantics
     primarily from ``V+``. At inference, ``s1_action_use_text_at_infer`` (default
     ``False``) allows zero-retraining comparison between text-free ActionDiT and
     text-enabled Stage-1 ActionDiT.

3. **BridgeProprio**:
   - ``encode_coarse_kv`` injects ``state=proprio`` (sequence mode) alongside the
     ``m`` coarse tokens across all 30 ActionDiT layers, then slices the cached
     ``KV_2`` back to length ``m`` so ``KV_2`` is pose- and gripper-aware without
     duplicating the state token in Stage 2.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.logging_config import get_logger

from .component.attention import KeyPaddingMask, prepare_key_padding_mask
from .helpers.batching import (
    ActionBatchResult,
    JointBatchResult,
    randn_per_sample,
    validate_batch_inputs,
)
from .specflow_wam_mot_joint import SpecFlowWAMMoTJoint

logger = get_logger(__name__)

_VARIANT_KEYS = (
    "grip_loss_idx",
    "coarse_grip_loss_weight",
    "p_drop_text_s1_action",
    "p_drop_text_s2",
    "s1_action_use_text_at_infer",
    "s2_use_text_at_infer",
    "bridge_use_proprio",
)


@dataclass
class GripInTextDropBridgePropConfig:
    """Variant-specific configuration layered on top of ``SpecFlowConfig``."""

    grip_loss_idx: list[int] = field(default_factory=lambda: [6])
    coarse_grip_loss_weight: float = 1.5
    p_drop_text_s1_action: float = 0.7
    p_drop_text_s2: float = 1.0
    s1_action_use_text_at_infer: bool = False
    s2_use_text_at_infer: bool = False
    bridge_use_proprio: bool = True

    def __post_init__(self) -> None:
        self.grip_loss_idx = [int(i) for i in self.grip_loss_idx]
        self.coarse_grip_loss_weight = float(self.coarse_grip_loss_weight)
        self.p_drop_text_s1_action = float(self.p_drop_text_s1_action)
        self.p_drop_text_s2 = float(self.p_drop_text_s2)
        self.s1_action_use_text_at_infer = bool(self.s1_action_use_text_at_infer)
        self.s2_use_text_at_infer = bool(self.s2_use_text_at_infer)
        self.bridge_use_proprio = bool(self.bridge_use_proprio)
        if not (0.0 <= self.p_drop_text_s1_action <= 1.0):
            raise ValueError(
                f"p_drop_text_s1_action must be in [0, 1], got {self.p_drop_text_s1_action}."
            )
        if not (0.0 <= self.p_drop_text_s2 <= 1.0):
            raise ValueError(
                f"p_drop_text_s2 must be in [0, 1], got {self.p_drop_text_s2}."
            )


class SpecFlowWAMGripInTextDropBridgePropMoTJoint(SpecFlowWAMMoTJoint):
    """SpecFlow-WAM (MoT-Joint) with 7D GripIn + Asymmetric TextDrop + BridgeProprio."""

    model_variant = "specflow_gripin_textdrop_bridgeprop_mot_joint"

    def __init__(
        self,
        *args,
        specflow_config: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        raw_cfg = dict(specflow_config or {})
        variant_kwargs = {}
        for k in _VARIANT_KEYS:
            if k in raw_cfg:
                variant_kwargs[k] = raw_cfg.pop(k)

        # Default to 7-dim unified DCT if caller did not explicitly override cont_idx/grip_idx
        if "cont_idx" not in raw_cfg and "grip_idx" not in raw_cfg:
            action_dim = int(raw_cfg.get("action_dim", 7))
            raw_cfg["cont_idx"] = list(range(action_dim))
            raw_cfg["grip_idx"] = []

        self.variant_cfg = GripInTextDropBridgePropConfig(**variant_kwargs)
        super().__init__(*args, specflow_config=raw_cfg, **kwargs)

        if self.state_position == "context" and (
            self.variant_cfg.p_drop_text_s1_action > 0.0
            or self.variant_cfg.p_drop_text_s2 > 0.0
        ):
            raise ValueError(
                "Asymmetric TextDrop requires `state_position='sequence'` so dropping "
                "text context never drops proprioceptive state."
            )

        # Attach learnable 1-token null text context inside `self.specflow` so
        # `save_checkpoint` / `load_checkpoint` automatically persist & restore it.
        text_dim = int(self.action_expert.text_dim)
        self.specflow.null_action_context = nn.Parameter(
            torch.randn(1, 1, text_dim, device=self.device, dtype=self.torch_dtype) * 0.02
        )

    # ------------------------------------------------------------------
    # Null-text & per-sample ActionDiT text dropout helpers (100% NaN-safe)
    # ------------------------------------------------------------------
    def _build_null_action_context(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return 1-token learnable null context [B, 1, text_dim] and all-True mask [B, 1]."""
        null_ctx = self.specflow.null_action_context.to(device=device, dtype=dtype).expand(
            batch_size, 1, -1
        )
        null_mask = torch.ones((batch_size, 1), dtype=torch.bool, device=device)
        return null_ctx, null_mask

    def _apply_action_text_dropout(
        self,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
        drop_prob: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-sample text dropout for ActionDiT ONLY (Video Expert keeps full text).

        Returns:
            act_context: [B, L_act, text_dim]
            act_mask:    [B, L_act] bool (at least 1 True entry per sample -> zero NaN risk)
            drop_ratio:  scalar tensor recording fraction of dropped samples
        """
        B, L, _ = context.shape
        device, dtype = context.device, context.dtype

        if drop_prob >= 1.0:
            null_ctx, null_mask = self._build_null_action_context(B, device, dtype)
            return null_ctx, null_mask, torch.tensor(1.0, device=device, dtype=torch.float32)

        if context_mask is None:
            base_mask = torch.ones((B, L), dtype=torch.bool, device=device)
        elif isinstance(context_mask, KeyPaddingMask):
            base_mask = context_mask.valid.to(device=device, dtype=torch.bool)
        else:
            base_mask = context_mask.to(device=device, dtype=torch.bool)

        if drop_prob <= 0.0:
            return context, base_mask, torch.tensor(0.0, device=device, dtype=torch.float32)

        drop_mask = torch.rand(B, device=device) < drop_prob  # [B]
        if not drop_mask.any():
            return context, base_mask, torch.tensor(0.0, device=device, dtype=torch.float32)
        if drop_mask.all():
            null_ctx, null_mask = self._build_null_action_context(B, device, dtype)
            return null_ctx, null_mask, torch.tensor(1.0, device=device, dtype=torch.float32)

        # Mixed batch: for dropped samples, put null_action_context at pos 0 and mask out pos 1..L-1
        null_vec = self.specflow.null_action_context.to(device=device, dtype=dtype)  # [1, 1, D]
        dropped_ctx = torch.zeros_like(context)
        dropped_ctx[:, 0:1, :] = null_vec.expand(B, 1, -1)
        dropped_mask = torch.zeros((B, L), dtype=torch.bool, device=device)
        dropped_mask[:, 0] = True

        dm_ctx = drop_mask.view(B, 1, 1)
        dm_mask = drop_mask.view(B, 1)
        act_ctx = torch.where(dm_ctx, dropped_ctx, context)
        act_mask = torch.where(dm_mask, dropped_mask, base_mask)
        return act_ctx, act_mask, drop_mask.float().mean()

    def _prepare_null_action_inference_cross_attention(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[tuple[tuple[torch.Tensor, torch.Tensor], ...]]]:
        """Precompute projected null context & cross-KV cache ONCE for inference ODE loops."""
        null_ctx, null_mask = self._build_null_action_context(batch_size, device, dtype)
        null_mask_attn = prepare_key_padding_mask(null_mask)
        null_action_ctx = (
            self.action_expert.project_context(null_ctx)
            if self.action_expert.cross_attention
            else null_ctx
        )
        null_cross_kv = None
        if (
            self.action_expert.cross_attention
            and getattr(self, "inference_cross_kv_reuse", False)
            and hasattr(self.action_expert, "prepare_cross_attention_kv")
        ):
            null_cross_kv = self.action_expert.prepare_cross_attention_kv(null_action_ctx)
        return null_ctx, null_mask_attn, null_action_ctx, null_cross_kv

    # ------------------------------------------------------------------
    # Bridge: encode clean coarse prefix at t_clean = 0.0 WITH proprio
    # ------------------------------------------------------------------
    def encode_coarse_kv(
        self,
        f_c_cond_norm: torch.Tensor,
        video_kv_stage2: list[dict[str, torch.Tensor]],
        video_seq_len_stage2: int,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
        *,
        action_context: Optional[torch.Tensor] = None,
        action_cross_kv_cache: Optional[tuple[tuple[torch.Tensor, torch.Tensor], ...]] = None,
        state: Optional[torch.Tensor] = None,
    ) -> list[dict[str, torch.Tensor]]:
        """Bridge (run ONCE per step/rollout): encode clean coarse prefix at t_clean = 0.0.

        When ``bridge_use_proprio=True`` and ``state`` is provided, appends ``state``
        alongside the ``m`` coarse tokens across all 30 ActionDiT layers, then slices
        each layer's returned KV cache to the first ``m`` coarse tokens so ``KV_2``
        remains length ``m`` while fusing current robot/gripper proprioception.
        """
        B = f_c_cond_norm.shape[0]
        m = self.specflow_cfg.num_low_freq
        device, dtype = f_c_cond_norm.device, f_c_cond_norm.dtype

        x_cond = (
            self.specflow.coarse_cond_proj(f_c_cond_norm)
            + self.specflow.coarse_pos.to(dtype=dtype)
        )
        t_clean = torch.zeros(B, device=device, dtype=dtype)
        freqs_coarse = self._identity_rope_freqs(m, device)

        bridge_state = state if self.variant_cfg.bridge_use_proprio else None
        coarse_pre = self._build_action_pre_from_embeds(
            tokens=x_cond,
            timestep=t_clean,
            freqs=freqs_coarse,
            context=context if action_context is None else action_context,
            context_mask=context_mask,
            context_is_projected=action_context is not None,
            cross_kv_cache=action_cross_kv_cache,
            state=bridge_state,
            state_use_identity_rope=True,
        )
        bridge_seq_len = int(coarse_pre["tokens"].shape[1])
        bridge_mask = self._build_prefix_action_mask(
            prefix_len=video_seq_len_stage2,
            action_len=bridge_seq_len,
            device=device,
        )
        _, coarse_kv_cache = self.mot.forward_action_with_video_cache(
            action_tokens=coarse_pre["tokens"],
            action_freqs=coarse_pre["freqs"],
            action_t_mod=coarse_pre["t_mod"],
            action_context_payload={
                "context": coarse_pre["context"],
                "mask": coarse_pre["context_mask"],
                "kv_cache": coarse_pre["cross_kv_cache"],
            },
            video_kv_cache=video_kv_stage2,
            attention_mask=bridge_mask,
            video_seq_len=video_seq_len_stage2,
            return_action_kv_cache=True,
        )
        # Keep only the first `m` coarse tokens in KV_2 (Stage 2 appends its own `state` token)
        if bridge_seq_len > m:
            coarse_kv_cache = [
                {"k": layer["k"][:, :m], "v": layer["v"][:, :m]}
                for layer in coarse_kv_cache
            ]
        return coarse_kv_cache

    # ------------------------------------------------------------------
    # Training forward (Video full text | S1 Action text-drop | Bridge+S2 null-text + proprio)
    # Inherits `forward(sample, global_step=None)` from `SpecFlowWAMMoTJoint`.
    # ------------------------------------------------------------------
    def _training_loss_from_inputs(
        self,
        inputs: dict[str, Any],
        global_step: int = 0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Core training loss operating on prepared latent inputs (unit-test friendly)."""
        cfg = self.specflow_cfg
        vcfg = self.variant_cfg
        input_latents = inputs["input_latents"]
        batch_size = int(input_latents.shape[0])
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]  # [B, H, D]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]
        state = inputs.get("state")

        if action.ndim != 3 or action.shape[1] != cfg.horizon or action.shape[2] != cfg.action_dim:
            raise ValueError(
                f"SpecFlow expected action shape [B, {cfg.horizon}, {cfg.action_dim}], "
                f"got {tuple(action.shape)}."
            )

        # 1. Exact spectral decomposition (7-dim unified DCT when grip_idx=[])
        f_c_gt_raw, _, _ = self.specflow.decomposer.decompose(action)
        f_c_gt_norm = self.specflow.decomposer.norm_coarse(f_c_gt_raw).to(dtype=action.dtype)

        # 2. Video + Stage 1 Coarse Flow Matching noise sampling
        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=input_latents.device,
            dtype=input_latents.dtype,
        )
        latents_video = self.train_video_scheduler.add_noise(
            input_latents, noise_video, timestep_video
        )
        target_video = self.train_video_scheduler.training_target(
            input_latents, noise_video, timestep_video
        )
        if inputs["first_frame_latents"] is not None:
            latents_video[:, :, 0:1] = inputs["first_frame_latents"]

        noise_coarse = torch.randn_like(f_c_gt_norm)
        if cfg.share_coarse_video_timestep:
            sigma_v = self._timestep_to_sigma(timestep_video, self.train_video_scheduler)
            timestep_coarse = (
                sigma_v * float(self.train_action_scheduler.num_train_timesteps)
            ).to(device=f_c_gt_norm.device, dtype=f_c_gt_norm.dtype)
        else:
            timestep_coarse = self.train_action_scheduler.sample_training_t(
                batch_size=batch_size,
                device=f_c_gt_norm.device,
                dtype=f_c_gt_norm.dtype,
            )
        sigma_c = self._timestep_to_sigma(timestep_coarse, self.train_action_scheduler)
        noisy_coarse = self.train_action_scheduler.add_noise(
            f_c_gt_norm, noise_coarse, timestep_coarse
        )
        target_coarse = self.train_action_scheduler.training_target(
            f_c_gt_norm, noise_coarse, timestep_coarse
        )

        # 3. Stage 1: Video Expert keeps 100% full text; Stage-1 ActionDiT applies text dropout
        video_pre = self.video_expert.pre_dit(
            prepare_rotary_factors=False,
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )
        s1_act_ctx, s1_act_mask, s1_drop_ratio = self._apply_action_text_dropout(
            context=context,
            context_mask=context_mask,
            drop_prob=vcfg.p_drop_text_s1_action if self.training else (
                0.0 if vcfg.s1_action_use_text_at_infer else 1.0
            ),
        )
        x_coarse_in = (
            self.specflow.coarse_in(noisy_coarse)
            + self.specflow.coarse_pos.to(dtype=noisy_coarse.dtype)
        )
        coarse_pre = self._build_action_pre_from_embeds(
            tokens=x_coarse_in,
            timestep=timestep_coarse,
            freqs=self._identity_rope_freqs(cfg.num_low_freq, x_coarse_in.device),
            context=s1_act_ctx,
            context_mask=s1_act_mask,
            state=state,
            state_use_identity_rope=True,
        )

        video_tokens = video_pre["tokens"]
        coarse_tokens = coarse_pre["tokens"]
        video_seq_len = int(video_tokens.shape[1])
        video_tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)

        stage1_mask = self._build_stage1_mot_mask(
            video_seq_len=video_seq_len,
            coarse_seq_len=int(coarse_tokens.shape[1]),
            video_tokens_per_frame=video_tokens_per_frame,
            device=video_tokens.device,
        )
        cache_len = (
            first_frame_tokens
            if (
                cfg.routing_mode == "asymmetric_hard"
                and self.video_expert.video_attention_mask_mode != "bidirectional"
            )
            else None
        )
        tokens_out, stage1_video_kv = self.mot(
            embeds_all={"video": video_tokens, "action": coarse_tokens},
            attention_mask=stage1_mask,
            freqs_all={"video": video_pre["freqs"], "action": coarse_pre["freqs"]},
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": coarse_pre["context"],
                    "mask": coarse_pre["context_mask"],
                },
            },
            t_mod_all={"video": video_pre["t_mod"], "action": coarse_pre["t_mod"]},
            return_video_kv_cache=True,
            video_cache_len=cache_len,
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_coarse = self.specflow.coarse_out(tokens_out["action"][:, : cfg.num_low_freq])

        # Video loss
        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial_video_step,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        # Coarse loss with explicit gripper weighting on cont_idx positions matching grip_loss_idx
        coarse_dim_w = torch.ones(
            len(cfg.cont_idx), device=pred_coarse.device, dtype=torch.float32
        )
        for pos, orig_dim in enumerate(cfg.cont_idx):
            if orig_dim in vcfg.grip_loss_idx:
                coarse_dim_w[pos] = float(vcfg.coarse_grip_loss_weight)
        coarse_loss_per_sample = (
            F.mse_loss(pred_coarse.float(), target_coarse.float(), reduction="none")
            * coarse_dim_w
        ).mean(dim=(1, 2))
        coarse_weight = self.train_action_scheduler.training_weight(timestep_coarse).to(
            coarse_loss_per_sample.device, dtype=coarse_loss_per_sample.dtype
        )
        loss_coarse = (coarse_loss_per_sample * coarse_weight).mean()

        # 4. Stochastic per-sample mixture for Stage 2 coarse condition + self-consistent residual target
        f_c_cond_norm, strategy_id, valid_sigma_ratio = self._sample_stage2_coarse_cond_mixture(
            f_c_gt_norm=f_c_gt_norm,
            f_c_noisy=noisy_coarse,
            sigma_c=sigma_c,
            v_c_pred=pred_coarse,
            global_step=global_step,
        )
        a_lp_cond = self.specflow.decomposer.lift(
            self.specflow.decomposer.denorm_coarse(f_c_cond_norm)
        )
        delta_f_target_raw = action - a_lp_cond
        delta_f_target_norm = self.specflow.decomposer.norm_fine(delta_f_target_raw)

        # 5. Stage 2 video KV (V0-only in asymmetric_hard) + text-dropped Bridge (with proprio!)
        video_kv_stage2, video_seq_len_stage2 = self._prepare_stage2_video_kv(
            stage1_video_kv=stage1_video_kv,
            first_frame_tokens=first_frame_tokens,
            first_frame_latents=inputs["first_frame_latents"],
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )
        s2_act_ctx, s2_act_mask, s2_drop_ratio = self._apply_action_text_dropout(
            context=context,
            context_mask=context_mask,
            drop_prob=vcfg.p_drop_text_s2 if self.training else (
                0.0 if vcfg.s2_use_text_at_infer else 1.0
            ),
        )
        coarse_kv_cache = self.encode_coarse_kv(
            f_c_cond_norm=f_c_cond_norm,
            video_kv_stage2=video_kv_stage2,
            video_seq_len_stage2=video_seq_len_stage2,
            context=s2_act_ctx,
            context_mask=s2_act_mask,
            state=state,
        )
        prefix_kv, prefix_len = self._concat_prefix_kv(video_kv_stage2, coarse_kv_cache)

        # 6. Stage 2 Fine Residual Flow Matching loss (text-free when p_drop_text_s2=1.0)
        noise_fine = torch.randn_like(delta_f_target_norm)
        timestep_fine = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=delta_f_target_norm.device,
            dtype=delta_f_target_norm.dtype,
        )
        noisy_fine = self.train_action_scheduler.add_noise(
            delta_f_target_norm, noise_fine, timestep_fine
        )
        target_fine = self.train_action_scheduler.training_target(
            delta_f_target_norm, noise_fine, timestep_fine
        )
        pred_fine = self._forward_stage2_fine(
            delta_f_t=noisy_fine,
            timestep_fine=timestep_fine,
            a_lp_cond=a_lp_cond,
            prefix_kv=prefix_kv,
            prefix_len=prefix_len,
            context=s2_act_ctx,
            context_mask=s2_act_mask,
            state=state,
        )

        # Explicit gripper loss weighting (works even when decomposer.grip_idx == [])
        dim_w = torch.ones(cfg.action_dim, device=pred_fine.device, dtype=torch.float32)
        for g_idx in vcfg.grip_loss_idx:
            dim_w[g_idx] = float(cfg.grip_loss_weight)
        fine_loss_token = (
            F.mse_loss(pred_fine.float(), target_fine.float(), reduction="none") * dim_w
        ).mean(dim=2)

        if action_is_pad is not None:
            valid = (~action_is_pad).to(device=fine_loss_token.device, dtype=fine_loss_token.dtype)
            fine_loss_per_sample = (fine_loss_token * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            fine_loss_per_sample = fine_loss_token.mean(dim=1)

        fine_weight = self.train_action_scheduler.training_weight(timestep_fine).to(
            fine_loss_per_sample.device, dtype=fine_loss_per_sample.dtype
        )
        weighted_fine_per_sample = fine_loss_per_sample * fine_weight
        loss_fine = weighted_fine_per_sample.mean()

        loss_action = (
            float(cfg.lambda_coarse) * loss_coarse + float(cfg.lambda_fine) * loss_fine
        )
        # Ensure `null_action_context` always participates in the autograd graph during
        # DDP/DeepSpeed training even on batches/ablations where no sample drops text.
        if self.specflow.null_action_context.requires_grad:
            loss_action = loss_action + 0.0 * self.specflow.null_action_context.float().sum()
        loss_total = (
            self.loss_lambda_action * loss_action + self.loss_lambda_video * loss_video
        )

        loss_dict: dict[str, torch.Tensor] = {
            "loss_video": loss_video.detach(),
            "loss_action": loss_action.detach(),
            "loss_coarse": loss_coarse.detach(),
            "loss_fine": loss_fine.detach(),
            "weighted_loss_action": (loss_action * self.loss_lambda_action).detach(),
            "weighted_loss_video": (loss_video * self.loss_lambda_video).detach(),
            "specflow_valid_sigma_ratio": valid_sigma_ratio,
            "specflow_s1_text_drop_ratio": s1_drop_ratio.detach(),
            "specflow_s2_text_drop_ratio": s2_drop_ratio.detach(),
        }
        for sid, sname in ((0, "tf"), (1, "pert"), (2, "pred")):
            mask_s = strategy_id == sid
            if mask_s.any():
                loss_dict[f"loss_fine_{sname}"] = weighted_fine_per_sample[mask_s].mean().detach()
        if self.specflow.vp_gate_logit is not None:
            loss_dict["specflow_vp_gate"] = torch.sigmoid(self.specflow.vp_gate_logit).detach()

        return loss_total, loss_dict

    # ------------------------------------------------------------------
    # Inference: Video full text | ActionDiT asymmetric text routing | BridgeProprio
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _predict_joint_coarse_noise_asymmetric(
        self,
        *,
        latents_video: torch.Tensor,
        latents_coarse: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_coarse: torch.Tensor,
        video_context_raw: torch.Tensor,
        video_context_mask: Optional[torch.Tensor],
        action_context_raw: torch.Tensor,
        action_context_mask: Optional[torch.Tensor],
        fuse_vae_embedding_in_latents: bool,
        video_context: Optional[torch.Tensor] = None,
        action_context: Optional[torch.Tensor] = None,
        video_cross_kv_cache: Optional[tuple[tuple[torch.Tensor, torch.Tensor], ...]] = None,
        action_cross_kv_cache: Optional[tuple[tuple[torch.Tensor, torch.Tensor], ...]] = None,
        state: Optional[torch.Tensor] = None,
        return_video_kv_cache: bool = False,
    ):
        cfg = self.specflow_cfg
        video_pre = self.video_expert.pre_dit(
            prepare_rotary_factors=False,
            x=latents_video,
            timestep=timestep_video,
            context=video_context_raw if video_context is None else video_context,
            context_mask=video_context_mask,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            context_is_projected=video_context is not None,
            cross_kv_cache=video_cross_kv_cache,
        )
        x_coarse_in = (
            self.specflow.coarse_in(latents_coarse)
            + self.specflow.coarse_pos.to(dtype=latents_coarse.dtype)
        )
        coarse_pre = self._build_action_pre_from_embeds(
            tokens=x_coarse_in,
            timestep=timestep_coarse,
            freqs=self._identity_rope_freqs(cfg.num_low_freq, x_coarse_in.device),
            context=action_context_raw if action_context is None else action_context,
            context_mask=action_context_mask,
            context_is_projected=action_context is not None,
            cross_kv_cache=action_cross_kv_cache,
            state=state,
            state_use_identity_rope=True,
        )

        video_seq_len = int(video_pre["tokens"].shape[1])
        video_tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)

        stage1_mask = self._build_stage1_mot_mask(
            video_seq_len=video_seq_len,
            coarse_seq_len=int(coarse_pre["tokens"].shape[1]),
            video_tokens_per_frame=video_tokens_per_frame,
            device=video_pre["tokens"].device,
        )
        cache_len = (
            first_frame_tokens
            if (
                return_video_kv_cache
                and cfg.routing_mode == "asymmetric_hard"
                and self.video_expert.video_attention_mask_mode != "bidirectional"
            )
            else None
        )
        mot_out = self.mot(
            embeds_all={"video": video_pre["tokens"], "action": coarse_pre["tokens"]},
            attention_mask=stage1_mask,
            freqs_all={"video": video_pre["freqs"], "action": coarse_pre["freqs"]},
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                    "kv_cache": video_pre["cross_kv_cache"],
                },
                "action": {
                    "context": coarse_pre["context"],
                    "mask": coarse_pre["context_mask"],
                    "kv_cache": coarse_pre["cross_kv_cache"],
                },
            },
            t_mod_all={"video": video_pre["t_mod"], "action": coarse_pre["t_mod"]},
            return_video_kv_cache=return_video_kv_cache,
            video_cache_len=cache_len,
        )
        if return_video_kv_cache:
            tokens_out, video_kv_cache = mot_out
        else:
            tokens_out, video_kv_cache = mot_out, None

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_coarse = self.specflow.coarse_out(tokens_out["action"][:, : cfg.num_low_freq])
        return pred_video, pred_coarse, video_kv_cache, first_frame_tokens

    @torch.no_grad()
    def sample_stage2_given_coarse(
        self,
        f_c_norm: torch.Tensor,
        video_kv_stage2: list[dict[str, torch.Tensor]],
        video_seq_len_stage2: int,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
        *,
        action_context: Optional[torch.Tensor] = None,
        action_cross_kv_cache: Optional[tuple[tuple[torch.Tensor, torch.Tensor], ...]] = None,
        state: Optional[torch.Tensor] = None,
        num_fine_steps: Optional[int] = None,
        sigma_shift: Optional[float] = None,
        seed: Optional[Union[int, Sequence[Optional[int]]]] = None,
        rand_device: str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bridge (with proprio!) + Stage 2 lightweight Fine ODE (zero video compute)."""
        cfg = self.specflow_cfg
        batch_size = f_c_norm.shape[0]
        device, dtype = f_c_norm.device, f_c_norm.dtype

        a_lp = self.specflow.decomposer.lift(
            self.specflow.decomposer.denorm_coarse(f_c_norm)
        )

        coarse_kv_cache = self.encode_coarse_kv(
            f_c_cond_norm=f_c_norm,
            video_kv_stage2=video_kv_stage2,
            video_seq_len_stage2=video_seq_len_stage2,
            context=context,
            context_mask=context_mask,
            action_context=action_context,
            action_cross_kv_cache=action_cross_kv_cache,
            state=state,
        )
        prefix_kv, prefix_len = self._concat_prefix_kv(video_kv_stage2, coarse_kv_cache)

        steps = int(cfg.num_fine_inference_steps if num_fine_steps is None else num_fine_steps)
        shift_override = cfg.fine_infer_shift if sigma_shift is None else sigma_shift
        infer_t_fine, infer_d_fine = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=steps,
            device=device,
            dtype=dtype,
            shift_override=shift_override,
        )

        latents_fine = randn_per_sample(
            (cfg.horizon, cfg.action_dim),
            seeds=seed,
            batch_size=batch_size,
            rand_device=rand_device,
        ).to(device=device, dtype=dtype)

        for step_t_f, step_d_f in zip(infer_t_fine, infer_d_fine):
            t_fine = step_t_f.expand(batch_size).to(device=device, dtype=dtype)
            pred_fine = self._forward_stage2_fine(
                delta_f_t=latents_fine,
                timestep_fine=t_fine,
                a_lp_cond=a_lp,
                prefix_kv=prefix_kv,
                prefix_len=prefix_len,
                context=context,
                context_mask=context_mask,
                action_context=action_context,
                action_cross_kv_cache=action_cross_kv_cache,
                state=state,
            )
            latents_fine = self.infer_action_scheduler.step(
                pred_fine, step_d_f, latents_fine
            )

        action_pred = self.specflow.decomposer.reconstruct(f_c_norm, latents_fine)
        return action_pred, a_lp

    @torch.inference_mode()
    def infer_joint_batch(
        self,
        prompt: Optional[Sequence[str]],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[Union[int, Sequence[Optional[int]]]] = None,
        rand_device: str = "cpu",
        test_action_with_infer_action: bool = False,
        decode_video: bool = True,
    ) -> JointBatchResult:
        del action, negative_prompt, text_cfg_scale, test_action_with_infer_action
        validate_batch_inputs(input_image, prompt, context, context_mask)
        self.eval()
        cfg = self.specflow_cfg
        vcfg = self.variant_cfg
        if int(action_horizon) != cfg.horizon:
            raise ValueError(
                f"SpecFlow expected action_horizon={cfg.horizon}, got {action_horizon}."
            )

        batch_size, _, height, width = input_image.shape
        self._check_resize_height_width(height, width, num_video_frames)
        if proprio is not None:
            if proprio.ndim != 2 or proprio.shape[1] != self.state_dim:
                raise ValueError(
                    f"`proprio` must be [B, {self.state_dim}], got {tuple(proprio.shape)}"
                )
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        latents_video = randn_per_sample(
            (self.vae.model.z_dim, latent_t, latent_h, latent_w),
            seeds=seed,
            batch_size=batch_size,
            rand_device=rand_device,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_coarse = randn_per_sample(
            (cfg.num_low_freq, len(cfg.cont_idx)),
            seeds=seed,
            batch_size=batch_size,
            rand_device=rand_device,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image)
        latents_video[:, :, 0:1] = first_frame_latents.clone()
        fuse_flag = bool(self.video_expert.fuse_vae_embedding_in_latents)

        if prompt is not None:
            context, context_mask = self.encode_prompt(prompt)
        else:
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        context_mask_attn = prepare_key_padding_mask(context_mask)
        video_context, full_action_context, video_cross_kv_cache, full_action_cross_kv_cache = (
            self._prepare_inference_cross_attention(context)
        )

        # Precompute 1-token null action context ONCE if needed by Stage 1 or Stage 2
        need_null = (not vcfg.s1_action_use_text_at_infer) or (not vcfg.s2_use_text_at_infer)
        if need_null:
            null_ctx_raw, null_mask_attn, null_action_ctx, null_action_cross_kv = (
                self._prepare_null_action_inference_cross_attention(
                    batch_size=batch_size,
                    device=self.device,
                    dtype=self.torch_dtype,
                )
            )
        else:
            null_ctx_raw = null_mask_attn = null_action_ctx = null_action_cross_kv = None

        if vcfg.s1_action_use_text_at_infer:
            s1_act_raw, s1_act_mask, s1_act_proj, s1_act_kv = (
                context, context_mask_attn, full_action_context, full_action_cross_kv_cache
            )
        else:
            s1_act_raw, s1_act_mask, s1_act_proj, s1_act_kv = (
                null_ctx_raw, null_mask_attn, null_action_ctx, null_action_cross_kv
            )

        if vcfg.s2_use_text_at_infer:
            s2_act_raw, s2_act_mask, s2_act_proj, s2_act_kv = (
                context, context_mask_attn, full_action_context, full_action_cross_kv_cache
            )
        else:
            s2_act_raw, s2_act_mask, s2_act_proj, s2_act_kv = (
                null_ctx_raw, null_mask_attn, null_action_ctx, null_action_cross_kv
            )

        # Stage 1: Joint Video (100% full text) + Coarse 7D DCT ODE
        infer_t_vid, infer_d_vid = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_t_coarse, infer_d_coarse = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=len(infer_t_vid),
            device=self.device,
            dtype=latents_coarse.dtype,
            shift_override=sigma_shift,
        )

        num_steps = len(infer_t_vid)
        stage1_video_kv = None
        first_frame_tokens = 0
        for step_idx, (st_v, sd_v, st_c, sd_c) in enumerate(
            zip(infer_t_vid, infer_d_vid, infer_t_coarse, infer_d_coarse)
        ):
            t_vid = st_v.expand(batch_size).to(device=self.device, dtype=latents_video.dtype)
            t_c = st_c.expand(batch_size).to(device=self.device, dtype=latents_coarse.dtype)
            is_last_step = step_idx == (num_steps - 1)

            pred_vid, pred_c, kv_cache, first_frame_tokens = (
                self._predict_joint_coarse_noise_asymmetric(
                    latents_video=latents_video,
                    latents_coarse=latents_coarse,
                    timestep_video=t_vid,
                    timestep_coarse=t_c,
                    video_context_raw=context,
                    video_context_mask=context_mask_attn,
                    action_context_raw=s1_act_raw,
                    action_context_mask=s1_act_mask,
                    fuse_vae_embedding_in_latents=fuse_flag,
                    video_context=video_context,
                    action_context=s1_act_proj,
                    video_cross_kv_cache=video_cross_kv_cache,
                    action_cross_kv_cache=s1_act_kv,
                    state=proprio,
                    return_video_kv_cache=is_last_step,
                )
            )
            if is_last_step:
                stage1_video_kv = kv_cache

            latents_video = self.infer_video_scheduler.step(pred_vid, sd_v, latents_video)
            latents_coarse = self.infer_action_scheduler.step(pred_c, sd_c, latents_coarse)
            latents_video[:, :, 0:1] = first_frame_latents.clone()

        # Prepare Stage 2 video KV (V0-only in asymmetric_hard -> zero extra video forward!)
        video_kv_stage2, video_seq_len_stage2 = self._prepare_stage2_video_kv(
            stage1_video_kv=stage1_video_kv,
            first_frame_tokens=first_frame_tokens,
            first_frame_latents=first_frame_latents,
            context=context,
            context_mask=context_mask_attn,
            fuse_vae_embedding_in_latents=fuse_flag,
            video_context=video_context,
            video_cross_kv_cache=video_cross_kv_cache,
        )

        # Bridge (1x, with proprio & null text) + Stage 2 Fine ODE (null text)
        action_pred, _ = self.sample_stage2_given_coarse(
            f_c_norm=latents_coarse,
            video_kv_stage2=video_kv_stage2,
            video_seq_len_stage2=video_seq_len_stage2,
            context=s2_act_raw,
            context_mask=s2_act_mask,
            action_context=s2_act_proj,
            action_cross_kv_cache=s2_act_kv,
            state=proprio,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
        )

        result: dict[str, Any] = {
            "action": action_pred.detach().to(device="cpu", dtype=torch.float32)
        }
        if decode_video:
            result["video"] = self._decode_latents(latents_video)
        return result

    def save_checkpoint(self, path, optimizer=None, step=None):
        """Single-write checkpoint save including variant_cfg metadata (null_action_context lives inside self.specflow)."""
        from .component.action_dit import policy_action_config
        from .component.lora import build_lora_checkpoint_payload, has_lora

        is_lora_model = has_lora(self.video_dit)
        if is_lora_model:
            payload = build_lora_checkpoint_payload(self, step=step)
        else:
            payload = {
                "mot": self.mot.state_dict(),
                "step": step,
                "torch_dtype": str(self.torch_dtype),
                "backbone_name": self.backbone_name,
                "model_variant": self.model_variant,
            }
        if self.state_encoder is not None and not is_lora_model:
            payload["state_encoder"] = self.state_encoder.state_dict()
        payload["state_position"] = self.state_position
        payload["action_config"] = policy_action_config(self)
        payload["specflow"] = self.specflow.state_dict()
        payload["specflow_config"] = asdict(self.specflow_cfg)
        payload["specflow_variant_config"] = asdict(self.variant_cfg)
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)
