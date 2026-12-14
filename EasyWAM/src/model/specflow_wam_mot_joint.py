from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.logging_config import get_logger

from .component.attention import (
    AttentionSegment,
    StructuredAttentionMask,
    build_structured_attention_mask,
    prepare_key_padding_mask,
)
from .component.spectral_decomposer import SpectralDecomposer
from .easywam_mot_joint import EasyWAMMoTJoint
from .helpers import endpoint
from .helpers.batching import (
    ActionBatchResult,
    JointBatchResult,
    randn_per_sample,
    validate_batch_inputs,
)

logger = get_logger(__name__)

VALID_ROUTING_MODES = ("symmetric_multiscale", "asymmetric_hard", "asymmetric_gated")


@dataclass
class SpecFlowConfig:
    """Configuration for SpecFlow-WAM (MoT-Joint) spectral multiscale causal flow."""

    horizon: int = 32
    action_dim: int = 7
    cont_idx: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4, 5])
    grip_idx: list[int] = field(default_factory=lambda: [6])
    num_low_freq: int = 2
    stats_path: Optional[str] = None

    # Stage 1 world-coarse coupling
    vp_sees_coarse: bool = False
    share_coarse_video_timestep: bool = False

    # Stage 2 fine routing: "symmetric_multiscale" | "asymmetric_hard" | "asymmetric_gated"
    routing_mode: str = "asymmetric_hard"
    vp_gate_init_logit: float = -2.0
    detach_v0_kv_for_stage2: bool = False

    # Per-sample stochastic mixture probs for Stage-2 coarse condition (sum to 1.0)
    p_tf: float = 0.2
    p_pert: float = 0.3
    p_pred: float = 0.5

    # Strategy 2 ("tf_perturbed"): Gaussian shift in normalized coarse DCT space
    sigma_pert: float = 0.25
    # Kept configurable for ablations; default 0.0 avoids variance explosion vs fine_std
    p_drop_coarse: float = 0.0

    # Strategy 3 ("predicted_coarse"): zero-cost 1-step RF estimate x_sigma - sigma * v_pred
    # EasyWAM convention: sigma=0 is clean, sigma=1 is pure noise -> valid when sigma <= pred_max_sigma
    pred_warmup_steps: int = 2000
    pred_max_sigma: float = 0.5
    pred_clamp_val: float = 5.0

    # Loss & inference settings
    lambda_coarse: float = 1.0
    lambda_fine: float = 1.0
    grip_loss_weight: float = 1.5
    num_fine_inference_steps: int = 10
    fine_infer_shift: Optional[float] = None

    def __post_init__(self) -> None:
        self.horizon = int(self.horizon)
        self.action_dim = int(self.action_dim)
        self.cont_idx = [int(i) for i in self.cont_idx]
        self.grip_idx = [int(i) for i in self.grip_idx]
        self.num_low_freq = int(self.num_low_freq)
        if self.routing_mode not in VALID_ROUTING_MODES:
            raise ValueError(
                f"Unknown routing_mode={self.routing_mode!r}; expected one of {VALID_ROUTING_MODES}."
            )
        prob_sum = float(self.p_tf) + float(self.p_pert) + float(self.p_pred)
        if abs(prob_sum - 1.0) > 1e-5:
            raise ValueError(
                f"p_tf + p_pert + p_pred must equal 1.0, got {prob_sum:.6f}."
            )
        if min(self.p_tf, self.p_pert, self.p_pred) < 0.0:
            raise ValueError("Mixture probabilities (p_tf, p_pert, p_pred) must be >= 0.")
        if not (0.0 < float(self.pred_max_sigma) <= 1.0):
            raise ValueError(
                f"pred_max_sigma must be in (0, 1], got {self.pred_max_sigma}."
            )

    @classmethod
    def from_dict(cls, cfg: Optional[dict[str, Any] | "SpecFlowConfig"]) -> "SpecFlowConfig":
        if cfg is None:
            return cls()
        if isinstance(cfg, cls):
            return cfg
        return cls(**dict(cfg))


class SpecFlowHeads(nn.Module):
    """Lightweight SpecFlow projections, spectral decomposer, and routing gate."""

    def __init__(self, cfg: SpecFlowConfig, hidden_dim: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.hidden_dim = int(hidden_dim)
        self.decomposer = SpectralDecomposer(
            horizon=cfg.horizon,
            action_dim=cfg.action_dim,
            cont_idx=cfg.cont_idx,
            grip_idx=cfg.grip_idx,
            num_low_freq=cfg.num_low_freq,
        )
        if cfg.stats_path:
            stats_file = Path(cfg.stats_path)
            if stats_file.is_file():
                self.decomposer.load_stats(stats_file)
                logger.info("Loaded SpecFlow spectral stats from %s", stats_file)
            else:
                logger.warning(
                    "SpecFlow stats_path=%s does not exist; using default unit stats.",
                    stats_file,
                )

        D_c = len(cfg.cont_idx)
        H, D, C = cfg.horizon, cfg.action_dim, self.hidden_dim

        # Stage 1 coarse low-freq DCT heads (shared ActionDiT blocks)
        self.coarse_in = nn.Linear(D_c, C)
        self.coarse_pos = nn.Parameter(torch.randn(1, cfg.num_low_freq, C) * 0.02)
        self.coarse_out = nn.Linear(C, D_c)

        # Bridge clean coarse prefix projection (at fixed t_clean = 0.0)
        self.coarse_cond_proj = nn.Linear(D_c, C)

        # Stage 2 fine time-domain residual heads: concat([delta_f_t, a_lp_cond]) -> C -> D
        self.fine_in = nn.Linear(2 * D, C)
        self.fine_pos = nn.Parameter(torch.randn(1, H, C) * 0.02)
        self.fine_out = nn.Linear(C, D)

        if cfg.routing_mode == "asymmetric_gated":
            self.vp_gate_logit = nn.Parameter(
                torch.tensor(float(cfg.vp_gate_init_logit), dtype=torch.float32)
            )
        else:
            self.register_parameter("vp_gate_logit", None)

        self.register_buffer("train_step_counter", torch.zeros((), dtype=torch.long))


class SpecFlowWAMMoTJoint(EasyWAMMoTJoint):
    """SpecFlow-WAM on top of EasyWAM-MoT-Joint.

    - Stage 1 (Coarse): Video V+ and m low-frequency DCT tokens A_c co-denoise inside MoT
      in a single video forward pass (V+ -> A_c controlled by `vp_sees_coarse`).
    - Bridge: Clean/perturbed/1-step-estimated F_c passes ONCE through shared ActionDiT at
      fixed zero-noise timestep `t_clean = 0.0` (blocking V+ in `asymmetric_hard` mode)
      to produce per-layer prefix `KV_2`, alongside analytic IDCT lift `A_LP`.
    - Stage 2 (Fine): Shared ActionDiT denoises H full-band time-domain residual tokens
      `delta_fine = A - A_LP` conditioned on `[L, V0, KV_2, A_LP]` (blocking V+ in
      `asymmetric_hard` mode, zero video compute).
    """

    model_variant = "specflow_mot_joint"

    def __init__(
        self,
        *args,
        specflow_config: Optional[dict[str, Any] | SpecFlowConfig] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.specflow_cfg = SpecFlowConfig.from_dict(specflow_config)
        if self.specflow_cfg.action_dim != int(self.action_expert.action_dim):
            raise ValueError(
                f"SpecFlow action_dim ({self.specflow_cfg.action_dim}) must match "
                f"ActionDiT action_dim ({self.action_expert.action_dim})."
            )
        self.specflow = SpecFlowHeads(
            cfg=self.specflow_cfg,
            hidden_dim=int(self.action_expert.hidden_dim),
        ).to(device=self.device, dtype=self.torch_dtype)

        # Register both `mot` and `specflow` inside `self.dit` (matching EasyWAMUnified / EasyWAMHidden)
        # so EasyWAMTrainer._apply_dit_only_train_mode trains SpecFlowHeads (and subclass params attached
        # to `self.specflow`, such as v2's `null_action_context`) while preserving 100% checkpoint compatibility.
        self.dit = nn.ModuleDict({"mot": self.mot, "specflow": self.specflow})

        # Freeze unused single-scale encoder/decoder on ActionDiT so DDP/DeepSpeed sees zero unused grads
        for unused_name in ("action_encoder", "action_decoder", "head"):
            mod = getattr(self.action_expert, unused_name, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(False)

    # ------------------------------------------------------------------
    # Timestep & RoPE helpers (strictly aligned with EasyWAM conventions)
    # ------------------------------------------------------------------
    @staticmethod
    def _timestep_to_sigma(timestep: torch.Tensor, scheduler) -> torch.Tensor:
        """Convert scheduler timestep to unit noise level sigma in [0, 1] (0=clean, 1=noise)."""
        # FlowUniPCScheduler uses sigma directly in [0, 1]; ContinuousFlowMatchScheduler uses [0, N]
        if hasattr(scheduler, "use_karras_sigmas"):
            return timestep.float()
        return timestep.float() / float(scheduler.num_train_timesteps)

    def _identity_rope_freqs(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Identity complex RoPE (1 + 0j) so frequency tokens do not collide with time RoPE."""
        half_dim = int(self.action_expert.attn_head_dim) // 2
        return torch.ones((seq_len, 1, half_dim), dtype=torch.complex64, device=device)

    def _build_action_pre_from_embeds(
        self,
        tokens: torch.Tensor,
        timestep: torch.Tensor,
        freqs: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
        *,
        context_is_projected: bool = False,
        cross_kv_cache: Optional[tuple[tuple[torch.Tensor, torch.Tensor], ...]] = None,
        state: Optional[torch.Tensor] = None,
        state_use_identity_rope: bool = False,
    ) -> dict[str, Any]:
        """Prepare ActionDiT pre_state from custom token embeddings with explicit freqs/RoPE."""
        batch_size, action_len, _ = tokens.shape
        expert = self.action_expert
        t = expert.time_embedding(expert._time_features(timestep, expert.freq_dim))
        t_mod = expert.time_projection(t).unflatten(1, (6, expert.hidden_dim)).unsqueeze(1)

        context_emb = (
            (context if context_is_projected else expert.project_context(context))
            if expert.cross_attention
            else None
        )
        context_attn_mask = prepare_key_padding_mask(context_mask)
        freqs = freqs.to(device=tokens.device)

        state_len = 0
        if (
            self.state_position == "sequence"
            and self.state_encoder is not None
            and state is not None
        ):
            state_tokens = self.state_encoder(
                state.to(device=tokens.device, dtype=tokens.dtype).unsqueeze(1)
            ).to(dtype=tokens.dtype)
            state_len = int(state_tokens.shape[1])
            zero_t = t.new_zeros(batch_size)
            state_t = expert.time_embedding(expert._time_features(zero_t, expert.freq_dim))
            state_t_mod = expert.time_projection(state_t).unflatten(1, (6, expert.hidden_dim))

            tokens = torch.cat([tokens, state_tokens], dim=1)
            t_mod = torch.cat(
                [
                    t_mod.expand(-1, action_len, -1, -1),
                    state_t_mod[:, None].expand(-1, state_len, -1, -1),
                ],
                dim=1,
            )
            if state_use_identity_rope:
                state_freqs = self._identity_rope_freqs(state_len, tokens.device)
            else:
                state_freqs = expert.freqs[action_len : action_len + state_len].view(
                    state_len, 1, -1
                ).to(tokens.device)
            freqs = torch.cat([freqs, state_freqs], dim=0)

        return {
            "tokens": tokens,
            "freqs": freqs,
            "t": t,
            "t_mod": t_mod,
            "context": context_emb,
            "context_mask": context_attn_mask,
            "cross_kv_cache": cross_kv_cache,
            "meta": {
                "batch_size": batch_size,
                "action_len": action_len,
                "state_len": state_len,
                "seq_len": action_len + state_len,
            },
        }

    # ------------------------------------------------------------------
    # Attention masks for Stage 1 (Joint), Bridge, and Stage 2 (Fine)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _build_stage1_mot_mask(
        self,
        video_seq_len: int,
        coarse_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> StructuredAttentionMask:
        """Stage 1 block mask over [V0, V+, A_c (+ state)].

        - V0 never attends to V+ or A_c (under causal modes) so cached V0_kv has zero V+ leak.
        - V+ attends to A_c iff `vp_sees_coarse=True`.
        - A_c attends to [V0, V+, A_c].
        """
        total_seq_len = video_seq_len + coarse_seq_len
        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
        mode = self.video_expert.video_attention_mask_mode
        vp_sees_c = bool(self.specflow_cfg.vp_sees_coarse)
        segments: list[AttentionSegment] = []

        if mode == "bidirectional":
            key_ranges = (
                ((0, total_seq_len),)
                if vp_sees_c and coarse_seq_len > 0
                else ((0, video_seq_len),)
            )
            segments.append(AttentionSegment(0, video_seq_len, key_ranges))
        elif mode == "first_frame_causal":
            segments.append(
                AttentionSegment(0, first_frame_tokens, ((0, first_frame_tokens),))
            )
            if first_frame_tokens < video_seq_len:
                vp_ranges = (
                    ((0, total_seq_len),)
                    if vp_sees_c and coarse_seq_len > 0
                    else ((0, video_seq_len),)
                )
                segments.append(
                    AttentionSegment(first_frame_tokens, video_seq_len, vp_ranges)
                )
        elif mode == "per_frame_causal":
            if video_seq_len % video_tokens_per_frame != 0:
                raise ValueError(
                    "`video_seq_len` must be divisible by `video_tokens_per_frame` "
                    "in per_frame_causal mode."
                )
            for frame_start in range(0, video_seq_len, video_tokens_per_frame):
                frame_end = frame_start + video_tokens_per_frame
                if vp_sees_c and frame_start >= first_frame_tokens and coarse_seq_len > 0:
                    key_ranges = ((0, frame_end), (video_seq_len, total_seq_len))
                else:
                    key_ranges = ((0, frame_end),)
                segments.append(AttentionSegment(frame_start, frame_end, key_ranges))
        else:
            raise ValueError(f"Unsupported video attention mask mode: {mode}")

        if coarse_seq_len > 0:
            segments.append(
                AttentionSegment(
                    video_seq_len,
                    total_seq_len,
                    ((0, video_seq_len), (video_seq_len, total_seq_len)),
                )
            )

        return build_structured_attention_mask(
            query_len=total_seq_len,
            key_len=total_seq_len,
            segments=segments,
            device=device,
        )

    @staticmethod
    @torch.no_grad()
    def _build_prefix_action_mask(
        prefix_len: int,
        action_len: int,
        device: torch.device,
    ) -> StructuredAttentionMask:
        """Full-prefix visibility mask for Bridge or Stage 2 with cached prefix KV."""
        total = prefix_len + action_len
        segments = [
            AttentionSegment(0, prefix_len, ((0, prefix_len),)),
            AttentionSegment(prefix_len, total, ((0, total),)),
        ]
        return build_structured_attention_mask(
            query_len=total,
            key_len=total,
            segments=segments,
            device=device,
        )

    # ------------------------------------------------------------------
    # Asymmetric V0/V+ KV preparation & Bridge (encode_coarse_kv)
    # ------------------------------------------------------------------
    def _prepare_stage2_video_kv(
        self,
        stage1_video_kv: list[dict[str, torch.Tensor]],
        first_frame_tokens: int,
        *,
        first_frame_latents: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        fuse_vae_embedding_in_latents: bool = True,
        video_context: Optional[torch.Tensor] = None,
        video_cross_kv_cache: Optional[tuple[tuple[torch.Tensor, torch.Tensor], ...]] = None,
    ) -> tuple[list[dict[str, torch.Tensor]], int]:
        """Build Stage-2/Bridge video KV cache respecting `routing_mode`.

        - asymmetric_hard: ONLY V0 (first_frame_tokens). Strictly isolates V+!
        - symmetric_multiscale: full V0 + V+.
        - asymmetric_gated: full V0 + V+, scaling V+ values by sigmoid(vp_gate_logit).
        """
        mode = self.specflow_cfg.routing_mode
        if mode == "asymmetric_hard":
            if (
                self.video_expert.video_attention_mask_mode == "bidirectional"
                and first_frame_latents is not None
            ):
                # In bidirectional video mode, frame 0 attended to V+ in Stage 1,
                # so prefill clean V0 alone to guarantee zero V+ leakage.
                B = first_frame_latents.shape[0]
                t0 = torch.zeros(B, device=first_frame_latents.device, dtype=first_frame_latents.dtype)
                v0_pre = self.video_expert.pre_dit(
                    prepare_rotary_factors=False,
                    x=first_frame_latents,
                    timestep=t0,
                    context=context if video_context is None else video_context,
                    context_mask=context_mask,
                    fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
                    context_is_projected=video_context is not None,
                    cross_kv_cache=video_cross_kv_cache,
                )
                v0_len = int(v0_pre["tokens"].shape[1])
                v0_mask = build_structured_attention_mask(
                    query_len=v0_len,
                    key_len=v0_len,
                    segments=[AttentionSegment(0, v0_len, ((0, v0_len),))],
                    device=v0_pre["tokens"].device,
                )
                v0_kv = self.mot.prefill_video_cache(
                    video_tokens=v0_pre["tokens"],
                    video_freqs=v0_pre["freqs"],
                    video_t_mod=v0_pre["t_mod"],
                    video_context_payload={
                        "context": v0_pre["context"],
                        "mask": v0_pre["context_mask"],
                        "kv_cache": v0_pre["cross_kv_cache"],
                    },
                    video_attention_mask=v0_mask,
                )
                kv_out = v0_kv
            else:
                kv_out = [
                    {
                        "k": layer["k"][:, :first_frame_tokens],
                        "v": layer["v"][:, :first_frame_tokens],
                    }
                    for layer in stage1_video_kv
                ]
            if self.specflow_cfg.detach_v0_kv_for_stage2:
                kv_out = [
                    {"k": layer["k"].detach(), "v": layer["v"].detach()}
                    for layer in kv_out
                ]
            return kv_out, int(kv_out[0]["k"].shape[1])

        if mode == "symmetric_multiscale":
            kv_out = stage1_video_kv
            return kv_out, int(kv_out[0]["k"].shape[1])

        # mode == "asymmetric_gated"
        gate = torch.sigmoid(self.specflow.vp_gate_logit).to(
            device=stage1_video_kv[0]["v"].device,
            dtype=stage1_video_kv[0]["v"].dtype,
        )
        kv_out = []
        for layer in stage1_video_kv:
            v_layer = layer["v"]
            if v_layer.shape[1] > first_frame_tokens:
                v_gated = torch.cat(
                    [
                        v_layer[:, :first_frame_tokens],
                        v_layer[:, first_frame_tokens:] * gate,
                    ],
                    dim=1,
                )
            else:
                v_gated = v_layer
            kv_out.append({"k": layer["k"], "v": v_gated})
        return kv_out, int(kv_out[0]["k"].shape[1])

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
    ) -> list[dict[str, torch.Tensor]]:
        """Bridge (run ONCE per step/rollout): encode clean coarse prefix at t_clean = 0.0."""
        B = f_c_cond_norm.shape[0]
        m = self.specflow_cfg.num_low_freq
        device, dtype = f_c_cond_norm.device, f_c_cond_norm.dtype

        x_cond = (
            self.specflow.coarse_cond_proj(f_c_cond_norm)
            + self.specflow.coarse_pos.to(dtype=dtype)
        )
        # EasyWAM convention: timestep 0.0 == clean (zero noise)
        t_clean = torch.zeros(B, device=device, dtype=dtype)
        freqs_coarse = self._identity_rope_freqs(m, device)

        coarse_pre = self._build_action_pre_from_embeds(
            tokens=x_cond,
            timestep=t_clean,
            freqs=freqs_coarse,
            context=context if action_context is None else action_context,
            context_mask=context_mask,
            context_is_projected=action_context is not None,
            cross_kv_cache=action_cross_kv_cache,
            state=None,
        )
        bridge_mask = self._build_prefix_action_mask(
            prefix_len=video_seq_len_stage2,
            action_len=m,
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
        return coarse_kv_cache

    @staticmethod
    def _concat_prefix_kv(
        video_kv: list[dict[str, torch.Tensor]],
        coarse_kv: list[dict[str, torch.Tensor]],
    ) -> tuple[list[dict[str, torch.Tensor]], int]:
        prefix_kv = [
            {
                "k": torch.cat([vk["k"], ck["k"]], dim=1),
                "v": torch.cat([vk["v"], ck["v"]], dim=1),
            }
            for vk, ck in zip(video_kv, coarse_kv)
        ]
        return prefix_kv, int(prefix_kv[0]["k"].shape[1])

    def _forward_stage2_fine(
        self,
        delta_f_t: torch.Tensor,
        timestep_fine: torch.Tensor,
        a_lp_cond: torch.Tensor,
        prefix_kv: list[dict[str, torch.Tensor]],
        prefix_len: int,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
        *,
        action_context: Optional[torch.Tensor] = None,
        action_cross_kv_cache: Optional[tuple[tuple[torch.Tensor, torch.Tensor], ...]] = None,
        state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Stage 2 velocity prediction on H time-domain residual tokens."""
        H = self.specflow_cfg.horizon
        device, dtype = delta_f_t.device, delta_f_t.dtype
        fine_input = torch.cat([delta_f_t, a_lp_cond.to(dtype=dtype)], dim=-1)
        x_fine = self.specflow.fine_in(fine_input) + self.specflow.fine_pos.to(dtype=dtype)
        freqs_fine = self.action_expert.freqs[:H].view(H, 1, -1).to(device=device)

        fine_pre = self._build_action_pre_from_embeds(
            tokens=x_fine,
            timestep=timestep_fine,
            freqs=freqs_fine,
            context=context if action_context is None else action_context,
            context_mask=context_mask,
            context_is_projected=action_context is not None,
            cross_kv_cache=action_cross_kv_cache,
            state=state,
            state_use_identity_rope=False,
        )
        fine_seq_len = int(fine_pre["tokens"].shape[1])
        fine_mask = self._build_prefix_action_mask(
            prefix_len=prefix_len,
            action_len=fine_seq_len,
            device=device,
        )
        fine_out_tokens = self.mot.forward_action_with_video_cache(
            action_tokens=fine_pre["tokens"],
            action_freqs=fine_pre["freqs"],
            action_t_mod=fine_pre["t_mod"],
            action_context_payload={
                "context": fine_pre["context"],
                "mask": fine_pre["context_mask"],
                "kv_cache": fine_pre["cross_kv_cache"],
            },
            video_kv_cache=prefix_kv,
            attention_mask=fine_mask,
            video_seq_len=prefix_len,
            return_action_kv_cache=False,
        )
        return self.specflow.fine_out(fine_out_tokens[:, :H])

    # ------------------------------------------------------------------
    # Stage 2 stochastic mixture condition sampler (3 strategies)
    # ------------------------------------------------------------------
    def _sample_stage2_coarse_cond_mixture(
        self,
        f_c_gt_norm: torch.Tensor,
        f_c_noisy: torch.Tensor,
        sigma_c: torch.Tensor,
        v_c_pred: torch.Tensor,
        global_step: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-sample stochastic selection across (teacher_forcing, tf_perturbed, predicted_coarse).

        Returns:
            f_c_cond_norm: [B, m, D_c] detached coarse condition
            strategy_id:   [B] long tensor (0=tf, 1=pert, 2=pred)
            valid_sigma_ratio: scalar float tensor (fraction of batch with sigma_c <= pred_max_sigma)
        """
        cfg = self.specflow_cfg
        B, device, dtype = f_c_gt_norm.shape[0], f_c_gt_norm.device, f_c_gt_norm.dtype
        f_tf = f_c_gt_norm.detach()

        # Strategy 2: Perturbed GT
        f_pert = f_tf + torch.randn_like(f_tf) * float(cfg.sigma_pert)
        if cfg.p_drop_coarse > 0.0:
            drop_mask = (torch.rand(B, 1, 1, device=device) < float(cfg.p_drop_coarse)).to(dtype)
            f_pert = f_pert * (1.0 - drop_mask)

        # Effective probs (during warmup, shift p_pred mass into pert or tf)
        p_tf, p_pert, p_pred = float(cfg.p_tf), float(cfg.p_pert), float(cfg.p_pred)
        if global_step < int(cfg.pred_warmup_steps) and p_pred > 0.0:
            if p_pert > 0.0:
                p_pert += p_pred
            else:
                p_tf += p_pred
            p_pred = 0.0

        # Strategy 3: Zero-cost 1-step RF estimate (EasyWAM: x_sigma = (1-sigma)x_0 + sigma*eps, v = eps - x_0 -> x_0 = x_sigma - sigma*v)
        valid_sigma = sigma_c.to(device=device, dtype=torch.float32) <= float(cfg.pred_max_sigma)
        valid_sigma_ratio = valid_sigma.float().mean()
        if p_pred > 0.0:
            sigma_view = sigma_c.to(device=device, dtype=torch.float32).view(B, 1, 1)
            f_pred_f32 = f_c_noisy.float() - sigma_view * v_c_pred.float()
            f_pred = f_pred_f32.detach().clamp(-float(cfg.pred_clamp_val), float(cfg.pred_clamp_val)).to(dtype)
            fallback = f_pert if cfg.p_pert > 0.0 else f_tf
            f_pred = torch.where(valid_sigma.view(B, 1, 1), f_pred, fallback)
        else:
            f_pred = f_tf

        u = torch.rand(B, device=device)
        is_tf = u < p_tf
        is_pert = (~is_tf) & (u < (p_tf + p_pert))
        strategy_id = torch.where(
            is_tf,
            torch.zeros(B, dtype=torch.long, device=device),
            torch.where(
                is_pert,
                torch.ones(B, dtype=torch.long, device=device),
                torch.full((B,), 2, dtype=torch.long, device=device),
            ),
        )
        # If pred sample fell back due to high sigma, track its effective strategy accurately
        if p_pred > 0.0:
            fallback_id = 1 if cfg.p_pert > 0.0 else 0
            strategy_id = torch.where(
                (strategy_id == 2) & (~valid_sigma),
                torch.full_like(strategy_id, fallback_id),
                strategy_id,
            )

        out = torch.where(
            is_tf.view(B, 1, 1),
            f_tf,
            torch.where(is_pert.view(B, 1, 1), f_pert, f_pred),
        )
        return out.detach(), strategy_id, valid_sigma_ratio.detach()

    # ------------------------------------------------------------------
    # Training loss (single video pass + Bridge + Stage 2)
    # ------------------------------------------------------------------
    def training_loss(
        self,
        sample: dict[str, Any],
        global_step: Optional[int] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if endpoint.enabled(self):
            raise NotImplementedError("SpecFlowWAMMoTJoint does not support endpoint visual_target.")

        if global_step is None:
            cur_step = int(self.specflow.train_step_counter.item())
            if self.training:
                self.specflow.train_step_counter.add_(1)
        else:
            cur_step = int(global_step)

        inputs = self.build_inputs(sample)
        return self._training_loss_from_inputs(inputs, global_step=cur_step)

    def _training_loss_from_inputs(
        self,
        inputs: dict[str, Any],
        global_step: int = 0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Core training loss operating on prepared latent inputs (unit-test friendly)."""
        cfg = self.specflow_cfg
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]  # [B, H, D]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]
        state = inputs.get("state")

        if action.shape[1] != cfg.horizon:
            raise ValueError(
                f"Expected action horizon {cfg.horizon}, got {action.shape[1]}."
            )

        # 1. Deterministic spectral decomposition
        f_c_gt, _, _ = self.specflow.decomposer.decompose(action)
        f_c_gt_norm = self.specflow.decomposer.norm_coarse(f_c_gt)  # [B, m, D_c]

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

        # 3. Stage 1 single joint forward pass (Video V0+V+ and m Coarse tokens)
        video_pre = self.video_expert.pre_dit(
            prepare_rotary_factors=False,
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )
        x_coarse_in = (
            self.specflow.coarse_in(noisy_coarse)
            + self.specflow.coarse_pos.to(dtype=noisy_coarse.dtype)
        )
        coarse_pre = self._build_action_pre_from_embeds(
            tokens=x_coarse_in,
            timestep=timestep_coarse,
            freqs=self._identity_rope_freqs(cfg.num_low_freq, x_coarse_in.device),
            context=context,
            context_mask=context_mask,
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
        # In asymmetric_hard + causal video mode, only cache first_frame_tokens (zero V+ memory!)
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

        # Coarse loss
        coarse_loss_per_sample = F.mse_loss(
            pred_coarse.float(), target_coarse.float(), reduction="none"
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
        delta_f_target_raw = action - a_lp_cond  # Exact identity: a_lp_cond + delta_f_target_raw == action
        delta_f_target_norm = self.specflow.decomposer.norm_fine(delta_f_target_raw)

        # 5. Prepare Stage 2 video KV (isolating V+ in asymmetric_hard) & run Bridge ONCE at t_clean=0.0
        video_kv_stage2, video_seq_len_stage2 = self._prepare_stage2_video_kv(
            stage1_video_kv=stage1_video_kv,
            first_frame_tokens=first_frame_tokens,
            first_frame_latents=inputs["first_frame_latents"],
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )
        coarse_kv_cache = self.encode_coarse_kv(
            f_c_cond_norm=f_c_cond_norm,
            video_kv_stage2=video_kv_stage2,
            video_seq_len_stage2=video_seq_len_stage2,
            context=context,
            context_mask=context_mask,
        )
        prefix_kv, prefix_len = self._concat_prefix_kv(video_kv_stage2, coarse_kv_cache)

        # 6. Stage 2 Fine Residual Flow Matching loss (independent timestep_fine, zero video compute)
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
            context=context,
            context_mask=context_mask,
            state=state,
        )

        dim_w = torch.ones(cfg.action_dim, device=pred_fine.device, dtype=torch.float32)
        dim_w[self.specflow.decomposer.grip_idx] = float(cfg.grip_loss_weight)
        fine_loss_token = (
            F.mse_loss(pred_fine.float(), target_fine.float(), reduction="none") * dim_w
        ).mean(dim=2)  # [B, H]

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
        loss_total = (
            self.loss_lambda_action * loss_action + self.loss_lambda_video * loss_video
        )

        # Diagnostic per-strategy fine loss buckets (to detect any variance imbalance early)
        loss_dict: dict[str, torch.Tensor] = {
            "loss_video": loss_video.detach(),
            "loss_action": loss_action.detach(),
            "loss_coarse": loss_coarse.detach(),
            "loss_fine": loss_fine.detach(),
            "weighted_loss_action": (loss_action * self.loss_lambda_action).detach(),
            "weighted_loss_video": (loss_video * self.loss_lambda_video).detach(),
            "specflow_valid_sigma_ratio": valid_sigma_ratio,
        }
        for sid, sname in ((0, "tf"), (1, "pert"), (2, "pred")):
            mask_s = strategy_id == sid
            if mask_s.any():
                loss_dict[f"loss_fine_{sname}"] = weighted_fine_per_sample[mask_s].mean().detach()
        if self.specflow.vp_gate_logit is not None:
            loss_dict["specflow_vp_gate"] = torch.sigmoid(self.specflow.vp_gate_logit).detach()

        return loss_total, loss_dict

    # ------------------------------------------------------------------
    # Inference: Stage 1 Joint ODE + Bridge (1x) + Stage 2 Fine ODE
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _predict_joint_coarse_noise(
        self,
        latents_video: torch.Tensor,
        latents_coarse: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_coarse: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
        fuse_vae_embedding_in_latents: bool,
        *,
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
            context=context if video_context is None else video_context,
            context_mask=context_mask,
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
            context=context if action_context is None else action_context,
            context_mask=context_mask,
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
        """Run Bridge ONCE (t_clean=0.0) + Stage 2 lightweight Fine ODE (zero video compute)."""
        cfg = self.specflow_cfg
        batch_size = f_c_norm.shape[0]
        device, dtype = f_c_norm.device, f_c_norm.dtype

        a_lp = self.specflow.decomposer.lift(
            self.specflow.decomposer.denorm_coarse(f_c_norm)
        )

        # Bridge: encode clean coarse prefix ONCE at fixed zero-noise t_clean = 0.0
        coarse_kv_cache = self.encode_coarse_kv(
            f_c_cond_norm=f_c_norm,
            video_kv_stage2=video_kv_stage2,
            video_seq_len_stage2=video_seq_len_stage2,
            context=context,
            context_mask=context_mask,
            action_context=action_context,
            action_cross_kv_cache=action_cross_kv_cache,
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
        if int(action_horizon) != cfg.horizon:
            raise ValueError(
                f"SpecFlowWAMMoTJoint expects action_horizon={cfg.horizon}, got {action_horizon}."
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
        if proprio is not None:
            context, context_mask = self._append_state_to_context(
                context=context, context_mask=context_mask, state=proprio
            )
        context_mask = prepare_key_padding_mask(context_mask)
        video_context, action_context, video_cross_kv_cache, action_cross_kv_cache = (
            self._prepare_inference_cross_attention(context)
        )

        # Stage 1: Joint Video + Coarse DCT ODE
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

            pred_vid, pred_c, kv_cache, first_frame_tokens = self._predict_joint_coarse_noise(
                latents_video=latents_video,
                latents_coarse=latents_coarse,
                timestep_video=t_vid,
                timestep_coarse=t_c,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                video_context=video_context,
                action_context=action_context,
                video_cross_kv_cache=video_cross_kv_cache,
                action_cross_kv_cache=action_cross_kv_cache,
                state=proprio,
                return_video_kv_cache=is_last_step,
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
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=fuse_flag,
            video_context=video_context,
            video_cross_kv_cache=video_cross_kv_cache,
        )

        # Bridge (1x) + Stage 2 Fine ODE
        action_pred, _ = self.sample_stage2_given_coarse(
            f_c_norm=latents_coarse,
            video_kv_stage2=video_kv_stage2,
            video_seq_len_stage2=video_seq_len_stage2,
            context=context,
            context_mask=context_mask,
            action_context=action_context,
            action_cross_kv_cache=action_cross_kv_cache,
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

    @torch.inference_mode()
    def infer_action_batch(
        self,
        prompt: Optional[Sequence[str]],
        input_image: torch.Tensor,
        action_horizon: int,
        num_video_frames: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[Union[int, Sequence[Optional[int]]]] = None,
        rand_device: str = "cpu",
    ) -> ActionBatchResult:
        out = self.infer_joint_batch(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_video_frames,
            action_horizon=action_horizon,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            decode_video=False,
        )
        return {"action": out["action"]}

    # ------------------------------------------------------------------
    # Checkpoint save / load (preserves SpecFlow heads + spectral stats!)
    # ------------------------------------------------------------------
    def save_checkpoint(self, path, optimizer=None, step=None):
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
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None, merge_lora: bool = False):
        payload = super().load_checkpoint(path, optimizer=optimizer, merge_lora=merge_lora)
        if "specflow" in payload:
            self.specflow.load_state_dict(payload["specflow"], strict=True)
        else:
            logger.warning(
                "Checkpoint %s has no `specflow` state_dict; keeping current SpecFlowHeads weights.",
                path,
            )
        return payload
