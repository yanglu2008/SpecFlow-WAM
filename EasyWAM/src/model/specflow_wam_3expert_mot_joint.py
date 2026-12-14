"""SpecFlow-WAM 3-Expert Asymmetric MoT (Video Expert + Coarse Expert + Fine Expert).

Clean 3-Expert architecture subclassing ``SpecFlowWAMMoTJoint`` without modifying
``mot.py``, ``specflow_wam_mot_joint.py``, or ``specflow_wam_gripin_textdrop_bridgeprop_mot_joint.py``:

1. **Three dedicated experts (zero shared-weight tug-of-war)**:
   - ``video_expert`` (Wan2.2 5B / Cosmos 2B): future visual dynamics ``V+``.
   - ``coarse_expert`` (``self.mot.mixtures["action"]``, independent ActionDiT 1024d):
     exclusively owns frequency-domain DCT tokens — runs Stage 1 joint denoising with
     ``[V0, V+]`` AND encodes clean ``f_c`` at ``t_clean=0.0`` (just like ``video_expert``
     encodes ``V0`` at ``t=0``) to emit per-layer ``KV_2`` for ``fine_expert``.
   - ``fine_expert`` (independent ActionDiT 1024d):
     exclusively owns time-domain residual tokens ``delta_fine = A - A_LP`` (32 tokens),
     attending to ``[V0_kv (from video_expert), KV_2 (from coarse_expert)]`` via MoT
     joint cross-expert attention across all 30 layers.
   - Both ``coarse_expert`` and ``fine_expert`` initialize from EasyWAM's pretrained
     1024-dim ActionDiT weights and register inside ``self.dit`` (alongside ``self.specflow``)
     so ``EasyWAMTrainer._apply_dit_only_train_mode`` trains every expert and SpecFlow head.

2. **Unified ``state_position: context`` (``C = [T5(l); W_p p + b]``)**:
   - Proprioception ``p = proprio[:, 0, :]`` is projected to ``text_dim`` and concatenated
     at the end of the text token sequence, so all three DiTs (Video, Coarse, Fine,
     including Bridge) attend to both language ``l`` and proprioception ``p`` uniformly.

3. **7D GripIn + Gentle M3b**:
   - Unified 7-dim DCT-II (``cont_idx=[0..6]``, ``grip_idx=[]``) with explicit gripper
     loss weighting (``grip_loss_idx=[6]``, ``1.5x`` on both Stage 1 & Stage 2).
   - Gentle Stage-2 coarse condition mixture (default ``p_tf=0.5, p_pert=0.3, p_pred=0.2``,
     ``sigma_pert=0.12``, ``pred_max_sigma=0.4``).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.logging_config import get_logger

from .backbone import load_easywam_backbone, normalize_backbone_config
from .backbone.protocol import BLOCK_PROTOCOL_STAGED
from .component.action_dit import ActionDiT, policy_action_config
from .component.attention import (
    StructuredAttentionMask,
    prepare_key_padding_mask,
)
from .component.mot import MoT
from .helpers.batching import (
    ActionBatchResult,
    JointBatchResult,
    randn_per_sample,
    validate_batch_inputs,
)
from .schedulers.factory import build_video_schedulers
from .specflow_wam_mot_joint import SpecFlowWAMMoTJoint

logger = get_logger(__name__)

_THREE_EXPERT_KEYS = (
    "grip_loss_idx",
    "coarse_grip_loss_weight",
    "coarse_cross_attention",
    "fine_cross_attention",
)


@dataclass
class SpecFlow3ExpertConfig:
    """Variant-specific configuration layered on top of ``SpecFlowConfig``."""

    grip_loss_idx: list[int] = field(default_factory=lambda: [6])
    coarse_grip_loss_weight: float = 1.5
    coarse_cross_attention: bool = True
    fine_cross_attention: bool = True

    def __post_init__(self) -> None:
        self.grip_loss_idx = [int(i) for i in self.grip_loss_idx]
        self.coarse_grip_loss_weight = float(self.coarse_grip_loss_weight)
        self.coarse_cross_attention = bool(self.coarse_cross_attention)
        self.fine_cross_attention = bool(self.fine_cross_attention)


def _load_action_dit_flexible(
    action_dit_config: dict[str, Any],
    action_dit_pretrained_path: Optional[str],
    skip_dit_load_from_pretrain: bool,
    device: str,
    torch_dtype: torch.dtype,
    cross_attention_override: Optional[bool] = None,
) -> ActionDiT:
    """Build an ActionDiT and load pretrained weights (supporting cross_attention=False cleanly)."""
    cfg = dict(action_dit_config)
    if cross_attention_override is not None:
        cfg["cross_attention"] = bool(cross_attention_override)

    # Standard path when cross_attention is True or skipping pretrain
    if (
        cfg.get("cross_attention", True)
        or skip_dit_load_from_pretrain
        or not action_dit_pretrained_path
    ):
        return ActionDiT.from_pretrained(
            action_dit_config=cfg,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )

    # Flexible load when cross_attention=False: load all matching backbone tensors (self_attn, ffn, time_emb)
    expert = ActionDiT(**cfg).to(device=device, dtype=torch_dtype)
    payload = torch.load(action_dit_pretrained_path, map_location="cpu")
    backbone = payload.get("backbone_state_dict", payload)
    state = expert.state_dict()
    expected = ActionDiT.backbone_key_set(state.keys())
    loaded = {
        k: v.to(device=device, dtype=torch_dtype)
        for k, v in backbone.items()
        if k in expected and tuple(v.shape) == tuple(state[k].shape)
    }
    missing = expected - set(loaded.keys())
    if missing:
        raise ValueError(
            f"Missing required ActionDiT backbone keys for cross_attention=False: {sorted(missing)[:8]}"
        )
    state.update(loaded)
    expert.load_state_dict(state, strict=True)
    logger.info(
        "Loaded %d pretrained backbone tensors into cross_attention=False ActionDiT from %s",
        len(loaded),
        action_dit_pretrained_path,
    )
    return expert


class SpecFlowWAM3ExpertMoTJoint(SpecFlowWAMMoTJoint):
    """3-Expert SpecFlow-WAM: independent Video, Coarse Action, and Fine Action Experts."""

    model_variant = "specflow_3expert_mot_joint"

    def __init__(
        self,
        *args,
        fine_expert: ActionDiT,
        specflow_config: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        raw_cfg = dict(specflow_config or {})
        extra_kwargs = {}
        for k in _THREE_EXPERT_KEYS:
            if k in raw_cfg:
                extra_kwargs[k] = raw_cfg.pop(k)

        # Default to 7-dim unified DCT if not explicitly overridden
        if "cont_idx" not in raw_cfg and "grip_idx" not in raw_cfg:
            action_dim = int(raw_cfg.get("action_dim", 7))
            raw_cfg["cont_idx"] = list(range(action_dim))
            raw_cfg["grip_idx"] = []

        self.three_expert_cfg = SpecFlow3ExpertConfig(**extra_kwargs)
        super().__init__(*args, specflow_config=raw_cfg, **kwargs)

        if fine_expert is None:
            raise ValueError("`fine_expert` is required for SpecFlowWAM3ExpertMoTJoint.")
        if int(fine_expert.num_heads) != int(self.video_expert.num_heads):
            raise ValueError("fine_expert num_heads must match video_expert.")
        if int(fine_expert.attn_head_dim) != int(self.video_expert.attn_head_dim):
            raise ValueError("fine_expert attn_head_dim must match video_expert.")
        if len(fine_expert.blocks) != len(self.video_expert.blocks):
            raise ValueError("fine_expert num_layers must match video_expert.")
        if int(fine_expert.hidden_dim) != int(self.action_expert.hidden_dim):
            raise ValueError("fine_expert hidden_dim must match coarse_expert hidden_dim.")

        self.coarse_expert = self.action_expert
        self.fine_expert = fine_expert.to(device=self.device, dtype=self.torch_dtype)

        # Remove unused single-scale ActionDiT heads on BOTH experts (and unused norm3 when
        # cross_attention=False) so EasyWAMTrainer's `model.dit.requires_grad_(True)` leaves
        # ZERO unused trainable parameters!
        for expert in (self.coarse_expert, self.fine_expert):
            for unused_name in ("action_encoder", "action_decoder", "head"):
                if hasattr(expert, unused_name):
                    setattr(expert, unused_name, None)
            if not expert.cross_attention:
                for block in expert.blocks:
                    if hasattr(block, "norm3"):
                        block.norm3 = None

        # Bridge runs clean f_c at t=0 through `coarse_expert` using `coarse_in` (just like
        # V0 at t=0 reuses `video_expert`'s input projection), so `coarse_cond_proj` is unused.
        self.specflow.coarse_cond_proj = None

        # CRITICAL: Register mot (video + coarse), fine_expert, AND specflow heads inside `self.dit`
        # (matching EasyWAMUnified / EasyWAMHidden) so EasyWAMTrainer._apply_dit_only_train_mode
        # trains all three experts AND all SpecFlow input/output projections!
        self.dit = nn.ModuleDict(
            {
                "mot": self.mot,
                "fine_expert": self.fine_expert,
                "specflow": self.specflow,
            }
        )

    @classmethod
    def from_backbone_pretrained(
        cls,
        backbone: dict[str, Any],
        *,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        state_dim: Optional[int] = None,
        state_position: str = "context",
        projector_hidden_dim: int = 64,
        action_dit_config: dict[str, Any],
        fine_action_dit_config: Optional[dict[str, Any]] = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        specflow_config: Optional[dict[str, Any]] = None,
        **model_init_kwargs: Any,
    ):
        cfg = normalize_backbone_config(backbone)
        components = load_easywam_backbone(
            cfg,
            device=device,
            torch_dtype=torch_dtype,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        )
        video_expert = components.dit
        if components.block_protocol == BLOCK_PROTOCOL_STAGED:
            raise NotImplementedError(
                "SpecFlowWAM3ExpertMoTJoint currently targets standard-protocol backbones (Wan2.2, Cosmos2.5)."
            )

        sf_raw = dict(specflow_config or {})
        coarse_xattn = sf_raw.get("coarse_cross_attention", True)
        fine_xattn = sf_raw.get("fine_cross_attention", True)

        coarse_cfg = copy.deepcopy(action_dit_config)
        fine_cfg = copy.deepcopy(
            action_dit_config if fine_action_dit_config is None else fine_action_dit_config
        )

        coarse_expert = _load_action_dit_flexible(
            action_dit_config=coarse_cfg,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
            cross_attention_override=coarse_xattn,
        )
        fine_expert = _load_action_dit_flexible(
            action_dit_config=fine_cfg,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
            cross_attention_override=fine_xattn,
        )

        model = cls(
            video_expert=video_expert,
            action_expert=coarse_expert,
            fine_expert=fine_expert,
            mot=MoT({"video": video_expert, "action": coarse_expert}),
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(components.text_dim),
            state_dim=state_dim,
            state_position=state_position,
            projector_hidden_dim=projector_hidden_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            specflow_config=sf_raw,
            **model_init_kwargs,
        )
        model.backbone_name = cfg["name"]
        model.train_video_scheduler, model.infer_video_scheduler = build_video_schedulers(
            family=components.dit.scheduler_family,
            config=cfg.get("video_scheduler"),
            num_train_timesteps=video_num_train_timesteps,
            train_shift=video_train_shift,
            infer_shift=video_infer_shift,
        )
        model.train_scheduler = model.train_video_scheduler
        model.infer_scheduler = model.infer_video_scheduler
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": action_dit_pretrained_path,
        }
        return model

    # ------------------------------------------------------------------
    # Expert-generic pre_dit & KV-cache forward (reuses MoT block primitives)
    # ------------------------------------------------------------------
    def _build_expert_pre_from_embeds(
        self,
        expert: ActionDiT,
        tokens: torch.Tensor,
        timestep: torch.Tensor,
        freqs: torch.Tensor,
        context: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
        *,
        context_is_projected: bool = False,
        cross_kv_cache: Optional[tuple[tuple[torch.Tensor, torch.Tensor], ...]] = None,
        state: Optional[torch.Tensor] = None,
        state_use_identity_rope: bool = False,
    ) -> dict[str, Any]:
        """Prepare pre_state for either ``coarse_expert`` or ``fine_expert``."""
        batch_size, action_len, _ = tokens.shape
        t = expert.time_embedding(expert._time_features(timestep, expert.freq_dim))
        t_mod = expert.time_projection(t).unflatten(1, (6, expert.hidden_dim)).unsqueeze(1)

        if expert.cross_attention and context is not None:
            context_emb = (
                context if context_is_projected else expert.project_context(context)
            )
            context_attn_mask = prepare_key_padding_mask(context_mask)
        else:
            context_emb = None
            context_attn_mask = None
            cross_kv_cache = None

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

    def _forward_fine_expert_with_prefix_cache(
        self,
        *,
        tokens: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
        context_payload: Optional[dict[str, Any]],
        prefix_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: StructuredAttentionMask,
        prefix_seq_len: int,
        return_kv_cache: bool = False,
    ):
        """Run ``self.fine_expert`` attending to cached prefix KV (V0 or [V0, KV_2]) across all layers."""
        expert = self.fine_expert
        mot = self.mot
        if len(prefix_kv_cache) != mot.num_layers:
            raise ValueError(
                f"Expected {mot.num_layers} prefix KV layers, got {len(prefix_kv_cache)}."
            )
        seq_len = int(tokens.shape[1])
        total_len = prefix_seq_len + seq_len
        if attention_mask.ndim != 2 or tuple(attention_mask.shape) != (total_len, total_len):
            raise ValueError(
                f"`attention_mask` must be [{total_len}, {total_len}], got {tuple(attention_mask.shape)}."
            )
        fine_attention_mask = attention_mask.slice(prefix_seq_len, total_len, 0, total_len)

        x = tokens
        out_kv_cache: list[dict[str, torch.Tensor]] = []
        use_gc = bool(expert.use_gradient_checkpointing) and torch.is_grad_enabled()

        for layer_idx in range(mot.num_layers):
            k_pref = prefix_kv_cache[layer_idx]["k"]
            v_pref = prefix_kv_cache[layer_idx]["v"]
            if k_pref.shape[1] != prefix_seq_len or v_pref.shape[1] != prefix_seq_len:
                raise ValueError(
                    f"prefix_kv_cache[{layer_idx}] seq len mismatch, expected {prefix_seq_len}."
                )

            def _layer_fn(
                _x: torch.Tensor,
                _k_pref: torch.Tensor,
                _v_pref: torch.Tensor,
                _layer_index: int = layer_idx,
            ):
                block = expert.blocks[_layer_index]
                (
                    q_fine,
                    k_fine,
                    v_fine,
                    residual_x,
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                ) = mot._build_expert_attention_io(
                    block=block,
                    x=_x,
                    freqs=freqs,
                    t_mod=t_mod,
                )
                k_cat = torch.cat([_k_pref, k_fine], dim=1)
                v_cat = torch.cat([_v_pref, v_fine], dim=1)
                mixed = mot._mixed_attention(
                    q_cat=q_fine,
                    k_cat=k_cat,
                    v_cat=v_cat,
                    attention_mask=fine_attention_mask,
                )
                out_x = mot._apply_post_block(
                    block=block,
                    residual_x=residual_x,
                    gate_msa=gate_msa,
                    shift_mlp=shift_mlp,
                    scale_mlp=scale_mlp,
                    gate_mlp=gate_mlp,
                    mixed_slice=mixed,
                    context_payload=mot._context_for_layer(context_payload, _layer_index),
                )
                if return_kv_cache:
                    return out_x, k_fine, v_fine
                return out_x

            if use_gc:
                layer_out = torch.utils.checkpoint.checkpoint(
                    _layer_fn, x, k_pref, v_pref, use_reentrant=False
                )
            else:
                layer_out = _layer_fn(x, k_pref, v_pref)

            if return_kv_cache:
                x, k_f, v_f = layer_out
                out_kv_cache.append({"k": k_f, "v": v_f})
            else:
                x = layer_out

        if return_kv_cache:
            return x, out_kv_cache
        return x

    # ------------------------------------------------------------------
    # Bridge inside `coarse_expert` (emits KV_2 just like video_expert emits V0_kv)
    # & Stage 2 inside `fine_expert` (pure time-domain controller attending to [V0_kv, KV_2])
    # ------------------------------------------------------------------
    def encode_coarse_kv(
        self,
        f_c_cond_norm: torch.Tensor,
        video_kv_stage2: list[dict[str, torch.Tensor]],
        video_seq_len_stage2: int,
        context: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
        *,
        action_context: Optional[torch.Tensor] = None,
        action_cross_kv_cache: Optional[tuple[tuple[torch.Tensor, torch.Tensor], ...]] = None,
    ) -> list[dict[str, torch.Tensor]]:
        """Bridge (run ONCE at t_clean=0.0): encode clean ``f_c`` via ``coarse_expert`` -> ``KV_2``.

        Mirrors how ``video_expert`` encodes ``V0`` at ``t=0`` -> ``V0_kv``: ``coarse_expert``
        exclusively owns DCT frequency tokens and emits ``KV_2`` in the shared MoT attention
        space so ``fine_expert`` cross-attends to ``[V0_kv, KV_2]`` symmetrically.
        """
        B = f_c_cond_norm.shape[0]
        m = self.specflow_cfg.num_low_freq
        device, dtype = f_c_cond_norm.device, f_c_cond_norm.dtype

        x_cond = (
            self.specflow.coarse_in(f_c_cond_norm)
            + self.specflow.coarse_pos.to(dtype=dtype)
        )
        t_clean = torch.zeros(B, device=device, dtype=dtype)
        freqs_coarse = self._identity_rope_freqs(m, device)

        coarse_pre = self._build_expert_pre_from_embeds(
            expert=self.coarse_expert,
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
            action_context_payload=(
                {
                    "context": coarse_pre["context"],
                    "mask": coarse_pre["context_mask"],
                    "kv_cache": coarse_pre["cross_kv_cache"],
                }
                if coarse_pre["context"] is not None
                else None
            ),
            video_kv_cache=video_kv_stage2,
            attention_mask=bridge_mask,
            video_seq_len=video_seq_len_stage2,
            return_action_kv_cache=True,
        )
        return coarse_kv_cache

    def _forward_stage2_fine(
        self,
        delta_f_t: torch.Tensor,
        timestep_fine: torch.Tensor,
        a_lp_cond: torch.Tensor,
        prefix_kv: list[dict[str, torch.Tensor]],
        prefix_len: int,
        context: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
        *,
        action_context: Optional[torch.Tensor] = None,
        action_cross_kv_cache: Optional[tuple[tuple[torch.Tensor, torch.Tensor], ...]] = None,
        state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Stage 2 velocity prediction on H residual tokens inside independent ``fine_expert``."""
        H = self.specflow_cfg.horizon
        device, dtype = delta_f_t.device, delta_f_t.dtype
        fine_input = torch.cat([delta_f_t, a_lp_cond.to(dtype=dtype)], dim=-1)
        x_fine = self.specflow.fine_in(fine_input) + self.specflow.fine_pos.to(dtype=dtype)
        freqs_fine = self.fine_expert.freqs[:H].view(H, 1, -1).to(device=device)

        fine_pre = self._build_expert_pre_from_embeds(
            expert=self.fine_expert,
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
        fine_out_tokens = self._forward_fine_expert_with_prefix_cache(
            tokens=fine_pre["tokens"],
            freqs=fine_pre["freqs"],
            t_mod=fine_pre["t_mod"],
            context_payload=(
                {
                    "context": fine_pre["context"],
                    "mask": fine_pre["context_mask"],
                    "kv_cache": fine_pre["cross_kv_cache"],
                }
                if fine_pre["context"] is not None
                else None
            ),
            prefix_kv_cache=prefix_kv,
            attention_mask=fine_mask,
            prefix_seq_len=prefix_len,
            return_kv_cache=False,
        )
        return self.specflow.fine_out(fine_out_tokens[:, :H])

    # ------------------------------------------------------------------
    # Training loss (inherits `forward(sample, global_step=None)` from base)
    # ------------------------------------------------------------------
    def _training_loss_from_inputs(
        self,
        inputs: dict[str, Any],
        global_step: int = 0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """3-Expert training loss with 7D GripIn explicit gripper weighting on both stages."""
        cfg = self.specflow_cfg
        ecfg = self.three_expert_cfg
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
                f"Expected action shape [B, {cfg.horizon}, {cfg.action_dim}], got {tuple(action.shape)}."
            )

        # 1. Deterministic 7D spectral decomposition
        f_c_gt, _, _ = self.specflow.decomposer.decompose(action)
        f_c_gt_norm = self.specflow.decomposer.norm_coarse(f_c_gt).to(dtype=action.dtype)

        # 2. Sample Video + Stage 1 Coarse Flow Matching noise & timesteps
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

        # 3. Stage 1: Video Expert + Coarse Expert joint MoT forward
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
        coarse_pre = self._build_expert_pre_from_embeds(
            expert=self.coarse_expert,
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
                "action": (
                    {
                        "context": coarse_pre["context"],
                        "mask": coarse_pre["context_mask"],
                    }
                    if coarse_pre["context"] is not None
                    else None
                ),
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
            if orig_dim in ecfg.grip_loss_idx:
                coarse_dim_w[pos] = float(ecfg.coarse_grip_loss_weight)
        coarse_loss_per_sample = (
            F.mse_loss(pred_coarse.float(), target_coarse.float(), reduction="none")
            * coarse_dim_w
        ).mean(dim=(1, 2))
        coarse_weight = self.train_action_scheduler.training_weight(timestep_coarse).to(
            coarse_loss_per_sample.device, dtype=coarse_loss_per_sample.dtype
        )
        loss_coarse = (coarse_loss_per_sample * coarse_weight).mean()

        # 4. Gentle stochastic mixture for Stage 2 coarse condition + self-consistent residual target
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

        # 5. Stage 2 video KV (V0-only in asymmetric_hard) + Bridge inside `fine_expert`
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

        # 6. Stage 2 Fine Residual Flow Matching inside `fine_expert`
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

        # Explicit gripper loss weighting (works even when decomposer.grip_idx == [])
        dim_w = torch.ones(cfg.action_dim, device=pred_fine.device, dtype=torch.float32)
        for g_idx in ecfg.grip_loss_idx:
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
        }
        for sid, sname in ((0, "tf"), (1, "pert"), (2, "pred")):
            mask_s = strategy_id == sid
            if mask_s.any():
                loss_dict[f"loss_fine_{sname}"] = weighted_fine_per_sample[mask_s].mean().detach()
        if self.specflow.vp_gate_logit is not None:
            loss_dict["specflow_vp_gate"] = torch.sigmoid(self.specflow.vp_gate_logit).detach()

        return loss_total, loss_dict

    # ------------------------------------------------------------------
    # Inference: precompute cross-attention projections/KVs per expert ONCE
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _prepare_fine_inference_cross_attention(self, context: torch.Tensor):
        if not self.fine_expert.cross_attention:
            return None, None
        fine_context = self.fine_expert.project_context(context)
        fine_cross_kv = None
        if getattr(self, "inference_cross_kv_reuse", False) and hasattr(
            self.fine_expert, "prepare_cross_attention_kv"
        ):
            fine_cross_kv = self.fine_expert.prepare_cross_attention_kv(fine_context)
        return fine_context, fine_cross_kv

    @torch.no_grad()
    def sample_stage2_given_coarse(
        self,
        f_c_norm: torch.Tensor,
        video_kv_stage2: list[dict[str, torch.Tensor]],
        video_seq_len_stage2: int,
        context: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
        *,
        coarse_context: Optional[torch.Tensor] = None,
        coarse_cross_kv_cache: Optional[tuple[tuple[torch.Tensor, torch.Tensor], ...]] = None,
        action_context: Optional[torch.Tensor] = None,
        action_cross_kv_cache: Optional[tuple[tuple[torch.Tensor, torch.Tensor], ...]] = None,
        state: Optional[torch.Tensor] = None,
        num_fine_steps: Optional[int] = None,
        sigma_shift: Optional[float] = None,
        seed: Optional[Union[int, Sequence[Optional[int]]]] = None,
        rand_device: str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bridge (1x in coarse_expert -> KV_2) + Stage 2 Fine ODE (in fine_expert)."""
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
            action_context=coarse_context,
            action_cross_kv_cache=coarse_cross_kv_cache,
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

        # In `state_position: context`, appends W_p p + b to T5(l) for ALL 3 experts!
        if proprio is not None:
            context, context_mask = self._append_state_to_context(
                context=context, context_mask=context_mask, state=proprio
            )
        context_mask_attn = prepare_key_padding_mask(context_mask)

        video_context, coarse_context, video_cross_kv_cache, coarse_cross_kv_cache = (
            self._prepare_inference_cross_attention(context)
        )
        fine_context, fine_cross_kv_cache = self._prepare_fine_inference_cross_attention(context)

        # Stage 1: Joint Video Expert + Coarse Expert ODE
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
                context_mask=context_mask_attn,
                fuse_vae_embedding_in_latents=fuse_flag,
                video_context=video_context,
                action_context=coarse_context,
                video_cross_kv_cache=video_cross_kv_cache,
                action_cross_kv_cache=coarse_cross_kv_cache,
                state=proprio,
                return_video_kv_cache=is_last_step,
            )
            if is_last_step:
                stage1_video_kv = kv_cache

            latents_video = self.infer_video_scheduler.step(pred_vid, sd_v, latents_video)
            latents_coarse = self.infer_action_scheduler.step(pred_c, sd_c, latents_coarse)
            latents_video[:, :, 0:1] = first_frame_latents.clone()

        # Stage 2 video KV (V0-only in asymmetric_hard -> zero extra video compute!)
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

        # Bridge (1x via `coarse_expert` -> KV_2) + Stage 2 Fine ODE (via `fine_expert` attending to [V0_kv, KV_2])
        action_pred, _ = self.sample_stage2_given_coarse(
            f_c_norm=latents_coarse,
            video_kv_stage2=video_kv_stage2,
            video_seq_len_stage2=video_seq_len_stage2,
            context=context,
            context_mask=context_mask_attn,
            coarse_context=coarse_context,
            coarse_cross_kv_cache=coarse_cross_kv_cache,
            action_context=fine_context,
            action_cross_kv_cache=fine_cross_kv_cache,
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

    # ------------------------------------------------------------------
    # Single-write checkpoint save / load (includes fine_expert + specflow)
    # ------------------------------------------------------------------
    def save_checkpoint(self, path, optimizer=None, step=None):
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
        payload["fine_expert"] = self.fine_expert.state_dict()
        payload["specflow"] = self.specflow.state_dict()
        payload["specflow_config"] = asdict(self.specflow_cfg)
        payload["specflow_3expert_config"] = asdict(self.three_expert_cfg)
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None, merge_lora: bool = False):
        payload = super().load_checkpoint(path, optimizer=optimizer, merge_lora=merge_lora)
        if "fine_expert" in payload:
            self.fine_expert.load_state_dict(payload["fine_expert"], strict=True)
        else:
            logger.warning(
                "Checkpoint %s has no `fine_expert` state_dict; keeping current fine_expert weights.",
                path,
            )
        return payload
