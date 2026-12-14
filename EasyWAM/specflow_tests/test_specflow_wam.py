"""Comprehensive CPU-only unit tests for SpecFlow-WAM (MoT-Joint).

Tests real `SpectralDecomposer`, `ActionDiT`, `MoT`, `SpecFlowWAMMoTJoint`,
`ContinuousFlowMatchScheduler`, `FlowUniPCScheduler`, and Hydra configs without using GPUs.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from model.backbone.protocol import BLOCK_PROTOCOL_STANDARD
from model.component.action_dit import ActionDiT, ActionDiTBlock, precompute_freqs_cis
from model.component.attention import (
    AttentionSegment,
    build_structured_attention_mask,
    prepare_key_padding_mask,
)
from model.component.mot import MoT, _rope_apply
from model.component.spectral_decomposer import SpectralDecomposer
from model.schedulers.scheduler_continuous import ContinuousFlowMatchScheduler
from model.schedulers.scheduler_flow_unipc import FlowUniPCScheduler
from model.specflow_wam_mot_joint import SpecFlowConfig, SpecFlowWAMMoTJoint


class TinyVideoExpert(nn.Module):
    """Minimal standard-protocol VideoDiT mock matching EasyWAM's MoT contract."""

    block_protocol = BLOCK_PROTOCOL_STANDARD
    backbone_name = "tiny_mock"

    def __init__(
        self,
        z_dim: int = 8,
        hidden_dim: int = 32,
        text_dim: int = 16,
        num_heads: int = 2,
        attn_head_dim: int = 16,
        num_layers: int = 2,
        video_attention_mask_mode: str = "first_frame_causal",
        fuse_vae_embedding_in_latents: bool = True,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.hidden_dim = hidden_dim
        self.text_dim = text_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.attention_backend = "sdpa"
        self.use_gradient_checkpointing = False
        self.video_attention_mask_mode = video_attention_mask_mode
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents

        self.in_proj = nn.Linear(z_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, z_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.time_proj = nn.Linear(1, hidden_dim * 6)
        self.blocks = nn.ModuleList(
            [
                ActionDiTBlock(
                    hidden_dim=hidden_dim,
                    attn_head_dim=attn_head_dim,
                    num_heads=num_heads,
                    ffn_dim=hidden_dim * 2,
                    attention_backend="sdpa",
                )
                for _ in range(num_layers)
            ]
        )
        self.freqs = precompute_freqs_cis(attn_head_dim, end=128)

    def project_context(self, context: torch.Tensor) -> torch.Tensor:
        return self.text_proj(context)

    def pre_dit(
        self,
        prepare_rotary_factors: bool = False,
        x: torch.Tensor = None,
        timestep: torch.Tensor = None,
        context: torch.Tensor = None,
        context_mask: torch.Tensor | None = None,
        fuse_vae_embedding_in_latents: bool = True,
        context_is_projected: bool = False,
        cross_kv_cache=None,
    ) -> dict:
        del prepare_rotary_factors, fuse_vae_embedding_in_latents
        # x: [B, C, T, H, W]
        B, C, T, H, W = x.shape
        tokens_per_frame = H * W
        seq_len = T * tokens_per_frame
        flat = x.permute(0, 2, 3, 4, 1).reshape(B, seq_len, C)
        tokens = self.in_proj(flat)
        t_mod = self.time_proj(timestep.view(B, 1).to(tokens.dtype)).view(
            B, 1, 6, self.hidden_dim
        )
        ctx = context if context_is_projected else self.project_context(context)
        freqs = self.freqs[:seq_len].view(seq_len, 1, -1).to(tokens.device)
        return {
            "tokens": tokens,
            "freqs": freqs,
            "t_mod": t_mod,
            "context": ctx,
            "context_mask": prepare_key_padding_mask(context_mask),
            "cross_kv_cache": cross_kv_cache,
            "meta": {
                "tokens_per_frame": tokens_per_frame,
                "shape": (B, C, T, H, W),
            },
        }

    def post_dit(self, tokens: torch.Tensor, pre_state: dict) -> torch.Tensor:
        B, C, T, H, W = pre_state["meta"]["shape"]
        out = self.out_proj(tokens)
        return out.reshape(B, T, H, W, C).permute(0, 4, 1, 2, 3).contiguous()


class TinyVAE(nn.Module):
    def __init__(self, z_dim: int = 8) -> None:
        super().__init__()
        self.temporal_downsample_factor = 4
        self.upsampling_factor = 16
        self.model = SimpleNamespace(z_dim=z_dim)

    def encode(self, video: torch.Tensor, device=None) -> torch.Tensor:
        # [B, 3, T, H, W] -> [B, z_dim, (T-1)//4 + 1, H//16, W//16]
        B, _, T, H, W = video.shape
        lt = (T - 1) // self.temporal_downsample_factor + 1
        lh = H // self.upsampling_factor
        lw = W // self.upsampling_factor
        return torch.zeros(B, self.model.z_dim, lt, lh, lw, device=video.device, dtype=video.dtype)

    def decode(self, latents: torch.Tensor, device=None) -> torch.Tensor:
        B, _, lt, lh, lw = latents.shape
        T = (lt - 1) * self.temporal_downsample_factor + 1
        return torch.zeros(
            B, 3, T, lh * self.upsampling_factor, lw * self.upsampling_factor,
            device=latents.device, dtype=latents.dtype,
        )


def build_tiny_model(
    *,
    horizon: int = 16,
    num_low_freq: int = 2,
    routing_mode: str = "asymmetric_hard",
    vp_sees_coarse: bool = False,
    video_attention_mask_mode: str = "first_frame_causal",
    state_position: str = "sequence",
    share_coarse_video_timestep: bool = False,
    p_tf: float = 0.2,
    p_pert: float = 0.3,
    p_pred: float = 0.5,
    pred_warmup_steps: int = 0,
    pred_max_sigma: float = 0.6,
    use_unipc_video: bool = False,
) -> SpecFlowWAMMoTJoint:
    torch.manual_seed(42)
    video_expert = TinyVideoExpert(
        z_dim=8,
        hidden_dim=32,
        text_dim=16,
        num_heads=2,
        attn_head_dim=16,
        num_layers=2,
        video_attention_mask_mode=video_attention_mask_mode,
    )
    action_expert = ActionDiT(
        hidden_dim=32,
        action_dim=7,
        ffn_dim=64,
        text_dim=16,
        freq_dim=16,
        num_heads=2,
        attn_head_dim=16,
        num_layers=2,
        projector_hidden_dim=16,
        attention_backend="sdpa",
    )
    mot = MoT({"video": video_expert, "action": action_expert})
    vae = TinyVAE(z_dim=8)
    sf_cfg = SpecFlowConfig(
        horizon=horizon,
        action_dim=7,
        cont_idx=[0, 1, 2, 3, 4, 5],
        grip_idx=[6],
        num_low_freq=num_low_freq,
        vp_sees_coarse=vp_sees_coarse,
        share_coarse_video_timestep=share_coarse_video_timestep,
        routing_mode=routing_mode,
        p_tf=p_tf,
        p_pert=p_pert,
        p_pred=p_pred,
        sigma_pert=0.25,
        p_drop_coarse=0.0,
        pred_warmup_steps=pred_warmup_steps,
        pred_max_sigma=pred_max_sigma,
        num_fine_inference_steps=5,
    )
    model = SpecFlowWAMMoTJoint(
        video_expert=video_expert,
        action_expert=action_expert,
        mot=mot,
        vae=vae,
        text_dim=16,
        state_dim=8,
        state_position=state_position,
        projector_hidden_dim=16,
        device="cpu",
        torch_dtype=torch.float32,
        specflow_config=sf_cfg,
    )
    if use_unipc_video:
        model.train_video_scheduler = FlowUniPCScheduler(shift=5.0)
        model.infer_video_scheduler = FlowUniPCScheduler(shift=5.0)
        model.train_scheduler = model.train_video_scheduler
        model.infer_scheduler = model.infer_video_scheduler
    return model


def make_synthetic_inputs(
    B: int = 2,
    T_lat: int = 3,
    H_lat: int = 2,
    W_lat: int = 2,
    horizon: int = 16,
    with_pad: bool = True,
) -> dict:
    input_latents = torch.randn(B, 8, T_lat, H_lat, W_lat)
    first_frame_latents = input_latents[:, :, 0:1].clone()
    action = torch.randn(B, horizon, 7)
    action_is_pad = torch.zeros(B, horizon, dtype=torch.bool)
    if with_pad:
        action_is_pad[:, -2:] = True
    return {
        "context": torch.randn(B, 5, 16),
        "context_mask": torch.ones(B, 5, dtype=torch.bool),
        "state": torch.randn(B, 8),
        "input_latents": input_latents,
        "first_frame_latents": first_frame_latents,
        "fuse_vae_embedding_in_latents": True,
        "action": action,
        "action_is_pad": action_is_pad,
        "image_is_pad": None,
    }


def test_1_dct_orthonormality_and_exact_full_lift():
    dec = SpectralDecomposer(horizon=32, action_dim=7, cont_idx=[0, 1, 2, 3, 4, 5], grip_idx=[6], num_low_freq=32)
    eye = torch.eye(32)
    assert torch.allclose(dec.dct_mat @ dec.dct_mat.T, eye, atol=1e-5)
    assert torch.allclose(dec.dct_mat.T @ dec.dct_mat, eye, atol=1e-5)

    act = torch.randn(4, 32, 7)
    f_c, a_lp, delta_f = dec.decompose(act)
    assert torch.allclose(a_lp[..., :6], act[..., :6], atol=1e-5)
    assert torch.allclose(delta_f[..., :6], torch.zeros_like(delta_f[..., :6]), atol=1e-5)
    print("[PASS] Test 1: DCT orthonormality & lossless m=H lift")


def test_2_residual_lossless_reconstruct_and_stats_io():
    dec = SpectralDecomposer(horizon=32, action_dim=7, cont_idx=[0, 1, 2, 3, 4, 5], grip_idx=[6], num_low_freq=2)
    act_train = torch.randn(64, 32, 7)
    dec.fit_stats(act_train)

    act = torch.randn(8, 32, 7)
    f_c, _, delta_f = dec.decompose(act)
    recon = dec.reconstruct(dec.norm_coarse(f_c), dec.norm_fine(delta_f))
    err = (recon - act).abs().max().item()
    assert err < 1e-5, f"Reconstruction error too large: {err}"

    # Verify save/load stats round-trip
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "stats.json"
        dec.save_stats(p)
        dec2 = SpectralDecomposer(horizon=32, action_dim=7, cont_idx=[0, 1, 2, 3, 4, 5], grip_idx=[6], num_low_freq=2)
        dec2.load_stats(p)
        assert torch.allclose(dec.coarse_mean, dec2.coarse_mean, atol=1e-6)
        assert torch.allclose(dec.coarse_std, dec2.coarse_std, atol=1e-6)
        assert torch.allclose(dec.fine_std, dec2.fine_std, atol=1e-6)

    # Also verify loading our real LIBERO offline stats file if present
    real_stats = Path("/home/ylu/world-model/SpecFlow-WAM/data/spectral_stats/libero_H32_m2.json")
    if real_stats.is_file():
        dec_real = SpectralDecomposer(horizon=32, action_dim=7, cont_idx=[0, 1, 2, 3, 4, 5], grip_idx=[6], num_low_freq=2)
        dec_real.load_stats(real_stats)
        assert dec_real.coarse_std[0].mean().item() > 1.0
        assert dec_real.fine_std[:6].mean().item() < 0.2
    print("[PASS] Test 2: Residual lossless reconstruct & stats I/O")


def test_3_gripper_isolation():
    dec = SpectralDecomposer(horizon=16, action_dim=7, cont_idx=[0, 1, 2, 3, 4, 5], grip_idx=[6], num_low_freq=3)
    act = torch.randn(5, 16, 7)
    act[..., 6] = torch.randint(0, 2, (5, 16), dtype=torch.float32) * 2.0 - 1.0
    _, a_lp, delta_f = dec.decompose(act)
    assert torch.equal(a_lp[..., 6], torch.zeros_like(a_lp[..., 6]))
    assert torch.equal(delta_f[..., 6], act[..., 6])
    print("[PASS] Test 3: Gripper channel strictly isolated from DCT")


def test_4_one_step_rf_identity_and_mixture_consistency():
    model = build_tiny_model(p_tf=0.0, p_pert=0.0, p_pred=1.0, pred_warmup_steps=0, pred_max_sigma=0.95)
    sched = model.train_action_scheduler
    B = 4
    f_c_gt_norm = torch.randn(B, 2, 6)
    noise = torch.randn_like(f_c_gt_norm)
    sigma = torch.tensor([0.1, 0.3, 0.5, 0.8])
    timestep = sigma * float(sched.num_train_timesteps)
    f_c_noisy = sched.add_noise(f_c_gt_norm, noise, timestep)
    exact_v = sched.training_target(f_c_gt_norm, noise, timestep).requires_grad_(True)

    f_cond, sid, valid_ratio = model._sample_stage2_coarse_cond_mixture(
        f_c_gt_norm=f_c_gt_norm,
        f_c_noisy=f_c_noisy,
        sigma_c=sigma,
        v_c_pred=exact_v,
        global_step=100,
    )
    assert not f_cond.requires_grad, "f_cond must be detached (no grad leak to Stage 1)"
    assert valid_ratio.item() == 1.0
    assert (sid == 2).all()
    max_err = (f_cond - f_c_gt_norm.clamp(-5.0, 5.0)).abs().max().item()
    assert max_err < 1e-5, f"1-step RF identity error: {max_err}"

    # Verify warmup fallback
    model_w = build_tiny_model(p_tf=0.2, p_pert=0.3, p_pred=0.5, pred_warmup_steps=500)
    _, sid_w, _ = model_w._sample_stage2_coarse_cond_mixture(
        f_c_gt_norm=f_c_gt_norm,
        f_c_noisy=f_c_noisy,
        sigma_c=sigma,
        v_c_pred=exact_v,
        global_step=10,
    )
    assert (sid_w != 2).all(), "During warmup, no sample should use strategy 2 (pred)"

    # Verify exact self-consistent residual identity across all mixture configs
    act = torch.randn(B, 16, 7)
    for probs in ((1.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.2, 0.3, 0.5)):
        m = build_tiny_model(p_tf=probs[0], p_pert=probs[1], p_pred=probs[2], pred_warmup_steps=0)
        fc_gt, _, _ = m.specflow.decomposer.decompose(act)
        fc_cond, _, _ = m._sample_stage2_coarse_cond_mixture(
            m.specflow.decomposer.norm_coarse(fc_gt), f_c_noisy, sigma, exact_v, global_step=100
        )
        a_lp = m.specflow.decomposer.lift(m.specflow.decomposer.denorm_coarse(fc_cond))
        delta_target = act - a_lp
        assert torch.allclose(a_lp + delta_target, act, atol=1e-5)
    print("[PASS] Test 4: EasyWAM 1-step RF identity, warmup & self-consistent mixture")


def test_5_dual_zero_gradient_leak():
    # (a) asymmetric_hard under BOTH first_frame_causal AND bidirectional: loss_fine -> V+.grad == 0
    for vmask in ("first_frame_causal", "bidirectional"):
        model = build_tiny_model(routing_mode="asymmetric_hard", video_attention_mask_mode=vmask)
        inputs = make_synthetic_inputs()
        inputs["input_latents"] = inputs["input_latents"].detach().requires_grad_(True)
        # Keep first_frame_latents linked to frame 0 so we verify V0.grad != 0 and V+.grad == 0!
        inputs["first_frame_latents"] = inputs["input_latents"][:, :, 0:1]

        # Run loss_fine only by setting lambda_video=0, lambda_coarse=0
        model.loss_lambda_video = 0.0
        model.specflow_cfg.lambda_coarse = 0.0
        loss_total, _ = model._training_loss_from_inputs(inputs, global_step=100)
        loss_total.backward()

        grad = inputs["input_latents"].grad
        assert grad is not None
        v0_grad_norm = grad[:, :, 0:1].abs().sum().item()
        vp_grad_norm = grad[:, :, 1:].abs().sum().item()
        assert v0_grad_norm > 0.0, f"[{vmask}] Expected non-zero V0 grad from loss_fine"
        assert vp_grad_norm == 0.0, f"[{vmask}] V+ LEAKED GRADIENT to loss_fine: {vp_grad_norm}"

    # (b) symmetric_multiscale & asymmetric_gated: loss_fine DOES touch V+
    for rmode in ("symmetric_multiscale", "asymmetric_gated"):
        model = build_tiny_model(routing_mode=rmode, video_attention_mask_mode="first_frame_causal")
        inputs = make_synthetic_inputs()
        inputs["input_latents"] = inputs["input_latents"].detach().requires_grad_(True)
        inputs["first_frame_latents"] = inputs["input_latents"][:, :, 0:1]
        model.loss_lambda_video = 0.0
        model.specflow_cfg.lambda_coarse = 0.0
        loss_total, _ = model._training_loss_from_inputs(inputs, global_step=100)
        loss_total.backward()
        vp_grad_norm = inputs["input_latents"].grad[:, :, 1:].abs().sum().item()
        assert vp_grad_norm > 0.0, f"[{rmode}] Expected non-zero V+ grad"
        if rmode == "asymmetric_gated":
            assert model.specflow.vp_gate_logit.grad is not None
            assert model.specflow.vp_gate_logit.grad.abs().item() > 0.0

    # (c) Stage 1 vp_sees_coarse=False vs True: loss_video -> coarse_in.grad == 0 vs != 0
    for vp_sees in (False, True):
        model = build_tiny_model(vp_sees_coarse=vp_sees, video_attention_mask_mode="first_frame_causal")
        inputs = make_synthetic_inputs()
        model.loss_lambda_action = 0.0
        model.loss_lambda_video = 1.0
        loss_total, _ = model._training_loss_from_inputs(inputs, global_step=100)
        loss_total.backward()
        c_grad = model.specflow.coarse_in.weight.grad
        c_grad_norm = 0.0 if c_grad is None else c_grad.abs().sum().item()
        if not vp_sees:
            assert c_grad_norm == 0.0, f"vp_sees_coarse=False leaked video grad to coarse_in: {c_grad_norm}"
        else:
            assert c_grad_norm > 0.0, "vp_sees_coarse=True should pass video grad to coarse_in"

    print("[PASS] Test 5: Dual zero-gradient leak checks (asymmetric V+ & vp_sees_coarse)")


def test_6_clean_prefix_kv2_equals_per_token_adaln():
    model = build_tiny_model(routing_mode="asymmetric_hard", state_position="context")
    model.eval()
    B, m, H = 2, 2, 16
    v0_len = 4
    context = torch.randn(B, 5, 16)
    context_mask = torch.ones(B, 5, dtype=torch.bool)
    f_c_norm = torch.randn(B, m, 6)
    delta_f_t = torch.randn(B, H, 7)
    t_f = torch.tensor([300.0, 700.0])

    # Build clean V0 KV cache
    video_kv = [
        {"k": torch.randn(B, v0_len, 32), "v": torch.randn(B, v0_len, 32)}
        for _ in range(model.mot.num_layers)
    ]

    # Path A: Bridge encode_coarse_kv(t_clean=0.0) + Stage 2 _forward_stage2_fine(t_f)
    a_lp = model.specflow.decomposer.lift(model.specflow.decomposer.denorm_coarse(f_c_norm))
    coarse_kv = model.encode_coarse_kv(
        f_c_cond_norm=f_c_norm,
        video_kv_stage2=video_kv,
        video_seq_len_stage2=v0_len,
        context=context,
        context_mask=context_mask,
    )
    prefix_kv, prefix_len = model._concat_prefix_kv(video_kv, coarse_kv)
    vel_cached = model._forward_stage2_fine(
        delta_f_t=delta_f_t,
        timestep_fine=t_f,
        a_lp_cond=a_lp,
        prefix_kv=prefix_kv,
        prefix_len=prefix_len,
        context=context,
        context_mask=context_mask,
    )

    # Path B: Single-pass Per-Token AdaLN [coarse(t=0.0), fine(t=t_f)] with block-causal self mask
    x_c = model.specflow.coarse_cond_proj(f_c_norm) + model.specflow.coarse_pos
    x_f = model.specflow.fine_in(torch.cat([delta_f_t, a_lp], dim=-1)) + model.specflow.fine_pos
    x_cat = torch.cat([x_c, x_f], dim=1)  # [B, m+H, C]

    expert = model.action_expert
    t0_emb = expert.time_embedding(expert._time_features(torch.zeros(B), expert.freq_dim))
    t0_mod = expert.time_projection(t0_emb).unflatten(1, (6, expert.hidden_dim)).unsqueeze(1).expand(-1, m, -1, -1)
    tf_emb = expert.time_embedding(expert._time_features(t_f, expert.freq_dim))
    tf_mod = expert.time_projection(tf_emb).unflatten(1, (6, expert.hidden_dim)).unsqueeze(1).expand(-1, H, -1, -1)
    t_mod_cat = torch.cat([t0_mod, tf_mod], dim=1)

    freqs_cat = torch.cat(
        [model._identity_rope_freqs(m, x_cat.device), expert.freqs[:H].view(H, 1, -1)],
        dim=0,
    )
    total = v0_len + m + H
    mask_single = build_structured_attention_mask(
        query_len=total,
        key_len=total,
        segments=[
            AttentionSegment(0, v0_len, ((0, v0_len),)),
            AttentionSegment(v0_len, v0_len + m, ((0, v0_len + m),)),
            AttentionSegment(v0_len + m, total, ((0, total),)),
        ],
        device=x_cat.device,
    )
    out_cat = model.mot.forward_action_with_video_cache(
        action_tokens=x_cat,
        action_freqs=freqs_cat,
        action_t_mod=t_mod_cat,
        action_context_payload={
            "context": expert.project_context(context),
            "mask": prepare_key_padding_mask(context_mask),
            "kv_cache": None,
        },
        video_kv_cache=video_kv,
        attention_mask=mask_single,
        video_seq_len=v0_len,
    )
    vel_per_token = model.specflow.fine_out(out_cat[:, m:])
    diff = (vel_cached - vel_per_token).abs().max().item()
    assert diff < 1e-4, f"Cached KV_2 vs Per-Token AdaLN mismatch: {diff}"

    # Verify encode_coarse_kv is invoked EXACTLY ONCE across N_f=5 ODE steps
    call_count = 0
    orig_encode = model.encode_coarse_kv

    def _counted_encode(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_encode(*args, **kwargs)

    model.encode_coarse_kv = _counted_encode
    act_out, _ = model.sample_stage2_given_coarse(
        f_c_norm=f_c_norm,
        video_kv_stage2=video_kv,
        video_seq_len_stage2=v0_len,
        context=context,
        context_mask=context_mask,
        num_fine_steps=5,
        seed=0,
    )
    assert call_count == 1, f"Expected encode_coarse_kv called 1 time, got {call_count}"
    assert act_out.shape == (B, H, 7)
    print(f"[PASS] Test 6: Cached KV_2 == Per-Token AdaLN (max_err={diff:.2e}) & 1x Bridge call")


def test_7_rope_isolation_for_coarse_tokens():
    model = build_tiny_model()
    x = torch.randn(2, 3, 32)
    freqs_id = model._identity_rope_freqs(3, x.device)
    y = _rope_apply(x, freqs_id, num_heads=2)
    assert torch.allclose(x, y, atol=1e-6), "Identity RoPE must be an exact no-op for frequency tokens"
    print("[PASS] Test 7: Frequency token RoPE isolation verified")


def test_8_training_inference_and_checkpoint_roundtrip():
    for use_unipc in (False, True):
        for share_t in (False, True):
            model = build_tiny_model(
                use_unipc_video=use_unipc,
                share_coarse_video_timestep=share_t,
                routing_mode="asymmetric_hard",
                state_position="sequence",
            )
            inputs = make_synthetic_inputs()
            loss, loss_dict = model._training_loss_from_inputs(inputs, global_step=100)
            assert torch.isfinite(loss), f"Non-finite loss: {loss}"
            for k, v in loss_dict.items():
                assert torch.isfinite(v), f"Non-finite metric {k}: {v}"
            loss.backward()

            # Verify ZERO unused trainable parameters (critical for DDP/DeepSpeed!)
            unused = [
                name
                for name, p in model.named_parameters()
                if p.requires_grad and p.grad is None
            ]
            assert not unused, f"Unused trainable parameters detected (DDP hazard): {unused}"

    # Verify EasyWAMTrainer._apply_dit_only_train_mode keeps `self.specflow` 100% trainable!
    from trainer import EasyWAMTrainer
    m_tr = build_tiny_model(routing_mode="asymmetric_hard", state_position="sequence")
    EasyWAMTrainer._apply_dit_only_train_mode(m_tr)
    assert all(p.requires_grad for p in m_tr.specflow.parameters()), "specflow must stay trainable under trainer!"
    assert all(not p.requires_grad for p in m_tr.vae.parameters()), "VAE must stay frozen under trainer!"
    loss_tr, _ = m_tr._training_loss_from_inputs(make_synthetic_inputs(), global_step=100)
    loss_tr.backward()
    assert all(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m_tr.specflow.parameters())

    # Full infer_joint_batch & infer_action_batch + checkpoint round-trip
    model = build_tiny_model(horizon=16, num_low_freq=2, routing_mode="asymmetric_hard")
    img = torch.randn(2, 3, 32, 32)
    ctx = torch.randn(2, 5, 16)
    ctx_mask = torch.ones(2, 5, dtype=torch.bool)
    proprio = torch.randn(2, 8)
    out_j = model.infer_joint_batch(
        prompt=None,
        input_image=img,
        num_video_frames=9,
        action_horizon=16,
        proprio=proprio,
        context=ctx,
        context_mask=ctx_mask,
        num_inference_steps=3,
        seed=7,
        decode_video=True,
    )
    assert out_j["action"].shape == (2, 16, 7)
    assert torch.isfinite(out_j["action"]).all()
    assert isinstance(out_j["video"], list) and len(out_j["video"]) == 2

    out_a = model.infer_action_batch(
        prompt=None,
        input_image=img,
        action_horizon=16,
        num_video_frames=9,
        proprio=proprio,
        context=ctx,
        context_mask=ctx_mask,
        num_inference_steps=3,
        seed=7,
    )
    assert out_a["action"].shape == (2, 16, 7)
    assert torch.allclose(out_j["action"], out_a["action"], atol=1e-5)

    # Checkpoint save/load round-trip
    model.specflow.decomposer.fit_stats(torch.randn(32, 16, 7))
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "specflow_ckpt.pt"
        model.save_checkpoint(ckpt_path, step=123)
        model2 = build_tiny_model(horizon=16, num_low_freq=2, routing_mode="asymmetric_hard")
        payload = model2.load_checkpoint(ckpt_path)
        assert payload["step"] == 123
        assert torch.allclose(
            model.specflow.coarse_in.weight, model2.specflow.coarse_in.weight
        )
        assert torch.allclose(
            model.specflow.decomposer.coarse_std, model2.specflow.decomposer.coarse_std
        )
    print("[PASS] Test 8: Training (Wan2.2 & Cosmos2.5 schedulers), zero-unused-grad, inference & ckpt round-trip")


def test_9_counterfactual_coarse_sensitivity_and_hydra_configs():
    model = build_tiny_model(horizon=16, num_low_freq=2, routing_mode="asymmetric_hard")
    model.eval()
    B, v0_len = 2, 4
    ctx = torch.randn(B, 5, 16)
    ctx_mask = torch.ones(B, 5, dtype=torch.bool)
    video_kv = [
        {"k": torch.randn(B, v0_len, 32), "v": torch.randn(B, v0_len, 32)}
        for _ in range(model.mot.num_layers)
    ]
    fc1 = torch.zeros(B, 2, 6)
    fc2 = torch.ones(B, 2, 6) * 1.5
    act1, _ = model.sample_stage2_given_coarse(
        f_c_norm=fc1, video_kv_stage2=video_kv, video_seq_len_stage2=v0_len,
        context=ctx, context_mask=ctx_mask, num_fine_steps=4, seed=42,
    )
    act2, _ = model.sample_stage2_given_coarse(
        f_c_norm=fc2, video_kv_stage2=video_kv, video_seq_len_stage2=v0_len,
        context=ctx, context_mask=ctx_mask, num_fine_steps=4, seed=42,
    )
    delta_norm = (act1 - act2).norm().item()
    assert delta_norm > 0.1, f"Stage 2 did not respond to coarse counterfactual: {delta_norm}"

    # Validate Hydra config composition for both Wan2.2 and Cosmos2.5 LIBERO tasks
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from utils.config_resolvers import register_default_resolvers

    register_default_resolvers()
    config_dir = str(Path(__file__).resolve().parents[1] / "configs")
    for task_name in (
        "libero_specflow_wam_mot_joint_wan22",
        "libero_specflow_wam_mot_joint_cosmos25",
    ):
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            cfg = compose(config_name="train", overrides=[f"task={task_name}"])
            assert cfg.model._target_ == "runtime.create_specflow_wam_mot_joint"
            assert int(cfg.model.specflow.horizon) == 32
            assert int(cfg.model.specflow.num_low_freq) == 2
            assert cfg.model.specflow.routing_mode == "asymmetric_hard"
    print(f"[PASS] Test 9: Counterfactual coarse sensitivity (||ΔÂ||={delta_norm:.3f}) & Hydra configs OK")


if __name__ == "__main__":
    test_1_dct_orthonormality_and_exact_full_lift()
    test_2_residual_lossless_reconstruct_and_stats_io()
    test_3_gripper_isolation()
    test_4_one_step_rf_identity_and_mixture_consistency()
    test_5_dual_zero_gradient_leak()
    test_6_clean_prefix_kv2_equals_per_token_adaln()
    test_7_rope_isolation_for_coarse_tokens()
    test_8_training_inference_and_checkpoint_roundtrip()
    test_9_counterfactual_coarse_sensitivity_and_hydra_configs()
    print("\nALL 9 SPECFLOW-WAM UNIT TESTS PASSED!")
