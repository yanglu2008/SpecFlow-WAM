"""Comprehensive CPU-only unit tests for SpecFlowWAMGripInTextDropBridgePropMoTJoint.

Verifies all three targeted upgrades without touching GPUs:
1. GripIn: 7-dim unified DCT-II + explicit gripper loss weighting on Stage 1 & Stage 2.
2. Asymmetric TextDrop: Video keeps 100% text, Stage-1 ActionDiT per-sample drop (0.7),
   Bridge & Stage-2 ActionDiT strict null-text (1.0) with zero NaN & zero DDP unused grads.
3. BridgeProprio: encode_coarse_kv fuses proprio across all layers and slices KV_2 back to m.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

# Ensure EasyWAM/src and EasyWAM/specflow_tests are importable
_EASYWAM_ROOT = Path(__file__).resolve().parents[1]
for _p in (_EASYWAM_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model.component.action_dit import ActionDiT
from model.component.attention import prepare_key_padding_mask
from model.component.mot import MoT
from model.schedulers.scheduler_flow_unipc import FlowUniPCScheduler
from model.specflow_wam_gripin_textdrop_bridgeprop_mot_joint import (
    SpecFlowWAMGripInTextDropBridgePropMoTJoint,
)
from test_specflow_wam import TinyVAE, TinyVideoExpert, make_synthetic_inputs


def build_tiny_variant_model(
    *,
    horizon: int = 16,
    num_low_freq: int = 2,
    routing_mode: str = "asymmetric_hard",
    video_attention_mask_mode: str = "first_frame_causal",
    state_position: str = "sequence",
    detach_v0_kv_for_stage2: bool = False,
    p_drop_text_s1_action: float = 0.7,
    p_drop_text_s2: float = 1.0,
    s1_action_use_text_at_infer: bool = False,
    s2_use_text_at_infer: bool = False,
    bridge_use_proprio: bool = True,
    grip_loss_weight: float = 1.5,
    coarse_grip_loss_weight: float = 1.5,
    use_unipc_video: bool = False,
    seed: int = 42,
) -> SpecFlowWAMGripInTextDropBridgePropMoTJoint:
    torch.manual_seed(seed)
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
    sf_cfg = {
        "horizon": horizon,
        "action_dim": 7,
        # Intentionally omit cont_idx/grip_idx to verify 7-dim default!
        "num_low_freq": num_low_freq,
        "routing_mode": routing_mode,
        "detach_v0_kv_for_stage2": detach_v0_kv_for_stage2,
        "p_tf": 0.2,
        "p_pert": 0.3,
        "p_pred": 0.5,
        "sigma_pert": 0.25,
        "pred_warmup_steps": 0,
        "pred_max_sigma": 0.6,
        "grip_loss_weight": grip_loss_weight,
        "num_fine_inference_steps": 4,
        # Variant-specific keys
        "grip_loss_idx": [6],
        "coarse_grip_loss_weight": coarse_grip_loss_weight,
        "p_drop_text_s1_action": p_drop_text_s1_action,
        "p_drop_text_s2": p_drop_text_s2,
        "s1_action_use_text_at_infer": s1_action_use_text_at_infer,
        "s2_use_text_at_infer": s2_use_text_at_infer,
        "bridge_use_proprio": bridge_use_proprio,
    }
    model = SpecFlowWAMGripInTextDropBridgePropMoTJoint(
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


def test_1_gripin_7d_dct_and_real_stats():
    model = build_tiny_variant_model(horizon=32, num_low_freq=2)
    dec = model.specflow.decomposer
    assert list(dec.cont_idx) == [0, 1, 2, 3, 4, 5, 6]
    assert list(dec.grip_idx) == []

    # Step-function binary gripper signal + continuous joints: exact identity reconstruction
    act = torch.randn(4, 32, 7)
    act[:, :16, 6] = -1.0
    act[:, 16:, 6] = 1.0
    f_c, a_lp, delta_f = dec.decompose(act)
    assert f_c.shape == (4, 2, 7)
    assert a_lp[..., 6].abs().sum().item() > 0.0, "Gripper must participate in Stage 1 low-freq A_LP"
    recon = dec.reconstruct(dec.norm_coarse(f_c), dec.norm_fine(delta_f))
    err = (recon - act).abs().max().item()
    assert err < 1e-5, f"7D identity reconstruction error too large: {err}"

    # Verify loading our real 7D LIBERO spectral stats file
    real_stats = Path("/home/ylu/world-model/SpecFlow-WAM/data/spectral_stats/libero_H32_m2_7d.json")
    assert real_stats.is_file(), f"Missing real 7D stats file: {real_stats}"
    dec.load_stats(real_stats)
    assert dec.coarse_std.shape == (2, 7)
    assert dec.fine_std.shape == (7,)
    assert dec.coarse_std[0, 6].item() > 2.0
    assert dec.fine_std[6].item() < 0.5
    print("[PASS] Test 1: GripIn 7-dim unified DCT, zero-Gibbs identity reconstruct & real 7D stats")


def test_2_explicit_gripper_loss_weighting():
    torch.manual_seed(0)
    inputs = make_synthetic_inputs(B=3, horizon=16)

    torch.manual_seed(123)
    m1 = build_tiny_variant_model(grip_loss_weight=1.0, coarse_grip_loss_weight=1.0, p_drop_text_s1_action=0.0)
    torch.manual_seed(999)
    _, d1 = m1._training_loss_from_inputs(inputs, global_step=100)

    torch.manual_seed(123)
    m2 = build_tiny_variant_model(grip_loss_weight=3.0, coarse_grip_loss_weight=3.0, p_drop_text_s1_action=0.0)
    torch.manual_seed(999)
    _, d2 = m2._training_loss_from_inputs(inputs, global_step=100)

    assert d2["loss_coarse"].item() > d1["loss_coarse"].item(), "coarse_grip_loss_weight had no effect"
    assert d2["loss_fine"].item() > d1["loss_fine"].item(), "grip_loss_weight had no effect on 7D GripIn"
    print(
        f"[PASS] Test 2: Explicit grip_loss_idx=[6] weighting active on both stages "
        f"(coarse {d1['loss_coarse']:.3f}->{d2['loss_coarse']:.3f}, fine {d1['loss_fine']:.3f}->{d2['loss_fine']:.3f})"
    )


def test_3_asymmetric_textdrop_isolation():
    # (a) Stage 2 strict text drop (p_drop_text_s2=1.0) -> ZERO grad from loss_fine to raw context
    model = build_tiny_variant_model(
        p_drop_text_s1_action=0.7,
        p_drop_text_s2=1.0,
        detach_v0_kv_for_stage2=True,
    )
    inputs = make_synthetic_inputs(B=4)
    inputs["context"] = inputs["context"].detach().requires_grad_(True)
    model.loss_lambda_video = 0.0
    model.specflow_cfg.lambda_coarse = 0.0
    loss_total, loss_dict = model._training_loss_from_inputs(inputs, global_step=100)
    assert torch.isfinite(loss_total)
    assert loss_dict["specflow_s2_text_drop_ratio"].item() == 1.0
    loss_total.backward()

    ctx_grad = inputs["context"].grad
    ctx_grad_norm = 0.0 if ctx_grad is None else ctx_grad.abs().sum().item()
    assert ctx_grad_norm == 0.0, f"Stage 2 leaked text gradient when p_drop_text_s2=1.0: {ctx_grad_norm}"
    assert model.specflow.null_action_context.grad is not None
    assert model.specflow.null_action_context.grad.abs().sum().item() > 0.0

    # (b) Video Expert ALWAYS receives 100% full text even when p_drop_text_s1_action=1.0
    model_v = build_tiny_variant_model(p_drop_text_s1_action=1.0, p_drop_text_s2=1.0)
    inputs_v = make_synthetic_inputs(B=3)
    inputs_v["context"] = inputs_v["context"].detach().requires_grad_(True)
    model_v.loss_lambda_action = 0.0
    model_v.loss_lambda_video = 1.0
    loss_v, _ = model_v._training_loss_from_inputs(inputs_v, global_step=100)
    loss_v.backward()
    assert inputs_v["context"].grad is not None
    assert inputs_v["context"].grad.abs().sum().item() > 0.0, "Video Expert must retain full text grad"

    # (c) Mixed per-sample dropout + KeyPaddingMask input safety
    model_m = build_tiny_variant_model(p_drop_text_s1_action=0.5, p_drop_text_s2=1.0)
    ctx = torch.randn(8, 5, 16)
    kpm = prepare_key_padding_mask(torch.ones(8, 5, dtype=torch.bool))
    torch.manual_seed(7)
    act_ctx, act_mask, ratio = model_m._apply_action_text_dropout(ctx, kpm, drop_prob=0.5)
    assert torch.isfinite(act_ctx).all()
    assert (act_mask.sum(dim=1) >= 1).all(), "Every sample must have >=1 valid token (NaN-safe)"
    assert 0.0 < ratio.item() < 1.0, f"Expected mixed batch drop ratio, got {ratio.item()}"
    # Also verify None context_mask works cleanly
    act_ctx2, act_mask2, _ = model_m._apply_action_text_dropout(ctx, None, drop_prob=0.5)
    assert act_ctx2.shape == ctx.shape and (act_mask2.sum(dim=1) >= 1).all()
    print("[PASS] Test 3: Asymmetric TextDrop isolation (S2 zero text grad, Video 100% text, NaN-safe mixed batch)")


def test_4_asymmetric_visual_routing_preserved():
    for vmask in ("first_frame_causal", "bidirectional"):
        model = build_tiny_variant_model(
            routing_mode="asymmetric_hard",
            video_attention_mask_mode=vmask,
        )
        inputs = make_synthetic_inputs(B=2)
        inputs["input_latents"] = inputs["input_latents"].detach().requires_grad_(True)
        inputs["first_frame_latents"] = inputs["input_latents"][:, :, 0:1]
        model.loss_lambda_video = 0.0
        model.specflow_cfg.lambda_coarse = 0.0
        loss_total, _ = model._training_loss_from_inputs(inputs, global_step=100)
        loss_total.backward()
        grad = inputs["input_latents"].grad
        assert grad[:, :, 0:1].abs().sum().item() > 0.0, f"[{vmask}] Expected non-zero V0 grad"
        assert grad[:, :, 1:].abs().sum().item() == 0.0, f"[{vmask}] V+ leaked grad to loss_fine"
    print("[PASS] Test 4: Asymmetric visual routing preserved (V0 grad > 0, V+ grad == 0)")


def test_5_bridge_proprio_length_and_sensitivity():
    B, m, v0_len = 2, 2, 4
    f_c = torch.randn(B, m, 7)
    video_kv = [
        {"k": torch.randn(B, v0_len, 32), "v": torch.randn(B, v0_len, 32)}
        for _ in range(2)
    ]

    # Enabled: bridge_use_proprio=True -> KV_2 length stays m, state grad > 0, state perturbation shifts KV_2
    model_on = build_tiny_variant_model(bridge_use_proprio=True)
    null_ctx, null_mask = model_on._build_null_action_context(B, torch.device("cpu"), torch.float32)
    state_a = torch.randn(B, 8, requires_grad=True)
    kv_a = model_on.encode_coarse_kv(
        f_c_cond_norm=f_c,
        video_kv_stage2=video_kv,
        video_seq_len_stage2=v0_len,
        context=null_ctx,
        context_mask=null_mask,
        state=state_a,
    )
    assert len(kv_a) == model_on.mot.num_layers
    for layer in kv_a:
        assert layer["k"].shape == (B, m, 32), f"Bridge KV_2 length must remain m={m}, got {layer['k'].shape}"
        assert layer["v"].shape == (B, m, 32)
    sum(layer["k"].sum() + layer["v"].sum() for layer in kv_a).backward()
    assert state_a.grad is not None and state_a.grad.abs().sum().item() > 0.0

    with torch.no_grad():
        kv_b = model_on.encode_coarse_kv(
            f_c_cond_norm=f_c,
            video_kv_stage2=video_kv,
            video_seq_len_stage2=v0_len,
            context=null_ctx,
            context_mask=null_mask,
            state=state_a.detach() + 2.0,
        )
        diff_on = max((a["k"] - b["k"]).abs().max().item() for a, b in zip(kv_a, kv_b))
        assert diff_on > 1e-3, f"BridgeProprio KV_2 did not respond to state change: {diff_on}"

    # Disabled: bridge_use_proprio=False -> KV_2 identical regardless of state
    model_off = build_tiny_variant_model(bridge_use_proprio=False)
    null_ctx2, null_mask2 = model_off._build_null_action_context(B, torch.device("cpu"), torch.float32)
    with torch.no_grad():
        kv_off_1 = model_off.encode_coarse_kv(
            f_c_cond_norm=f_c, video_kv_stage2=video_kv, video_seq_len_stage2=v0_len,
            context=null_ctx2, context_mask=null_mask2, state=state_a.detach(),
        )
        kv_off_2 = model_off.encode_coarse_kv(
            f_c_cond_norm=f_c, video_kv_stage2=video_kv, video_seq_len_stage2=v0_len,
            context=null_ctx2, context_mask=null_mask2, state=state_a.detach() + 5.0,
        )
        diff_off = max((a["k"] - b["k"]).abs().max().item() for a, b in zip(kv_off_1, kv_off_2))
        assert diff_off == 0.0
    print(f"[PASS] Test 5: BridgeProprio KV_2 length=m & state-sensitive (max ΔK={diff_on:.4f})")


def test_6_zero_unused_params_and_validation():
    for use_unipc in (False, True):
        for p_s1, p_s2 in ((0.7, 1.0), (1.0, 1.0), (0.0, 0.0), (0.7, 0.0)):
            model = build_tiny_variant_model(
                use_unipc_video=use_unipc,
                p_drop_text_s1_action=p_s1,
                p_drop_text_s2=p_s2,
            )
            inputs = make_synthetic_inputs(B=3)
            loss, loss_dict = model._training_loss_from_inputs(inputs, global_step=100)
            assert torch.isfinite(loss), f"Non-finite loss for unipc={use_unipc}, ({p_s1}, {p_s2})"
            for k, v in loss_dict.items():
                assert torch.isfinite(v), f"Non-finite metric {k}"
            loss.backward()
            unused = [
                name
                for name, p in model.named_parameters()
                if p.requires_grad and p.grad is None
            ]
            assert not unused, (
                f"Unused trainable params (DDP hazard) for unipc={use_unipc}, ({p_s1},{p_s2}): {unused}"
            )

    # Verify EasyWAMTrainer._apply_dit_only_train_mode keeps `self.specflow` & `null_action_context` trainable!
    from trainer import EasyWAMTrainer
    m_tr = build_tiny_variant_model(p_drop_text_s1_action=0.7, p_drop_text_s2=1.0)
    EasyWAMTrainer._apply_dit_only_train_mode(m_tr)
    assert all(p.requires_grad for p in m_tr.specflow.parameters()), "specflow + null_action_context must stay trainable!"
    assert all(not p.requires_grad for p in m_tr.vae.parameters()), "VAE must stay frozen!"
    loss_tr, _ = m_tr._training_loss_from_inputs(make_synthetic_inputs(B=3), global_step=100)
    loss_tr.backward()
    assert all(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m_tr.specflow.parameters())

    # Guardrail: state_position='context' with TextDrop must raise ValueError
    raised = False
    try:
        build_tiny_variant_model(state_position="context", p_drop_text_s2=1.0)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError when combining state_position='context' with TextDrop"
    print("[PASS] Test 6: Zero unused trainable params across Wan2.2/Cosmos2.5 & all dropout combos")


def test_7_inference_and_s1_text_toggle():
    model = build_tiny_variant_model(
        horizon=16,
        num_low_freq=2,
        s1_action_use_text_at_infer=False,
        s2_use_text_at_infer=False,
    )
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
    assert out_j["action"].shape == (2, 16, 7)
    assert torch.isfinite(out_j["action"]).all()
    assert isinstance(out_j["video"], list) and len(out_j["video"]) == 2
    assert torch.allclose(out_j["action"], out_a["action"], atol=1e-5)

    # Toggle s1_action_use_text_at_infer=True without retraining -> must change output!
    model.variant_cfg.s1_action_use_text_at_infer = True
    out_s1_text = model.infer_action_batch(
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
    diff = (out_a["action"] - out_s1_text["action"]).abs().max().item()
    assert diff > 1e-4, f"Toggling s1_action_use_text_at_infer had no effect: {diff}"
    print(f"[PASS] Test 7: Inference & zero-retrain S1 text toggle verified (max Δ={diff:.4f})")


def test_8_checkpoint_roundtrip():
    model = build_tiny_variant_model(horizon=16, num_low_freq=2)
    model.specflow.decomposer.fit_stats(torch.randn(32, 16, 7))
    with torch.no_grad():
        model.specflow.null_action_context.fill_(0.42)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "variant_ckpt.pt"
        model.save_checkpoint(ckpt_path, step=456)
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert raw["model_variant"] == "specflow_gripin_textdrop_bridgeprop_mot_joint"
        assert raw["specflow_variant_config"]["p_drop_text_s1_action"] == 0.7
        assert raw["specflow_variant_config"]["p_drop_text_s2"] == 1.0
        assert raw["specflow_variant_config"]["bridge_use_proprio"] is True
        assert "null_action_context" in raw["specflow"]

        model2 = build_tiny_variant_model(horizon=16, num_low_freq=2, seed=99)
        payload = model2.load_checkpoint(ckpt_path)
        assert payload["step"] == 456
        assert torch.allclose(
            model.specflow.null_action_context, model2.specflow.null_action_context
        )
        assert torch.allclose(
            model.specflow.coarse_in.weight, model2.specflow.coarse_in.weight
        )
        assert torch.allclose(
            model.specflow.decomposer.coarse_std, model2.specflow.decomposer.coarse_std
        )
    print("[PASS] Test 8: Single-write checkpoint save/load round-trip preserves null_action_context & 7D stats")


def test_9_hydra_configs_and_runtime_factory():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    import runtime
    from utils.config_resolvers import register_default_resolvers

    assert hasattr(runtime, "create_specflow_wam_gripin_textdrop_bridgeprop_mot_joint")
    register_default_resolvers()
    config_dir = str(_EASYWAM_ROOT / "configs")
    for task_name in (
        "libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22",
        "libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_cosmos25",
    ):
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            cfg = compose(config_name="train", overrides=[f"task={task_name}"])
            assert (
                cfg.model._target_
                == "runtime.create_specflow_wam_gripin_textdrop_bridgeprop_mot_joint"
            )
            sf = cfg.model.specflow
            assert int(sf.horizon) == 32
            assert list(sf.cont_idx) == [0, 1, 2, 3, 4, 5, 6]
            assert list(sf.grip_idx) == []
            assert int(sf.num_low_freq) == 2
            assert (_EASYWAM_ROOT / str(sf.stats_path)).is_file(), f"Stats path missing: {sf.stats_path}"
            assert list(sf.grip_loss_idx) == [6]
            assert float(sf.coarse_grip_loss_weight) == 1.5
            assert float(sf.p_drop_text_s1_action) == 0.7
            assert float(sf.p_drop_text_s2) == 1.0
            assert bool(sf.s1_action_use_text_at_infer) is False
            assert bool(sf.s2_use_text_at_infer) is False
            assert bool(sf.bridge_use_proprio) is True
    print("[PASS] Test 9: Hydra config composition (Wan2.2 & Cosmos2.5) & runtime factory OK")


if __name__ == "__main__":
    test_1_gripin_7d_dct_and_real_stats()
    test_2_explicit_gripper_loss_weighting()
    test_3_asymmetric_textdrop_isolation()
    test_4_asymmetric_visual_routing_preserved()
    test_5_bridge_proprio_length_and_sensitivity()
    test_6_zero_unused_params_and_validation()
    test_7_inference_and_s1_text_toggle()
    test_8_checkpoint_roundtrip()
    test_9_hydra_configs_and_runtime_factory()
    print("\nALL 9 SPECFLOW-WAM (GripIn + TextDrop + BridgeProprio) UNIT TESTS PASSED!")
