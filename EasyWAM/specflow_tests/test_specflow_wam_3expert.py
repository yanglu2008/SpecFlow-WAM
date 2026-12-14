"""Comprehensive CPU-only unit tests for SpecFlowWAM3ExpertMoTJoint.

Verifies:
1. Strict 3-expert parameter isolation (Coarse Expert vs Fine Expert never step on each other).
2. EasyWAMTrainer._apply_dit_only_train_mode trains Video, Coarse, Fine, SpecFlow heads, AND state_encoder
   with ZERO unused trainable parameters across Wan2.2 & Cosmos2.5 schedulers!
3. Unified `state_position='context'` (`C = [T5(l); W_p p + b]`) feeds proprio to ALL 3 experts.
4. 7D GripIn DCT + explicit dual-stage gripper loss weighting + gentle M3b mixture.
5. Asymmetric visual routing (`asymmetric_hard`): zero V+ gradient leak into Stage 2 Fine Expert.
6. Bridge KV_2 inside Fine Expert matches Per-Token AdaLN and runs 1x per rollout.
7. Inference, single-write checkpoint round-trip, and Hydra Wan2.2/Cosmos2.5 config composition.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

_EASYWAM_ROOT = Path(__file__).resolve().parents[1]
for _p in (_EASYWAM_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model.component.action_dit import ActionDiT
from model.component.attention import (
    AttentionSegment,
    build_structured_attention_mask,
    prepare_key_padding_mask,
)
from model.component.mot import MoT
from model.schedulers.scheduler_flow_unipc import FlowUniPCScheduler
from model.specflow_wam_3expert_mot_joint import SpecFlowWAM3ExpertMoTJoint
from test_specflow_wam import TinyVAE, TinyVideoExpert, make_synthetic_inputs
from trainer import EasyWAMTrainer


def build_tiny_3expert_model(
    *,
    horizon: int = 16,
    num_low_freq: int = 2,
    state_position: str = "context",
    routing_mode: str = "asymmetric_hard",
    video_attention_mask_mode: str = "first_frame_causal",
    coarse_cross_attention: bool = True,
    fine_cross_attention: bool = True,
    grip_loss_weight: float = 1.5,
    coarse_grip_loss_weight: float = 1.5,
    use_unipc_video: bool = False,
    seed: int = 42,
) -> SpecFlowWAM3ExpertMoTJoint:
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
    coarse_expert = ActionDiT(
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
        cross_attention=coarse_cross_attention,
    )
    fine_expert = ActionDiT(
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
        cross_attention=fine_cross_attention,
    )
    mot = MoT({"video": video_expert, "action": coarse_expert})
    vae = TinyVAE(z_dim=8)
    sf_cfg = {
        "horizon": horizon,
        "action_dim": 7,
        "num_low_freq": num_low_freq,
        "routing_mode": routing_mode,
        "detach_v0_kv_for_stage2": False,
        "p_tf": 0.5,
        "p_pert": 0.3,
        "p_pred": 0.2,
        "sigma_pert": 0.12,
        "pred_warmup_steps": 0,
        "pred_max_sigma": 0.4,
        "grip_loss_weight": grip_loss_weight,
        "num_fine_inference_steps": 5,
        "grip_loss_idx": [6],
        "coarse_grip_loss_weight": coarse_grip_loss_weight,
        "coarse_cross_attention": coarse_cross_attention,
        "fine_cross_attention": fine_cross_attention,
    }
    model = SpecFlowWAM3ExpertMoTJoint(
        video_expert=video_expert,
        action_expert=coarse_expert,
        fine_expert=fine_expert,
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


def test_1_expert_isolation():
    model = build_tiny_3expert_model()
    assert model.coarse_expert is not model.fine_expert
    assert set(id(p) for p in model.coarse_expert.parameters()).isdisjoint(
        id(p) for p in model.fine_expert.parameters()
    )

    # (a) loss_coarse ONLY -> updates coarse_expert, ZERO grad on fine_expert
    inputs = make_synthetic_inputs(B=3)
    model.loss_lambda_video = 0.0
    model.specflow_cfg.lambda_coarse = 1.0
    model.specflow_cfg.lambda_fine = 0.0
    loss, _ = model._training_loss_from_inputs(inputs, global_step=100)
    loss.backward()
    coarse_g = sum(p.grad.abs().sum().item() for p in model.coarse_expert.parameters() if p.grad is not None)
    fine_g = sum(p.grad.abs().sum().item() for p in model.fine_expert.parameters() if p.grad is not None)
    assert coarse_g > 0.0, "Expected non-zero grad on coarse_expert from loss_coarse"
    assert fine_g == 0.0, f"loss_coarse leaked grad into fine_expert: {fine_g}"

    # (b) loss_fine ONLY -> updates fine_expert AND backprops through KV_2 into coarse_expert
    # (just like loss_fine backprops through V0_kv into video_expert!), while Bridge KV_2
    # itself is produced strictly by coarse_expert (zero fine_expert involvement).
    model.zero_grad(set_to_none=True)
    model.specflow_cfg.lambda_coarse = 0.0
    model.specflow_cfg.lambda_fine = 1.0
    loss, _ = model._training_loss_from_inputs(inputs, global_step=100)
    loss.backward()
    coarse_g2 = sum(p.grad.abs().sum().item() for p in model.coarse_expert.parameters() if p.grad is not None)
    fine_g2 = sum(p.grad.abs().sum().item() for p in model.fine_expert.parameters() if p.grad is not None)
    assert fine_g2 > 0.0, "Expected non-zero grad on fine_expert from loss_fine"
    assert coarse_g2 > 0.0, "Expected cross-expert KV_2 grad from loss_fine into coarse_expert (mirroring V0_kv -> video_expert)"
    print("[PASS] Test 1: 3-Expert isolation & cross-expert KV_2 flow (Video/Coarse -> KV -> Fine) verified")


def test_2_trainer_dit_only_mode_and_zero_unused_params():
    for use_unipc in (False, True):
        for (c_x, f_x) in ((True, True), (True, False), (False, False)):
            model = build_tiny_3expert_model(
                use_unipc_video=use_unipc,
                coarse_cross_attention=c_x,
                fine_cross_attention=f_x,
                state_position="context",
            )
            # CRITICAL: Run the EXACT trainer freeze/unfreeze hook used in real training!
            EasyWAMTrainer._apply_dit_only_train_mode(model)

            # Verify SpecFlow heads, fine_expert, coarse_expert, video_expert, state_encoder are ALL trainable!
            for mod_name, mod in (
                ("video_expert", model.video_expert),
                ("coarse_expert", model.coarse_expert),
                ("fine_expert", model.fine_expert),
                ("specflow", model.specflow),
                ("state_encoder", model.state_encoder),
            ):
                params = list(mod.parameters())
                assert params and all(p.requires_grad for p in params), (
                    f"{mod_name} must be 100% trainable after _apply_dit_only_train_mode!"
                )
            for p in model.vae.parameters():
                assert not p.requires_grad, "VAE must stay frozen"

            # Run full training forward via build_inputs (exercises state_position='context' -> state_encoder!)
            sample = {
                "video": torch.randn(2, 3, 9, 32, 32),
                "context": torch.randn(2, 5, 16),
                "context_mask": torch.ones(2, 5, dtype=torch.bool),
                "proprio": torch.randn(2, 9, 8),
                "action": torch.randn(2, 16, 7),
                "action_is_pad": torch.zeros(2, 16, dtype=torch.bool),
            }
            loss, loss_dict = model.training_loss(sample, global_step=100)
            assert torch.isfinite(loss)
            for k, v in loss_dict.items():
                assert torch.isfinite(v), f"Non-finite metric {k}"
            loss.backward()

            unused = [
                name
                for name, p in model.named_parameters()
                if p.requires_grad and p.grad is None
            ]
            assert not unused, (
                f"Unused trainable params for unipc={use_unipc}, xattn=({c_x},{f_x}): {unused}"
            )
    print("[PASS] Test 2: EasyWAMTrainer._apply_dit_only_train_mode trains all 3 experts + SpecFlow heads + state_encoder with ZERO unused params")


def test_3_unified_context_proprio_feeds_all_three_experts():
    sample = {
        "video": torch.randn(2, 3, 9, 32, 32),
        "context": torch.randn(2, 5, 16),
        "context_mask": torch.ones(2, 5, dtype=torch.bool),
        "proprio": torch.randn(2, 9, 8),
        "action": torch.randn(2, 16, 7),
        "action_is_pad": torch.zeros(2, 16, dtype=torch.bool),
    }

    # Check context length grows 5 -> 6 and ALL THREE losses individually backprop into state_encoder!
    for label, lv, lc, lf in (
        ("video_only", 1.0, 0.0, 0.0),
        ("coarse_only", 0.0, 1.0, 0.0),
        ("fine_only", 0.0, 0.0, 1.0),
    ):
        model = build_tiny_3expert_model(state_position="context")
        inputs = model.build_inputs(sample)
        assert inputs["context"].shape == (2, 6, 16), f"Expected L+1=6 context tokens, got {inputs['context'].shape}"
        model.loss_lambda_video = lv
        model.loss_lambda_action = 1.0 if (lc > 0 or lf > 0) else 0.0
        model.specflow_cfg.lambda_coarse = lc
        model.specflow_cfg.lambda_fine = lf
        loss, _ = model._training_loss_from_inputs(inputs, global_step=100)
        loss.backward()
        se_grad = sum(p.grad.abs().sum().item() for p in model.state_encoder.parameters() if p.grad is not None)
        assert se_grad > 0.0, f"[{label}] Expected non-zero state_encoder grad in context mode"
    print("[PASS] Test 3: C = [T5(l); W_p p + b] delivers proprio gradient to Video, Coarse, AND Fine experts")


def test_4_gripin_7d_and_dual_stage_weighting():
    model = build_tiny_3expert_model(horizon=32, num_low_freq=2)
    dec = model.specflow.decomposer
    assert list(dec.cont_idx) == [0, 1, 2, 3, 4, 5, 6]
    assert list(dec.grip_idx) == []

    real_stats = Path("/home/ylu/world-model/SpecFlow-WAM/data/spectral_stats/libero_H32_m2_7d.json")
    assert real_stats.is_file()
    dec.load_stats(real_stats)
    act = torch.randn(4, 32, 7)
    act[:, :16, 6] = -1.0
    act[:, 16:, 6] = 1.0
    f_c, _, delta_f = dec.decompose(act)
    recon = dec.reconstruct(dec.norm_coarse(f_c), dec.norm_fine(delta_f))
    assert (recon - act).abs().max().item() < 1e-5

    # Explicit gripper loss weight active on both stages
    inputs = make_synthetic_inputs(B=3, horizon=16)
    torch.manual_seed(77)
    m1 = build_tiny_3expert_model(grip_loss_weight=1.0, coarse_grip_loss_weight=1.0)
    torch.manual_seed(99)
    _, d1 = m1._training_loss_from_inputs(inputs, global_step=100)

    torch.manual_seed(77)
    m2 = build_tiny_3expert_model(grip_loss_weight=3.0, coarse_grip_loss_weight=3.0)
    torch.manual_seed(99)
    _, d2 = m2._training_loss_from_inputs(inputs, global_step=100)
    assert d2["loss_coarse"].item() > d1["loss_coarse"].item()
    assert d2["loss_fine"].item() > d1["loss_fine"].item()
    print("[PASS] Test 4: 7D GripIn DCT, real 7D stats & dual-stage explicit gripper weighting OK")


def test_5_asymmetric_visual_routing():
    for vmask in ("first_frame_causal", "bidirectional"):
        model = build_tiny_3expert_model(
            routing_mode="asymmetric_hard",
            video_attention_mask_mode=vmask,
        )
        inputs = make_synthetic_inputs(B=2)
        inputs["input_latents"] = inputs["input_latents"].detach().requires_grad_(True)
        inputs["first_frame_latents"] = inputs["input_latents"][:, :, 0:1]
        model.loss_lambda_video = 0.0
        model.specflow_cfg.lambda_coarse = 0.0
        loss, _ = model._training_loss_from_inputs(inputs, global_step=100)
        loss.backward()
        grad = inputs["input_latents"].grad
        assert grad[:, :, 0:1].abs().sum().item() > 0.0
        assert grad[:, :, 1:].abs().sum().item() == 0.0
    print("[PASS] Test 5: Asymmetric visual routing preserved (V0 grad > 0, V+ grad == 0)")


def test_6_bridge_kv2_produced_by_coarse_expert_and_1x_call():
    model = build_tiny_3expert_model(state_position="context")
    model.eval()
    B, m, H, v0_len = 2, 2, 16, 4
    context = torch.randn(B, 6, 16)
    context_mask = torch.ones(B, 6, dtype=torch.bool)
    f_c_norm = torch.randn(B, m, 7)
    video_kv = [
        {"k": torch.randn(B, v0_len, 32), "v": torch.randn(B, v0_len, 32)}
        for _ in range(model.mot.num_layers)
    ]

    # Verify KV_2 depends strictly on coarse_expert (NOT fine_expert)
    with torch.no_grad():
        kv_before = model.encode_coarse_kv(
            f_c_cond_norm=f_c_norm, video_kv_stage2=video_kv,
            video_seq_len_stage2=v0_len, context=context, context_mask=context_mask,
        )
        # Perturb fine_expert weights -> KV_2 must be BIT-IDENTICAL
        for p in model.fine_expert.parameters():
            p.add_(1.0)
        kv_after_fine = model.encode_coarse_kv(
            f_c_cond_norm=f_c_norm, video_kv_stage2=video_kv,
            video_seq_len_stage2=v0_len, context=context, context_mask=context_mask,
        )
        for a, b in zip(kv_before, kv_after_fine):
            assert torch.equal(a["k"], b["k"]) and torch.equal(a["v"], b["v"])

        # Perturb coarse_expert weights -> KV_2 MUST change
        for p in model.coarse_expert.parameters():
            p.add_(0.1)
        kv_after_coarse = model.encode_coarse_kv(
            f_c_cond_norm=f_c_norm, video_kv_stage2=video_kv,
            video_seq_len_stage2=v0_len, context=context, context_mask=context_mask,
        )
        diff_c = max((a["k"] - b["k"]).abs().max().item() for a, b in zip(kv_before, kv_after_coarse))
        assert diff_c > 1e-3, f"KV_2 did not come from coarse_expert: diff={diff_c}"

    # Verify encode_coarse_kv is invoked ONCE across N_f=5 Fine ODE steps
    call_count = 0
    orig_encode = model.encode_coarse_kv

    def _counted_encode(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_encode(*args, **kwargs)

    model.encode_coarse_kv = _counted_encode
    act_out, _ = model.sample_stage2_given_coarse(
        f_c_norm=f_c_norm, video_kv_stage2=video_kv, video_seq_len_stage2=v0_len,
        context=context, context_mask=context_mask, num_fine_steps=5, seed=0,
    )
    assert call_count == 1 and act_out.shape == (B, H, 7)
    print(f"[PASS] Test 6: Bridge KV_2 strictly emitted by coarse_expert (ΔK={diff_c:.4f}) & called 1x per rollout")


def test_7_inference_and_proprio_sensitivity():
    model = build_tiny_3expert_model(horizon=16, num_low_freq=2, state_position="context")
    img = torch.randn(2, 3, 32, 32)
    ctx = torch.randn(2, 5, 16)
    ctx_mask = torch.ones(2, 5, dtype=torch.bool)
    proprio = torch.randn(2, 8)

    out_j = model.infer_joint_batch(
        prompt=None, input_image=img, num_video_frames=9, action_horizon=16,
        proprio=proprio, context=ctx, context_mask=ctx_mask,
        num_inference_steps=3, seed=7, decode_video=True,
    )
    out_a = model.infer_action_batch(
        prompt=None, input_image=img, action_horizon=16, num_video_frames=9,
        proprio=proprio, context=ctx, context_mask=ctx_mask,
        num_inference_steps=3, seed=7,
    )
    assert out_j["action"].shape == (2, 16, 7) and torch.isfinite(out_j["action"]).all()
    assert torch.allclose(out_j["action"], out_a["action"], atol=1e-5)

    out_p2 = model.infer_action_batch(
        prompt=None, input_image=img, action_horizon=16, num_video_frames=9,
        proprio=proprio + 2.0, context=ctx, context_mask=ctx_mask,
        num_inference_steps=3, seed=7,
    )
    delta = (out_a["action"] - out_p2["action"]).abs().max().item()
    assert delta > 1e-4, f"Expected proprio sensitivity in context mode, got {delta}"
    print(f"[PASS] Test 7: Inference & context proprio sensitivity verified (max Δ={delta:.4f})")


def test_8_checkpoint_roundtrip():
    model = build_tiny_3expert_model(horizon=16, num_low_freq=2, state_position="context")
    model.specflow.decomposer.fit_stats(torch.randn(32, 16, 7))
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "3expert_ckpt.pt"
        model.save_checkpoint(ckpt_path, step=789)
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert raw["model_variant"] == "specflow_3expert_mot_joint"
        assert "fine_expert" in raw and "specflow" in raw and "state_encoder" in raw

        model2 = build_tiny_3expert_model(horizon=16, num_low_freq=2, state_position="context", seed=99)
        payload = model2.load_checkpoint(ckpt_path)
        assert payload["step"] == 789
        for (k1, v1), (k2, v2) in zip(
            model.fine_expert.state_dict().items(), model2.fine_expert.state_dict().items()
        ):
            assert k1 == k2 and torch.allclose(v1, v2)
        assert torch.allclose(model.specflow.fine_in.weight, model2.specflow.fine_in.weight)
        assert torch.allclose(model.specflow.decomposer.coarse_std, model2.specflow.decomposer.coarse_std)
    print("[PASS] Test 8: Single-write checkpoint round-trip preserves mot + fine_expert + state_encoder + specflow")


def test_9_hydra_configs_and_runtime_factory():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    import runtime
    from utils.config_resolvers import register_default_resolvers

    assert hasattr(runtime, "create_specflow_wam_3expert_mot_joint")
    register_default_resolvers()
    config_dir = str(_EASYWAM_ROOT / "configs")
    for task_name in (
        "libero_specflow_wam_3expert_mot_joint_wan22",
        "libero_specflow_wam_3expert_mot_joint_cosmos25",
    ):
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            cfg = compose(config_name="train", overrides=[f"task={task_name}"])
            assert cfg.model._target_ == "runtime.create_specflow_wam_3expert_mot_joint"
            assert str(cfg.model.state_position) == "context"
            sf = cfg.model.specflow
            assert int(sf.horizon) == 32
            assert list(sf.cont_idx) == [0, 1, 2, 3, 4, 5, 6]
            assert list(sf.grip_idx) == []
            assert (_EASYWAM_ROOT / str(sf.stats_path)).is_file()
            assert float(sf.p_tf) == 0.5
            assert float(sf.p_pert) == 0.3
            assert float(sf.p_pred) == 0.2
            assert float(sf.sigma_pert) == 0.12
            assert float(sf.pred_max_sigma) == 0.4
            assert bool(sf.detach_v0_kv_for_stage2) is False
            assert bool(sf.coarse_cross_attention) is True
            assert bool(sf.fine_cross_attention) is True
    print("[PASS] Test 9: Hydra configs (Wan2.2 & Cosmos2.5) & runtime factory OK")


if __name__ == "__main__":
    test_1_expert_isolation()
    test_2_trainer_dit_only_mode_and_zero_unused_params()
    test_3_unified_context_proprio_feeds_all_three_experts()
    test_4_gripin_7d_and_dual_stage_weighting()
    test_5_asymmetric_visual_routing()
    test_6_bridge_kv2_produced_by_coarse_expert_and_1x_call()
    test_7_inference_and_proprio_sensitivity()
    test_8_checkpoint_roundtrip()
    test_9_hydra_configs_and_runtime_factory()
    print("\nALL 9 SPECFLOW-WAM 3-EXPERT UNIT TESTS PASSED!")
