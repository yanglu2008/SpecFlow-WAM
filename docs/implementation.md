# SpecFlow-WAM 实现文档（基于 EasyWAM · `mot_joint` 版本）

本文档与当前 [EasyWAM](../EasyWAM/) 代码库中的实际实现保持严格同步，记录环境与资产路径、EasyWAM 底座对齐细节、实际文件结构、离线频谱诊断结果、单元测试状态与训练/消融命令。

> 底座仓库：`EasyWAM`（位于 `../EasyWAM`，上游 `https://github.com/OpenMOSS/EasyWAM`）  
> 核心想法：[idea.md](./idea.md) · 原始技术规格：[wam-spectral-multiscale-spec.html](./wam-spectral-multiscale-spec.html)  
> 当前状态：**`mot_joint` 版本（兼容 Wan2.2-5B 与 Cosmos2.5-2B）代码已实现并通过全部 9 项 CPU 单元测试**；`mot_idm` 版本暂未实现，留待后续扩展。

---

## 1. 环境、权重与数据布局（均已就绪）

- **Conda 环境**：`easywam`（`/home/ylu/miniconda3/envs/easywam`）
  - Python 3.10 + `torch==2.7.1+cu128` + `torchvision==0.22.1+cu128` + `deepspeed==0.16.9` + `easywam`（editable 安装）。
- **目录与软链**：
  - `EasyWAM/checkpoints -> ../weight`
  - `EasyWAM/data -> ../data`

```text
SpecFlow-WAM/
├── idea.md
├── implementation.md
├── spectral_diagnostics_libero_H32.png                 # LIBERO 离线频谱诊断图
├── weight/                                             # 所有预训练与初始化权重
│   ├── Wan2.2-TI2V-5B/                                 # 32G (DiT + VAE + UMT5-XXL)
│   ├── Cosmos-Predict2.5-2B/                           # 4.4G (post-trained DiT + tokenizer)
│   ├── Cosmos-Reason1-7B/                              # 16G (Cosmos 文本编码器)
│   ├── ActionDiT_Wan22_5B_alphascale_1024hdim.pt       # 2.0G (已预处理)
│   └── ActionDiT_CosmosPredict25_2B_alphascale_1024hdim.pt  # 1.4G (已预处理)
├── data/
│   ├── libero-lerobot-v3.0/                            # 4.4G (OpenMOSS 官方 LIBERO v3.0)
│   ├── text_embeds_cache/libero/{wan22,cosmos25}/      # 各 40/40 prompts 已预计算
│   └── spectral_stats/libero_H32_m{2,3,4,6}.json       # 离线频谱归一化统计量
└── EasyWAM/                                            # 代码仓库
```

---

## 2. 实际代码结构与改动清单

设计原则：不破坏原版 `EasyWAMMoTJoint` / `ActionDiT` 权重加载与基线复现，通过子类继承 + 2 处向后兼容勾子接入。

```text
EasyWAM/
├── src/
│   ├── runtime.py                                      # [修改] 注册 create_specflow_wam_mot_joint 并透传 specflow 配置
│   └── model/
│       ├── component/
│       │   ├── mot.py                                  # [修改] MoT.forward 支持 return_video_kv_cache/video_cache_len；
│       │   │                                           #        forward_action_with_video_cache 支持 return_action_kv_cache 与 GC
│       │   └── spectral_decomposer.py                  # [新增] 无参正交 DCT-II/IDCT-II、fit_stats、尺度归一化与 JSON I/O
│       └── specflow_wam_mot_joint.py                   # [新增] SpecFlowConfig、SpecFlowHeads、SpecFlowWAMMoTJoint（继承 EasyWAMMoTJoint）
├── configs/
│   ├── model/
│   │   ├── specflow_wam_mot_joint_wan22.yaml           # [新增] Wan2.2-5B 模型配置（默认 m=2, asymmetric_hard, M3b）
│   │   └── specflow_wam_mot_joint_cosmos25.yaml        # [新增] Cosmos2.5-2B 模型配置（默认 m=2, asymmetric_hard, M3b）
│   └── task/
│       ├── libero_specflow_wam_mot_joint_wan22.yaml    # [新增] LIBERO Wan2.2 任务配置（bs=16, 20k steps）
│       └── libero_specflow_wam_mot_joint_cosmos25.yaml # [新增] LIBERO Cosmos2.5 任务配置（bs=8, 40k steps）
├── scripts/
│   └── compute_spectral_stats.py                       # [新增] 离线频谱能量诊断与统计量导出脚本
└── specflow_tests/
    └── test_specflow_wam.py                            # [新增] 9 项纯 CPU 单元测试（已全通）
```

---

## 3. 与 EasyWAM 底座的关键实现对齐细节

1. **时间步方向与双调度器统一（核心）**：
   - EasyWAM 统一约定 **`sigma = 0` 为干净、`sigma = 1` 为纯噪声**，`x_sigma = (1 - sigma) * x_0 + sigma * eps`，`target = eps - x_0`。
   - 差异处理：`ContinuousFlowMatchScheduler`（Wan2.2 视频 & 所有动作流）的 `timestep ∈ [0, 1000]`；`FlowUniPCScheduler`（Cosmos2.5 视频）的 `timestep` 本身即 `sigma ∈ [0, 1]`。代码中由 `_timestep_to_sigma()` 统一换算。
   - **Bridge 干净前缀时间步**：固定为 **`t_clean = 0.0`**（不是 `1.0`）。
   - **策略 3 的 1-step 终点估计**：`f_pred = (f_c_noisy - sigma_c * v_c_pred).detach().clamp(-pred_clamp_val, pred_clamp_val)`，仅在低噪声样本 `sigma_c <= pred_max_sigma`（默认 `0.6`）启用，高噪声样本自动回退到 `f_pert` / `f_tf`。
   - **粗动作时间步开关**：提供 `share_coarse_video_timestep`（默认 `false`，与原版 `EasyWAMMoTJoint` 独立采样 `timestep_action` 保持一致；设为 `true` 则与视频 `sigma_v` 同步）。
2. **非对称 `V0 / V+` 路由与零泄露保证**：
   - 利用 EasyWAM 原生 `first_frame_tokens = min(video_tokens_per_frame, video_seq_len)` 切分 `V0` 与 `V+`。
   - **`asymmetric_hard`**（主方案）：
     - 在 `first_frame_causal` / `per_frame_causal` 下，Stage 1 `MoT.forward(..., return_video_kv_cache=True, video_cache_len=first_frame_tokens)` 直接缓存 `V0_kv`（零额外视频计算，数学上 `V+.grad == 0`）；
     - 若视频掩码为 `bidirectional`，自动对 `first_frame_latents` 单帧 `prefill_video_cache` 以阻断首帧经由双向注意力泄露 `V+` 梯度。
   - **`symmetric_multiscale`**（消融 M1）：Stage 2 复用全部 `V0 + V+` KV 缓存。
   - **`asymmetric_gated`**（变体）：对 `V+` 区间缓存的 Value 乘以可学习标量门控 `sigmoid(vp_gate_logit)`（初值 `-2.0`）。
   - **Stage 1 `vp_sees_coarse`**：`False` 时 `V+` 看不到 `A_c`（`loss_video` 对 `coarse_in` 梯度为 0）；`True` 时仅 `V+`（不含 `V0`）双向看 `A_c`。
3. **RoPE 位置编码隔离**：
   - 频域 token `A_c`（长度 `m`）使用单位复数旋转 `_identity_rope_freqs`（`1 + 0j`，严格 no-op）+ 可学习 `coarse_pos`，彻底避免与时域 RoPE 索引冲突；
   - 时域残差 token `A_f`（长度 `H`）保留 `ActionDiT` 原生时域 RoPE `freqs[:H]` + 可学习 `fine_pos`。
4. **DDP / DeepSpeed 与 Checkpoint 兼容性**：
   - `SpecFlowWAMMoTJoint.__init__` 冻结 `action_expert` 上不再使用的单尺度 `action_encoder` / `action_decoder` / `head`，确保训练步中**零 unused trainable 参数**；
   - `SpecFlowHeads` 持有 `train_step_counter` buffer（自动计数以支持 `pred_warmup_steps`，无需改动 `trainer.py`）；
   - 覆写 `save_checkpoint` / `load_checkpoint` 单次读写完整保存和恢复 `specflow` 权重及频谱统计 buffer（支持全参和 LoRA）。
5. **方差稳定性**：
   - 默认 `p_drop_coarse = 0.0`（保留配置项可供消融），避免 `A - Ã_LP` 除以小 `fine_std` 产生 100× MSE 尖峰；
   - `loss_dict` 自动分桶上报 `loss_coarse`、`loss_fine`、`loss_fine_tf`、`loss_fine_pert`、`loss_fine_pred`、`specflow_valid_sigma_ratio`（及门控值 `specflow_vp_gate`）。

---

## 4. Phase 0 离线频谱诊断结果（LIBERO 全量，已完成）

脚本：`scripts/compute_spectral_stats.py --horizon 32 --export-ms 2 3 4 6`（遍历全部 1,712 条轨迹 / 277,713 个 `H=32` 归一化动作块，诊断图见 [spectral_diagnostics_libero_H32.png](../spectral_diagnostics_libero_H32.png)）：

| `m` | 总体 `ρ(m)` | 平移 `xyz` | 旋转 `rpy` | DCT RMSE | 时域下采样插值 RMSE | DCT 相对降误差 | `u=0 / fine_cont` 标准差比 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 57.39% | 53.73% | 72.19% | 0.2071 | 0.2071 | +0.0% | — |
| **2（默认）** | **84.68%** | **83.79%** | **88.28%** | **0.1242** | **0.2178** | **+43.0%** | **10.16×** (`1.1471 / 0.1129`) |
| 3 | 94.46% | 94.37% | 94.83% | 0.0747 | 0.1185 | +37.0% | 16.48× (`1.1471 / 0.0696`) |
| 4 | 97.29% | 97.33% | 97.13% | 0.0522 | 0.0782 | +33.2% | 23.28× (`1.1471 / 0.0493`) |
| 6 | 99.02% | 99.08% | 98.77% | 0.0315 | 0.0457 | +31.2% | 38.11× (`1.1471 / 0.0301`) |

**结论**：LIBERO (`H=32`) 上主方案锁定 **`m = 2`**（刚好落入 70%–85% 黄金瓶颈区间，且 DCT 比同等 2 节点时域插值降低 43.0% 重构误差）；消融扫描 `m ∈ {1, 2, 3}`。

---

## 5. 单元测试状态（`EasyWAM/specflow_tests/test_specflow_wam.py`）

执行命令（纯 CPU，不占 GPU）：
```bash
CUDA_VISIBLE_DEVICES="" /home/ylu/miniconda3/envs/easywam/bin/python /home/ylu/world-model/SpecFlow-WAM/EasyWAM/specflow_tests/test_specflow_wam.py
```

- [x] **Test 1 · DCT 正交性与无损抬升**：`C @ C.T ≈ I_32`（`atol=1e-5`），`m=H` 无损还原。
- [x] **Test 2 · 残差无损重组与统计量 I/O**：随机块重构误差 `< 1e-5`，且成功加载真实 `libero_H32_m2.json`。
- [x] **Test 3 · 夹爪通道隔离**：`a_lp[..., 6] == 0` 且 `delta_fine[..., 6] == A[..., 6]`。
- [x] **Test 4 · EasyWAM 1-step 恒等式与三策略自洽**：精确速度下 `f_c_noisy - sigma * v == f_c_gt`（`< 1e-5`），warmup 正确回退，且 `f_c_cond` 对 Stage 1 零梯度泄露。
- [x] **Test 5 · 双重路由零梯度泄露**：`asymmetric_hard`（含 `first_frame_causal` 与 `bidirectional`）下 `loss_fine` 对 `V+` 梯度严格为 0 且对 `V0` 非零；`vp_sees_coarse=False/True` 精确控制 `loss_video` 对 `coarse_in` 梯度开关。
- [x] **Test 6 · Bridge `KV_2` 与 Per-Token AdaLN 数值等价**：`t_clean=0.0` 缓存路径与单次逐 token 时间步输出最大误差 **`8.94e-08`**，且 5 步细 ODE 中 `encode_coarse_kv` 仅调用 **1 次**。
- [x] **Test 7 · RoPE 隔离检查**：`_identity_rope_freqs` 经 `_rope_apply` 为严格恒等变换（`atol=1e-6`）。
- [x] **Test 8 · 双调度器训练、推理与 Checkpoint 闭环**：覆盖 `ContinuousFlowMatchScheduler`（Wan2.2）和 `FlowUniPCScheduler`（Cosmos2.5），断言**零 unused trainable 参数**，`infer_joint_batch` / `infer_action_batch` 与 `save/load_checkpoint` 全通。
- [x] **Test 9 · 反事实粗意图敏感度与 Hydra 配置校验**：固定 `V0` 替换 `F_coarse` 输出明显响应（`||ΔÂ|| = 8.031`），Wan2.2 与 Cosmos2.5 两套 LIBERO Hydra 配置解析无误。

---

## 6. 核心消融矩阵与训练启动命令（待 GPU 就绪）

| 编号 | 路由模式 (`routing_mode`) | `vp_sees_coarse` | `(p_tf, p_pert, p_pred)` | 对应 Hydra Override（基于主任务） |
| :--- | :--- | :---: | :---: | :--- |
| **M0** | 原版 `EasyWAM-MoT-Joint` | — | — | `task=libero_easywam_mot_joint_{wan22,cosmos25}` |
| **M1** | `symmetric_multiscale` | `false` | `(1.0, 0.0, 0.0)` | `model.specflow.routing_mode=symmetric_multiscale model.specflow.p_tf=1.0 model.specflow.p_pert=0.0 model.specflow.p_pred=0.0` |
| **M2** | `asymmetric_hard` | `false` | `(1.0, 0.0, 0.0)` | `model.specflow.p_tf=1.0 model.specflow.p_pert=0.0 model.specflow.p_pred=0.0` |
| **M3a** | `asymmetric_hard` | `false` | `(0.5, 0.5, 0.0)` | `model.specflow.p_tf=0.5 model.specflow.p_pert=0.5 model.specflow.p_pred=0.0` |
| **M3b** | `asymmetric_hard` | `false` | `(0.2, 0.3, 0.5)` | 默认配置（无需额外 override） |
| **M3c** | `asymmetric_hard` | `true` | `(0.2, 0.3, 0.5)` | `model.specflow.vp_sees_coarse=true` |

启动示例：
```bash
conda activate easywam
cd /home/ylu/world-model/SpecFlow-WAM/EasyWAM

# Wan2.2-5B 主方案 M3b
NPROC_PER_NODE=8 bash scripts/train_zero1.sh task=libero_specflow_wam_mot_joint_wan22

# Cosmos2.5-2B 主方案 M3b
NPROC_PER_NODE=8 bash scripts/train_zero1.sh task=libero_specflow_wam_mot_joint_cosmos25
```

### 后续待办
- [ ] GPU 就绪后先跑小步数冒烟测试，核对显存、吞吐与推理延迟（目标额外延迟 `< 10%`）。
- [ ] 在 LIBERO / LIBERO-Plus / LIBERO-Pro 上完成 M0–M3c 评测，以及反事实偏移干预曲线统计（`||ΔA_fine||` vs. 成功率）。
- [ ] 如需扩展至 `mot_idm`，新增 `specflow_wam_mot_idm.py`（复用现有 `spectral_decomposer.py` 与 `mot.py` KV 缓存接口）。
