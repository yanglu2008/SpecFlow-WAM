# SpecFlow-WAM (Wan2.2-5B, M3b) — LIBERO Failure Forensics & Architectural Diagnosis (v1)

- **Checkpoint**: `runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06/checkpoints/weights/step_020000.pt`
- **Eval Dir**: `evaluate_results/libero/libero_specflow_wam_mot_joint_wan22/20261210_073438/`
- **Overall LIBERO Result**: **96.85%** (`63 / 2,000` failures)

---

## 1. Suite Comparison vs. EasyWAM Official Baselines (Wan2.2-TI2V-5B)

| Model | Spatial | Object | Goal | LIBERO-10 | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| EasyWAM-MoT (Official) | 97.0 | 99.2 | 96.6 | 94.0 | 96.7 |
| **EasyWAM-MoT-Joint (Official Baseline)** | **98.2** | 98.0 | **97.6** | **96.8** | **97.7** |
| **SpecFlow-WAM (Ours, M3b)** | 97.6 (-0.6) | **100.0 (+2.0)** | 96.4 (-1.2) | 93.4 (-3.4) | 96.85 (-0.85) |
| EasyWAM-MoT-IDM (Official) | 99.0 | 99.2 | 98.8 | 97.4 | 98.6 |

- **核心反差**：在单阶段搬运为主的 `libero_object` 上拿到 **100.0% (+2.0%)** 满分；但在长视野、多阶段、高频抓放切换的 **`libero_10` (-3.4%)** 和 **`libero_goal` (-1.2%)** 上落后于原版 `MoT-Joint`。
- **错误高度集中**：全部 63 次失败全部集中在 **16/40 个任务**，其中前 **6 个任务就占了 63.5%（40/63）** 的失败（见 `fig2_libero_task_breakdown.png`）：
  1. `libero_goal_3` (*open the top drawer and put the bowl inside*): **80%** (10/50 fail)
  2. `libero_10_8` (*put both moka pots on the stove*): **84%** (8/50 fail)
  3. `libero_10_2` (*turn on the stove and put the moka pot on it*): **88%** (6/50 fail)
  4. `libero_goal_2` (*put the wine bottle on top of the cabinet*): **88%** (6/50 fail)
  5. `libero_spatial_4` (*pick up black bowl in top drawer...*): **90%** (5/50 fail)
  6. `libero_10_4` / `libero_10_6` (dual-object multi-stage): **90%** (各 5/50 fail)

---

## 2. 排除的假象（证明以下**不是**主因）

1. **不是训练没收敛或崩溃（`fig1_training_curves.png`）**：
   - `train/loss_action_avg`: `1.241 (2k) → 0.526 (10k) → 0.216 (16k) → 0.152 (20k)`；
   - `eval/action_l1` 收敛至 `0.015–0.0165`，`eval/action_l2` 收敛至 `0.0009–0.0013`，`eval/psnr_rg` 稳定升至 `23.23 dB`，梯度范数平稳降到 `0.483`。
2. **不是 `m=2` DCT 频谱截断过狠导致高频动作学不好（`fig5_spectral_error_correlation.png`）**：
   - 全 40 任务统计显示：Stage-2 高频残差能量占比 `1 - ρ(m=2)` 与错误率**无正相关**（Spearman `ρ = -0.17, p = 0.296`），旋转高频能量（`ρ = -0.16, p = 0.330`）和前 10 执行步残差 RMSE（`ρ = -0.21, p = 0.184`）均不显著。
   - 反而错误率第 2 高的 `libero_10_8`（16% err）拥有全基准最低的高频占比之一（`1 - ρ = 6.4%`，93.6% 能量都在 `m=2` 低频中）！
3. **不是 Stage-2 发生了 Posterior Collapse（忽略粗意图）**：
   - 反事实探针 `f_c → 0` 使 6-DoF 输出偏移 **`0.052`**（正常 L1 误差 `0.0247` 的 **2.1 倍**），在夹爪切换帧处使夹爪翻转 **`15.3%`**（`dGrip = 0.329`），证明 M3b 混合策略与 Bridge `KV_2` 有效传递了粗意图。
4. **不是 Stage-2 Fine ODE 步数（10 步）不够**：
   - 把 Fine ODE 从 10 步加到 20 步，6-DoF L1 反而微增（`0.0247 → 0.0265`），夹爪二值错误率完全不变（`3.4% → 3.4%`）。

---

## 3. 真正定位出的 3 大根因（视频取证 + 相关性 + 单卡因果探针）

### 根因 ①（最核心的结构缺陷）：**Gripper 通道被隔离出 Stage 1，且 Stage 2 对未来视频 `V+` 严格盲区（`asymmetric_hard`）**
- **单卡因果探针铁证（`fig6_stage1_vs_stage2_probe.png`）**：
  - 高错任务与零错任务的 6-DoF 连续动作 L1 **几乎一致**（`0.0249` vs `0.0244`）；
  - 但高错任务的 **夹爪二值错误率翻倍**（**`4.3%`** vs **`2.1%`**），且 **100% 集中在夹爪切换帧**（切换帧 **`6.9%`** vs 稳态帧 **`0.0%`**）！
  - **最致命的证据**：即使给 Stage 2 喂入 **Oracle 真值粗意图 `f_c_gt`**，夹爪切换帧的错误率几乎纹丝不动（**`6.9% → 6.3%`**，只降了 0.6%）！
- **失败视频直接印证（`fig3_top9_failure_keyframes.png` & `contact_sheets/`）**：
  - `libero_10_8_trial17`：把第二个摩卡壶稳稳放到炉灶上，但**夹爪死活不松手，停在炉灶上空僵住 280 帧**；
  - `libero_goal_3_trial20`：抓到上层抽屉把手后**僵住 320 帧拉不开**；
  - `libero_10_6_trial20`：放完白杯后悬停在巧克力布丁正上方**僵住 420 帧不闭合抓起**；
  - `libero_goal_2_trial13` / `libero_spatial_4_trial18`：抓酒瓶/抽屉里的碗时**漏抓（夹爪闭合时机偏差）**，随后空爪飞到目标点上空悬停直到超时！
- **结构机理**：
  - 在 `SpecFlow-WAM (M3b)` 中，`grip_idx=[6]` 完全排除在 Stage 1 之外（`a_lp[..., 6] = 0`），而 Stage 2 被 `asymmetric_hard` 禁止看 `V+`。
  - 当机械臂到达接触点短暂停顿（准备“抓起”或“松手”）时，6-DoF 速度接近 0 → `f_coarse ≈ 0`，此时 `f_coarse` **不携带任何“该开/关夹爪了”的未来信号**；而 Stage 2 看不到 `V+`（`V+` 明明已经预测出松手/拉开抽屉的未来画面！），仅靠静态的 `V0` + `f_coarse ≈ 0` 极易陷入**接触死锁（Stall/Freeze，占全部失败的 22.2%）或漏抓**！

### 根因 ②（次核心结构缺陷）：**长视野多阶段子目标切换时，Stage 1 偶发错序 / `asymmetric_hard` 切断 `V+` 导致细微相位对齐误差**
- **相关性铁证（`fig5`）**：
  - 任务平均步长 `mean_ep_len` 与错误率高度正相关（Spearman `ρ = +0.461, p = 0.0027`；Pearson `r = +0.552, p = 0.0002`）；
  - 夹爪切换次数 `mean_grip_switches` 与错误率显著正相关（Pearson `r = +0.396, p = 0.0114`，高错任务均值 `3.15` 次 vs 零错任务 `2.15` 次）。
- **视频与探针印证**：
  - `libero_goal_3_trial17`：还没开抽屉就先去抓碗；`libero_10_4_trial15`：把白杯和黄白杯的左右盘放反了。
  - 在 `fig6` Panel 3 中，`goal_3` 和 `spatial_4` 的 Stage-1 粗意图误差贡献占比约 ~22%（高于其他任务），说明在**多阶段/遮挡场景**里，单靠 `m=2`（2 个 token）在 Stage 1 与 `V+` 对齐时，还承担着子目标排序压力，且与 Stage 2 共用同一个 ActionDiT（3 种角色复用同一套 1B 权重）。

### 根因 ③（数据集本身的强混杂因素）：**LIBERO 训练集演示数量严重不均**
- `num_demos` 与错误率呈极强负相关（**Spearman `ρ = -0.601, p = 0.00004`**）：
  - 错误率第 1 的 `libero_goal_3`（20% err）只有 **33 条**训练 demo；
  - 错误率第 2 的 `libero_10_8`（16% err，全基准最长 406 步！）也只有 **33 条** demo；
  - `libero_10_9` 只有 **32 条** demo；而 24 个 0% 错误任务平均有 **45.1 条** demo。
- 由于 SpecFlow-WAM 在同一 20k 步内要同时拟合 `loss_coarse` + `loss_fine` 两套头，在仅 32~33 条 demo 的长视野任务上比单头 `MoT-Joint` 更容易在边界初始状态下泛化不足。

---

## 4. 讨论后的结构改进决策（v2 路线锁定）

| 编号 | 候选方向 | 决策 | 理由 |
| :---: | :--- | :---: | :--- |
| **P0** | **7 维统一频谱分解：将 Gripper 低频意图纳入 Stage 1**（`cont_idx=[0..6]`、`m=2` 的 `k=0` 表示平均开合态、`k=1` 表示开合切换趋势；Stage 2 仍严格遵循 `asymmetric_hard` 只看 `V0 + KV_2`，预测精确残差 `delta_fine = A - a_lp`，恒等式重构无 Gibbs 振铃） | **采用（v2 核心改动）** | 精准击穿根因 ①（夹爪对 `V+` 盲区 & 接触死锁），同时让所有 7 维动作统一走一套频谱分解，**完全不破坏 `asymmetric_hard` 的 OOD 抗视觉幻觉主线**。 |
| **P1** | `asymmetric_gated`（允许可学习门控放行部分 `V+` 给 Stage 2） | **明确放弃** | 偏离论文核心故事主线（Stage 2 高频执行必须严格隔离未来视频 `V+` 幻觉）。 |
| **P2** | 给 Bridge（`encode_coarse_kv`）补充注入 `state=proprio`（Stage 1 与 Stage 2 本身已传 `state=proprio`） | **暂缓（后期可选）** | 属次要细节，本次 v2 保持单变量干净迭代，暂不改动。 |
| **P3** | 按任务 demo 数重采样或增加数据 | **明确放弃** | 修改训练数据分布会破坏与 EasyWAM 官方基线的严格公平对比（仅将 `num_demos` 不均记录为客观误差背景因子）。 |

---

## 5. 本目录生成文件索引

- [fig1_training_curves.png](./fig1_training_curves.png) — 20,000 步训练/验证 Loss、Action L1/L2、PSNR 与梯度曲线
- [fig2_libero_task_breakdown.png](./fig2_libero_task_breakdown.png) — 4 套件基线对比、失败帕累托分布与 Top-12 高错任务排名
- [fig3_top9_failure_keyframes.png](./fig3_top9_failure_keyframes.png) — Top-9 高错任务代表性失败视频 6 帧关键帧总览
- [fig4_failure_motion_forensics.png](./fig4_failure_motion_forensics.png) — 全部 63 段失败视频的运动学分类（Stall/Freeze vs Active Timeout）
- [fig5_spectral_error_correlation.png](./fig5_spectral_error_correlation.png) — 40 任务错误率与步长、夹爪切换、频谱残差、Demo 数量的相关性散点图
- [fig6_stage1_vs_stage2_probe.png](./fig6_stage1_vs_stage2_probe.png) — 单卡因果探针（Normal vs Oracle Coarse vs Fine-20 ODE vs Per-Task Attribution）
- [contact_sheets/](./contact_sheets/) — Top-9 高错任务共 27 张细分失败视频关键帧切片
- `01_extract_all_diagnostics.py`、`02_spectral_and_architecture_analysis.py`、`03_live_specflow_probe.py` — 全部可复现分析脚本与 JSON 原始数据
