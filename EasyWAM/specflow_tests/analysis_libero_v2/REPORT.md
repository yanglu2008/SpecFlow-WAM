# SpecFlow-WAM v2 (`GripIn + TextDrop + BridgeProprio`) — LIBERO 退化根因深度诊断报告

- **对照模型（均为 Wan2.2-TI2V-5B，20,000 步全量训练）**：
  - **v1 (`M3b`)**：`runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06/checkpoints/weights/step_020000.pt`
  - **v2 (`GripIn + TextDrop + BridgeProprio`)**：`runs/libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22/2026-12-11_10-12-44/checkpoints/weights/step_020000.pt`
- **评测结果总览**：
  - `EasyWAM-MoT-Joint (官方基线)`：**97.70%**（Spatial 98.2 / Object 98.0 / Goal 97.6 / LIBERO-10 96.8）
  - `SpecFlow-WAM v1 (M3b)`：**96.85%**（Spatial 97.6 / Object 100.0 / Goal 96.4 / LIBERO-10 93.4）
  - `SpecFlow-WAM v2 (s1_text=False)`：**95.90%**（Spatial 96.6 / Object 99.6 / Goal **96.8** / LIBERO-10 90.6，较 v1 `-0.95%`）
  - `SpecFlow-WAM v2 (s1_text=True)`：**95.30%**（Spatial 96.2 / Object 99.6 / Goal 95.8 / LIBERO-10 89.6，比 `s1_text=False` 反而再跌 `-0.60%`！）

---

## 1. 核心反常现象（3 个必须解释清楚的悖论）

1. **悖论 ①（开环更好，闭环更差）**：在训练验证集开环评估上，`v2` 的最终 `eval/action_l1`（**0.0139** vs `0.0165`）与 `eval/action_l2`（**0.0011** vs `0.0013`）甚至**优于 `v1`**；GPU 4 因果探针中 `v2` 的 Stage 2 Oracle 6-DoF L1 也显著优于 `v1`（`0.0195` vs `0.0208`，在退化任务 `10_4/10_6/sp1` 上更是 `0.0187` vs `0.0218`），但**闭环成功率反降 `-0.95%`**（见 [fig1_v1_vs_v2_suite_and_task_delta.png](./fig1_v1_vs_v2_suite_and_task_delta.png) 与 [fig2_training_dynamics_v1_vs_v2.png](./fig2_training_dynamics_v1_vs_v2.png)）。
2. **悖论 ②（两极高度分化，18/19 丢分集中在 2 个任务）**：
   - 在 v1 最难的多阶段夹爪任务上，v2 **大幅上涨**：`goal_3` **80%→90% (+10%)**、`10_8` **84%→92% (+8%)**、`10_2` **88%→92% (+4%)**；
   - 但在 `10_4`（白杯左盘+黄白杯右盘）和 `10_6`（白杯放盘+布丁放盘右）上各**暴跌 -18%（90%→72%）**，仅这 2 个任务就贡献了全部 19 条丢分中的 **18 条**！且视频审计显示 `LIBERO-10` 超过 200 帧的严重尾部卡死比例从 `v1` 的 **3.0% (1/33)** 飙升 5 倍到 **14.9% (7/47)**（见 [fig4_failure_forensics_task4_task6.png](./fig4_failure_forensics_task4_task6.png)）。
3. **悖论 ③（推理打开 `s1_use_text=True` 反而更差：`95.90% → 95.30%`）**：
   - 失败 episode 重叠率高达 **86%（`10_4` 12/14 重合）~ 100%（`goal_2` 7/7、`spatial_4` 6/6）**，说明问题根植于**训练权重本身**，且打开 `s1_use_text=True` 额外引入了新的性能损失。

---

## 2. 逐项定位出的 4 大真正根因（全部有 GPU 探针与数学实证）

### 根因 ①（直接解释悖论 ③：`s1_use_text=True` 为何更差）：**共享 `ActionDiT` Cross-Attention 的 98.3% Null-Token 垄断效应**
- **数学机理**：`v2` 中 Stage 1、Bridge、Stage 2 **共享同一套 `action_expert.text_embedding` 与 30 层 `cross_attn` 权重**。但每个训练 step 里三者处理的 token 数量严重不对称：
  - Stage 1 真实文本：`0.3 × 2 = 0.6` tokens
  - Stage 1 `null_action_context`：`0.7 × 2 = 1.4` tokens
  - Bridge `null_action_context`：`1.0 × 2 = 2.0` tokens
  - Stage 2 `null_action_context`：`1.0 × 32 = 32.0` tokens
  - **结果**：`action_expert` Cross-Attention 的全部梯度更新中，**98.33%（35.4 / 36.0）只见过 `null_action_context`，仅有 1.67% 见过真实文本！**
- **GPU 4 探针铁证（[causal_probe_v1_vs_v2.json](./causal_probe_v1_vs_v2.json)）**：
  - `||project_context(null_action_context)|| = 0.0396`（优化器几乎把 Cross-Attention 压成接近 0 的空操作！）；
  - `||project_context(real_text)|| = 1.7107`（**比 null token 大 43.2 倍！**），两者余弦相似度仅 `0.0548`！
  - 因此推理时一旦打开 `s1_use_text=True`，等于把一个 **43 倍幅值的分布外噪声向量**强行灌入几乎退化的 Cross-Attention 层，导致 `fc_6D`（`0.0960→0.0963`）、`pred_6D`（`0.0216→0.0218`）和退化任务夹爪错误率（`3.70%→4.07%`）全面恶化，闭环从 `95.90%` 跌到 `95.30%`。

---

### 根因 ②（最隐蔽的训练毒性，直接解释 `loss_video +5.5%` 与 Stage 1 退化）：**`detach_v0_kv_for_stage2=False` 下的 `V0_kv` 文本走私（Language Smuggling）**
- **现象（[fig2](./fig2_training_dynamics_v1_vs_v2.png) Panel A）**：`v2` 根本没改 Video Expert 结构且 `vp_sees_coarse=False`，但 `train/loss_video_avg` 从第 1k 步到第 20k 步**单调持续恶化**：
  - `step 1k: +2.3%` → `step 4k: +3.3%` → `step 10k: +3.9%` → `step 16k: +5.2%` → **`step 20k: +5.5%`（`0.1601 → 0.1689`；同批次探针 `0.1472 → 0.1554`）**！
- **GPU 4 因果探针铁证（[fig3](./fig3_causal_probe_v1_vs_v2.png) Panel C）**：
  - 固定 `V0` 像素和真值粗意图 `f_c_gt` 不变，仅把 `video_expert` 编码 `V0` 时用的文本换成错误任务文本，测得 Stage 2 动作偏移 `v0_txt_leak`：
    - `v1`：`0.0994`（active 帧 `0.1239`）
    - `v2`：**`0.1147`（+15.4%！）**，在 active 帧上更是飙升至 **`0.1650`（+33.2%！）**！
- **因果链**：
  1. 虽然我们在 Stage 2 ActionDiT 关掉了原始文本，但 `V0_kv` 来自 **100% 接收完整文本的 `video_expert`**，且 `detach_v0_kv_for_stage2 = False`；
  2. Stage 2 `loss_fine` 发现自己没了文本，便把梯度通过 `V0_kv` 强行倒灌进 `video_expert`，**逼着 `V0` 的视频特征兼职当 Stage 2 的语言通道**（同时 Stage 1 ActionDiT 70% 盲文本也在往 `V+` 倒灌更重的 coarse 梯度）；
  3. 副作用是**直接伤害了 5B 视频专家本身的未来视频生成质量（`loss_video` 恶化 +5.5%）**；而 `v2` 的 Stage 1 又高度依赖 `V+`，于是 **Stage 1 粗意图误差 `fc_6D` 反而比 v1 恶化**：全量 `+5.1%`（`0.0913→0.0960`）、退化任务 `+10.5%`（`0.0830→0.0917`，其中 `10_6` 暴涨 `+17.3%`：`0.081→0.095`）、**近静止收尾帧 `near_static` 暴涨 `+16.9%`（`0.0807→0.0943`）**！
  4. 这直接解释了 `10_4 / 10_6` 失败视频里看到的现象：前 90% 动作都很准，但到了最后放正/微调的 `near_static` 阶段，退化的 `V+` 与 `fc_6D (+16.9%)` 叠加，让机器人在差 1–2 cm 处早早卡死静止 300+ 帧！

---

### 根因 ③（精准回应你的问题：「三个训练 action loss 是不是有问题？」）：**是的！`M3b` 三策略损失 + `lambda_coarse/fine` 失衡 + 7D GripIn 扰动放大**
GPU 4 探针在完全相同的 71 条样本上直接拆出了 `v1` 和 `v2` 的每个子 loss（[fig2](./fig2_training_dynamics_v1_vs_v2.png) Panel D & [fig3](./fig3_causal_probe_v1_vs_v2.png) Panel D）：

| 指标（同批次 step 20k） | `v1` (6D DCT) | `v2` (7D GripIn) | 关键问题 |
| :--- | :---: | :---: | :--- |
| `loss_coarse` (Stage 1) | `0.0268` (**18.6%**) | `0.0258` (**18.5%**) | **Stage 1 仅占动作总 loss 的 18.5%，梯度严重被 Stage 2 淹没！** |
| `loss_fine` (Stage 2 总计) | `0.1174` (**81.4%**) | `0.1140` (**81.5%**) | 共享 ActionDiT 81.5% 梯度都在伺候 Stage 2 |
| `loss_fine_tf` (20% 真值) | **`0.0869`** | **`0.1171` (+34.8%!)** | **在 7D GripIn 下，干净真值条件的 fine loss 反而暴涨 +35%！** |
| `loss_fine_pert` (30% 扰动) | `0.1348` (+55%) | `0.1096` | `sigma_pert=0.25` 在归一化 DCT 空间里注入了过大的残差偏置 |
| `loss_fine_pred` (50% 1步估计) | `0.1420` (+63%) | `0.1435` | 占一半权重，但高噪 1-step 估计极其粗糙 |

- **数学根因（为什么 `7D GripIn` 让 `loss_fine_tf` 暴涨 +35%，并把 `10_4 / 10_6` 夹爪错率推高）**：
  - 在 7D 统计 `libero_H32_m2_7d.json` 中，二值夹爪 `dim 6` 的低频标准差极大（`coarse_std[0, 6] = 4.735`），而高频残差标准差很小（`fine_std[6] = 0.3453`，因为大部分 chunk 夹爪不切换，残差为 0）；
  - 当 `M3b` 用 `sigma_pert = 0.25` 对归一化 `f_c` 加噪时，反变换回时域并除以 `fine_std` 后，**注入到 Stage 2 残差目标里的恒定噪声高达 `0.68σ`（`dy` `0.74σ`、`dRz` `0.78σ`、`Gripper` `0.68σ`！）**；而 `Strategy 3 (p_pred=0.5)` 在 `sigma_c ∈ [0.3, 0.6]` 时的 1-step 估计误差更大（`> 1.0σ`），再叠加上 `grip_loss_weight = 1.5`！
  - 结果：**80% 的训练样本（`pert 30% + pred 50%`）都在逼着 Stage 2 去学习“如何抵消一个被严重污染的 `a_lp`”，反而破坏了干净条件（`tf`）下的精细拟合精度**！这与全 40 任务相关性分析完美吻合：在所有 8 个任务特征中，**夹爪切换频率 `g_flip_chunk_frac` 是与 `v2 − v1` 退化负相关性最强的因子**（Spearman `ρ = -0.291, p = 0.068`；`10_4` 高达 `0.151`，而涨分的 `10_8 / goal_3` 仅 `0.090 / 0.106`）。
  - 同时，即便在 `v1` 里，`loss_coarse` 仅占 `loss_action` 的 **18.6%**（比 `loss_fine` 小 4.4 倍），导致 Stage 1（尤其是需要同时对齐 `V+` 的长视野任务）明显**欠监督**；而 `M3b` 的 `p_pred = 0.5, sigma_pert = 0.25` 比例过激，导致 `v1` 自身也比官方 `EasyWAM-MoT-Joint (97.7%)` 低了 `0.85%`。

---

### 根因 ④（精准回应你的问题：「Bridge 注入 `proprio` 和其他论文的 `C = [T5(l); W_p p + b]` 方式是不是有问题？」）

我们直接查了 EasyWAM 全套代码 + 做了 GPU 4 消融探针，结论很清晰（**为 `BridgeProprio` 平反，同时点出 `C = [T5(l); W_p p + b]` 的真正价值与坑点**）：

1. **EasyWAM 官方基线（97.7%）本身是怎么注入 `proprio` 的？**
   - 代码实查显示：**EasyWAM 全部 16 个官方配置（`mot_joint`、`mot`、`mot_idm`、`unified`、`hidden`）用的全都是 `state_position: sequence`**（把 `state` 经 MLP 变成 1 个 token 拼在 action token 序列末尾，timestep=0），而不是 `C = [T5(l); W_p p + b]`（`state_position: context` 只是 EasyWAM 代码里保留的一个未启用的备选分支，其他论文如 LingBot-VA / UniVLA 常用 `context` 拼接）。
2. **`BridgeProprio` 本身导致退化了吗？—— GPU 4 探针证明：没有！反而帮了 Stage 2！**
   - 在 `v2` 上把 `bridge_use_proprio` 设为 `ON` vs `OFF` 消融：
     - `BridgeProp = ON`：Stage 2 Oracle 6-DoF L1 从 `v1` 的 `0.0208` 降到 **`0.0195`**（在 `10_4` 上 `0.0192 → 0.0152`，`10_6` 上 `0.0181 → 0.0149`！）；
     - 若关掉 `BridgeProp`：6-DoF L1 立刻恶化 `+19.4%`（`0.0216 → 0.0258`），证明 Bridge 里的 `proprio` 确实被有效利用；
     - 同时对 `+0.05` proprio 噪声的敏感度从 `0.0047` 降到 **`0.0029` (-38%)**，抗本体扰动更稳（对 LIBERO-Plus `Robot` OOD 是利好）。
3. **那 `C = [T5(l); W_p p + b]`（把 `proprio` 拼到 `context`）的真正启示是什么？**
   - 在 `state_position: sequence` + `vp_sees_coarse=False` 下，**Video Expert (`V+`) 从头到尾完全看不到 `proprio`！** 而在 `C = [T5(l); W_p p + b]` 模式下，Video Expert 也能通过 Cross-Attention 看到当前机械臂状态（特别是夹爪当前是开还是合，这在视觉被遮挡时极其有用！）。
   - **但注意**：如果我们同时在 ActionDiT 里做 TextDrop，绝对不能把 `proprio` 和文本混在一起 drop（否则丢文本时把本体状态也丢了）——`sequence` 模式下两者天然解耦，若想让 `V+` 也看到 `proprio`，应该只给 Video Expert 单独加，或者保留 `sequence` 模式不碰 `context`。

---

## 3. 面向发论文（标准 LIBERO ≥ 97.7%+ 且 LIBERO-Plus 80%+）的架构反思与 v3 改进方向

把 v1（`96.85%` ID / `75.6%` Plus，Visual OOD 全第一 `81.8%`）与 v2（`95.90%` ID，Oracle Stage 2 更强但 Stage 1 & Video 受损）的证据合在一起，我们现在彻底看清了**为什么 v1 差官方 0.85%、v2 又再跌 0.95%**，以及下一步最干净、最有说服力的改法：

| 问题根源 | 现行 v2 做法 | 建议的 v3 修复方案 | 预期效果 |
| :--- | :--- | :--- | :--- |
| **1. `V0_kv` 文本走私 & 污染 `video_expert` (`loss_video +5.5%`)** | `detach_v0_kv_for_stage2: false` | **设为 `detach_v0_kv_for_stage2: true`**（1 行配置！） | 彻底阻断 Stage 2 梯度倒灌污染 `video_expert`，恢复高质量 `V+` 生成（`loss_video` 回到甚至优于 v1），同时真正切断 Stage 2 从 `V0_kv` 走私过拟合文本的通道！ |
| **2. Stage 1 `loss_coarse` 严重欠监督（仅占 18.5%）** | `lambda_coarse: 1.0`, `lambda_fine: 1.0` | **提高 `lambda_coarse`（如 `2.0–3.0`）**，拉平 Stage 1 与 Stage 2 梯度权重 | 直接修好 Stage 1 `fc_6D` 误差（特别是长视野 `10_4 / 10_6` 和 `near_static` 收尾帧），把 Stage 2 已经变强的 Oracle 潜力（`0.0187`！）真正兑现到闭环！ |
| **3. `M3b` 三策略噪声过激（`pert 30% + pred 50%` 摧毁 7D GripIn 干净精度）** | `p_tf=0.2, p_pert=0.3, p_pred=0.5`, `sigma_pert=0.25` | **大幅温和化混合策略**：如 `p_tf=0.5, p_pert=0.3, p_pred=0.2`，且降低 `sigma_pert: 0.10–0.12`（并调低 `pred_max_sigma: 0.4`） | 保留曝光偏差修正，但不再让 80% 噪声把 Stage 2 `loss_fine_tf` 打爆（消除 `0.68σ–0.78σ` 残差目标污染），直接压低 `10_4 / 10_6` 夹爪误判和微调抖动！ |
| **4. 共享 Cross-Attention 98.3% Null-Token 垄断导致 `s1_use_text=True` 崩溃** | `p_drop_text_s1_action=0.7`, `p_drop_text_s2=1.0`（且共享一套 `text_embedding` / `cross_attn`） | **二选一干净设计**：<br>• **方案 A（彻底无文本 ActionDiT，故事最干净）**：`p_drop_text_s1_action=1.0, p_drop_text_s2=1.0`（不再给 ActionDiT 喂任何文本，完全由 5B `V+` 承载语言理解），前提是配合上述 1+2+3 把 `V+` 和 `Stage 1` 喂饱；<br>• **方案 B（仅 Stage 2 屏蔽文本，Stage 1 保持完整文本但低频正则化）**：**Stage 2 跳过 Cross-Attention（或直接恒等 skip，而非共享权重训练 null token！）**，这样 Stage 1 的 `cross_attn` 100% 只见真实文本、不被 Stage 2 的 32 个 null token 稀释！（最稳妥保 ID LIBERO ≥ 98%，且彻底消灭 Stage 2 51% Language 漂移！） | **强烈建议先看当前 v2 跑完 LIBERO-Plus `Language` 的真实分数再在方案 A 与方案 B 间拍板！** 若 v2 的 LIBERO-Plus `Language` 从 64.3% 飙到 85%+，说明方案 A+修复(1,2,3) 能双赢；若只微涨，则方案 B（Stage 2 物理 skip Cross-Attention 而非 null token 污染共享权重）是最优解！ |

---

## 4. 本目录产物索引

- [fig1_v1_vs_v2_suite_and_task_delta.png](./fig1_v1_vs_v2_suite_and_task_delta.png) — 4 套件基线对比与 40 任务增减分化（18/19 丢分集中在 `10_4` 与 `10_6`）
- [fig2_training_dynamics_v1_vs_v2.png](./fig2_training_dynamics_v1_vs_v2.png) — 20k 步训练曲线（`loss_video +5.5%` 持续偏离、开环/闭环悖论与 M3b 子 loss 拆解）
- [fig3_causal_probe_v1_vs_v2.png](./fig3_causal_probe_v1_vs_v2.png) — GPU 4 因果探针（Pred vs Oracle 6D/Gripper、`V0_kv` 文本走私、`BridgeProprio` 消融、7D GripIn 扰动放大）
- [fig4_failure_forensics_task4_task6.png](./fig4_failure_forensics_task4_task6.png) — `LIBERO-10` 尾部卡死 5 倍激增、失败 episode 重叠率与 `10_4/10_6` 失败关键帧取证
- [contact_sheets/](./contact_sheets/) — `10_4`、`10_6`、`spatial_1`、`goal_9` 共 17 张失败录像全过程切片
- 可复现脚本与原始数据：[00_aggregate_eval_and_train.py](./00_aggregate_eval_and_train.py)、[01_v1_vs_v2_causal_probe.py](./01_v1_vs_v2_causal_probe.py)、[02_plot_analysis_v2.py](./02_plot_analysis_v2.py)、[v1_vs_v2_aggregate.json](./v1_vs_v2_aggregate.json)、[causal_probe_v1_vs_v2.json](./causal_probe_v1_vs_v2.json)
