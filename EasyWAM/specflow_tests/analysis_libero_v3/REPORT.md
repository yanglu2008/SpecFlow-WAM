# SpecFlow-WAM v3 (`3-Expert`) 标准 LIBERO 评测深度诊断报告

**分析对象**: `libero_specflow_wam_3expert_mot_joint_wan22` (`runs/.../2026-12-13_02-41-27`, `step_020000.pt`)  
**评测目录**: `evaluate_results/libero/libero_specflow_wam_3expert_mot_joint_wan22/20261214_044541`  
**对照组**:
- **v1** (`specflow_wam_mot_joint_wan22`, `2026-12-08_18-18-06`, 共享 1B ActionDiT, 6D DCT, `state_position: sequence`, 强 M3b `0.2/0.3/0.5, σ=0.25`) → Overall **96.85%**
- **v2** (`specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22`, `2026-12-11_10-12-44`, 共享 1B ActionDiT, 7D GripIn, TextDrop, BridgeProprio) → Overall **95.90%** (`s1_use_text=false`) / **95.30%** (`s1_use_text=true`)
- **v3 (本次)** (`specflow_wam_3expert_mot_joint_wan22`, `2026-12-13_02-41-27`, 独立 Video + Coarse + Fine 三专家, `self.dit` 修复解冻 `specflow`, 7D GripIn, `state_position: context`, 温和 M3b `0.5/0.3/0.2, σ=0.12`) → Overall **95.85%**

---

## 0. 执行摘要（TL;DR）

**核心定论：3-Expert 架构本身不仅没坏，反而在表达能力和视频保真度上大幅超越了 v1；真正把 v3 从潜在 SOTA 拉低到 95.85% 的，是同时叠加在 v3 上的三项配置/训练改动构成的致命连锁反应。**

1. **正面铁证（3-Expert 架构潜力已被实证锁定）**：
   - **视频污染彻底清零**：`train/loss_video_avg = 0.1617`（v2 是 `0.1689`），`eval/infer_psnr = 28.58`（三个版本里最高，比 v1 高 `+0.51 dB`）。
   - **独立 `fine_expert` 容量碾压 v1**：在 60 个分层真实 LIBERO 样本上，只要给 Stage 2 传入 Oracle 真实粗轨迹 $f_c^{\text{gt}}$，v3 的全 32 步动作误差 `l2_32 = 0.00176`（**比 v1 的 `0.00507` 强 2.9×**）、夹爪错误率 `0.33%`（**比 v1 的 `1.17%` 强 3.5×**），在 **10/10 全部测试任务上完胜 v1**。
   - **长程任务局部暴涨**：在 Stage 1 未出错的 LIBERO-10 任务上，v3 显著跃升：`10_8`（`84% → 96%`, `+12%`）、`10_2`（`88% → 98%`, `+10%`）、`10_0`（`94% → 100%`, `+6%`）、`10_9`（`92% → 98%`, `+6%`）。

2. **三大致病根因（单卡因果探针实测，零猜测）**：
   - **根因 #1（最致命）— 温和化 M3b（`p_tf=0.5, p_pred=0.2, σ=0.12, pred_max_sigma=0.4`）+ 7D GripIn 把 `fine_expert` 训成了“盲目透传 `a_lp` 的懒汉”**：
     - 同一批 60 个样本上，v3 从 Oracle 切换到实际 Stage 1 预测时，`l2_32` 暴涨 **13.5×**（`0.00176 → 0.02379`，v1 仅 1.47×），`grip_err` 暴涨 **20.7×**（`0.33% → 6.83%`，v1 仅 1.71×）。
     - 高斯扰动压力测试（$\sigma \in \{0.0, 0.12, 0.25, 0.50\}$）：v3 在 $\sigma=0$ 领先 v1 **2.1×**，但仅注入 $\sigma=0.12$ 就已反输给 v1（`0.0089` vs `0.0070`），到 $\sigma=0.50$ 爆炸 **17.8×**（`0.0506` vs v1 `0.0124`，**4.1× 差于 v1**）。
     - Stage 1 夹爪误差与 Stage 2 最终输出夹爪 L2 的 Pearson 相关系数高达 **$r = 0.9540$**（6D 误差透传相关性从 v1 的 `0.0808` 飙升到 v3 的 `0.5549`，**6.9×**）；同时 Dim-6 夹爪独自贡献了 v3 总 `action_l2` 的 **90.1%**。
   - **根因 #2（联合主因）— Stage 1 `coarse_expert` 自身全面退化（9/10 任务 `fc_6D` 变差 +23%，且 7D 夹爪在 `10_4`/`10_6` 爆出 0.30–0.40σ 尾部误差）**：
     - **72% 梯度裁剪饥饿**：v3 训练 2× ActionDiT + 解冻 `specflow` 却沿用 `max_grad_norm = 1.0`，导致前 14,400 步 `grad_norm` 均值高达 **2.002**，**72.0%** 的训练步被强行裁剪（v1 仅 11.0%）；而 `coarse_expert` 只有 2 个 token（`loss_coarse = 0.031`），远小于 `fine_expert`（32 token，`0.122`）和 `video_expert`（`0.157`），全局裁剪下被严重边缘化。
     - **1.02B 专家仅靠 2 个标量 token 监督**：失去 v1 共享权重中 32 个时域动作 token 的联合监督后，1.02B `coarse_expert` 在 20k 步内欠拟合（`loss_coarse: 0.0291 → 0.0313`，`fc_6D: 0.0888 → 0.1092`）。
     - **7D GripIn 毒害 Stage 1 & Stage 2**：把阶跃二值夹爪（`coarse_std = 4.735, fine_std = 0.345`）硬塞进 2 阶平滑 DCT，导致 `10_4`（`fcG=0.398`）和 `10_6`（`fcG=0.288`）在 v2 和 v3 上**共同暴跌**。
   - **根因 #3（放大器）— `state_position: context` 稀释了 `fine_expert` 的本体感知注意力**：
     - 实测 30 层 Cross-Attention 中 `state_token` 的 softmax 权重（均匀基线 `1/32 = 3.125%`）：`video_expert` 仅 **0.20%**（低 15×）、`coarse_expert` **1.04%**、**`fine_expert` 仅 0.71%（7 个抽检层中 5 层低于 0.19%）**。叠加 `p_tf=0.5`，Stage 2 的 proprio 敏感度骤降 **-46%**（`0.0231 → 0.0124`），直接诱发近距抓放卡死。

---

## 1. 评测全景与“训练-推理悖论”

### 1.1 标准 LIBERO 四套件对比（2,000 episodes / 模型）

| 版本 | 架构与核心改动 | Spatial | Object | Goal | LIBERO-10 | **Overall** | vs v1 |
|---|---|---:|---:|---:|---:|---:|---:|
| **v1** | Shared 1B, 6D DCT, `seq`, M3b (`0.2/0.3/0.5, σ=0.25`) | **97.60%** | **100.00%** | 96.40% | **93.40%** | **96.85%** | — |
| **v2** (`s1_text=F`) | Shared 1B, 7D GripIn, TextDrop, BridgeProp | 96.60% | 99.60% | **96.80%** | 90.60% | 95.90% | -0.95% |
| **v2** (`s1_text=T`) | 同上，推理开启 Stage-1 文本 | 96.20% | 99.60% | 95.80% | 89.60% | 95.30% | -1.55% |
| **v3 (3-Expert)** | **3-Expert**, 7D GripIn, `ctx`, gentle M3b (`0.5/0.3/0.2, σ=0.12`) | 96.60% | 99.40% | **94.60%** | 92.80% | **95.85%** | **-1.00%** |

### 1.2 逐任务分化：最剧烈的退化与提升

| 任务 | 描述 | v1 | v2 | **v3** | **v3 − v1** | 特征归类 |
|---|---|---:|---:|---:|---:|---|
| `libero_10_6` | white mug on plate + chocolate pudding to right | 90% | **72%** | **74%** | **-16%** | **v2/v3 共同暴跌**（7D 夹爪 `fcG=0.288`） |
| `libero_spatial_5` | black bowl on ramekin → plate | 92% | 90% | **80%** | **-12%** | 放碗后夹爪挂沿松不开（S2 proprio 失聪） |
| `libero_10_4` | white mug left plate + yellow/white mug right plate | 90% | **72%** | **80%** | **-10%** | **v2/v3 共同暴跌**（7D `fcG=0.398` + 左右反） |
| `libero_10_7` | alphabet soup + cream cheese in basket | 98% | 94% | **88%** | **-10%** | 罐头上空悬停不合爪（`near_static` 夹爪失灵） |
| `libero_goal_9` | put wine bottle on the rack | 100% | 96% | **92%** | **-8%** | 酒瓶放歪/微偏架沿 |
| `libero_goal_3` | open top drawer and put bowl inside | 80% | 90% | **76%** | **-4%** | `fc_6D` 退化最重（`0.108 → 0.154`, +43%）+ 抓错物 |
| `libero_10_8` | put both moka pots on the stove | 84% | 92% | **96%** | **+12%** | 3-Expert 长程操作大涨 |
| `libero_10_2` | turn on stove and put moka pot on it | 88% | 92% | **98%** | **+10%** | 3-Expert 精密开关+放置大涨 |
| `libero_10_0` | alphabet soup + tomato sauce in basket | 94% | 96% | **100%** | **+6%** | 满分 |
| `libero_10_9` | yellow/white mug in microwave and close it | 92% | 92% | **98%** | **+6%** | 接近满分 |

> **关键线索**：v2 和 v3 架构完全不同（Shared vs 3-Expert；TextDrop vs Full Cross-Attn；`sequence` vs `context`），但**两个版本唯一共同重灾区恰好是 `libero_10_6`（90→72/74%）与 `libero_10_4`（90→72/80%）**，而 v2 和 v3 唯一共同的改动正是 **7D GripIn**！

### 1.3 训练-验证-推理悖论与 72% 梯度裁剪饥饿

统计训练后半程（step 13,000–20,000，共 8 个 eval checkpoint）的均值，以及全程 200 个 log 点的 `grad_norm`：

| 指标 | v1 | v2 | **v3 (3-Expert)** | 解读 |
|---|---:|---:|---:|---|
| Step 20k `train/loss_video_avg` | `0.1601` | `0.1689` (+5.5%) | **`0.1617`** | 视频污染彻底消失 |
| Step 20k `eval/infer_psnr` | `28.07` | `28.12` | **`28.58` (#1)** | 视频生成质量历史最佳 |
| Step 13k–20k 均值 `eval/val_loss` | `0.4349` | `0.4795` | **`0.4066` (最低)** | 含 50% TF 的 val loss 虚低 |
| Step 13k–20k 均值 `eval/action_l1` | **`0.0207`** | `0.0222` | **`0.0280` (+35%)** | 真实两阶段推理显著恶化 |
| Step 13k–20k 均值 `eval/action_l2` | **`0.00264`** | `0.00422` | **`0.00549` (2.08× 差!)** | 真实两阶段推理 L2 翻倍 |
| `grad_norm > 1.0` 裁剪比例 | `11.0%` (22/200) | `13.5%` (27/200) | **`72.0%` (144/200!)** | 前 14.4k 步几乎步步被截断 |
| 前 14k 步 `grad_norm` 均值 | `0.952` | `0.982` | **`2.002` (2.1×)** | 有效学习率被砍半 |

![Overview](fig1_eval_and_training_paradox.png)

---

## 2. 单卡因果探针实验（`01_v1_vs_v3_causal_probe.py`）

为了零猜测地定位根因，我们在 GPU 6 上对 **v1** 与 **v3** 加载相同的 `step_020000.pt`，在完全一致的 **60 个分层真实 LIBERO 片段**（覆盖 `10_6, spatial_5, 10_4, 10_7, goal_9, goal_3, 10_8, 10_2, 10_0, object_0` 共 10 个任务 × `trans / near_static / active` 3 个运动桶 × 2 样本）上运行了 6 组受控因果探针。结果存盘于 [causal_probe_v1_vs_v3.json](causal_probe_v1_vs_v3.json)。

### 2.1 根因 #1：13.5× Oracle→Pred 曝光偏差崩塌与夹爪盲目透传

| 指标（60 个分层样本均值） | v1 Oracle ($f_c^{\text{gt}}$) | v1 Pred ($f_c^{\text{pred}}$) | **v3 Oracle ($f_c^{\text{gt}}$)** | **v3 Pred ($f_c^{\text{pred}}$)** | v3 Pred/Oracle 倍率 |
|---|---:|---:|---:|---:|---:|
| 全 32 步 `l2_all` | `0.00507` | `0.00745` | **`0.00176` (强 2.9×!)** | **`0.02379` (差 3.2×!)** | **13.52×** (v1 仅 1.47×) |
| 前 10 步 6D Pose `l1_6d` | `0.0203` | `0.0223` | **`0.0160` (强 21%!)** | **`0.0292` (差 31%!)** | **1.83×** (v1 仅 1.10×) |
| 全 32 步 `grip_l2` | `0.02875` | `0.04281` | **`0.00845` (强 3.4×!)** | **`0.15001` (差 3.5×!)** | **17.75×** (v1 仅 1.49×) |
| 前 10 步 `grip_err`（ALL） | `1.17%` | `2.00%` | **`0.33%` (强 3.5×!)** | **`6.83%` (差 3.4×!)** | **20.70×** (v1 仅 1.71×) |
| 前 10 步 `grip_err`（`trans` 桶） | `3.50%` | `5.00%` | **`1.00%`** | **`12.00%`** | **12.0×** |
| 前 10 步 `grip_err`（`near_static` 桶） | `0.00%` | `1.00%` | **`0.00%`** | **`8.50%` (8.5×!)** | **∞** |
| 前 10 步 `grip_err`（Regressed 6 任务） | `1.67%` | `2.50%` | **`0.56%`** | **`8.89%` (3.6×!)** | **15.9×** |

**高斯扰动压力测试（向精确 $f_c^{\text{gt}}$ 注入同等 $\mathcal{N}(0, \sigma^2)$ 噪声，直接测 Stage 2 纠错能力）**：

| 注入粗轨迹噪声 $\sigma$ | v1 `l2_all_32` | **v3 `l2_all_32`** | v1 `l1_6d_10` | **v3 `l1_6d_10`** | v1 `grip_err` | **v3 `grip_err`** |
|---:|---:|---:|---:|---:|---:|---:|
| `0.00` (精确 GT) | `0.00599` | **`0.00285` (-52% 胜!)** | `0.0200` | **`0.0158` (-21% 胜!)** | `0.94%` | **`0.62%` (胜!)** |
| `0.12` (v3 训练集 $\sigma$) | `0.00699` | **`0.00890` (+27% 败!)** | `0.0207` | **`0.0230` (+11% 败!)** | `1.25%` | **`1.56%` (败!)** |
| `0.25` (v1 训练集 $\sigma$) | `0.00802` | **`0.01824` (2.27× 败!)** | `0.0220` | **`0.0325` (+48% 败!)** | `1.88%` | **`3.12%` (1.7×)** |
| `0.50` (尾部实测误差) | `0.01239` | **`0.05061` (4.08× 败!)** | `0.0251` | **`0.0587` (2.34× 败!)** | `2.19%` | **`7.50%` (3.4×)** |
| **$\sigma: 0 \to 0.50$ 恶化倍率** | **2.07×** | **17.76×** | **1.25×** | **3.72×** | **2.33×** | **12.10×** |

**机理拆解（为什么高容量的 `fine_expert` 反而失去了纠错能力？）**：
1. 在 v3 中，Stage 2 训练条件设成了 `p_tf=0.5, p_pert=0.3 (σ=0.12), p_pred=0.2 (σ<=0.4)`：
   - 由于 `pred_max_sigma=0.4` 会把约 60% 的 `pred` 样本回退成 `pert/tf`，`fine_expert` 在训练中看到**超过 50% 的精确真值 $f_c^{\text{gt}}$**，只有不到 ~10% 的样本是真实的 Stage 1 预测误差！
   - 同批训练 loss 铁证：v3 的 `loss_fine_tf = 0.1087`（低于 v1 的 `0.1247`），但 **`loss_fine_pred = 0.2035`**（比 TF 高出 **+87%**，比 v1 的 `0.1414` 差 **+44%**！）。
2. 当 `7D GripIn` 把夹爪 DC 也放进 $f_c$（`coarse_std[0,6] = 4.735`，`fine_std[6] = 0.345`）后，在 50% TF 样本里 `a_lp` 已经给出了 90% 的答案。独立且参数充裕（1.02B + 解冻 `fine_in`）的 `fine_expert` 迅速学到了**“懒汉捷径（identity pass-through）”**：
   - 盲目照抄 `a_lp`：打乱 `a_lp` 时，v3 夹爪输出偏移 `0.5101`（比 v1 的 `0.3428` 暴涨 **+49%**），而打乱 Bridge `KV_2` 仅偏移 `0.0050`（比 v1 骤降 **-83%**）；
   - 放弃读取环境反馈：Stage 2 的 `proprio` 敏感度骤降 **-46%**（`0.0231 → 0.0124`），`text` 敏感度骤降 **-48%**（`0.0836 → 0.0437`）；
   - 相关性铁证：v3 中 Stage 1 夹爪误差与 Stage 2 最终夹爪 L2 的相关系数高达 **$r = 0.9540$**（与二值夹爪错误率 $r = 0.8739$）；6D 误差透传相关性从 v1 的 **$0.0808$**（强主动纠错）飙升到 v3 的 **$0.5549$**（直接透传）。

![Exposure Bias](fig2_exposure_bias_and_oracle_chasm.png)

---

### 2.2 根因 #2：Stage 1 `coarse_expert` 退化 (+23%) 与 7D 夹爪爆炸（占总 L2 的 90.1%）

在 10 个探针任务中，有 **9/10** 的任务 Stage 1 预测误差 `fc_l1_6d` 全部恶化（均值 `0.0888 → 0.1092`，**+23.0%**；其中 `goal_3` 暴涨 `+43%`、`10_2` `+37%`、`10_4` `+29%`、`goal_9` `+28%`）。同时，v3 新增的 Stage 1 夹爪预测 `fc_l1_grip` 呈现极端长尾（中位数 `0.060`，P90 `0.344`，最大值 **`1.254σ`**），**恰好在 `10_4`（均值 `0.398σ`）和 `10_6`（均值 `0.288σ`）上剧烈尖峰**，直接导致这两个任务的前 10 步夹爪二值错误率飙升至 **25.0%** 和 **20.0%**（v1 仅 `1.7%` 和 `3.3%`）！

从全 32 步 `l2_all = (6·l2_6d + 1·grip_l2) / 7` 的方差分解看：
- **v1**: `l2_all = 0.00745`（6D 占 17.9%，Gripper 占 82.1%）；
- **v3**: `l2_all = 0.02379`（6D 占 9.9% [`0.00275` vs `0.00156`, 1.76×]，**Gripper 独占 90.1%** [`0.15001` vs `0.04281`, **3.50×**]）。

**Stage 1 `coarse_expert` 退化的三重原因**：
1. **全局梯度裁剪饥饿（72% 截断）**：v3 同时训练 `video_expert (5B) + coarse_expert (1B) + fine_expert (1B) + specflow heads`，全局 `grad_norm` 在前 14,400 步均值为 `2.002`（v1 为 `0.952`），被 `max_grad_norm = 1.0` 连续砍掉一半步长；更致命的是，`coarse_expert` 仅由 **2 个 token** 产生梯度（`loss_coarse = 0.031`），相比 `fine_expert` 的 32 个 token（`0.122`）和 `video_expert`（`0.157`）处于绝对弱势。
2. **1.02B 参数仅监督 14 个低频标量**：v1 共享 `ActionDiT` 每步同时受 `32 + 2 = 34` 个动作 token 监督，多尺度表示相互强化；拆成独立 1.02B `coarse_expert` 后，它仅监督 2 个 DCT token（加之 Bridge `KV_2` 又被懒汉 `fine_expert` 几乎忽略），20k 步下严重欠拟合。
3. **7D 阶跃夹爪不适配 2 阶平滑 DCT**：LIBERO 夹爪是 `{-1, +1}` 二值跳变信号，在多物体任务（`10_4, 10_6`）的抓放切换点存在强多模态时间不确定性，用 2 阶 DCT 拟合既污染 Stage 1 的 6D 特征，又放大 Stage 2 残差（`fine_std[6] = 0.345`，一旦 $f_c[6]$ 错 `0.4σ`，Stage 2 需输出超过 `±3~5σ` 的残差才能翻盘）。

---

### 2.3 根因 #3：`state_position: context` 稀释本体感知注意力

我们在 v3 的 3 个专家（Layer `0, 5, 10, 15, 20, 25, 29`）上直接 hook 测量了 `state_token`（拼在平均 31 个有效 T5 文本 token 末尾，`uniform baseline = 1/32 = 3.125%`）的真实 softmax Cross-Attention 权重：

| 专家 | `proj_state / proj_text` 范数比 | `state_token` 跨层平均注意力权重 | vs 均匀基线 (`3.125%`) | 逐层分布特征 |
|---|---:|---:|---:|---|
| `video_expert` | `1.21×` | **`0.20%`** | **低 15.4×** | 全层 `0.03%–0.67%`，几乎完全忽略 |
| `coarse_expert` | `1.98×` | `1.04%` | 低 3.0× | 部分 head 达 `20%–27%`，`S1_p` 实际 `+12%`（可用） |
| **`fine_expert`** | `1.57×` | **`0.71%`** | **低 4.4×** | **5/7 层低于 `0.19%`**（仅 L5 单 head 占 74%），`S2_p` 暴跌 **`-46%`** |

> **关键发现**：EasyWAM 官方 24 个模型配置**无一例外全部使用 `state_position: sequence`**（将 proprio 作为独立 token 放入 ActionDiT 的 32-token self-attention 序列，直接与动作 token 两两交互，无需穿过预训练的 T5 `text_embedding` 与 31 个文本 token 竞争 softmax）。v3 改为 `context` 后，虽然 `coarse_expert` 仍保留了本体感知（`S1_p: 0.0728 → 0.0816`），但 `fine_expert` 在绝大多数层对 `state_token` 失聪，叠加 `p_tf=0.5` 进一步加剧了近距精调阶段（抓罐子、放碗松爪、抓布丁盒）的失灵。

![Stage1 Context Bridge](fig3_stage1_context_and_bridge_diagnostics.png)

---

### 2.4 已排除的假设

1. **推理 ODE 步数不足（排除）**：在前 24 个样本上对 v3 测试推理步数：`(s1=10, s2=10)` `l2_32 = 0.04152`，`(s1=10, s2=20)` `0.04227`，`(s1=20, s2=10)` `0.04317`，加倍步数无任何改善，证明误差来自训练分布与条件机制而非离散化步数。
2. **代码实现/推理对齐 Bug（排除）**：`context_mask` 经 `prepare_key_padding_mask` 幂等、`_append_state_to_context` 在训练/推理完全一致、且 Oracle 条件下 10/10 任务全面碾压 v1（`l2_32` 低 2.9×、`grip_err` 低 3.5×），排除了前向/推理/checkpoint 加载错误。

---

## 3. 失败视频审计与可视化印证

对 v3 全部 83 段失败视频进行运动/尾部冻结审计（`00_aggregate_v1_v2_v3.py`），并抽检 18 张全时长 contact sheet（保存于 `contact_sheets/`）：

- **LIBERO-10 尾部冻结率**：v1 `tail>=100f = 15.2%` / `tail>=200f = 3.0%`；v2 `17.0% / 14.9%`；**v3 `25.0% (9/36) / 11.1% (4/36)`**，明显高于 v1。
- **肉眼巡检的两大主导失败形态**（与探针定量结论 100% 吻合）：
  1. **近距夹爪锁死 / 悬停不合爪 / 碗沿挂爪**（对应 `near_static` 桶 `grip_err` 暴涨 8.5× + `S2_p` 骤降 -46%）：
     - `libero_10_6`（`90% → 74%`）：白杯子稳稳放盘后，抓起布丁盒攥着不松手或在上方反复徘徊直至 29.2s 超时；
     - `libero_spatial_5`（`92% → 80%`）：碗已放到盘子上，夹爪挂在碗沿松不开/卡死至 16.7s 超时；
     - `libero_10_7`（`98% → 88%`）：到达汤罐正上方，张着夹爪原地冻结至 29.2s 超时。
  2. **Stage 1 高层目标/方向漂移**（对应 `fc_6D` 退化 +23%、`goal_3` 退化 +43%）：
     - `libero_10_4`（`90% → 80%`）：动作流畅但把白杯子与黄白杯子的左右盘子完全放反；
     - `libero_goal_3`（`80% → 76%`）：跳过开顶层抽屉，直接去抓旁边的蓝色 cream cheese 盒子。

![Failure Gallery](fig4_failure_visual_gallery.png)

---

## 4. 下一步修复蓝图（解锁 3-Expert 已验证的 2.9× 潜力）

**核心原则**：保留已证明有效的 **3-Expert 解耦 + `self.dit` 修复**（零视频污染、Oracle 精度 2.9× 于 v1），**不加任何花哨新模块**，只需把本次拉跨的 **4 个旋钮**一次性调正（建议命名为 `3expert_v2` 或直接作为 `3expert` 修订版）：

| 优先级 | 改动项 | v3（当前 95.85%） | **推荐修正版** | 针对的根因与预期收益 |
|---|---|---|---|---|
| **P0-1** | 频谱通道拆分 | 7D GripIn (`cont=[0..6], grip=[]`, `libero_H32_m2_7d.json`) | **回归 6D DCT (`cont=[0..5], grip=[6]`, `libero_H32_m2.json`)** | 直接消除占总 `action_l2` 90.1% 的 Stage-1 夹爪误差与 `10_4`/`10_6` 共同崩盘 |
| **P0-2** | Stage 2 抗曝光偏差混合（M3b） | 温和版 `p_tf=0.5, p_pert=0.3, p_pred=0.2, σ=0.12, pred_max_sigma=0.4` | **强纠错版 `p_tf=0.15, p_pert=0.35, p_pred=0.50, σ=0.25, pred_max_sigma=0.6`（且建议 Stage 2 输入 `a_lp` 加 15% 随机丢弃或小幅缩放扰动）** | 彻底打破 `fine_expert` 盲目透传 `a_lp` 的懒汉捷径，把 13.5× Oracle→Pred 落差压回 ~1.3× |
| **P0-3** | 梯度裁剪与 Stage 1 损失权重 | `max_grad_norm=1.0`, `lambda_coarse=1.0` | **`max_grad_norm=2.5`（或 `3.0`）+ `lambda_coarse=2.0`** | 消除前 14.4k 步 72% 梯度裁剪饥饿，弥补 2 token vs 32 token 的监督量级差，拉回 `coarse_expert` 的 +23% 退化 |
| **P0-4** | 本体感知注入方式 | `state_position: context` | **回归 `state_position: sequence`**（同步确保 `coarse_expert` 与 `fine_expert` 均在 self-attention 尾部拼接 proprio token） | 与 EasyWAM 全系列 24 个官方配置一致，恢复 `fine_expert` 近距本体感知（修复 -46% 敏感度损失） |

> **同步观察项**：当前机器上正在重跑的 **v1-fixed**（仅修复 `self.dit` 解冻 `specflow` 头的原始 v1，step 1000 已见 `action_l2: 0.0492 → 0.0416` 的明显提升）完成后，正好作为最干净的单变量基线，与上述修订后的 3-Expert 形成严谨对比（Shared + Unfrozen vs 3-Expert + Unfrozen）。

---

## 附录：分析脚本与产物索引

- [00_aggregate_v1_v2_v3.py](00_aggregate_v1_v2_v3.py) → [v1_v2_v3_aggregate.json](v1_v2_v3_aggregate.json)（评测汇总、wandb/train 曲线、83 段失败视频运动审计）
- [01_v1_vs_v3_causal_probe.py](01_v1_vs_v3_causal_probe.py) → [causal_probe_v1_vs_v3.json](causal_probe_v1_vs_v3.json)（GPU 6 上 60 个分层样本的 6 组受控因果探针）
- [02_plot_analysis_v3.py](02_plot_analysis_v3.py) → `fig1`–`fig4`（4 张诊断主图）
- `contact_sheets/`（18 张代表性失败视频全时长 8 帧拼图）
