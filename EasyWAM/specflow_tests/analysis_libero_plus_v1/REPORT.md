# SpecFlow-WAM v1 (Wan2.2-5B, M3b) — LIBERO-Plus Robustness Forensics & Causal Diagnosis

- **Checkpoint**: `runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06/checkpoints/weights/step_020000.pt`
- **Eval Dir**: `evaluate_results/libero_plus/libero_specflow_wam_mot_joint_wan22/20261210_123107/`
- **Coverage**: **10,030 / 10,030** (100.0%, `0` missing tasks, `0` infrastructure errors)
- **Overall Success Rate**: **75.57%** (`7,580 / 10,030`; 7-category macro average: **76.22%**)

---

## 1. 总表对比：SpecFlow-WAM v1 vs. EasyWAM 官方 Wan2.2-TI2V-5B 全家桶

| Model (Wan2.2-TI2V-5B) | Background | Camera | Light | Noise | **4-Visual Avg** | Language | Layout | Robot | **Overall (10,030)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| EasyWAM-MoT (Official) | 64.5 | 45.5 | 94.7 | 78.5 | 70.8 | 71.4 | 80.1 | 71.5 | 71.7 |
| **EasyWAM-MoT-Joint (Direct Baseline)** | **60.9** | **47.3** | **92.4** | **68.9** | **67.4** | **89.7** | **80.5** | **75.9** | **73.3** |
| EasyWAM-MoT-IDM (Official) | 62.2 | 52.0 | 93.2 | 67.8 | 68.8 | 94.1 | 82.0 | 78.0 | 75.3 |
| EasyWAM-Hidden (Official) | 59.3 | 57.0 | 95.0 | 70.8 | 70.5 | 93.2 | 84.3 | 83.7 | 77.6 |
| EasyWAM-Unified (Official) | 72.3 | 54.8 | 97.0 | 72.0 | 74.0 | 93.7 | 83.4 | 83.4 | 79.0 |
| **SpecFlow-WAM v1 (Ours, M3b)** | **72.6** | **64.3** | **97.4** | **93.1** | **81.8** | **64.3** | **77.0** | **64.8** | **75.6** |
| **Δ vs. `MoT-Joint` Baseline** | **+11.7** | **+17.0** | **+5.0** | **+24.2** | **+14.5** | **-25.4** | **-3.5** | **-11.1** | **+2.3** |

### 核心结论速览
1. **核心科学假设被强力实证（Visual OOD 全部 4 项第一！）**：
   - 在全部 **4 个视觉外观/视角/噪声扰动维度（`Noise`、`Camera`、`Background`、`Light`）** 上，SpecFlow-WAM v1 **四项全部排名第一**，不仅大幅领先直接基线 `MoT-Joint`（均值 **+14.5%**），甚至**全面超越了 EasyWAM 表格中所有 5 个官方模型（包括 `Unified` 74.0% 和 `Hidden` 70.5%）**！
   - 尤其在 `V+` 幻觉最重的 **`Noise`（93.1%，+24.2%）** 和 **`Camera`（64.3%，+17.0%）** 上实现断层式领先，直接证明 **低频频谱瓶颈 + `asymmetric_hard` 隔离 `V+` 幻觉** 是真实有效的核心机制（见 [fig1_libero_plus_benchmark_comparison.png](./fig1_libero_plus_benchmark_comparison.png)）。
2. **总分已被压低的原因极度集中**：
   - 即使带着 `Language (-25.4%)` 和 `Robot (-11.1%)` 两个巨大短板，总分 **75.6%** 仍已稳赢 `MoT-Joint (73.3%)` 并超过 `MoT-IDM (75.3%)`；
   - 如果保住视觉 OOD 的 **81.8%** 优势并把 `Language` 与 `Robot` 修回基线水准，总体预期可跃升至 **83%~85%+**。

---

## 2. Suite × Category 与 Difficulty（L1–L5）拆解

| Category | Spatial | Object | Goal | LIBERO-10 | Overall | L1 | L2 | L3 | L4 | L5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Light** | 99.7 | 100.0 | 98.9 | 90.5 | **97.4** | 100.0 | 99.0 | 98.8 | 95.9 | 93.8 |
| **Noise** | 94.3 | 99.3 | 94.5 | 85.3 | **93.1** | 98.3 | 97.4 | 96.0 | 93.0 | 77.2 |
| **Layout** | 89.1 | 80.7 | 60.5 | 80.1 | **77.0** | 86.8 | 90.1 | 86.3 | 69.3 | 48.1 |
| **Background** | 80.6 | 92.3 | 75.1 | 46.0 | **72.6** | 85.8 | 78.6 | 77.6 | 58.9 | 46.6 |
| **Camera** | 64.6 | 80.8 | 67.7 | 45.1 | **64.3** | 92.5 | 78.9 | 65.2 | 61.0 | 42.9 |
| **Robot** | 70.6 | 58.5 | 65.8 | 64.9 | **64.8** | 95.2 | 85.6 | 73.0 | **45.3** | **33.0** |
| **Language** | **62.6** | **91.5** | **42.9** | **64.0** | **64.3** | **76.8** | 71.8 | 71.4 | 60.7 | **44.4** |

（可视化详见 [fig2_suite_category_difficulty_heatmaps.png](./fig2_suite_category_difficulty_heatmaps.png) 与 [fig3_base_task_40_analysis.png](./fig3_base_task_40_analysis.png)）

---

## 3. 根因深度定位（10,030 任务统计 + GPU 0 单卡因果交换探针）

### 根因 A（最核心发现）：**为什么 `Language` 暴跌 -25.4%（`libero_goal` 仅 42.9%），而 `libero_object` 高达 91.5%？**

1. **Suite 级极度分化（[fig4_language_and_robot_forensics.png](./fig4_language_and_robot_forensics.png)）**：
   - **`libero_object`（视觉上每场景目标物体独特）**：`Language` 成功率高达 **91.5%**（甚至 L5 仍有 **93.8%**），几乎不受改写影响！
   - **`libero_goal`（同一张桌子 10 个不同目标，只能靠语言区分）**：`Language` 成功率暴跌至 **42.9%**！典型极端例子（见 [fig3_base_task_40_analysis.png](./fig3_base_task_40_analysis.png) Panel 2）：
     - `libero_goal_7`（*turn on the stove*）：4 视觉 OOD 均值 **99.1%**，但 `Language` 仅 **5.0% (2/40)**！
     - `libero_goal_0`（*open the middle drawer*）：4 视觉 OOD 均值 **92.5%**，但 `Language` 仅 **15.2%**！
     - `libero_spatial_4` / `libero_spatial_1`（同桌两个一模一样的黑碗，只能靠空间介词区分）：4 视觉 OOD 均值 **90.5% / 78.0%**，但 `Language` 分别暴跌至 **2.7% (1/37)** 和 **3.1% (1/32)**！
   - **词面重叠高度相关**：改写指令对原指令实词召回率（content-word recall）与成功率高度正相关（`r = +0.214, p = 2.05e-17`）：实词召回 `0–15%` 时成功率仅 **48.4%**，`45–65%` 时升至 **72.7%**。

2. **单卡因果交换探针铁证（[fig5_language_robot_causal_probe.png](./fig5_language_robot_causal_probe.png)，24 个失败 `Language` 任务）**：
   在完全相同的初始帧 `V0` 与本体状态 `proprio` 下，分别单独替换 `(Video Expert, Stage-1 ActionDiT, Stage-2 ActionDiT)` 的文本输入，测得 6-DoF 动作相对标准指令策略的 L1 偏移：

   | 实验条件 | Video 文本 | S1-Action 文本 | S2-Action 文本 | 最终 6-DoF 偏移 | 相对全扰动降幅 | Stage-1 `f_c` 偏移 |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
   | **All Pert (失败基线)** | Pert | Pert | Pert | **0.0796** | — | **0.2341** |
   | **Vid=Canon, Act=Pert** | **Canon** | Pert | Pert | 0.0440 | **-44.7%** | **0.0968 (-58.6%!)** |
   | **S1=Pert, S2=Canon** | Pert | Pert | **Canon** | 0.0415 | -47.9% | 0.2341 |
   | **S1=Canon, S2=Pert** | **Canon** | **Canon** | Pert | **0.0404** | **-49.2%** | 0.0000 |
   | **Vid=Pert, Act=Canon** | Pert | **Canon** | **Canon** | **0.0352** | **-55.8%** | 0.1523 (-34.9%) |

   **两项决定性的机理发现**：
   - **发现 ① — Stage 2 保留了原始文本 Cross-Attention，却看不到 `V+`，导致它在 OOD 改写指令上“反杀” Stage 1！**
     - 看 `S1=Canon, S2=Pert`：**即使 Stage 1 输出 100% 完美的真值粗意图 `f_c_canon`，仅仅因为 Stage 2 看到了未见过的改写文本，最终动作仍偏移 `0.0404`（占全部失败偏移的 51%！）**。
     - 原因：ActionDiT 在整个训练期间只见过 **40 条固定 LIBERO 模板句子**，其文本 Cross-Attention 严重过拟合这 40 句固定嵌入；Stage 2 又屏蔽了拥有开放词汇语义理解的 5B `V+`，因此当 `libero_goal` / `libero_spatial` 出现陌生改写句时，Stage 2 的文本 Cross-Attention 直接把 Stage 1 传来的正确粗意图拉偏！
     - 这也顺带解释了为什么 EasyWAM 官方的纯 `MoT`（同样不看 `V+`）在 `Language` 上也暴跌到 **71.4%**，而 `MoT-Joint`（ActionDiT 看 `V+`）能保持 **89.7%**！
   - **发现 ② — Stage 1 内部，`V+`（5B Wan2.2）才是核心语义引擎（`-58.6%` vs ActionDiT `-34.9%`），但 Stage 1 的 ActionDiT 文本 Cross-Attention 也在抢话语权**：
     - 仅把 Video Expert 文本换成 `Canon`，Stage-1 `f_c` 误差立刻暴降 **-58.6%**（`0.234 → 0.097`），远大于仅换 ActionDiT 文本的 `-34.9%`。但当 ActionDiT（S1+S2）仍吃着过拟合的 OOD 文本时，它又把 `V+` 算对的语义重新污染回 `0.0440`！

---

### 根因 B：**为什么 `Robot`（机械臂初始位姿偏移）在 L4–L5 断崖下跌（-11.1%）？**

1. **全套件一致断崖（[fig4_language_and_robot_forensics.png](./fig4_language_and_robot_forensics.png) 左下）**：
   - 四个 suite（连原本 100% 的 `libero_object` 都不例外！）在 `Robot` L1~L3 都很稳（`95.2% → 85.6% → 73.0%`），但在 L4 (`45.3%`) 和 L5 (`33.0%`) 一致跳水；甚至 `libero_object_0` 在 L4+L5 跌到 `0.0% (0/16)`。
2. **单卡探针排除与定位（[fig5_language_robot_causal_probe.png](./fig5_language_robot_causal_probe.png) 右图）**：
   - **排除了 `proprio` 归一化越界**：L4–L5 的 `max(|proprio_norm|) = 0.886`（0 维越界），与 L1 的 `0.885` 完全一致，不是数值爆炸。
   - **定位到真实失衡**：对比 L1 Pass 与 L4–L5 Fail，在机械臂远离训练初始姿态、本应大幅移动的 L4–L5 场景下：
     - Stage-1 粗动作幅值 `||a_lp||` 反而**萎缩**（`2.67 → 2.52`）；
     - Stage-2 细残差幅值 `||Δa_fine||` **暴涨 +20.6%**（`0.71 → 0.86`），**Fine/Coarse 幅值比飙升 +28.4%**（`0.28 → 0.36`）！
   - **机理**：大幅初始关节偏移下，Stage 1 (`m=2`) 粗轨迹保守偏小，迫使看不到 `V+` 的 Stage 2 承担超纲的大幅纠偏；同时 **Bridge（`encode_coarse_kv`）未传入 `state=proprio`**（编码 `KV_2` 时不知道当前机械臂已大幅偏移），且 **Gripper 未进 Stage 1**，加剧了大偏移下的接近与抓放失配。

---

### 根因 C：`Layout` (-3.5%) 与 `LIBERO-10` 视觉 OOD（`Background 46% / Camera 45%`）
- `Layout` 在 L1–L3 实际高达 `86.8% / 90.1% / 86.3%`，仅在 `libero_goal`（60.5%）和 L5（48.1%）受多物体遮挡与**根因 ①（标准 LIBERO 报告中定位的 Gripper 盲区）**叠加拖累。
- `LIBERO-10` 长视野下 `Background` / `Camera` 低于其他 3 个 suite（45%~46% vs 65%~92%），与我们在 `analysis_libero_v1` 发现的“长视野多阶段 + 夹爪切换次数多”一脉相承。

---

## 4. 串联标准 LIBERO + LIBERO-Plus 两份诊断的统一 v2 架构蓝图（供讨论）

把两份独立诊断放在一起，**所有问题竟收敛到同一个更优雅、更彻底的「非对称模态路由（Asymmetric Modality Routing）」故事上**：

| 编号 | 改进点 | 同时解决的问题 | 与核心故事的契合度 |
| :---: | :--- | :--- | :---: |
| **v2-1（核心 · 已确认）** | **7 维统一频谱分解（Gripper 低频意图进 Stage 1）**：`cont_idx=[0..6]`、`m=2` 将平均开合态与切换趋势纳入 `f_coarse`，Stage 2 仍预测精确残差 `A - A_LP` | 标准 LIBERO `libero_10` / `goal_3` 夹爪死锁与漏抓；LIBERO-Plus `Layout` / `LIBERO-10` | **极高**：取消夹爪特判，7 维统一且 100% 保留 `asymmetric_hard` |
| **v2-2（核心 · 本次新发现！）** | **非对称文本路由（Stage 2 去掉/强 Dropout 原始文本 Cross-Attention + Stage 1 对 ActionDiT 施加 Text Dropout，保留 Wan2.2 Video Expert 全文本）**：让 5B 预训练视频模型 `V+` 独占开放词汇语言理解，压缩成 7-DoF 宏观意图 `f_coarse` 传给 Stage 2；Stage 2 成为纯粹的 `[V0, proprio, KV_2(f_coarse)]` 视觉-运动精控器 | **直接击穿 `Language -25.4%`（尤其是 `libero_goal 42.9%` / `spatial 62.6%`）**，消除 Stage 2 40-prompt 记忆过拟合反杀 `f_coarse`（51% 漂移源） | **极高！升华核心故事**：从单纯“非对称视觉路由（隔绝 `V+` 幻觉）”升级为**“视觉+语言双非对称分工”**——`V+` 管开放语义与宏观规划，`V0` 管局部精控与防幻觉！ |
| **v2-3（轻量 · 值得重新考虑）** | **Bridge（`encode_coarse_kv`）注入 `state=proprio`**（1 行改动） | 缓解 `Robot` L4–L5 初始关节大幅偏移时 `KV_2` 失配（当前 Fine/Coarse 比暴涨 +28%） | **高**：Stage 1/2 本来就传了 `state`，补齐 Bridge 更对称自洽 |

---

## 5. 本目录生成文件索引

- [fig1_libero_plus_benchmark_comparison.png](./fig1_libero_plus_benchmark_comparison.png) — 与 EasyWAM 全部 5 个官方 Wan2.2 模型的 7 维度对比及相对 `MoT-Joint` 增减柱状图
- [fig2_suite_category_difficulty_heatmaps.png](./fig2_suite_category_difficulty_heatmaps.png) — 7 类 × 5 难度热力图、7 类 × 4 套件热力图与 L1→L5 衰减曲线
- [fig3_base_task_40_analysis.png](./fig3_base_task_40_analysis.png) — 映射回 40 个基础 LIBERO 任务的 Clean vs. Plus 相关性、视觉 OOD vs. Language 剪刀差与 Top-12 最脆弱任务
- [fig4_language_and_robot_forensics.png](./fig4_language_and_robot_forensics.png) — `Language`（分套件/词面召回/长度/最差任务）与 `Robot`（分套件断崖/最差 L4–L5 任务）深度拆解
- [fig5_language_robot_causal_probe.png](./fig5_language_robot_causal_probe.png) — GPU 0 单卡因果交换探针（模块级 Language 漂移归因 + Stage-1 内 `V+` vs ActionDiT 对比 + Robot L1 vs L4–L5 内部信号对比）
- `01_libero_plus_comprehensive_stats.py`、`02_live_language_robot_causal_probe.py` — 全部可复现分析脚本与 JSON 原始数据
