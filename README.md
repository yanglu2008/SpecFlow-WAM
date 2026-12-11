# SpecFlow-WAM: Spectral Multi-Scale Causal Flow Matching for World Action Models

基于 [OpenMOSS/EasyWAM](https://github.com/OpenMOSS/EasyWAM)（上游基线 commit `cbf331316a689e2b03193349ecd1b9f3300b4785`）实现的 **SpecFlow-WAM**（当前为 `mot_joint` 版本，兼容 **Wan2.2-TI2V-5B** 与 **Cosmos-Predict2.5-2B**）。

---

## 核心思路

针对联合视频-动作世界模型（WAM）中 **未来视频前瞻收益（`V+`）与视觉幻觉污染精细动作执行** 之间的矛盾，SpecFlow-WAM 将动作生成拆分为两个连续 Flow Matching 阶段，并实施非对称视觉路由：

1. **Stage 1（宏观粗意图 · 频谱低频瓶颈）**：对 `H=32` 动作块做无参正交 DCT-II 截取前 `m=2` 阶低频系数 `F_coarse`，与未来视频流 `[V0, V+]` 联合建模，吃满世界模型长程前瞻。
2. **Bridge + Stage 2（微观细执行 · 严格非对称路由）**：无参 IDCT 抬升得到平滑轨迹 `A_LP`，以零噪声 `t_clean=0.0` 编码干净粗前缀 `KV_2`；Stage 2 在时域预测全频带残差 `ΔA_fine = A - A_LP`，**严格屏蔽 `V+`**（`asymmetric_hard`），只盯当前高清真实帧 `V0` 与 `KV_2` 完成精准控制与抗幻觉纠偏。
3. **三策略混合纠偏训练（M3b）**：Stage 2 条件按 `(p_tf=0.2, p_pert=0.3, p_pred=0.5)` 混合真值、高斯扰动与 Stage 1 一步预测估计，消除暴露偏差并避免 Posterior Collapse。

---

## 仓库导航

```text
SpecFlow-WAM/
├── README.md
├── docs/
│   ├── motivation.md                         # 研究动机
│   ├── idea.md                               # 核心方案与设计评审
│   ├── implementation.md                     # EasyWAM 实现对齐文档、消融矩阵与命令
│   └── wam-spectral-multiscale-spec.html     # 完整技术规格书
├── data/
│   └── spectral_stats/libero_H32_m{2,3,4,6}.json   # Phase 0 离线频谱统计量
├── spectral_diagnostics_libero_H32.png       # Phase 0 LIBERO 全量频谱诊断图
├── libero_plus_config/config.yaml            # LIBERO-Plus 隔离路径配置模板
├── run.sh                                    # LIBERO 8 卡评测启动脚本
├── run_libero_plus.sh                        # LIBERO-Plus 8 卡评测启动脚本
└── EasyWAM/
    ├── src/
    │   ├── runtime.py                        # [修改] 注册 create_specflow_wam_mot_joint
    │   └── model/
    │       ├── component/mot.py              # [修改] KV Cache 与梯度隔离向后兼容扩展
    │       ├── component/spectral_decomposer.py   # [新增] 正交 DCT-II / IDCT-II 分解器
    │       └── specflow_wam_mot_joint.py     # [新增] SpecFlowWAMMoTJoint 主模型
    ├── configs/
    │   ├── model/specflow_wam_mot_joint_{wan22,cosmos25}.yaml
    │   └── task/libero_specflow_wam_mot_joint_{wan22,cosmos25}.yaml
    ├── scripts/compute_spectral_stats.py     # [新增] 离线频谱诊断与统计量导出
    └── specflow_tests/
        ├── test_specflow_wam.py              # 9 项纯 CPU 单元测试（全通）
        ├── analysis_libero_v1/               # v1 标准 LIBERO 失败取证与因果诊断报告
        │   ├── REPORT.md                     # 完整分析报告与 v2 改进决策
        │   └── fig1~fig6 + contact_sheets/   # 训练曲线、失败取证与单卡因果探针图
        └── analysis_libero_plus_v1/          # v1 LIBERO-Plus (10,030 任务) 鲁棒性诊断报告
            ├── REPORT.md                     # 7 维度对比、Language/Robot 因果交换探针与 v2 蓝图
            └── fig1~fig5                     # 对比总表、热力图、40 任务映射与因果归因图
```

---

## 当前进展（Wan2.2-TI2V-5B · M3b · v1）

- **Phase 0 离线频谱诊断**：LIBERO 全量 277,713 动作块上，`m=2` 捕获 **84.68%** 能量，重构 RMSE 相比等维度时域插值降低 **43.0%**。
- **单元测试**：`EasyWAM/specflow_tests/test_specflow_wam.py` 全部 **9/9** 项通过（含双重路由零梯度泄露、Bridge 数值等价误差 `8.94e-08`、反事实粗意图敏感度）。
- **标准 LIBERO 全量 4 套件评测（20,000 steps，2,000 episodes）**：

| Model (Wan2.2-TI2V-5B) | Spatial | Object | Goal | LIBERO-10 | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| EasyWAM-MoT (Official) | 97.0 | 99.2 | 96.6 | 94.0 | 96.7 |
| EasyWAM-MoT-Joint (Official) | 98.2 | 98.0 | 97.6 | 96.8 | 97.7 |
| **SpecFlow-WAM v1 (Ours, M3b)** | 97.6 | **100.0** | 96.4 | 93.4 | **96.85** |

- **LIBERO-Plus 全量鲁棒性评测（10,030 / 10,030 任务，100% 覆盖、0 报错）**：

| Model (Wan2.2-TI2V-5B) | Background | Camera | Light | Noise | **4-Visual Avg** | Language | Layout | Robot | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| EasyWAM-MoT (Official) | 64.5 | 45.5 | 94.7 | 78.5 | 70.8 | 71.4 | 80.1 | 71.5 | 71.7 |
| EasyWAM-MoT-Joint (Official) | 60.9 | 47.3 | 92.4 | 68.9 | 67.4 | 89.7 | 80.5 | 75.9 | 73.3 |
| EasyWAM-MoT-IDM (Official) | 62.2 | 52.0 | 93.2 | 67.8 | 68.8 | 94.1 | 82.0 | 78.0 | 75.3 |
| EasyWAM-Unified (Official) | 72.3 | 54.8 | 97.0 | 72.0 | 74.0 | 93.7 | 83.4 | 83.4 | 79.0 |
| **SpecFlow-WAM v1 (Ours, M3b)** | **72.6** | **64.3** | **97.4** | **93.1** | **81.8 (+14.5)** | 64.3 | 77.0 | 64.8 | **75.6 (+2.3)** |

- **v1 两份因果诊断报告**（详见 [LIBERO 报告](./EasyWAM/specflow_tests/analysis_libero_v1/REPORT.md) 与 [LIBERO-Plus 报告](./EasyWAM/specflow_tests/analysis_libero_plus_v1/REPORT.md)）：
  - **核心亮点**：在全部 **4 个视觉 OOD 维度（Noise +24.2%、Camera +17.0%、Background +11.7%、Light +5.0%）全部排名第一**，强力验证低频频谱瓶颈 + `asymmetric_hard` 对 `V+` 幻觉的隔离能力；
  - **标准 LIBERO 根因**：Gripper 被排除出 Stage 1 + Stage 2 对 `V+` 盲区，导致夹爪切换帧错误率翻倍（`6.9%` vs 稳态 `0.0%`）；
  - **LIBERO-Plus 根因**：单卡因果交换探针证明 Stage 2 保留了过拟合于 40 条固定模板的原始文本 Cross-Attention，在 `libero_goal` 等语义歧义场景下“反杀”了 Stage 1 正确的粗意图（贡献 51% 漂移）；`Robot` L4–L5 下 Stage 1 保守、Stage 2 Fine/Coarse 比暴涨 +28%；
  - **v2 路线蓝图**：7 维统一频谱分解（Gripper 低频意图进 Stage 1）+ 非对称文本路由（Stage 2 去掉/强 Dropout 原始文本，让 5B `V+` 独占开放词汇语义）+ 评估 Bridge 注入 `state=proprio`。

---

## 环境与资产准备（大文件已忽略）

本仓库不包含权重、数据集、第三方仿真器与评测日志，本地复现请按 [docs/implementation.md](./docs/implementation.md) 准备以下目录并建立软链：

```bash
# 权重与数据集软链（在 EasyWAM/ 目录下）
ln -s ../weight EasyWAM/checkpoints
ln -s ../data   EasyWAM/data

# 运行 9 项纯 CPU 单元测试
CUDA_VISIBLE_DEVICES="" python EasyWAM/specflow_tests/test_specflow_wam.py
```
