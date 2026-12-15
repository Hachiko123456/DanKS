# DanKS V5 训练防呆清单与踩坑台账

> **硬原则**：每一条踩过的坑，必须对应到代码里的硬断言或自动化单元测试；只有口头教训而没有代码闸门的，不算闭环。

---

## 一、上云训练前 10 项必勾清单（少一项不推）

- [ ] **1. 基座权重完整 SHA-256 校验**：明确锁死目标权重哈希（`v51-dual-u0080` = `c1c0f2fc9d7f8f831dfb69e7f2954b538974fdabfd370cab4166d63b70d5b760`），禁止自动回退到 A100 或其他权重。
- [ ] **2. 种子四段零重叠检查**：`dev_select (615M)`、`dev_val (615.1M)`、`shared_final_locked (640M)`、`smoke (810M)` 严格隔离；严禁触碰普通单/双排 `630M` 与已归档 `700M`。
- [ ] **3. 信息边界隔离测试通过**：确认盲排侧无法读取队友牌、明牌侧绝不偷看敌方分牌（训练回归目标满足 Tower Property 无策略融合）。
- [ ] **4. 成熟基座保护检查**：外挂新能力默认冻结旧主干（`torch.no_grad()`）与旧 `BeliefHead`，严禁给全量 `20.55M` 基座和新零初始化模块共用学习率或抬高 `belief_lr`。
- [ ] **5. 残差通路位置合理性**：新能力必须拥有无污染表征（如显式分离 `my / partner / enemy_unseen / played`）并能**直达最终 `logits`**，严禁指望上游小 MLP 盲猜冻结非线性层隐空间。
- [ ] **6. 训练信号无对抗幻觉验证**：严禁用仅在 on-policy 轨迹训练的状态价值网络 `V(s')` 直接评估 off-policy 候选动作；反事实信号必须来自**同牌真实打完到终局的配对分叉（CRN）**或**精确完全信息搜索**。
- [ ] **7. 评测精度与确定性锁死**：评测统一 `float32` + `allow_tf32=False`，`finally` 中恢复训练 AMP/TF32；验证同权重在不同 `batch_size / num_envs` 下逐局 bit-exact 一致。
- [ ] **8. 验收门禁 Fail-Closed**：缺对照臂、缺第三方护栏（`V4.6 / HCO-Avg / FableDan`）或 `0` 局评测时严禁输出 `PROMOTE`。
- [ ] **9. 本地物理量与微缩收益体检通过**：上云前不仅要验“代码不崩”，还必须验：① 单测全绿（含 CUDA FP16 / ONNX 一致性）；② 关键物理量正常（`bb_d=0`、监督回归样本外相关性 `>0`、微缩训练本地评测为正趋势）。
- [ ] **10. 仓库与产出目录干净**：Kaggle 代码一律克隆至 `/tmp/DanKS`，禁止污染 `/kaggle/working` 文件配额；按规则 `kaggle kernels push` 后立即返回，不轮询空等。

---

## 二、历史踩坑台账（根因 → 已落地闸门）

| 编号 | 踩过的坑 / 现象 | 真实根因 | 已落地的代码闸门 / 自动化测试 |
|---|---|---|---|
| **P0-1** | 默认 Kaggle 脚本找不到 `u0080` 时静默回退到 A100 | `kaggle_dual_shared_t4x2.py` 缺少强校验与 `kernel_sources` | `verify_checkpoint_sha256` 强锁完整 SHA-256；单测 `test_u0080_sha256_lock_and_no_silent_fallback` |
| **P0-2** | 相同权重在训练内置评测与独立评测结果不同（`0.000` vs `-0.250`） | Ampere GPU 默认 BF16（`0.0625` ULP）下动态批大小触发 argmax 翻转 | `GPUBatchRunnerV5.precision_context(amp_dtype="float32", allow_tf32=False)`；单测 `test_fp32_eval_per_game_determinism_across_batch_and_envs` |
| **P0-3** | 模型选优与最终验证共用 `615M` 前 300 副牌（30% 重叠） | `dev_select` 与 `dev_val` 未分号段 | 四段隔离常量 `SPLIT_SEED_BASE`；单测 `test_formal_acceptance_gates_and_seed_isolation` |
| **P0-4** | 缺对照组或 `guardrail_deals=0` 时可能误判 `PROMOTE` | 门禁逻辑未把缺失/`0` 局判为不可晋级 | `evaluate_acceptance_gates` 强校验 `n_deals > 0` 与全组件完备；单测 `test_formal_acceptance_gates_and_seed_isolation` |
| **K-1** | Kaggle v1 报 `ModuleNotFoundError: DanKS_v4.data` 且输出塞满 `.git` | `diag_dual_shared_step1_3.py` 间接导入被忽略的 `DanKS_v4`；克隆到了 `/kaggle/working` | 自包含 `make_deals_v5` + 克隆至 `/tmp/DanKS`（commit `1bd46bd`） |
| **S1A** | Stage 1A 明牌与盲排双双显著掉点（`-0.138` / `-0.103`） | 统一 `lr=2e-5` + 2× `belief_lr=1e-4` 导致 92% 策略偏移来自基座与 `BeliefHead` 漂移，而零初始化残差分支几乎休眠（`p_rms=0.001`） | 新增 `--freeze-base-backbone`、`--freeze-belief-head`、`--partner-lr` 与实时 `bb_d / p_rms` 遥测；单测 `test_frozen_backbone_zero_drift_and_partner_differential_lr` |
| **S1B** | Stage 1B 冻结基座止血到 `+0.0015`，但仍无显著明牌超额收益 | ① 上游盲加残差要穿越冻结非线性层，且旧 `CardConv/Belief/ActionExpander` 仍把队友牌混在 `unseen` 中；② 低熵（`0.13`）on-policy PPO 根本探索不到 `<1%` 频率的高价值配合动作 | 升级为 `DanKS-TeamV2`（冻结 `u0080` + 4 分区 `36×13` 干净侧塔 + `BeliefHead2Enemy` + 下游直达 `CoopAdvantageHead`）+ 反事实同牌分叉蒸馏（PIMC-ExIt） |
| **V-1** | 零训练 1-ply `V_oracle(T(s,a))` 重排暴亏 `-3.75`（作弊上界也亏 `-0.25`） | 在策略状态价值网络 $V^{\pi_0}(s')$ 存在离策略对抗幻觉（乱砸大牌/炸弹“吓唬”下家状态价值获得虚假高分） | 严禁使用 1-ply `V(s')` 评价离策略动作；改用 C++ `t.clone()` 同牌真实打到终局的配对分叉 $\Delta G_{\text{real}}$（已实测零幻觉，`M3` 零训练 8σ 打出 `+0.2525 G`）；写入 `danks-rl-preflight-guard.md` |
| **H-1** | 无脑强行 `feed_1t`（`-0.063`）与 `skip_redundant_bomb`（`-0.570`）均为负收益 | 掼蛋协同强依赖牌序、拦截风险与双方手数，局部启发式规则在 35%～45% 场景反而损益 | 严禁硬编码未过全盘配对实测的启发式规则；所有协同动作一律由同牌反事实真实 $\Delta G_{\text{real}}$ 驱动学习 |
