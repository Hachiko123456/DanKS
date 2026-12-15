# DanKS v5 互知底牌双排（`danks_v5_dual_shared_v1`）P0-1 ～ P0-4 修复与验收报告

> 日期：2026-12-15 · 分支：`feat/v5-dual-shared-hand`  
> 约束遵循：保持既有完整模型架构（`20,887,847` 部署参数）与首轮训练预算（`4w + 40a × 512g ≈ 2.25 万局`）不变；暂不启动 Kaggle 正式训练。

---

## 一、修复清单与落地文件

| 问题 / 要求 | 修复措施 | 涉及文件 |
|---|---|---|
| **P0-1 + 要求 5**：默认 Kaggle 静默回退 A100 | 1. 删除 `kaggle_dual_shared_t4x2.py` 与 `train_dual_shared_v5.py` 中所有自动回退 `A100` 的逻辑；<br>2. 默认强校验 `deploy_actor_u0080.pt` 完整 SHA-256（`c1c0f2fc9d7f8f831dfb69e7f2954b538974fdabfd370cab4166d63b70d5b760`），文件缺失或哈希不符即刻中止；<br>3. `kernel-metadata.json` 按本地下载日志名 `danks-v51-step3-dual-50k-solo-20k.log` 挂载 `kernel_sources: ["hachiko123/danks-v51-step3-dual-50k-solo-20k"]`（注：本机未安装 `kaggle` CLI，无法远程在线探测该私有 kernel 挂载，已在代码层以硬 SHA-256 校验兜底，首轮提交 Kaggle 时若路径有差异会立刻显式报错而非静默回退）。 | [kernel-metadata.json](../../versions/v5/kaggle/kernel-metadata.json)<br>[kaggle_dual_shared_t4x2.py](../../versions/v5/kaggle/kaggle_dual_shared_t4x2.py)<br>[train_dual_shared_v5.py](../../versions/v5/DanKS_v5/rl/train_dual_shared_v5.py)<br>[diag_dual_shared_step1_3.py](../../versions/v5/DanKS_v5/rl/diag_dual_shared_step1_3.py)<br>[eval_dual_shared_acceptance.py](../../versions/v5/DanKS_v5/rl/eval_dual_shared_acceptance.py) |
| **P0-2 + 要求 1 & 2**：BF16 动态合批导致贪心评测非确定性 | 1. 根因证实：Ampere GPU 上 `amp_dtype="auto"` 启用 `bfloat16`（7 位尾数），在 logits 量级 `8..16` 下单 ULP 高达 `0.0625`；多线程动态合批 `B=1` vs `B=4` 实测最大 logit 差达 `0.0625 ~ 0.1094`，在 `deal #3 (810_000_003)` 翻转了 top1–top2 间隔 `0.0251` 的 greedy argmax；而 `float32 (allow_tf32=False)` 同项差异仅 `3e-6`；<br>2. 在 `GPUBatchRunnerV5` 新增 `precision_context(amp_dtype="float32", allow_tf32=False)` 上下文管理器：训练 rollout 保持硬件 AMP（`allow_tf32=True`），内置监控评测与独立验收统一切至 **FP32 + 关闭 TF32**，评测退出（含异常退出）时严格恢复原训练 AMP/TF32 与全局 CUDA TF32 标志；<br>3. `compute_coop_defect_metrics` 新增逐局记录 `per_game_records`、`per_game_g` 与全量逐局摘要 `per_game_digest_sha256`（覆盖 `episode_id, seed, seat_shift, g0, finish_order, steps, decision_steps`）。 | [gpu_batch_runner.py](../../versions/v5/DanKS_v5/rl/gpu_batch_runner.py)<br>[diag_dual_shared_step1_3.py](../../versions/v5/DanKS_v5/rl/diag_dual_shared_step1_3.py)<br>[train_dual_shared_v5.py](../../versions/v5/DanKS_v5/rl/train_dual_shared_v5.py)<br>[eval_dual_shared_acceptance.py](../../versions/v5/DanKS_v5/rl/eval_dual_shared_acceptance.py) |
| **P0-3**：选优与验证 30% 重叠 & 占用 `630M` | 实施 4 段零重叠隔离，**彻底移除 `630M`**：<br>• `dev_select`：`615_000_000` 起 300 副（训练期监控与 `best_deploy.pt` 选优）<br>• `dev_val`：`615_100_000` 起 1,000 副（首轮零重叠配对验证）<br>• `shared_final_locked`：`640_000_000` 起（互知底牌专用一次性锁终验，不碰普通线的 `630M / 700M`）<br>• `smoke`：`810_000_000` 起（本地工程冒烟） | [eval_dual_shared_acceptance.py](../../versions/v5/DanKS_v5/rl/eval_dual_shared_acceptance.py)<br>[kaggle_dual_shared_t4x2.py](../../versions/v5/kaggle/kaggle_dual_shared_t4x2.py)<br>[DanKS_V5_DUAL_SHARED_HAND_GUIDE.md](../../versions/v5/DanKS_V5_DUAL_SHARED_HAND_GUIDE.md) |
| **P0-4**：`ΔG_info` 命名不严谨 | 全仓字段、日志与文档统一更正为 **`paired_delta_shared_pkg_minus_control`（`ΔG_shared_pkg`）**，明确标注其为“明牌完整方案（共享手牌信息 + 341,992 残差参数 + 16 维人工协同特征 + 训练随机性）相对等预算盲排续训的综合增益”，二期再按需以同架构置盲输入对照拆分纯信息增量。 | [eval_dual_shared_acceptance.py](../../versions/v5/DanKS_v5/rl/eval_dual_shared_acceptance.py)<br>[train_dual_shared_v5.py](../../versions/v5/DanKS_v5/rl/train_dual_shared_v5.py)<br>[kaggle_dual_shared_t4x2.py](../../versions/v5/kaggle/kaggle_dual_shared_t4x2.py)<br>[DanKS_V5_DUAL_SHARED_HAND_GUIDE.md](../../versions/v5/DanKS_V5_DUAL_SHARED_HAND_GUIDE.md) |
| **要求 3**：明牌与普通模型信息隔离测试 | 新增 3 层隔离单测 `test_shared_and_blind_information_isolation`：① PyTorch 层向盲排模型强灌随机非零队友张量输出 `logits / v_pub` 逐位一致；② C++ `BatchedEnvPool` 传输层在 `team_shared_mask=0b01` 下用 `99.0` 哨兵预填缓冲区，盲排 Team 1 被强制清零，而明牌 Team 0 的公开 `state_vec[606]` 逐位一致且 `partner_state` 随队友暗牌变化；③ 决策层盲排模型对队友暗牌换牌完全不变（`0.0` 差），非零权重明牌模型对队友暗牌变化显著响应。 | [test_v5_dual_shared.py](../../versions/v5/tests/test_v5_dual_shared.py) |
| **要求 4**：缺对照或第三方权重禁出 `PROMOTE` | 抽出纯函数 `evaluate_acceptance_gates`：将 `control`、`vs_v46`、`vs_hco_avg`、`vs_fabledan` 设为必检项（含 `n_deals > 0 / n_games > 0` 校验），缺失任一项即写入 `missing_required_components`、对应门置 `MISSING`、`promote_allowed=False` 并**严格禁止输出 `PROMOTE`**；在 `shared_final_locked` 模式下更会在将锁文件改写为 `RUNNING` 前直接拒跑，防止误烧封存锁。 | [eval_dual_shared_acceptance.py](../../versions/v5/DanKS_v5/rl/eval_dual_shared_acceptance.py)<br>[test_v5_dual_shared.py](../../versions/v5/tests/test_v5_dual_shared.py) |

---

## 二、P0-2 逐局一致性验证证据（要求 1 & 2）

在本地 RTX 3050 Ti 上先以 AMP rollout + FP32 监控评测（`--eval-every 1`，完整经历 `AMP rollout → FP32 eval → 恢复 AMP rollout → FP32 eval` 闭环）产出权重 `smoke_shared_p0fix/final_deploy_shared_full.pt`，再在 **810M 相同 4 副镜像牌（8 局）** 上对比训练器内置评测与 4 组独立 CLI 配置，并对原 P0-2 复现权重 `smoke_shared/final_deploy_shared_full.pt` 同口径复检（完整逐局账本位于本地 `runs/v5_dual_shared/p0_2_per_game_verification.json`）：

### 1. `smoke_shared_p0fix`（训练内置评测 vs 独立验收跨配置 / 重复运行）

| 验证配置 | `num_envs` | `num_threads` | `min_batch` | 评测精度 / TF32 | 8 局逐局 `G` 序列 | `decision_steps` | 逐局全字段 SHA-256 摘要 |
|---|---:|---:|---:|---|---|---:|---|
| 训练内置 `au=2`（AMP 训后切 FP32） | 8 | 2 | 32 | `float32 / False` | `[4, -4, -4, 1, -4, 4, -4, 4]` | `242` | `7662189b3e7ddad7...` |
| 独立 CLI `ne1_nt1_mb1` | 1 | 1 | 1 | `float32 / False` | `[4, -4, -4, 1, -4, 4, -4, 4]` | `242` | `7662189b3e7ddad7...`（**100% 一致**） |
| 独立 CLI `ne4_nt2_mb4` | 4 | 2 | 4 | `float32 / False` | `[4, -4, -4, 1, -4, 4, -4, 4]` | `242` | `7662189b3e7ddad7...`（**100% 一致**） |
| 独立 CLI `ne8_nt2_mb32` 第 1 次 | 8 | 2 | 32 | `float32 / False` | `[4, -4, -4, 1, -4, 4, -4, 4]` | `242` | `7662189b3e7ddad7...`（**100% 一致**） |
| 独立 CLI `ne8_nt2_mb32` 第 2 次 | 8 | 2 | 32 | `float32 / False` | `[4, -4, -4, 1, -4, 4, -4, 4]` | `242` | `7662189b3e7ddad7...`（**100% 一致**） |

8 局完整逐局记录（所有 5 次运行 `episode_id / seed / seat_shift / g0 / finish_order / steps / decision_steps` 全部逐项一致）：
- `ep0 (810000000, shift=0)`: `g0=+4, finish=[2,0,1,3], steps=83, dec=32`
- `ep1 (810000000, shift=1)`: `g0=-4, finish=[3,1,0,2], steps=95, dec=31`
- `ep2 (810000001, shift=0)`: `g0=-4, finish=[3,1,0,2], steps=91, dec=34`
- `ep3 (810000001, shift=1)`: `g0=+1, finish=[0,1,3,2], steps=82, dec=26`
- `ep4 (810000002, shift=0)`: `g0=-4, finish=[3,1,0,2], steps=89, dec=30`
- `ep5 (810000002, shift=1)`: `g0=+4, finish=[0,2,1,3], steps=93, dec=26`
- `ep6 (810000003, shift=0)`: `g0=-4, finish=[3,1,0,2], steps=84, dec=32`
- `ep7 (810000003, shift=1)`: `g0=+4, finish=[0,2,1,3], steps=87, dec=31`

### 2. 原 P0-2 复现权重 `smoke_shared`（FP32 + 关闭 TF32 跨配置复检）

- 4 组配置（`ne=1/nt=1/mb=1`、`ne=4/nt=2/mb=4`、`ne=8/nt=2/mb=32` 第 1 次与第 2 次）全部逐局一致：`EV = -0.2500`，`per_game_g = [4, -4, -1, 1, -4, 4, -4, 2]`，全字段逐局摘要均为 `0a89d92700431e90...`（原 BF16 下的 `deal #3` 翻转已彻底消除）。

---

## 三、拒跑拦截与独立回归测试结果

### 1. Fail-Closed 命令行实测
- 传入 `A100` 权重启动 `train_dual_shared_v5.py` → 立即报错 `SHA-256 mismatch` 退出（非零返回码）；
- 传入不存在的 `--init-ckpt` → 立即报错 `not found` 退出（不再静默回退 `A100`）；
- `eval_dual_shared_acceptance.py --split shared_final_locked --disable-fabledan`（缺 `--control` 与 FableDan）→ 立即拒跑退出，且锁文件状态保持 `LOCKED` 未被消耗。

### 2. 独立回归测试汇总

| 测试集 | 执行环境 | 结果 |
|---|---|---|
| Schema 同步校验 (`generate_cpp_schema.py --check`) + 字节码编译 (`py_compile`) | `.venv_cuda` / 系统 Python | **PASS**（基座 `SCHEMA_SHA256 = 8a1edd3c6aa14443...` 零变化） |
| `test_v5_dual_shared.py`（11 项核心 / 3 层信息隔离 / SHA-256 锁 / 门禁 / 精度恢复 / 逐局确定性） | `.venv_cuda` (CUDA) | **11/11 PASS** |
| `test_v5_native_parity.py`（5 项 C++ 引擎与 7 张量一致） | `.venv_cuda` | **5/5 PASS** |
| `test_v5_core_and_parity.py -k "not onnx"`（2 项） | `.venv_cuda` | **2/2 PASS** |
| `test_v5_phase2_and_adapter.py` + `test_v5_ppo_warmstart.py`（10 项含 V4.6 零拷贝与 9 槽 PPO 冒烟） | `.venv_cuda` (CUDA) | **10/10 PASS**（以上 28 项同进程联合跑 **28/28 PASS**，耗时 `194.28s`） |
| ONNX 回归：`test_shared_onnx_export_if_available`（`belief_override=False/True`）+ `test_full_v50_m_onnx_export_and_latency` | 系统 Python (`onnx 1.23.2 / ort 1.32.0`) | **2/2 PASS**（耗时 `14.63s`） |

**总结论**：30/30 独立回归测试与全部逐局一致性、Fail-Closed 拦截验收通过；已准备好进入首轮 Kaggle T4×2 双卡试训（本次未触发远程训练）。
