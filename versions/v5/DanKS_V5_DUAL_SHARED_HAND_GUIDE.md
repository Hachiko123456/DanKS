# DanKS v5 Dual Shared-Hand（互知底牌双排）架构与 7 步研发手册

> 分支：`feat/v5-dual-shared-hand` · 扩展契约：`danks_v5_dual_shared_v1`  
> 严格物理隔离：基座 `danks_v5_schema_v3`（`606d` 状态、`144d` 动作、SHA-256 `8a1edd3c6aa14443...`）与现役单双排模型权重**零改动**。

---

## 一、完整模型架构（`DanKSv5Net` + Shared-Hand 零初始化残差扩展）

总部署参数约 **`20.89M`**（比原版 `20.55M` 仅增 `~0.34M`，CPU FP32 单文件 ONNX 约 **`84 MB`**）：

1. **原 `606d` 公开状态与 `BeliefHead (3×16+15)` 参数布局完全保留**：杜绝 `unseen` 语义变动引发的 OOD 分布偏移，强制以冻结 `v51-dual-u0080`（完整 SHA-256 `c1c0f2fc9d7f8f831dfb69e7f2954b538974fdabfd370cab4166d63b70d5b760`，**禁止静默回退 A100**）**无损热启**（关闭信念覆写时 Step 0 与原版 `max|Δlogit| < 1e-6`）。
2. **状态侧队友编码零残差分支（`132d -> d_model=512`）**：
   - `[0:54]` 队友自然手牌 + `[54:108]` 队友级牌对齐手牌；
   - `[108:120]` 队友 12 维结构画像（轮次、孤单牌、自然顺、三带二、总炸数、最大炸等级、开局牌力、王数、级牌数、1 手走完标志、2 手走完标志）；
   - `[120:132]` 团队分工与两敌精确排雷（双方轮次差 `my_turns - partner_turns`、团队最快轮次、团队总炸、控张差、敌方天王炸可能性、敌方最大可能炸等级、我方无敌炸标志、敌存活同花顺窗口、队友非炸/需炸接当前牌标志、完全信息残局标志、队友未走完标志）。
   - 输出层严格零初始化（`weight=0, bias=0`）。
3. **精确队友信念覆写器（`21d` 零参数覆写，可选开关 `--use-partner-belief-override`，默认关闭）**：
   - 经 Step 2–3 在 615M 500 副（4,000 局）实测：直接把硬 `0/1` 队友信念塞进冻结 `u0080` 的平滑 `belief_actor_proj` 会产生 Step-0 OOD 扰动（对 `u0080` 为 `ΔEV = -0.092`）；
   - 因此默认关闭该硬覆写，保证 **Step 0 严格等价 `u0080`（`max|Δlogit| < 1e-6`，零 OOD 掉分）**，将全部精确队友手牌、炸弹、结构与逐动作协同通过零初始化残差分支（`132d + 16d`）平滑学入；若后续单变量消融需要测试 2-Enemy 条件信念头，可加 `--use-partner-belief-override` 一键开启。
4. **逐动作 `16d` 队友精确协同零残差分支（严格 $O(N)$，C++20 预计算）**：
   - 精准喂牌（队友非炸可接、最小接牌点数差、喂到队友弱项牌型、**精确 1 手送队友非炸/炸弹走完**）；
   - 让权与接棒（PASS 时队友能否非炸接 / 是否被迫交炸、队友掌权可 2 手走完 / 卡手、我更快时主动接棒）；
   - 敌人专属排雷（仅相对两敌不可被非炸压过、两敌更高牌数、我方炸弹确定性大于敌方理论最大炸、队友有更低成本应答时防重复交炸、走头游送队友接风就绪、出牌后团队最小轮次）。
5. **C++20 `VectorizedEnvPool` 混合槽位与双模式支持**：
   - `EpisodeSpec.team_shared_mask`（`0=全盲`、`1=0/2席明牌`、`2=1/3席明牌`、`3=四席双明牌 PFSP 自博弈`）；
   - `GPUBatchRunnerV5` 支持按槽位独立 `ModelConfig`，可直接在同一个高速线程池里让明牌模型直战盲排 `u0080 / A100 / V4.6 / HCO-Avg / FableDan` 以及历史明牌 PFSP 池。

---

## 二、7 步缺陷驱动研发闭环（可直接执行的命令）

### Step 1–3：零训练定位 4 类配合缺陷 + 完整对局零训练探针（615M Dev）
```powershell
.\.venv_cuda\Scripts\python.exe versions\v5\DanKS_v5\rl\diag_dual_shared_step1_3.py `
  --n-deals 500 --num-envs 64 --num-threads 4 `
  --out-json runs\v5_dual_shared\step1_3_diag_615m_500d.json
```

### Step 5：小规模双臂受控训练（Kaggle T4×2 并行 / 本地单卡）
- **精度纪律**：训练 rollout 继续使用硬件 AMP（保持吞吐）；所有开发集监控评测与独立验收统一切换至 **`FP32` 并关闭 `TF32`**（消除 Ampere+/BF16 动态合批 `0.0625` ULP 翻转 greedy argmax 的非确定性），评测结束后立即恢复原训练 AMP/TF32 配置。
- **种子域 4 段零重叠隔离**（严禁触碰普通单/双排的 `630M` 及已归档的 `700M`）：
  - `615_000_000` 起 300 副（`dev_select`）：训练过程周期监控与 `best_deploy.pt` 选优；
  - `615_100_000` 起 1,000 副（`dev_val`）：首轮配对效果验证（与选优 0% 重叠）；
  - `640_000_000` 起（`shared_final_locked`）：互知底牌专用封存一次性终验；
  - `810_000_000+`（`smoke`）：本地工程冒烟。
- **对照组口径（`ΔG_shared_pkg`）**：首轮 `Shared − Control`（`paired_delta_shared_pkg_minus_control`）严格定义为**明牌完整方案相对等预算普通续训的综合增益**（含共享手牌信息 + 新增 341,992 参数残差结构 + 16 维人工协同特征 + 训练随机性）；若首轮显著正向，二期再补同架构置盲输入对照拆分纯信息贡献。
- **Kaggle T4×2 一键启动**（同时跑 `shared_full` on GPU 0 + `blind_control` on GPU 1 + `dev_val (615_100_000)` 零重叠配对验证 + ONNX 导出）：
  - 脚本：[kaggle_dual_shared_t4x2.py](kaggle/kaggle_dual_shared_t4x2.py)
  - 元数据：[kernel-metadata.json](kaggle/kernel-metadata.json)（挂载 `hachiko123/danks-v51-step2-payload` 与 `hachiko123/danks-v51-step3-dual-50k-solo-20k`，强校验 `u0080` 完整 SHA-256）
  - 推送命令：`kaggle kernels push -p versions/v5/kaggle`
  - 默认预算：`4 预热 + 40 Actor 更新 ≈ 2.25 万局`（T4×2 双臂并行约 **48 分钟**）；若方向验证通过，改环境变量 `DUAL_SHARED_ACTOR_UPDS=100` 放大至 `5.3 万局`（~1.8 小时），二期再开启 `DUAL_SHARED_PFSP_PROB=0.35` 冲上限。

- **单臂独立 CLI**（支持 `shared_full | shared_state_only | blind_control`）：
```powershell
.\.venv_cuda\Scripts\python.exe versions\v5\DanKS_v5\rl\train_dual_shared_v5.py `
  --arm shared_full --out-dir runs\v5_dual_shared\arm_shared_s1 `
  --games-per-update 512 --warmup-updates 4 --actor-updates 40 --save-full-state
```

### Step 6：互知底牌专用独立终验（`640M shared_final_locked` 一次性锁）+ ONNX 200 态核验
- 严格门禁：缺少规定盲排对照（`--control`）或任一第三方护栏权重（`V4.6 / HCO-Avg / FableDan`）时**严禁输出 `PROMOTE`**（在 `shared_final_locked` 模式下更会在消费一次性锁前直接拒跑）。
```powershell
.\.venv_cuda\Scripts\python.exe versions\v5\DanKS_v5\rl\eval_dual_shared_acceptance.py `
  --candidate <best_shared.pt> --control <best_control.pt> `
  --split shared_final_locked --n-deals 2000 --guardrail-deals 2000 `
  --lock-file <lock.json> --out-json <final_report.json> `
  --export-onnx <danks_v5_dual_shared.onnx>
```

---

## 三、开发单测与编译验证
```powershell
.\.venv_cuda\Scripts\python.exe versions\v5\native\build_native.py --verify
.\.venv_cuda\Scripts\python.exe -m pytest versions\v5\tests\test_v5_dual_shared.py -v
python -m pytest versions\v5\tests\test_v5_dual_shared.py -k onnx -v
```
