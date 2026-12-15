# DanKS v4 Colab NVIDIA L4 云端训练与本地离线 Tier-2 晋级赛操作手册

本手册覆盖从 **打包上传 → Colab L4 云端训练（Phase 2 / Phase 2.5 / Phase 3） → 本地多核 CPU 离线 Tier-2 晋级赛（`v4` vs `v3 u000050 + NewRet-v3`）** 的完整闭环。

> **核心算力红线**：Colab L4 GPU 只运行零 `NewRet`、零 `versions/v3` 的高速监督训练与强化学习（含 Tier-1 在线考场）。**严禁在 Colab GPU 上运行 `NewRet-v3` / Tier-2 对战**——Tier-2 晋级赛一律在下载里程碑权重回本地后，使用本机多核 CPU 离线执行。

---

## 一、Google Drive 精确上传位置

1. 本地构建并校验最新自包含云端包（若需重新打包）：
   ```powershell
   d:\project\DanKS\.venv_cuda\Scripts\python.exe d:\project\DanKS\versions\v4\colab\build_colab_l4_bundle.py --verify
   ```
   产物位于：`d:\project\DanKS\runs\colab_v4_l4\danks_v4_colab_l4_bundle.zip`（约 40 MB，内含 `guandan`、`DanKS_v4`、8 个冻结 Phase 0 数据文件、`external/fabledan` 与权重、以及 `bundle_manifest.json`，零 `versions/v3` / 零 `.pt` / 零 `__pycache__`）。
2. 在 Google Drive 根目录创建文件夹 `danks_v4`，并将 zip 上传到精确路径：
   ```text
   MyDrive/danks_v4/danks_v4_colab_l4_bundle.zip
   ```
   对应 Colab 挂载路径为：`/content/drive/MyDrive/danks_v4/danks_v4_colab_l4_bundle.zip`。
3. 同步上传两个一键运行本（也可直接在 Colab 中从本地打开）：
   - `d:\project\DanKS\versions\v4\colab\DanKS_v4_Phase2_HCO_BC_L4.ipynb`
   - `d:\project\DanKS\versions\v4\colab\DanKS_v4_Phase25_3_RL_L4.ipynb`

---

## 二、Colab NVIDIA L4 分步执行顺序

所有 Notebook 均要求在 Colab 右上角 **更改运行时类型 → 硬件加速器选择 `L4 GPU`**（24 GB VRAM，原生 `bfloat16`）。

### 第 1 步：Phase 2 监督训练（Notebook 1：`DanKS_v4_Phase2_HCO_BC_L4.ipynb`）
1. 确认 `MyDrive/danks_v4/danks_v4_colab_l4_bundle.zip` 已上传到位。
2. 点击 **代码执行程序 → 全部运行（Run All）**：
   - 自动挂载 Drive、校验 L4 `bf16` 与 `/content` ≥ 45 GB 本地 NVMe 磁盘；
   - 复制并解压 zip 到本地 SSD，逐文件比对 `bundle_manifest.json` SHA-256 及锁定 `blind_47` SHA-256（`368c35f0a9ba128a22176c63ade3b1303b204730fd35ab351685dd199892c116`）；
   - 按顺序自动执行 `extract → kscb_pretrain → hco_room_avg → hco_winner → bc_init → eval`（全阶段 `--resume` 可断点续跑）。
3. **Scorecard 验收（Cell 6）**：
   - 检查 `v4_hco_room_avg`、`v4_hco_winner`、`v4_bc_deploy` 在 `blind_47` 与 `blind_100` 上的 `all_top1_acc`、`multi_choice_top1_acc`、`multi_choice_non_pass_top1_acc`、`multi_choice_nll`、`pass_play_acc`、`ece_15bin`、Platt `T*`、行为对齐 `L1` 与 9 局金丝雀通过率；
   - 确认 Drive 目录 `MyDrive/danks_v4/phase2/exports/` 下 5 个导出权重全部非空：
     - `v4_kscb_pretrain.pt`
     - `v4_hco_room_avg_deploy.pt`
     - `v4_hco_winner_deploy.pt`
     - `v4_bc_init.pt`
     - `v4_bc_deploy.pt`

### 第 2 步：Phase 2.5 验证门控 50k 局（Notebook 2：`DanKS_v4_Phase25_3_RL_L4.ipynb`，Wave 4 独立目录）
1. 保持 Cell 1 默认配置 `RUN_MODE = "phase25_l4_50k"`（自动隔离写入全新 Wave 4 目录 `MyDrive/danks_v4/rl_phase25_v4w4_50k/`，不碰撞旧目录），点击 **全部运行**（L4 预计约 1 小时，自动先测 `u=0` 起跑线再每 10,000 局考一次试）。
2. 训练结束后查看 **Cell 5** 四项 Wave 4 Go/No-Go 门控指标，全部 `PASS` 方可进入 Phase 3：
   - **吞吐**：`mean_gph >= 10,000 games/hr`（仅统计 `u > 0` 非 warmup 步）
   - **特权评论家（真实样本外）**：`oracle_ev_pre >= 0.35`（同步查看 `oracle_ev_pre_mc` 与 `ref_kl`）
   - **策略健康**：`norm_entropy` 处于 `[0.15, 0.85]`（`u > 0` 非 warmup 步）且全程无 Watchdog `halt`
   - **实战强度**：同一最佳 `u > 0` checkpoint 行上 `baseline_wr >= 53%`、`fabledan_wr >= 52%` 且 `eval_wr >= u0_eval_wr + 3%`（同时关注 `canary >= 6/9`）

### 第 3 步：Phase 3 生产训练 500k → 1M+ 局（同一 Notebook 2）
1. **500k 生产跑**：在 Notebook 2 的 **Cell 1** 将 `RUN_MODE` 改为 `"phase3_l4_500k"` 并运行。脚本自动路由至全新干净的 Wave 4 生产目录 `MyDrive/danks_v4/rl_phase3_v4w4_prod/`（绝不覆盖旧 `rl_phase3_prod` 或 Phase 2.5 产物），每 12 分钟原子同步断点与 `milestones/*.pt` 至 Drive。
2. **无缝续跑到 1M+ 局**：500k 完成后，只需在 **Cell 1** 将 `RUN_MODE` 改为 `"phase3_l4_1m"` 并再次运行。由于 `phase3_l4_500k` 与 `phase3_l4_1m` 共享 `MyDrive/danks_v4/rl_phase3_v4w4_prod/` 且开启 `--resume`，系统会从 500k 精确接续训练状态、PFSP 对手池与固定探针批次直到 1,000,000 局。

---

## 三、本地 Windows PowerShell 离线 Tier-2 晋级赛（2,000 局镜像对战 `v3 u000050 + NewRet-v3`）

从 Google Drive（例如 `MyDrive/danks_v4/rl_phase3_v4w4_prod/best_deploy.pt` 或某里程碑权重）下载模型到本地：
`d:\project\DanKS\runs\colab_v4_l4\v4_best_deploy.pt`

然后在本地 **Windows PowerShell 5.1** 中执行以下一行命令（`n_pairs=1000` 即严格镜像交换座位的 **2,000 局**对战，默认 8 核 CPU 并行；注意单线程 BLAS 与 `if __name__ == '__main__':` 保护）：

```powershell
$env:PYTHONPATH = 'd:\project\DanKS\versions\v4;d:\project\DanKS'; $env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'; $code = @'
import json, pathlib
from DanKS_v4.rl.eval_arena import run_tier2_local_v3_duel
if __name__ == '__main__':
    res = run_tier2_local_v3_duel(
        v4_deploy_ckpt=r'd:\project\DanKS\runs\colab_v4_l4\v4_best_deploy.pt',
        v3_ckpt=r'D:\project\guance\local_data\models\catalog\danks-v3-newretv3-hco-u000050\weights\newretv3_hco_u000050.pt',
        n_pairs=1000,
        num_workers=8,
    )
    out = pathlib.Path(r'd:\project\DanKS\runs\colab_v4_l4\tier2_v4_vs_v3_u000050_2000g.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(res['duel'], indent=2, ensure_ascii=False))
'@; d:\project\DanKS\.venv_cuda\Scripts\python.exe -c $code
```

> **对手权重说明（全部按严格只读方式加载，严禁修改 `D:\project\guance\` 或 `versions\v3\`）**：
> - **默认主考官 `v3 u000050`（只读）**：`D:\project\guance\local_data\models\catalog\danks-v3-newretv3-hco-u000050\weights\newretv3_hco_u000050.pt`（SHA-256 `110a573c6e685ccac7581060dbdd7f89d5f1a69493f9f601a4a1bea9d35edf73`，与 Phase 0.5 校准基线完全一致）。
> - **可选替代对手 1 — Guance 现网目录 `v3 u000020`（只读）**：`D:\project\guance\local_data\models\catalog\danks-v3-newretv3-hco-u000020\weights\newretv3_hco_u000020.pt`。
> - **可选替代对手 2 — 仓库内置回退权重**：`d:\project\DanKS\checkpoints\top10_selector_v3_online.pt`。

---

## 四、如何解读 95% 配对自助法置信区间（Paired Bootstrap CI）与 Bean EV

Tier-2 考场使用 **1,000 副锁定牌局 × 2 局镜像换座（2,000 局）**，每副牌对 `v4` 分别执 `(0, 2)` 队与 `(1, 3)` 队各打一局，完全消除起手牌运方差，并严格按腾讯掼蛋 **`1 : 2 : 4`** 番数结算（双下/头游二游 `±4`、单下 `±2`、小胜/小负 `±1`）：

| 关键字段 | 含义 | 晋级 / 压制判定标准 |
| --- | --- | --- |
| `win_rate` & `win_rate_ci95` | 2,000 局配对胜率及 95% Paired Bootstrap 置信区间 `[lo, hi]` | 强晋级建议 `win_rate_ci95[0] > 0.50`（下界严格过 50%），说明在 95% 置信度下显著强于 `v3 + NewRet-v3` |
| `bean_ev` & `bean_ev_ci95` | 每局平均净赢豆倍率（范围 `[-4, +4]`）及 95% CI `[lo, hi]` | **核心上线指标**：必须看 `bean_ev_ci95[0] > 0.0`（下界严格大于 0）；若 `bean_ev > +0.15` 且下界 > 0，代表在 `1:2:4` 真实结算体系下具备稳定正收益优势 |
| `p_bean_gt_zero` | 2,000 次配对自助抽样中 `bean_ev > 0` 的比例 | 建议 `>= 0.975`（单侧 97.5% / 双侧 95% 显著） |
| `double_win_rate` vs `double_loss_rate` | `±4` 番双上/双下占比 | 核验模型是否以“高双下风险换小胜”；健康强模型应表现为 `double_win_rate > double_loss_rate` 且 `bean_ev` 与 `win_rate` 同向提升 |
| `reward_norm_ev` | `bean_ev / 4.0`（归一化到 `[-1, +1]`） | 与 RL 训练日志及 Tier-1 考场保持同一量纲，便于跨里程碑纵向对比 |

若某次评估出现 `win_rate > 50%` 但 `bean_ev <= 0`（赢小局输双下），属于典型的 `1:2:4` 番数失衡，**不可直接上线**，应结合 `double_loss_rate` 与 `canary_9` 排查炸弹保留与收官策略后再迭代。
