# 第三方 DanKS-Train v0.1.1 权重验证

日期：2026-11-19（北京时间）。本地 DanKS 基线：`795986366d3e74f16c86a7e003c9bf93653f6aa0`。

## 结论

**可作为当前 V3 的主模型推理权重和继续训练的起点。** 主代理已经下载原始发布文件，核对哈希，使用本地 V3 代码严格加载、运行前向、接入 ProPolicy 普通决策，并通过当前 PPO CLI 完成一次合成数据的 CPU 更新。

这是第三方自行训练的权重。它的存在使“必须从随机初始化开始”的路线成为可选方案；应先独立测量这份权重的棋力，再决定是否继续 PPO 或补充人类 BC。它的实战强度、完整升级赛泛化及 Kaggle 训练性能没有在本次验收。

随附在线训练代码可供复用，但发布版的实际入口要求 Ray 和四张 GPU，不能直接按 README 的单卡示例在 Kaggle 启动。该资源门槛来自训练调度代码，**不代表推理或使用这份模型权重需要四张 GPU**。

## 1. 来源与文件身份

- [原仓库 issue #6](https://github.com/Calix-L/DanKS/issues/6)：Lloomverse 提供自己的训练仓库和发布链接，并明确区分其与原仓库官方权重。
- [第三方仓库](https://github.com/Lloomverse/DanKS-Train)。
- [v0.1.1 发布页](https://github.com/Lloomverse/DanKS-Train/releases/tag/v0.1.1)。
- [原始权重下载](https://github.com/Lloomverse/DanKS-Train/releases/download/v0.1.1/top10_selector_v3_online.pt)。
- 与发布匹配的源码提交：`e773917db2ece178b25c019fba0023edf78c3d73`。
- 文件名：`top10_selector_v3_online.pt`。
- 文件大小：**18,151,074 字节**，约 17.31 MiB。
- SHA-256：`91356edfd46ccfd54d03d5ce8bf181d3b31326d5650897a5a3d0c29e1bcedb08`，与发布页一致。

GitHub REST API 在本次读取时返回限流，后续使用公开发布下载与固定 tag 源码完成验证，没有依赖缺失的 API 内容。发布方的 NOTICE 和权重说明声明代码及权重采用 Apache-2.0；本次未进一步审计训练数据来源。

文件和匹配源码保存在本机临时审查目录，未放入项目源码树。原始发布文件在所有检查后再次核对哈希，未被训练检查覆盖。合成数据更新产生的是另一份诊断文件，不应作为实际对战权重使用。

## 2. 与本地模型的匹配情况

读取采用 `torch.load(..., map_location='cpu', weights_only=True)`；checkpoint 的不安全全局对象检查为空，无需开启任意 pickle 对象加载。

| 项目 | 发布文件 | 本地契约 | 结果 |
| --- | --- | --- | --- |
| 状态维度 | 444 | 444 | 匹配 |
| 候选维度 | 121 | 121 | 匹配 |
| 候选数量/支持 | 10 / structured_topk | 同左 | 匹配 |
| 特征与模型类型 | top10_selector_v12_calibrated_tactics1 | 同左 | 匹配 |
| 历史长度/维度 | 15 × 61 | 同左 | 匹配 |
| 历史与信念协议 | checkpoint 声明的当前协议 | 当前 schema 常量 | 匹配 |
| hidden_dim / candidate_hidden_dim | 256 / 192 | 默认网络尺寸 | 匹配 |
| 参数量 | 4,525,461 | 同一网络构造 | 匹配 |

主代理逐字比较固定发布源码与本地源码，确认 schema、featurizer、team_belief、context、card_memory、ranker、action_generator 以及引擎 table/types 一致。partitioner 的主要差异为默认是否启用 native；model 的差异主要是静态 batch 优化、等价索引写法和可选 forward 返回值，参数键和形状一致。

额外执行 `load_state_dict(..., strict=True)`，**缺失参数为 0，多余参数为 0**。所有存储张量均有限。

## 3. 实际执行的行为检查

本地环境：Python 3.12、PyTorch 2.13.0+cpu，使用当前项目 V3/V3Pro 源码，没有安装第三方仓库为当前环境的 DanKS 包。

1. 使用本地 `build_selector_from_checkpoint` 构建模型并严格载入。
2. 用当前 `ProPolicy` 对两个小型合成局面进行普通决策，覆盖主动出牌与含 PASS 的跟牌候选；两次选出的动作编号均合法，输出有限。
3. 对上述样本组成的四行输入运行完整策略、价值与信念前向；信念形状为 `(4, 10, 3, 7)`，全部结果有限。
4. 仅对已审查差异的第三方 model 模块进行比较：加载同一权重，策略、价值、信念输出与本地模型在这些输入上的最大绝对差分别为 **0、0、0**。这不是对所有输入或所有后端的等价证明。
5. 根据上述输入构造四条合成 rollout，以当前项目真实 `train_ppo` CLI 从发布权重初始化，关闭行为预训练，完成一次 CPU PPO 更新并保存新文件。
6. 更新指标均有限，**180 个参数张量发生变化**，更新后参数均有限。原始发布权重哈希保持不变。

实际 learner 参数如下；变量对应审查目录中的真实输入和输出，而非已经准备好的实战数据：

```powershell
python -X utf8 -m DanKS.training.train_ppo `
  --init-checkpoint $checkpoint --rollout $syntheticRollout `
  --device cpu --behavior-pretrain-epochs 0 `
  --epochs 1 --train-iters 1 --batch-size 4 `
  --lr 0.00001 --target-kl 1 --disable-tactical-resampling `
  --output $diagnosticOutput
```

完整诊断脚本已在临时审查目录实际执行：

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = "$PWD;$PWD\versions\v3;$PWD\versions\v3pro"
$weightReview = Join-Path $env:TEMP 'danks-weights-review-b99de6b185404f40b096900a6f3ab801'
python -X utf8 (Join-Path $weightReview 'verify_release_weight.py')
```

**该命令实际退出码为 0，所有上述断言通过。** 输入仍为合成数据，没有实测完整对局胜率或实际 CUDA 性能。

## 4. 可以继续训练，但不属于完整状态恢复

发布文件 `kind` 为 `top10_online`，内容是模型参数与特征/架构元数据，不含 AdamW 动量、RNG、采样进度或残局专家身份。

本地 learner 在本次继续训练时实际报告 `optimizer_state=legacy_fresh`：模型从预训练参数开始，优化器重新创建。这是有效的权重热启动，不是发布方长跑作业的精确断点续接。后续自己的 PPO checkpoint 可采用本项目的优化器伴随文件，但仍需完善整套采样和恢复状态。

下一步可以省掉“必须先从随机权重训练第一份模型”的要求。行为克隆仍可作为后续实验选项，是否有价值应由对抗结果和失误分析决定。

## 5. 发布方自报棋力的适用边界

[发布页](https://github.com/Lloomverse/DanKS-Train/releases/tag/v0.1.1)给出的比较为：

- v0.1.0 对某个初始 baseline checkpoint：200 局，57.5%。初始对手的具体身份未公开，不能自行认定它是随机模型或高手模型。
- v0.1.1 对发布的 v0.1.0：种子 2026 下 200 局为 55.0%；种子 2027 下另一组 200 局为 56.5%。

这些是发布方记录，主代理没有独立复现。不能从中推出胜过熟练玩家、原作者模型或其他强 AI 的胜率。

固定 tag 的评测脚本交替交换队伍，但每次重新发牌，没有同一副牌换边重放；小样本及相关牌局的统计范围也要另核对。脚本将奖励除以 3 后输出 `avg_score_*`，证据文件使用 `avg_levels_*`，因此报告中的平均升级数不能直接视为当前代码已复现的同尺度指标。

此外，[公开采样代码](https://github.com/Lloomverse/DanKS-Train/blob/e773917db2ece178b25c019fba0023edf78c3d73/versions/v3/DanKS/training/train_online.py#L429)每次新建桌，从打 2 的小局开始，终局后重开桌；底层引擎虽支持升级与进贡，当前采样和评测循环没有训练完整升级赛。该主权重在其他级牌、完整升级流程和对手风格上的泛化需专项测量。

## 6. Kaggle 采用建议

**模型可以采用，附带的在线训练入口需要适配。** 主代理对照源码确认了子代理指出的限制：

1. [`train_online.main`](https://github.com/Lloomverse/DanKS-Train/blob/e773917db2ece178b25c019fba0023edf78c3d73/versions/v3/DanKS/training/train_online.py#L2741) 无条件调用 Ray 入口；后者要求 `RAY_ADDRESS` 和同节点至少四张 GPU，并创建两个各占两张卡的 actor。Kaggle T4×2 无法直接满足。
2. 本地多进程函数保留在源码中，但普通 CLI 不调用它；其本身也要求不同的加速设备。
3. 训练硬编码 BF16，并存在面向较多 CPU/大量牌桌的配置。T4 数值精度和四核 CPU 的适配必须单独处理，不能外推发布方省略硬件配置的高吞吐数字。
4. README 的 `--batch-size` 不在该入口参数中，且示例遗漏必填 `--infer-device`。本次也读取了当时 main 的 train_online 源码，其 SHA-256 与 tag 文件相同。
5. 在线默认更新一次，而保存周期为每 100 次；退出没有最终保存。导出不带优化器、采样和随机状态，需要补齐短作业保存与跨会话恢复。

因此，应先用当前 V3 对这份权重做独立完整规则对抗，复用第三方的采样/评测实现时进行明确移植，再建立适合 Kaggle 的单机训练模式。原先“自行补全部训练工程”的预算应随实际复用范围重新估计，不再把从随机初始化训练 BC 作为唯一前置条件。

## 7. V3Pro 的边界

本次已证明该权重可以用于当前 ProPolicy 的普通决策，因此可以研究配牌保护与等价理牌增强。这个发布文件没有提供与其匹配的 `specialist` / `extended_specialist`；不能因此宣称自动获得学习型残局搜索或原作者残局专家能力。

## 8. 最终验收结论

- 发布文件可下载且哈希匹配：**通过**。
- 当前 V3 严格加载、有限前向和合成合法候选选择：**通过**。
- 与已审查发布模型的样本前向结果比较：**通过**。
- 当前项目真实 PPO CLI 从该权重进行一次 CPU 更新：**通过**，使用新优化器。
- 原始权重保持不变：**通过**。
- 完整实战棋力、完整升级赛泛化、实际 CUDA/Kaggle 吞吐与长期训练恢复：**未验收**。

第三方训练/评测代码由 deepseek-coder 子代理只读审查后，主代理独立复核固定级牌、小局终止、Ray 四卡入口、权重导出、保存周期和评测计分代码。没有将静态审查或发布方自报数字当作独立胜率测试。

本次未修改模型、训练或网页服务代码。验证产物位于临时目录，项目仅新增/更新分析文档。建议将这份权重作为当前最先评测的候选起点；其“可用”已经有技术验证，“足够强”仍需对抗证据。
