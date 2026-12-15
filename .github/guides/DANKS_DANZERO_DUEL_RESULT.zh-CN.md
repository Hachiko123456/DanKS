# DanKS v0.1.1 对 DanZero：40 局结果

日期：2026-11-19（北京时间）。实际对战和原始证据位于 `runs/danks_v011_vs_danzero_40_20261119/`。

| 模型 | 胜场 | 胜率 | 团队净级分 |
| --- | ---: | ---: | ---: |
| 第三方 DanKS-Train v0.1.1 | 30 | 75% | +60 |
| rlcard-guandan 随库 DanZero | 10 | 25% | -60 |

DanKS 平均每局团队收益 +1.50 级。20 组同牌换边中，DanKS 双赢 10 组，双方各胜一局 10 组，没有 DanZero 双赢的组。

按整组成对 bootstrap，DanKS 胜率 95% 区间约 65%–85%，平均每局级分区间约 +1.125 至 +1.90。本轮对这份随库 DanZero 权重的优势较清楚；该小样本不能直接代表其他 DanZero checkpoint、论文成绩或人类高手对战结果。

## 与上一轮的对照

两轮使用完全相同的 20 个实际发牌案例、级牌和首家，每组两腿只交换模型队伍。DanKS 权重、默认 Top10 召回和 max_partitions=8 保持不变，没有训练或叠加 V3Pro。

| DanKS 的对手 | DanKS 胜场/总局数 | DanKS 胜率 | DanKS 团队净级分 |
| --- | ---: | ---: | ---: |
| FableDan 本机权重 | 23/40 | 57.5% | +16 |
| DanZero 随库权重 | 30/40 | 75% | +60 |

这说明该 DanKS 权重在本批牌上对 DanZero 的表现优于其对 FableDan 的表现；没有据此推导 FableDan 与 DanZero 的直接对战胜率。

## 规则与实际对手

- 使用现有 SingleDealEngine，single_deal_no_tribute_v1，固定 108 张物理牌、13 个级牌与四种首家。
- seed=20261119，20 组各换边一次，共 40 局；单局不进贡、不延续升级赛，不设置墙钟超时判负。
- DanZero 文件为 `D:\project\rlcard-guandan\guandan_rlcard\baselines\danzero\q_network.ckpt`，SHA-256 为 `a6f132e50e205709c0efdb1b550d935c5bfc313b21726b0e70e300b6cd7ea1a3`。
- DanKS SHA-256 为 `91356edfd46ccfd54d03d5ce8bf181d3b31326d5650897a5a3d0c29e1bcedb08`。
- DanZero 复用原生 567 维状态动作特征、Q 网络和候选顺序；受限加载 12 个 NumPy 数组并冻结。所有 **1,323 次多候选决策均检查了真实 Q 网络调用**。单候选按原生语义直接返回，没有随机或规则回退。
- 两边只看到自己的手牌、公开信息和裁判合法候选；没有向策略提供其他玩家暗手或 oracle。
- 先单进程完成两局 pilot，再用四个 CPU 工作进程、每进程一个数值线程完成剩余 38 局。数值库、环境、来源文件、权重、原牌组清单和每局 manifest 摘要均有记录。

随库 DanZero 文件不包含训练步数或论文实验身份元数据，本轮只对这个可核对的具体模型负责。

## 独立验收

- 40 局正常完成，20 对完整，0 失败记录。
- 单独执行 verify 入口，逐步重放 **3,522 步**，观察、合法动作、Q 调用证据、终局名次与得分通过。
- 主代理另从 40 份原始 JSON 重新计算胜场、±3/2/1、成对分布、动作数、Q调用数和权重摘要；得到 30 胜、净 +60 级，与汇总一致。
- 缺失 Q 执行、错误对手身份、非法动作、篡改得分和错误 manifest 绑定五类负例全部被拒绝。
- 两份原权重与外部来源只读；前后哈希一致。旧 FableDan 的 manifest、40 份逐局记录和来源身份保持不变。
- 新入口、适配与相关仓库约束专项 **74 项通过（7.48 秒）**。全仓测试 **144 通过、1 失败（19.53 秒）**，唯一失败仍是既有 Windows CRLF 导致服务 LICENSE 字节哈希不一致。

测试由 deepseek-coder 子代理编写后，主代理亲自审查断言、运行专项与全仓测试，再执行真实 pilot、正式比赛、独立重放和原始计分复算；没有将子代理自测当作最终验收。

## 延迟限制

本轮 Windows CPU 未启用 DanKS C++ 召回内核。整个选牌过程平均耗时：DanKS 约 **1.040 秒**，DanZero 约 **0.0036 秒**；最慢一手分别约 **127.39 秒**和 **0.19 秒**。

DanKS 网络前向平均约 **10.2 毫秒**，主要长尾仍在 Python 结构召回，31 手超过 10 秒。由于本轮不按超时判负，75% 不能直接解释为有限时实战胜率。与上一轮的耗时差异还包含对手出牌路径和并行度不同，不代表已经优化了性能。

## 文件与复现命令

- [实施规范](DANKS_DANZERO_DUEL_SPEC.zh-CN.md)。
- [独立 DanZero 对战入口](../../examples/danks_danzero_duel.py)、[测试](../../tests/test_danks_danzero_duel.py)。原 FableDan 入口没有修改。
- [最终统计](../../runs/danks_v011_vs_danzero_40_20261119/summary.json)、[完整重放结论](../../runs/danks_v011_vs_danzero_40_20261119/verification.json)、[独立复算](../../runs/danks_v011_vs_danzero_40_20261119/independent_recount.json)。
- 同目录 `manifest.json`、`games/`、`games.jsonl`、`negative_checks.json`、`acceptance_checks.json` 保存来源和逐步证据。`runs/` 按现有规则仅本地保留。

设置 PYTHONHASHSEED=0、单线程数值库环境及当前 V3、examples、arena 根目录/src、rlcard-guandan 的 PYTHONPATH 后，实际执行：

```powershell
python -X utf8 examples/danks_danzero_duel.py run --pairs 20 --workers 1 --max-games 2 --output runs/danks_v011_vs_danzero_40_20261119
python -X utf8 examples/danks_danzero_duel.py run --pairs 20 --workers 4 --resume --output runs/danks_v011_vs_danzero_40_20261119
python -X utf8 examples/danks_danzero_duel.py verify --output runs/danks_v011_vs_danzero_40_20261119
```

对战与独立重放命令实际退出码均为 0。本次不训练、不上传云端、不改变原模型或来源。

**本轮小样本对战验收通过，DanKS 30:10 领先这份 DanZero。有限时部署性能、其他权重和更大样本的结论需要单独验证。**
