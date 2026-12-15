# DanKS v0.1.1 对 FableDan：40 局结果

日期：2026-11-19（北京时间）。完整原始记录与复盘文件保存在本项目 `runs/danks_v011_vs_fabledan_40_20261119/`。

| 模型 | 胜场 | 胜率 | 团队净级分 |
| --- | ---: | ---: | ---: |
| 第三方 DanKS-Train v0.1.1 | 23 | 57.5% | +16 |
| 本机 FableDan 推理权重 | 17 | 42.5% | -16 |

采用现有统一裁判，20 组同牌换边共 40 局，覆盖 13 个级牌及四种首家。两模型各占一队两个座位，第二腿仅交换模型队伍；牌、级牌与首家保持一致。本轮仅比较单局出牌，不进贡、不延续升级赛，不叠加 V3Pro。

DanKS 双赢 5 组、双方各胜一局 13 组、FableDan 双赢 2 组。DanKS 平均每局团队级分 +0.40。按整组成对 bootstrap，胜率 95% 区间约 45%–70%，平均级分区间约 -0.05 至 +0.85。因此结论限于“本轮 DanKS 占优”，尚不足以认定稳定强于 FableDan。

## 独立验收

- 40 局全部正常结束，20 组均完整，无失败记录。
- 单独启动 verify 入口，完整重放 **3,523 步**，观察摘要、合法动作、终局名次和团队 ±3/2/1 逐项核对通过。
- 主代理另从原始 40 份 JSON 重新计算胜场、配对、级分与耗时，和汇总一致。
- 篡改动作、分数、队伍和观察摘要的四类负例均被拒绝。
- DanKS 与 FableDan 原权重 SHA-256 在运行前后不变；外部来源只读。
- 对战专项及源码约束 **51 项通过**。全仓测试 **121 通过、1 失败**，唯一失败是原有 Windows CRLF 造成服务 LICENSE 字节哈希不同，未修改该文件绕过校验。

主代理审查并独立测试了 deepseek-coder 子代理交付的适配器，没有以子代理自测代替验收。逐局重放验证合法性和计分，并不等同于重新执行每手神经网络推理；实际模型身份由只读权重摘要、源码摘要及正常对战入口绑定。

## 实战延迟限制

Windows CPU、本轮未启用 DanKS C++ 召回内核。整个选牌过程平均耗时：DanKS **0.831 秒**、FableDan **0.373 秒**；最慢一手分别为 **264.95 秒**和 **0.88 秒**。DanKS 神经网络前向平均约 **9.1 毫秒**，其主要长尾来自 Python 结构召回，25 手超过 10 秒。

比赛等待每手计算完成，没有按墙钟超时判负。因此该胜率不能直接代表有限时实战表现；原生加速或搜索预算改进后仍需单独验证耗时与棋力。

## 关键文件与命令

- [对战规范](DANKS_FABLEDAN_DUEL_SPEC.zh-CN.md)。
- [DanKS 公开观察适配器](../../examples/danks_arena_adapter.py)。
- [对战、续跑与独立重放入口](../../examples/danks_fabledan_duel.py)。
- [适配边界测试](../../tests/test_danks_arena_adapter.py)、[成对计划与汇总测试](../../tests/test_danks_fabledan_duel.py)。
- [详细结果报告](../../runs/danks_v011_vs_fabledan_40_20261119/summary.md)、[最终统计](../../runs/danks_v011_vs_fabledan_40_20261119/summary.json)、[完整重放结论](../../runs/danks_v011_vs_fabledan_40_20261119/verification.json)、[独立复算](../../runs/danks_v011_vs_fabledan_40_20261119/independent_recount.json)。`runs/` 为本地结果，按现有规则不进入 Git。

设置固定哈希种子、单线程数值库和依赖源码的 PYTHONPATH 后，实际执行：

```powershell
python -X utf8 examples/danks_fabledan_duel.py verify --output runs/danks_v011_vs_fabledan_40_20261119
python -X utf8 -m pytest -q tests/test_danks_arena_adapter.py tests/test_danks_fabledan_duel.py tests/test_repository.py::test_public_tree_contains_only_source_and_public_metadata tests/test_repository.py::test_examples_do_not_rewrite_python_import_paths
```

对战先以 1 进程完成两局 pilot，再以同一 manifest 和 `--resume --workers 2` 完成剩余 38 局。全部命令及来源/权重身份见详细报告与 `manifest.json`。

**本次几十局实测已完成并通过对战验收。剩余风险为小样本、当前 FableDan 权重代表性、单局协议以及 DanKS 的本机 Python 召回延迟。**
