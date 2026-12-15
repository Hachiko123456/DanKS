# DanKS v0.1.1 对 DanZero：40 局同牌小样本规范

日期：2026-11-19（北京时间）。用户要求继续用 DanZero 对第三方 DanKS v0.1.1 作小样本实测。

## Spec

- 完整复用上一轮 DanKS/FableDan 的 20 个实际案例：相同 108 张物理牌、13 个级牌、四类首家及 seed=20261119，每组仅交换模型队伍，共 40 局。
- 使用同一只读 SingleDealEngine，协议 single_deal_no_tribute_v1。单局、不进贡、不延续升级赛，不启用 V3Pro，也不训练或设置墙钟超时判负。
- DanKS 主权重 SHA-256 为 `91356edfd46ccfd54d03d5ce8bf181d3b31326d5650897a5a3d0c29e1bcedb08`，现有 V3 适配与 max_partitions=8 不变。
- DanZero 使用 rlcard-guandan 随库 `guandan_rlcard/baselines/danzero/q_network.ckpt`，SHA-256 为 `a6f132e50e205709c0efdb1b550d935c5bfc313b21726b0e70e300b6cd7ea1a3`。复用已存在的 evalsuite.danzero_adapter.DanZeroDiagnosticAgent，受限加载12个NumPy数组、CPU冻结、保持原生特征与候选顺序。
- 模型只收自己手牌与明确公开观察，不能读取其他暗手。DanZero 多候选决策必须真实执行原生 Q 网络；单候选遵从原生直接返回语义。异常不得回退随机/规则策略，也不能计为负场。
- 全部记录明确命名为 DanZero，不改写成 FableDan 或复用其权重字段。保存原始动作、Q调用证据、名次、团队级分、耗时和完整案例。

## Acceptance Criteria

1. 预检 DanZero 原始文件摘要、受限数组加载与真实960候选的Q推理；只能选当前合法编号。
2. 单独运行新入口专项，检查对手身份、公开输入、成对案例、按队计分、异常拒绝和旧结果不被改写。
3. 先跑一组两局真实pilot并独立重放，再沿同一manifest完成剩余38局；已完成局不重复计数。
4. 最终40局、20对完整，所有动作逐步重放、观察与候选、终局及独立团队±3/2/1复算通过。
5. 运行前后复查两份权重与只读依赖摘要；报告本轮和之前FableDan轮使用相同的完整案例。
6. 胜率、平均升级收益及按pair bootstrap区间均以完整记录计算；小样本不视作稳定强弱或论文成绩复现。

预期验证：`python -X utf8 -m pytest -q tests/test_danks_danzero_duel.py`，以及实际新入口的 `run` / `verify` 命令；精确命令和实际结果存入最终报告。

## 计划、依赖与修改范围

- 主代理新增 examples/danks_danzero_duel.py，负责加载、真实对战、持久化、独立重放与汇总，并执行pilot、40局、复算和报告。
- deepseek-coder子代理仅新增 tests/test_danks_danzero_duel.py，独立审查DanZero适配器并编写有效边界测试；不改运行代码或外部来源。
- 新入口可复用旧入口的通用哈希、JSON、案例生成和观测摘要等纯工具，但不修改 examples/danks_fabledan_duel.py、examples/danks_arena_adapter.py、原40局结果及其manifest，保持原验收可重放。
- 对外测试接口：DANZERO_SHA、danzero_config(config)、generate_cases(pairs,seed)、summarize(records,planned)、verify_record(record,case_data,max_steps)。配置包含 referee_source 与 danzero_checkpoint；danzero_config 返回现有受限代理所需 sources.rlcard / diagnostic_danzero / match.device。
- D:\project\guandan-arena、D:\project\rlcard-guandan、D:\project\FableDan 与原权重全部只读；只在当前DanKS项目写入本次入口、测试、文档和 runs/danks_v011_vs_danzero_40_20261119/。
- 本次只做本机CPU对战，不进行云端任务、训练或改变已有来源。
