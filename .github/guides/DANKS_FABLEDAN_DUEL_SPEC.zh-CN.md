# DanKS v0.1.1 对 FableDan：40 局成对实测规范

日期：2026-11-19（北京时间）。任务：实际比较已验证的第三方 DanKS-Train v0.1.1 主权重与本机 FableDan 推理权重，完成几十局对战并报告原始结果。

## Spec

- 使用现有 guandan-arena 的 `SingleDealEngine` 与 `single_deal_no_tribute_v1` 协议，复用只读的 rlcard-guandan 裁判和 FableDan 原生 NumPy 推理适配器。
- DanKS 使用原 V3 网络与默认结构召回，不叠加 V3Pro，不训练，不更改权重；新增公开观察到 V3 特征的适配器。
- 两人一队：座位 0/2 对 1/3。20 个具体发牌案例各运行两次，第二次交换两队模型，保持该案例的 108 张物理牌、级牌和首家相同，共 40 局。
- 固定 seed=20261119；案例覆盖全部 13 个级牌，并轮换首家。只有当前单局，不执行进贡或下一局升级。
- FableDan 使用 `D:\project\FableDan\dist\fabledan_weights.npz`，预期 SHA-256 为 `86570527c988026f74e21e84bf2f50876ede1d38c962d196e444115cf3571310`。
- DanKS 使用此前已下载并验证的原始发布权重，预期 SHA-256 为 `91356edfd46ccfd54d03d5ce8bf181d3b31326d5650897a5a3d0c29e1bcedb08`。
- 两个模型仅接收自己的手牌、四家剩牌数、公开动作历史与相同裁判给出的当前合法动作。禁止传入对手/队友暗手、oracle、环境或可回溯到环境的对象。
- 动作编号、实体牌副本、配子声明、牌型、大小王以及序列比较点必须保留原裁判含义。DanKS 普通序列以高点编码；裁判原生序列 key 为低点，需要明确转换。
- 记录胜率、团队升级分 ±3/2/1、同牌成对净分、实际动作/名次、按级牌分组结果、耗时、非法动作和运行异常。小样本不作高手棋力结论。

## Acceptance Criteria

1. 先验证映射边界：四王、大小王、三带二、A2345/TJQKA、三连对与二连三、PASS、相对剩牌数与绝对历史座位。
2. DanKS 模型严格加载，输出有限，只选择当前合法候选编号；FableDan 通过已存在的原生编码与权重校验路径运行，无静默规则回退。
3. 先完成一组两局真实对抗并计时，审查观察与动作记录；失败不得跳过或改记为获胜。
4. 正式完成 20 组/40 局，所有记录均可由独立重放核对合法性、终局名次和团队得分。两腿的案例、实际牌和首家一致，仅模型队伍交换。
5. 运行前后复核两份权重哈希。断点续跑只补缺失局，拒绝混合不同案例、权重或代码身份。
6. 主代理独立审查子代理 diff 与断言，运行相关测试与真实对战，并亲自重算汇总。

预期命令：`python -m pytest -q tests/test_danks_arena_adapter.py tests/test_danks_fabledan_duel.py`；实际比赛和重放入口由 `examples/danks_fabledan_duel.py` 提供，并在结果报告保存精确命令。

## 执行计划和修改范围

- 子代理负责 `examples/danks_arena_adapter.py` 与 `tests/test_danks_arena_adapter.py`，只实现 DanKS 适配器与边界测试。
- 主代理负责 `examples/danks_fabledan_duel.py`、`tests/test_danks_fabledan_duel.py`、项目分析文档与本次 `runs/` 下结果；实现成对案例、运行/续跑、证据、独立重放与汇总。
- 接口冻结：`DanKSArenaAgent(checkpoint, seat, expected_sha256=..., max_partitions=8)`，提供 `inference_version`、`reset(AgentContext)`、`act(Observation)->int` 与可选 `last_diagnostics` 字典。
- 外部来源 D:\project\FableDan、D:\project\guandan-arena、D:\project\rlcard-guandan 和原权重全部只读；保留其现有未提交修改。临时诊断产物不替代原始权重。
- 本次仅本机 CPU 对战，不进行云端上传、训练或自动改动其他项目。
