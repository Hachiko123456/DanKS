# 2026-12-14 中级场只读研究规范

## 范围与接口
主样本固定 desktop-281bd6d5a70145ae9f123f5c0e860947，截止 game-0021，ID ≤1757。对照只取截止前中级场，按模型完整哈希及策略分层。读取 Guance SQLite mode=ro + query_only 单事务和公开回放、日志、事故、手牌案例、部署及训练记录。禁止写原库、回放、业务代码和权重，禁止训练、访问封存牌集、线上操作、云算力。输出仅在本目录。

## 执行顺序
1. 主分析核实批次、来源、身份、房间、重复副牌和结算，独立审计日志、工程异常及模型。并行由 deepseek-coder 仅写 endgame.py，提供基于本人牌的自由领出最小手数及测试。
2. 主分析 audit.py 生成 UTF-8 CSV，逐局键为 session_id + game_id + episode_id + started_at，关联原库 id 和公开牌序摘要。逐动作键再加 idx。逐局回算净豆，逐手重放，决策只看公开前缀及自己手牌。对照尾部、置信区间、单会话限制及空组。证据按 A 逻辑、B 强线索、C 待模拟、D 结果偏见分层。
3. 主分析独立复算、抽查、审阅差异，形成报告、案例与下一轮预注册建议。无双端证据不推定组队，只有一次会话不推断长期盈亏。

## 验收
从项目根执行 python -B reports/guance_20261214/endgame.py、python -B reports/guance_20261214/audit.py 和 python -B reports/guance_20261214/verify.py。核对 21 个唯一结算、可读回放和 SHA，名次与结算逐条一致，分解含残差闭合，动作牌数守恒，异常和无法配对项显式计数，独立检查净额、回撤及残局拆分。对照 git status 和 git diff，不得覆盖已有工作。若证据不足，标为 INCONCLUSIVE。
