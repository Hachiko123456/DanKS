# 三模型 Kaggle CPU 评测实施规范与验收

日期：2026-11-19（北京时间）。用户已授权完成 CPU 加速评测工程、上传其 Kaggle 并运行评测。默认私有 Dataset、私有 CPU Kernel，独立于既有 PerfectDan 任务，不修改或停止其他任务。

## Spec

- 复用已经验证的统一裁判、DanKS V3、FableDan NumPy 和 DanZero 原生 Q 适配，所有源码/权重只读。
- 三个对阵：DanKS/FableDan、DanKS/DanZero、FableDan/DanZero。每组同牌换边两局，13 级牌 × 4 首家 ×10种子=520对/对阵，1,040局/对阵，总3,120局。种子固定为20261119至20261128。
- 所有对阵共享实际发牌案例。按种子、级牌、首家与对阵交错调度，先完成种子20261119的104局/对阵（312局）云端验收，再自动继续其余预定案例，不根据胜率改变样本量。
- 单局不进贡、不跨局升级，不启用V3Pro。两边模型只收公开观察与自己手牌。多候选DanZero必须真实执行Q网络，异常不得计为正常胜负或回退规则/随机。
- Linux现场构建当前V3 C++内核；新进程比较Python与native路径的候选、分值、logits、动作，必须将结果写入证据。失败时显式退出或使用明确标记的Python后端，不能静默混算。
- 配置和payload仅使用相对路径；显式白名单封包推理源码、必要构建源码、三份已核对权重、许可及最小验收样本。不得上传用户凭据、.git、环境、其他项目结果或不相关文件。
- CPU四核最多4进程，每进程1数值线程，GPU和TPU关闭。先用1/2/4进程相同小计划计时确定云端并发；保留数值/软件版本、源摘要和后端身份。
- 10–10.5小时软预算，停止派发后等待在途pair完成，完整核验后原子保存receipt。最后输出完整或partial报告并正常退出，发布输出可用于跨会话续跑。失败局不计数，明确保存错误。
- 输出中文阶段与进度日志、JSON事件、逐局动作与模型调用证据、paired bootstrap区间、胜率、团队±3/2/1、按种子/级牌及延迟。只将已重放验证的完整pair纳入正式统计。

## 模块接口与数据

新独立包 `cpu_eval/`；保留旧examples和40局结果冻结。

打包结构：`application/cpu_eval/`、`application/examples/danks_arena_adapter.py`、`upstream/danks/`（V3源码含native_cpp）、`upstream/arena/`（裁判/适配入口）、`upstream/rlcard/`（原生推理依赖闭包）、`upstream/fabledan/`（NumPy推理闭包）、`weights/`、`licenses/`、`config.json`、`payload_manifest.json`。Dataset含payload.zip和dataset-metadata.json；kernel脚本绑定archive SHA256与manifest SHA256。

`config.json` 顶层固定 `schema='danks_cpu_round_robin_v1'`；sources为danks/arena/rlcard/fabledan相对路径；weights为danks/fabledan/danzero的path/sha256；seeds、levels、first_seats、comparisons、max_steps=1000、max_partitions=8。

公共函数：

- `cpu_eval.common`: sha256_file、canonical_hash、save_json、load_json、configure_cpu、resolve_config(root)、configure_imports(root,config)。
- `cpu_eval.plan`: `build_plan(config)` 返回版本、cases、jobs与plan_hash；job含job_id、comparison（两个模型名）、case、seed、seed_index；每job两腿。
- `cpu_eval.worker`: `initialize(root, config, backend, run_identity)`、`execute_pair(job, output)`；后者保存并返回receipt，游戏文件包括原案例、comparison、pair/leg、动作、结果、秒数和run_identity。`verify_pair(receipt, root_or_config, run_identity)` 独立重放并验证文件哈希、身份、完整两腿和计分。
- `cpu_eval.report`: `summarize(receipts, plan)`、`write_reports(output,receipts,plan)`，按comparison独立统计，receipt games为两腿记录。
- `cpu_eval.suite`: CLI与有限派发、恢复、心跳、工作进程。
- `cpu_eval.preflight`: 构建/后端对照、真实小样本和并发测速。
- `cpu_eval.package`: build封包与安全解包/文件核验。
- `kaggle/cpu_evaluation.py`: 绑定payload的私有CPU入口，验证解包、安装缺失依赖、native预检、有限时suite、最后封装结果，支持输入续跑。

## 分工与文件写入范围

- 主代理：common.py、plan.py、report.py、suite.py、kaggle/cpu_evaluation.py、集成测试、文档和最终验收/上传/云端跟进。
- deepseek-coder代理A：仅worker.py、tests/test_cpu_eval_worker.py；复用来源，正确真实模型、每pair对战、逐步重放、receipt与负例。
- deepseek-coder代理B：仅package.py、tests/test_cpu_eval_package.py；白名单文件/三权重身份、相对配置、许可、payload SHA、Kaggle metadata与防越界解包。
- deepseek-coder代理C：仅preflight.py、tests/test_cpu_eval_preflight.py；Linux构建、Python/native配对固定观察对照、源码不变、不可用时明确skip、真实1/2/4CPU吞吐测量工具。

并行任务之间禁止共写文件。所有外部项目只读，保留其未提交修改。主代理独立审查diff、断言、运行测试、真实小对局、恢复/篡改拒绝和隔离包后才上传。

## Acceptance Criteria 与实际命令

1. 源摘要、三份权重摘要、私有CPU metadata、无凭据白名单检查通过。
2. 新模块专项单测通过；缺少本机可选来源时可解释skip，不破坏原root-only CI。
3. 本地三对阵至少一组真实pair各自完成、独立逐步重放；原模型权重不变、无暗手泄漏。
4. 串行/并行、真实安全停止/恢复后的既有pair不重复、不改写，缺失/损坏证据拒绝加载。
5. 打包隔离后仅依赖payload与公共Python依赖可运行相同结果；Linux native对照只能在实际Linux环境验收，不以Windows模拟替代。
6. 私有Dataset上传就绪，Kernel GPU=false/TPU=false，实际提交后检查远端状态及启动日志。运行到云端104局/对阵验收完成后才计入正式继续阶段；若失败必须修复、重新验收并清楚记录。
7. 长评测若未在本次会话全部完成，至少确认真实云端启动/后端/模型和阶段进度，交付准确运行链接和当前状态；不得把提交成功写成已完成3,120局或最终胜率。

验证命令将以实际实现CLI补充并记录在本项目 `.github/guides/KAGGLE_CPU_DELIVERY.zh-CN.md` 与 `runs/kaggle_cpu_acceptance/`。本规范不宣称尚未发生的编译、运行或上传成功。
