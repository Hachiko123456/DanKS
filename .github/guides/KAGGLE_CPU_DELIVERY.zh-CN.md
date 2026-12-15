# 三模型 Kaggle CPU 评测交付记录

日期：2026-11-19（北京时间）。用户已明确授权完成工程、私有上传并运行评测。

最终更新（2026-11-20）：用户回传结果包，3,120局已全部正常完成。主代理核对全部1,560个pair和3,120份游戏文件、复算计分，并抽样60局/5,451步规则重放通过。正式胜率：DanKS/FableDan为62.60%，DanKS/DanZero为75.77%，FableDan/DanZero为52.69%。完整统计边界与延迟分析见[最终结果分析](KAGGLE_CPU_FINAL_RESULTS.zh-CN.md)。下方运行中内容保留为历史交付证据，当前状态以本更新为准。

## 当前状态

已实现、独立测试并上传私有 Dataset；第 2 版云端运行已实际通过 Linux C++ 编译及双后端推理对照，并完成并发配置测速。程序已按选择的四进程配置开始 3,120 局计划，首个种子验收已通过，后续种子正在评测；完整结果尚未完成，不能将启动成功视为评测完成。

进度更新（2026-11-19 21:49，北京时间）：实际流日志已核验 **1,188/3,120 局，38.1%**，首个种子门槛已通过，任务仍为 RUNNING。正式运行约 3 小时 22 分；累计约 353 局/小时，近半小时约 419 局/小时。按当前速度估算尚需约 4.5–5.5 小时，预计 11 月 20 日凌晨约 02:30–03:30 完成；软停止派发预算约为 04:32，随后仍需收尾。原始最新日志、输出可用性检查和计算在 `runs/kaggle_cpu_acceptance/progress_check/`。

本版控制台遗漏了实时胜率输出，只打印进度；胜率定期写入运行目录的 summary.json。当前 Kaggle 最新版本和明确 v2 的输出列表都为空，尚未发布可读取的汇总文件，因此本次进度查询无法可靠给出中途胜率。不能将此前40局或局数进度作为当前胜率。

- [私有 CPU Notebook](https://www.kaggle.com/code/hachiko123/danks-three-model-cpu-cbf731c2bdc1b81c)。
- [私有输入 Dataset](https://www.kaggle.com/datasets/hachiko123/danks-three-model-cpu-payload-cbf731c2bdc1b81c)。
- 服务器返回确认 `is_private=true`、`enable_gpu=false`、`enable_tpu=false`、`machine_shape=None`。
- 预先固定三组对阵、10 个种子、13 个级牌、4 种首家，520 个案例 / 1,560 个同牌 pair / 3,120 局。每对阵 1,040 局。
- 上传交接时已核验 62/3,120 局，当时首个种子的 312 局门槛尚未完成；后续进度以本节带时间的更新为准。测速的 18 局独立保存，不混入正式计分。任务继续在 Kaggle 上运行，不依赖本机保持开机。

## 完成的工程

- 独立 `cpu_eval/`：相对路径、源码/权重摘要、均衡计划、三份真实冻结策略、持久 CPU 工作进程、完整 pair 重放收据、成对区间及分层报告。
- 仅完整且核验通过的两腿进入统计；DanZero 保留原生 Q 调用、Q 输出与 argmax 证据，禁止错误时退回随机或规则策略。
- 每次最多四个在途 pair，单进程数值线程为一；心跳、停止派发、等待收尾与结果恢复均有实现。
- 首个种子的 104 局/对阵必须全部核验后，才允许进入其余种子。
- C++ 预检在新进程分别运行 Python/native 模式，比较真实合法观察、召回候选顺序、结构分数、输入张量、logits/value 及最终动作；Windows 的 Python 通过不冒充 Linux native 通过。
- 约 38.3 MB 白名单载荷，三权重及必要推理/构建源码、原许可，不包含凭据或其他项目运行数据。ZIP 与每份原文件都由固定摘要绑定。
- Kaggle 入口支持原 ZIP 或平台自动展开的 Dataset，验证同一 manifest 与每份文件后复制到 working。
- 云端先编译并验收 native，再对同样三对 pair 实测 1/2/4 进程，选择实际最快并发。总会话使用约 10.25 小时软预算，保存 complete/partial 并封装结果。

## 主代理实际独立验证

- 原来源三组对阵真实六局通过，各局均经过独立裁判重放。
- v1 隔离包六局 / 三个 pair 通过，随后用停止标记真实恢复；既有收据通过重放，不重复派发，仍保持六局。
- 五类固定观察覆盖真实首手、少牌、跟牌、大小王、四王、配子、A低/高顺，最终 v3 隔离 Python 推理通过。
- 新模块专项：144 通过、3 个明确跳过；另外显式绑定真实隔离载荷的 preflight 专项 37 通过。
- 最终全仓：294 通过、3 跳过、1 个原有失败（33.73 秒）。失败仍是 Windows CRLF 导致网页服务 LICENSE 的原字节摘要不同，未修改服务文件掩盖。
- Kaggle 自动展开输入修复后：入口/封包专项 60 通过、1 个 Windows symlink 权限跳过；完整真实 99 文件展开载荷验证通过。
- 云端第 2 版 native 预检实际返回 `passed=true`、`backend=native`、`native_available=true`、`native_passed=true`，编译与对照总耗时约 114.96 秒。
- 云端相同三组 pair / 六局实测（包含启动、推理和重放）：1 进程配置 232.86 秒、2 进程 128.23 秒、4 进程 120.11 秒，选择四进程。仅三个在途任务的小负载不等于四核满载极限，也不是 C++ 相对 Python 的加速倍数。
- 原来源串行六局与隔离包双进程六局的逐步动作、观察摘要、名次和得分逐值相同。
- 重新拉取云端第 2 版源代码与私有 CPU 元数据，上传脚本 AST 与本地通过测试的脚本一致。

主代理独立审查了三个 deepseek-coder 工作包的关键代码和断言，实际运行上述测试与真实推理，没有把子代理自测当成最终结论。

## 发现与修复闭环

1. 初次隔离 preflight 发现双副牌副本保留逻辑错误，构造配子局面时 StopIteration。已改为按牌码多重集合保留目标，新增真实默认观察重建断言；随后实际隔离推理通过。
2. CLI 相对上传路径被拼入 Windows 临时缓存，首次上传在本地失败。改用解析后的绝对目录，私有 Dataset 上传成功并实际 ready。
3. 云端第 1 版因 Dataset 自动展开而找不到 ZIP，未进入比赛。读取实际云端文件清单后，补齐展开输入的 manifest 与逐文件校验，单测及真实完整载荷检查通过；用同一 Dataset、同一 Notebook 提交第 2 版。没有把失败局计入胜负。

## 身份与可复现证据

输入 archive SHA-256：`cbf731c2bdc1b81cc35f892dbbc906765c83c6ceaf0c725c1295d31beeb1a69d`。

本地构建目录：`build/kaggle_cpu_eval_v3/`。实际原始日志与检查保存在 `runs/kaggle_cpu_acceptance/`，包括 `local_acceptance.json`、三组 pilot、隔离 suite/恢复、preflight 报告、私有元数据、各云端版本日志和失败修复证据。

原来的两轮 40 局入口、数据、原始模型及外部来源保持不变。运行结果若为 partial，应使用完整输出清单与原配置恢复，不能只凭控制台胜率继续混算。

## 实际操作

```powershell
python -X utf8 -m cpu_eval.package build/kaggle_cpu_eval_v3 --owner hachiko123
kaggle datasets create -p <解析后的dataset绝对目录>
kaggle datasets status hachiko123/danks-three-model-cpu-payload-cbf731c2bdc1b81c --format json
kaggle kernels push -p <解析后的kernel绝对目录>
kaggle kernels status hachiko123/danks-three-model-cpu-cbf731c2bdc1b81c
```

云端实际后端、阶段进度、吞吐、完整/部分结果以之后保存的真实日志和报告更新，当前不虚构加速倍数或最终胜率。

## 运行中交接边界

工程实现、私有封包上传、云端 CPU 配置、Linux native 对照与启动验收已完成；**整轮评测仍在进行，尚未交付最终胜率**。最近状态与原始证据见 `runs/kaggle_cpu_acceptance/cloud_handoff.json`、UTF-8 实时日志和 `cloud_v2_identity.json`。

程序以约 10.25 小时总软预算正常收尾，输出 `/kaggle/working/danks-cpu-evaluation-results.zip`，其中包含已核验的完整 pair、统计与错误记录。若该次会话为 partial，必须使用原始完整输出、同一计划及匹配的源码/数值后端恢复；禁止按日志数字补造记录或将未完成局计为负场。跨环境不匹配会明确拒绝合并。
