# DanKS V5.1 Dual u0080 Final-Test 独立复核

2026-12-14 · 审核对象为固定权重的双排模拟验收。仅读取现成记录，未生成或重跑任何 Final 牌局，未训练、导出、替换模型或改动锁。

## 决议

**确认现行六项规则下 PROMOTE 成立。GO，批准后续将指定 u0080 单独导出为双排 ONNX 候选。** 不批准自动切换生产默认模型。单排保留 A100。导出后还要完成第 6 节的格式、数值和路由验收。本次没有产生新 ONNX。

**封存纪律有例外。** 本地冒烟先运行了正式 700M 区间前 8 副，占 0.32%。候选、基准和规则在这之前已有锁定记录，在所查材料中只见一次完整 2,500 副运行。不能宣称全部 2,500 副从未提前使用。第 3 节以现有汇总给出删除这 8 副的保守界，六项仍过线。此判断不依赖重新发牌。保留封存例外记录，700M 域不再用于选优或新模型确认。

**结论只覆盖本模型的模拟表现。** 对 A100 的名次收益提升有证据，胜率提升未获证实。指定混合对手下模拟净豆相对改善，有些场景绝对收益仍为负。没有 u0080 真人盈利或单排替代证据，也不能由单一训练种子证明整个训练方法稳定复现。

## 1. 证据、权重与锁

主要证据为 [正式 JSON](runs/v51_final_dual_u0080/kaggle_out/out/final_eval_dual_u0080.json)、[终验日志](runs/v51_final_dual_u0080/kaggle_out/out/final_eval_dual_u0080.log)、[完整 Kaggle 日志](runs/v51_final_dual_u0080/kaggle_out/danks-v51-final-dual-u0080-2500.log)、[完成锁](runs/v51_final_dual_u0080/final_test_lock.json)、[评测器](versions/v5/DanKS_v5/rl/eval_acceptance.py)。下文 E 指该评测器。外部本地取证目录 K 为 `C:/Users/yhx/.gemini/antigravity/brain/70738753-1cd7-4bd3-9097-23aadddee084/scratch/kaggle_final_u0080`。

| 文件 | SHA-256 |
|---|---|
| 指定双排输入 [dual_50k_s1/deploy_actor_u0080.pt](runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt) | `c1c0f2fc9d7f8f831dfb69e7f2954b538974fdabfd370cab4166d63b70d5b760` |
| 旧基准 [r4_i03_a100_exact.pt](runs/v50_final_eval/r4_ckpts/r4_i03_a100_exact.pt) | `28d5e670e076a22c4f215fdfe2e3e915534db173ef2dd4931d8e8584e9ee9d5b` |
| 单排 A100 ONNX，交付目录、Guance 本地目录、发行目录三份相同 | `566091a9f2dfcf7d9be817fd7acfdc10a70516d1f889875aa1115ef6525aa095` |
| K/dataset/final_test_lock.json，原始 LOCKED | `0c54df847dc20e343b9600ea2a5ce094794b9887a193fe14d7827989ec81cfb3` |
| 根目录和 Kaggle 输出两份 COMPLETED 锁 | `0189e3b7d78d807546347f1e591d5c533dfe342d26b8f4d9414581509bdb9d2c` |
| 正式 JSON | `8f9c03aa8609bf9f1a997b1240ed1b757f2c1bcccc7c4a610e8a2e1b03dd226b` |
| K/dataset/code.tar.gz | `26609c1ec62aa6c2afb2f1759908723af7def739f364b91da7ef0aa0dbe323fd` |
| E，项目与本地上传包内容相同 | `3876031b13f128f6188483f3d5c2eda63feccd45ce7a9acf8c4fcb2f112faa5d` |

核实候选和基准的锁、正式 JSON 与磁盘 PT 一致。上传候选与锁、代码压缩包均与本地 final_payload_sha256.json 一致。只读比较包内 E、pareto_gate.py、fast_table.cpp、network.py、onnx_export.py，均与项目版本相同。配套五个输入文件也与本地 payload_sha256.json 一致，含 V4.6、RoomAvg、Winner、FableDan 和 A100。日志显示 Kaggle 核对了 5+2 个文件。Kernel 校验循环跳过 code.tar.gz，远端没有另打印运行代码的完整哈希，故本地取证强于纯口述，仍不能作远端逐字节执行证明。

### 时间线与问题

以下为北京时间，采用文件内部 UTC 字段换算，忽略下载时间戳。

| 时间 | 已保存的证据 |
|---|---|
| 08:23:41 | K/dataset/final_test_lock.json 已锁定候选、基准、模式、范围、护栏与阈值 |
| 08:24:11–08:24:41 | K/local_sim/working/out/final_test_lock.json 与同目录终验 JSON 记录 split=final、seed_base=700000000、N=8，INCONCLUSIVE |
| 08:26:41–08:36:23 | Kaggle 正式锁 2,500 副，报告核心评测 575.1 秒，脚本返回 0，完成锁 PROMOTE |

K/kernel/danks-v51-final-dual-u0080-2500.py 第 138–166 行每次从数据集复制原锁，冒烟只改两个 N，仍传 final。E:346–402 接受 RUNNING 重入、阻止当前文件 COMPLETED 再运行。锁无法阻止从原始副本跨任务重新启动。E 未将 noninf_eps 和 fabledan_min_wr 纳入 expected_pairs，但本次真实命令明确为 0.10 和 72.0，与原锁吻合。正式 N 和护栏 N 均为 2,500，启用了护栏。没有发现利用预跑结果换权重、改阈值或第二次完整终验的记录，不能排除未归档运行。

**修正**。后续冒烟使用独立 smoke 域或 Dev，禁止复制 Final 锁试跑；正式任务用持久化、排他的一次性运行记录，连同脚本、所有模型、精度、阈值、情景及报告哈希一起归档。RUNNING 仅允许同一任务续未完成部分。保留逐副汇总供复算。现有材料不应改写，更不能通过重复测试消除审计例外。

## 2. 独立复核的六项结果

E:107–163、165–218、280–328、511–625。记 L、U 为用逐副均值及样本标准差构造的双侧 95% 正态近似区间端点。

| 判据 | 数值与 95% CI | 真实脚本要求 | 结果 |
|---|---|---|---|
| 1 主牌力，直接对 A100 | +0.11040 [ +0.05367, +0.16713 ] | L>0 | PASS |
| 2a 对 V4.6，候选减 A100 | +0.12820 [ +0.05444, +0.20196 ] | L>−0.10 | PASS |
| 2b 对 HCO-Avg，候选减 A100 | +0.07560 [ +0.00116, +0.15004 ] | L>−0.10 | PASS |
| 2c 对 FableDan 的双排胜率 | 76.06% [75.00657%,77.11343%] | 点值 ≥72% | PASS |
| 3a 共同对手初级对称加倍人均净豆差 | +0.10992 [ +0.04229, +0.17756 ] | 均值>0 | PASS |
| 3b 共同对手中级压力人均净豆差 | +0.14647 [ +0.04137, +0.25158 ] | U≥0 | PASS |

最后一项仅拦截已检出的负向变化，规则自身不能证明非劣。本次经济两项连 L 都大于零，FableDan 的 L 也高于 72%。即使提高这三项的证据要求，完整报告仍通过。E:321–329 对传入字典执行全过判决，未硬编码必需键全集；本次另外检查键集合恰好六项，无遗漏、无 FAIL 和 INCONCLUSIVE。

- 双排各副 shift=0、1，固定候选在 0、2 席。versions/v5/native/src/fast_table.cpp:159、166 的首出与持牌轮换同向，交换两方，避免将整副镜像局当两个独立样本。主对战一组，三种第三方环境各跑新旧两个模型，共七组 × 5,000 局 = 35,000 局，仍只有 2,500 个设计上的发牌单位。FableDan 不进入经济池。
- 直接牌力 SD=1.44729，SE=0.02895，z≈3.814，双侧 p≈0.000137。胜率 50.22% [49.19%,51.25%]，未证明胜率提高。双上 26.88%、双下 22.80%，±4 项净贡献 +0.1632，其他项合计 −0.0528。实际提升下界 +0.05367，不能宣称真实改善超过 +0.08。
- 对第三方逐副先作同对手新旧差，再算 SE。经济合并先在同一副内均分两对手的差，再跨副统计。按报告 SD 反推两对手增量相关系数，初级约 0.0576，中级压力约 0.0651，均可行。复核全部 89 组已输出的 SD、SE、区间，逐项核对差值、台费、团队倍数与池化均值，均在舍入容差内。E 的 _strip_private 移除原始逐副数组，无法独立再算真实协方差、逐副顺序或证实全部发牌互异，未以重跑补足。

## 3. 删除预跑 8 副的保守敏感性分析

以下为边界推导，不把本地与 T4 的实际出牌假设成相同，也没有从总数直接减去本地成绩。前提是两端采用相同 seed、级牌、首出与确定性开局强度算法。pareto_gate.py:352–374 与 E 的生成顺序支持此前提。

设 n=2,500、m=2,492。若预跑所涉 8 副在正式结果中最多贡献 B，总体样本均值为 x、SD 为 s，则剩余均值至少 (nx−B)/m。剩余离均差平方和不会超过原样本离均差平方和，故剩余 SE 至多 s√[(n−1)/(m(m−1))]。采用报告小数最后一位的向外舍入余量。

- 主牌力逐副上限 4，故 B=32。两第三方差值上限 8，B=64。胜率按百分点 B=800。
- 经济项可由本地 8 副 FableDan 结果约束其开局倍率。记每副镜像名次均值为 xᵢ，初级对称倍率下双方各自平均倍率的乘积为 wᵢ。换边后 wᵢ 相同且 ≥1，初级人均净收益为 wᵢxᵢ−0.10。冒烟中候选对 FableDan 的原始均值 2.0625、SD 1.65697，净值均值 1.9625、SD 1.65697。加回台费，前两矩一致。由于 xᵢ 只能以 0.5 为格、wᵢ 是 1、1.5、2、2.25、3 或 4，任何非零 xᵢ 配 wᵢ>1 至少令平方和增加 0.3125，远超舍入误差。因此所有非零 xᵢ 的 wᵢ=1。由 Cauchy 不等式，非零个数 ≥(Σxᵢ)²/Σxᵢ²≈5.113，至少 6 副四手开局强度全低于 7.30。
- 这 6 副对所有阵容的初级倍率因子为 1，中级压力因子至多 2；另两副最多为 4、8。配对名次差绝对值≤8，故两个经济差的 B 分别为 6×8+2×32=112 和 6×16+2×64=224。该界只依赖开局手牌相同，与后续策略无关。

| 剔除任意上述 8 副贡献后 | 保守限值 | 判定 |
|---|---:|---|
| 主牌力 L | ≥+0.04099 | 过 |
| V4.6 差 L | ≥+0.02892 | 过 |
| HCO-Avg 差 L | ≥−0.02453 | 过 |
| FableDan 胜率均值 | ≥75.98% | 过 |
| 初级净豆差均值 | ≥+0.06532 | 过 |
| 中级压力差均值 | ≥+0.05704，故 U>0 | 过 |

上述限值证明在同一开局算法条件下，六项原判据对这次重叠稳健。不能将它们当作 2,492 副的实际区间，也不保证删样后两项经济差仍显著。没有改变既有正式记录。

## 4. 多重检验边界

预先选择一个双排模型，要求多个必要条件同时满足，方向性优效和非劣检验属于交并检验的结构。只要必要统计条件全部要求通过，对这些条件的联合声明不用再按六项简单除 α。以双侧 95% 区间下界判定，单项正向尾概率在边界约 2.5%。初级均值门槛和压力“未检出恶化”并非同等强度的假设检验，不能把脚本 PROMOTE 解释为六个独立显著性发现、总体成功概率 95% 或联合检验力 80%。

补充敏感性分析，以完整汇总、单个固定候选为条件。若把 H2H、两项在 −0.10 界上的非劣、FableDan 胜率超过 72% 和两项经济差大于零都作统计检验，相应双侧近似 p 约为 0.000137、1.33×10⁻⁹、3.77×10⁻⁶、4.22×10⁻¹⁴、0.001445、0.006306。即使用 Bonferroni 0.05/6≈0.00833，六个观察量仍越过各自的界。这是额外检查，不能追溯性消除冒烟提前使用。

“优于所有第三方”更强。V4.6、HCO-Avg、FableDan 的 EV 差对零双侧 p 分别约 0.00066、0.04653、0.01461。三项按 Bonferroni 校正时 HCO-Avg 未过 0.01667。保留既定的非劣及胜率底线陈述。FableDan 绝对胜率 76.06%，A100 为 75.34%，两者相差 0.72 个百分点。缺少配对胜率差方差，不据此宣布胜率显著提高。

## 5. 模拟净豆的三个不同问题

设 G 为带符号的 1、2、4 名次结果，S 为本人倍率，M 为两名对手倍率均值。E:88–163 对每个己方席位按 SMG−台费/底注计，先取两席人均再平均两次镜像。团队总值为人均两倍。座位回映射 (s+4−shift)%4 与 native/src/fast_table.cpp:166 一致。初级及中级对称情景均在开局强度 ≥7.30 时 2 倍，台费分别为 0.10 和 0.15。压力情景我方规则不变，对手强度 ≥5.50 时 2 倍、≥7.30 时 4 倍。费用在同场配对差中抵消，故两种对称情景不提供两份独立增益证据。

**相对收益。** 对 V4.6 与 HCO-Avg 各 50%，同副先算 u0080 减 A100，初级差为 (0.13780+0.08205)/2≈0.10992，中级压力差为 (0.17820+0.11475)/2≈0.14647。两项汇总均正，HCO-Avg 单项的初级差区间 [−0.01123,+0.17533]、中级压力差区间 [−0.02992,+0.25942] 均跨零。不能外推所有对手都提高净收益。

**绝对净值。** 表内为 u0080 每人每局底注及未作多重调整的 95% CI。A100 直战行是候选直接面对 A100 的场景，其他行是分别面对共同第三方。

| 对手 | 初级对称 | 中级对称 | 中级对手 2x/4x 压力 |
|---|---|---|---|
| A100 | +0.04155 [−0.02903,+0.11213] | −0.00845 [−0.07903,+0.06213] | −0.38245 [−0.49345,−0.27145] |
| V4.6 | +0.14850 [+0.07278,+0.22422] | +0.09850 [+0.02278,+0.17422] | **−0.22175 [−0.34061,−0.10289]** |
| HCO-Avg | +0.45100 [+0.37604,+0.52596] | +0.40100 [+0.32604,+0.47596] | +0.26210 [+0.14252,+0.38168] |

面对 V4.6，压力场从 A100 的 −0.39995 改善至 −0.22175，体现减亏。V4.6 与 HCO-Avg 等权的候选绝对净值分别约 +0.29975、+0.24975、+0.02018。报告提供的是合并差值的区间，不能直接套给合并绝对值。以压力场为例，仅凭两个边际区间不能确认混合绝对盈利。E 的 statistically_profitable 是单场景、单对手区间下界大于零的标志。

**真人环境。** 脚本按冻结开局与终局重结算，没有验证实盘封顶、余额、特殊结算、加倍后行为反馈、真实对手组成和会话相关性。故不能从本次结果承诺真人盈利或修改线上倍率策略。若后续需要这类主张，必须另用可识别双排身份及版本的独立实际会话和真实扣费流水。

## 6. 双排专用 ONNX 交付闸门

**允许导出，不自动批准安装与切流。** 以下为下一次交付的验收要求，当前未执行。参考 [onnx_export.py](versions/v5/DanKS_v5/model/onnx_export.py)、[A100 旧版验证报告](runs/v50_onnx_delivery/danks-v5-v50-r4-iter03-a100-onnx/export_verification.json) 和 `D:/project/guance/src/guance/infrastructure/model/danks_v5/onnx_runtime.py`。

1. **来源与隔离。** 仅接受第 1 节指定 SHA 的 u0080。建议新 ID `danks-v5-v51-dual-u0080-onnx`，独立目录、版本、清单、SHA256SUMS 和测试样本。不得沿用 A100 的 model_id、文件名、默认模型或旧黄金输出。清单标记 dual-only、候选 PT 哈希、导出器版本、ONNX 哈希、验收 JSON 哈希、封存例外及回退目标。
2. **接口兼容。** CPU FP32、opset 18、自包含单文件、无外部数据，符合现有 128 MiB 上限。输入 state_vec[1,606]、history_seq[1,128,42]、flat_actions[N,144]，输出 logits[N]、v_pub[1]，N 动态。保留 arch_version=v50 与 danks_v5_schema_v3 的真实架构契约，schema SHA-256 为 `8a1edd3c6aa144435dceee3e28a4414e0c1fb32c2aa0f40e8ccdb7210d2df133`。核验 use_belief_in_actor、公开前向、20,545,855 部署参数和加载器语义元数据，不得包含 Oracle 输入或依赖暗牌。通过 ONNX checker 与实际 Guance CPU 加载器测试。
3. **数值及动作。** 以同一份 u0080 PyTorch CPU FP32 为黄金基准，逐项核对合法动作顺序、logits、v_pub 和最终具体出牌。建议至少 200 个非封存真实决策状态，另测 N=1、30、120、400 和超过 64 动作的真实场景、过牌、配牌及接近并列。建议最大绝对误差 ≤1e−4、所有输出有限、固定测试集首选动作 100% 一致。差异必须查明后再放行。重新生成候选黄金样本。Kaggle 使用 AMP auto，需额外用非封存 Dev 检查评测后端与 CPU 的动作差异，避免把 FP32 格式一致性当成不同精度全部等价。
4. **路由回归。** 仅显式确认双排时允许使用新 ID；单排、未知模式、切回单排、应用重启、另一席异常退出和新模型损坏时验证路由。单排始终加载原 A100，双排失败按明确回退策略返回 A100 或停止该分支。核对两席使用独立公开输入，日志记模式和实际模型哈希。若当前客户端没有可靠的按模式选择，只交付隔离文件，禁止设为全局默认。
5. **原文件与可回滚性。** 安装前后核对项目交付目录及 Guance 的 `local_data/models/catalog`、`release/Guance/_internal/data/models/catalog` 中 A100 ONNX 三处仍为第 1 节哈希，原单排选择配置和固定用例输出不变。记录同机同线程中位、P95 延迟和双席并发峰值，旧版 2 线程真实回合中位约 9.73 ms、P95 20.87 ms，仅作比较基线。验证移除新 ID 后单排正常，任何路由或哈希异常均阻断发布。

## 7. 独立复核命令

在项目根目录执行下列纯 Python 检查，仅解析本地 JSON、锁和文件字节。程序不导入游戏引擎或训练器，不调用评测入口。另检查了 K 中的上传清单、原锁、冒烟记录及代码压缩包。以下 112 与 224 的上限依据第 3 节冒烟取证推导，适用条件同该节。

```powershell
@'
from pathlib import Path
import math,hashlib,json,statistics as st
root=Path('runs/v51_final_dual_u0080')
o=root/'kaggle_out/out'
def read(f):return json.loads(f.read_text(encoding='utf8'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
d=read(o/'final_eval_dual_u0080.json')
g=d['guardrails'];p=d['primary']
eco=d['economics']['common_opp_pooled_delta_net_per_seat']['scenarios']
lock=read(root/'final_test_lock.json')
assert sha(root/'final_test_lock.json')==sha(o/'final_test_lock.json')
for name,role in [('candidate','cand'),('baseline','a100')]:
 assert sha(Path(lock[name+'_path']))==lock[name+'_sha256']==d['weights'][role]['sha256']
for key in ['mode','split','seed_base','n_deals','guardrail_deals']:assert lock[key]==d[key]
assert lock['status']=='COMPLETED' and lock['guardrails_enabled'] and lock['noninf_eps']==.10 and lock['fabledan_min_wr']==72
n=2500
assert d['mode']=='dual' and d['split']=='final' and d['seed_base']==700000000 and d['n_deals']==d['guardrail_deals']==n
def near(a,b,tol=1.61e-5): assert abs(a-b)<tol,(a,b)
def walk(v):
 if not isinstance(v,dict):return 0
 if set(v)>={'mean','se','sd_deal','n_deals','ci95'}:
  assert v['n_deals']==n
  se=v['sd_deal']/math.sqrt(n)
  near(v['se'],se)
  for i,a in zip((-1,1),v['ci95']):near(a,v['mean']+1.96*i*se)
  return 1
 return sum(map(walk,v.values()))
print('stats',walk(d))
for a in [p]+[v[k] for v in g.values() for k in ('cand','a100')]:
 assert a['n_games']==2*n and a['n_deals']==n
 E=a['econ']
 near(E['entry_no_double']['per_seat']['mean'],a['ev']['mean']-.1)
 near(E['entry_sym_2x']['per_seat']['mean']-.05,E['middle_sym_2x']['per_seat']['mean'])
 for q in E.values():
  for key in ['mean','sd_deal','se']:near(2*q['per_seat'][key],q['team_total'][key])
def diff(k):return g[k]['paired_cand_minus_a100']
for k,a in g.items():
 near(a['cand']['ev']['mean']-a['a100']['ev']['mean'],diff(k)['delta_ev']['mean'])
 for q,v in diff(k)['delta_econ_per_seat'].items():
  near(a['cand']['econ'][q]['per_seat']['mean']-a['a100']['econ'][q]['per_seat']['mean'],v['mean'])
for q,v in eco.items():
 x,y=[diff(key)['delta_econ_per_seat'][q] for key in ('vs_v46','vs_hco_avg')]
 near((x['mean']+y['mean'])/2,v['mean'])
 sx,sy=x['sd_deal'],y['sd_deal']
 rho=(4*v['sd_deal']**2-sx*sx-sy*sy)/(2*sx*sy)
 assert abs(rho)<=1
 print(q,'rho',round(rho,5))
v46=diff('vs_v46')['delta_ev'];avg=diff('vs_hco_avg')['delta_ev']
fb=g['vs_fabledan']['cand']['wr_pct']
ent=eco['entry_sym_2x'];mid=eco['middle_opp_2x4x']
ok={'gate1_primary_ev':p['ev']['ci95'][0]>0,'gate2_guard_vs_v46':v46['ci95'][0]>-.1,'gate2_guard_vs_hco_avg':avg['ci95'][0]>-.1,'gate2_guard_fabledan_floor':fb['mean']>=72,'gate3_entry_delta_net':ent['mean']>0,'gate3_middle_stress_risk':mid['ci95'][1]>=0}
assert all(ok.values()) and {k:'PASS' for k in ok}==d['gates'] and lock['verdict']==d['verdict']=='PROMOTE'
print('6 PASS',p['ev'])
for a,b,bound in [(p['ev'],0,32),(v46,-.1,64),(avg,-.1,64),(fb,72,800),(ent,0,112),(mid,0,224)]:
 se=a['sd_deal']/50
 z=(a['mean']-b)/se
 lower_mean=(n*(a['mean']-.0000051)-bound)/(n-8)
 se_max=(a['sd_deal']+.0000051)*math.sqrt((n-1)/((n-8)*(n-9)))
 print('z, p2, minmean, minL',round(z,4),math.erfc(z/2**.5),round(lower_mean,6),round(lower_mean-1.96*se_max,6))
for v in (p['ev'],v46,avg,diff('vs_fabledan')['delta_ev'],ent,mid):
 print('zero p2',math.erfc(v['mean']*50/(v['sd_deal']*2**.5)))
K=Path('C:/Users/yhx/.gemini/antigravity/brain/70738753-1cd7-4bd3-9097-23aadddee084/scratch/kaggle_final_u0080')
if (K/'dataset/final_payload_sha256.json').exists():
 for filename,expected in read(K/'dataset/final_payload_sha256.json').items():
  assert sha(K/'dataset'/filename)==expected
 initial=read(K/'dataset/final_test_lock.json')
 assert initial['status']=='LOCKED' and all(lock[k]==v for k,v in initial.items() if k!='status')
 sim=read(K/'local_sim/working/out/final_eval_dual_u0080.json')
 assert sim['split']=='final' and sim['n_deals']==8 and sim['seed_base']==lock['seed_base']
 assert sim['weights']['cand']['sha256']==lock['candidate_sha256']
 sample=sim['guardrails']['vs_fabledan']['cand']
 x=sample['ev'];w=sample['econ']['entry_sym_2x']['per_seat']
 near(x['mean'],w['mean']+.10)
 near(x['sd_deal'],w['sd_deal'])
 assert 64*x['mean']**2/(7*x['sd_deal']**2+8*x['mean']**2)>5
 print('8-deal overlap documented')
'@ | python -B -
```
