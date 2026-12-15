# DanKS NEXT 第二轮独立审查

2026-12-13 · 只读验证 · 0 Colab CU，无训练、无优化器更新、无权重或业务代码改动。仅新增本审查文档。结论以当前工作区文件为准，版本目录与 NEXT 原稿在 git 中未跟踪，不能只凭 HEAD 还原。

**NO-GO 启动现有训练流程。GO 修订设计、修复采样与放行逻辑并作独立验收。INCONCLUSIVE 固定参考能否超过 A100、是否优于 EMA 或局部解冻、单双排的真实净收益。** 单排与双排可以独立晋级。固定参考是复杂度较低的候选对照，暂无胜出证据。

## 1. 阻断项与最小修正

路径缩写 S 为 versions/v5/DanKS_v5/rl/train_ppo_warmstart_v50.py，P 为同目录 ppo_trainer.py，N 为 versions/v5/native/src，B 为 runs/bean_audit_v50。历史诊断位于 C:/Users/yhx/.gemini/antigravity/brain/70738753-1cd7-4bd3-9097-23aadddee084/scratch。P0 表示会阻断对应结论或下一阶段，P1 表示限制外推。

### P0 采样偏差与训练域

S:518–605,1703 和 N/env_pool.cpp:240–252、N/fast_table.cpp:158–160,189–234 确认 fp_opt 和 shift 均为 i%4，最终先手为二者之和模 4。本地调用原生引擎 512 次得到 [256,0,256,0]。当前双席和单席阵营均一直先手。单席数据中多个对手分支按 i 奇偶选队友，队友又和谁首出绑定。原 Gate-0B/B2 与 128 局测速同样使用这组参数。diag3a 的 +0.7733 是特定镜像桌先手队的观测均值，不能作为固定修正值。此问题针对复用该入口的采样，不能据此推翻别处平衡轮换的离线评测，也未证明历史权重必然受同样影响。

最低成本为按模式、队友和对手预排最终先手，反算 fp_opt=(目标先手-shift)%4，独立打乱。训练 seed 当前来自 [1,2^62−1)，未落实 NEXT 指定的保留区间。先离线展开全量计划，按实际起手牌哈希排重（保留设计内的镜像配对），再用少量真实 summary 查表。均衡目标下 512 局每席 128，每个可整除分层均衡，其余差至多 1。若先手缺席、牌组冲突或席位绑定则退回。不借此声称真实平台也均匀。

### P0 默认配置与基准

S:501–513,582–589,1407–1476,1508–1511,1591–1623,1740–1768,1787–1846。入口混合两种模式，目标野队友梯度比 0.45，只生成 0001/0101。槽位齐全时 V4.6/PFSP/Winner/Fable 权重 45/25/15/15，缺项会重归一，HCO 可回退初始模型。每轮动态刷新 PFSP，评估可回滚和入池。P:368–395 与 S 指向 3 epochs、LR 3e−5、温度 .85、clip .20、预热 2–4、目标 .22。NEXT:245–253 则是 2 epochs、1.5e−5、.70/.75、.15、8–16 等。不能只更改初始检查点和 tau。

先保存实际解析配置、展开后的对手/队友哈希、温度、掩码、先手、保存和回滚计划。固定池需冻结权重和抽签表，动态 PFSP 单列。区分 Gate-1S、1D 和后续 1X（四席/EMA），不对未用配置预付算力。Gate-1 的前三个预热更新可并入 Gate-2，严格通过 Gate-2 后再将各自前 3 个 Actor 更新作为容量验证，避免随机 Critic 梯度。若独立测速，使用一次性副本并丢弃状态。正式负载要求真实保存、无缺席/回退、无非有限值或 OOM、显存余量按事先约定口径达标，记录设备空闲量与峰值 allocated/reserved。保留 0.8 GiB 仅作建议，不保证长期稳定。两席改 40% 四席只将期望记录席数从 2 提到 2.8，实际决策量、独立样本量和耗时均须另计。

S:1764 的 games_per_sec 仅含采集。按假定全程 18k 局/小时，512 局/次，3 次需 5.12 分，8–16 次 13.65–27.31 分，20–30 次 34.13–51.20 分。后者为 10,240–15,360 局，不是 15k–20k。三段独立串行 52.91–83.63 分，复用前三次后两段合计 47.79–78.51 分，均未另计评测和保存。冷启动、预热、Actor 应分段实测；第二训练臂需另计。上述为假设推算，无实测时限承诺。

### P0 预热关口

P:214–225,1649–1655,1853–1864,1913–1928,2582–2597。pre_mc 是更新前旧值与当前批按席 MC 的解释方差。只有牌局相对之前更新独立时才属下一批预测检查。oracle_ev 用更新后预测和训练批 λ-return，尺度不同。达到最大步数直接退出预热，下一次更新才有策略梯度。最低步数后单批达标也可提前退出。V4.5 日志 198 行中 163 行满足 oracle_ev ∈ [.68,.74] 且有 pre_mc，范围 .33142–.45394，均值 .39599，3 行 ≥.45。原核验脚本第 133 行仅看前 20 行。该历史分布不能设定 V5 门槛。

EV=1−Var(Y−V)/Var(Y) 对常数偏差不敏感。分模式划定独立牌组与允许偏差，在最后一次更新后用冻结验证批确认相对常数基线的 MC MSE 改善、平均误差、分阶段/决策步表现及预定 EV 下限。按牌聚类，固定一次放行检查，校准集与验收集分开。上限未过、NaN 或恢复时无合格标记均禁止 Actor.step。用低于目标、恰达目标、非有限以及恢复状态做边界测试。预热期策略路径含 Belief 必须逐张量相同，Solo 可更新独立 v_pub_head，若要求全部公开头不动应显式冻结它。仅哈希整个训练文件会混入 Critic 和优化器状态。

## 2. Gate-0 复核

### 数值和 GAE

原 verify_review_part2_gate0_tests.py:42–133 使用 16 局混合、FP32 重算，后段引用不匹配的接口。verify_review_part2b_gate0cd.py:35–65 使用不同种子的 8 局四席 .70 和 256 步分块。两者不能识别精度效应。只打印若干统计值，未给出统一自动断言。独立测试采用冻结 A100、禁用梯度、固定每个温度下的同一 BF16 轨迹，分别重算 BF16 与 FP32。每温度 24 局，单席/双席/四席各 8 局，固定 shift=0 且先手轮换，弱化原先手混杂。每局仅做推理。种子及完整调用在文末。

| T | 决策步 | BF16 p99 / max | FP32 p99 / max | BF16 单 / 双 / 四席 p99 |
|---|---:|---:|---:|---:|
| .70 | 918 | .03692 / .08116 | .04058 / .06741 | .03337 / .02866 / .03740 |
| .75 | 937 | .04197 / .06355 | .03725 / .07766 | .03073 / .05087 / .03837 |
| .85 | 946 | .03467 / .06380 | .03481 / .06734 | .03064 / .03623 / .03084 |

指标为绝对比率误差 |exp(logπ_new−logπ_old)−1|。.70/.85 使用连续 128 步，.75 使用真实 shuffle 和 8192 token/128 步切批，不能跨温度作因果比较。所有最大值低于 .15。按 NEXT 指定的双排 .70 和单排 .75，小样本 p99 达到 <.05，.75 双席对照略超；不宜用总均值掩盖分层。不同采集批次和随机采样顺序可能改变具体数值。统一 AMP 可作为工程选择，不能由此推出跨精度必错。待正式配置第一次更新前只需验证实际分组、真实温度、实际切批的误差尾部、初始 KL 与伪裁剪。建议任一主层 p99≥.05 即先排查，该阈值是建议值。

部署转全模型只缺 37 个 Oracle 键，unexpected 为空。三次共 168 条按席轨迹，检查掩码、终点唯一、终奖等于 summary、非末步奖励为零。用 λ-return 反向展开独立核对，原始优势、return、归一优势最大绝对误差分别 ≤4.77e−8、2.97e−8、1.19e−7。csr_buffer.py:969–1012 按 partner_mode 和 opponent_bucket 去均值并使用全局尺度。此次采集 API 默认小桶界限 256，P:394 正式默认 128。接受已测递推，不重复；在真实采集批确认小桶回退、强制动作、席位结算方向、极端终局和采样分布。四席成绩相关，不能当四副独立牌。

### 暗牌隔离

原单状态 39 动作，10 次重发。随机初始化的 Oracle 输出有变化仅作正对照。新增 32 局随机合法动作，覆盖四席与强制动作，738 个行动前状态各 3 次重发。2,214 次公开向量、历史、候选动作完全相同，1,979 次特权输入改变。N/fast_table.cpp:106–115 在观察者为行动者时保留合法动作缓存。network.py:1349–1422 公开路径只用公开输入。通过当前 FastTable 路径，未覆盖生产批打包、外部客户端、ONNX 端到端。低成本补缺只检查实际打包及候选重建中正对照确有变化的状态，任何公开差异即拦截。不得把随机 Oracle 波动解释为价值有效。

### P1 Belief 与重发

N/feature_encoder.cpp:104–134,178–180 证实两类事件含同花顺。沿用 Gate-0D 固定 120 局 A100 贪心自博弈，每局随机取 15–54 步一个状态，每状态三席。增加每状态 256 次独立均匀重发，95% 区间按局先平均再用 1.96×SE，限于此分布，未作多指标调整。

| 目标 | 真值率 | Belief / 8次 / 256次均值 | 同顺序 Brier | 同顺序 LogLoss |
|---|---:|---|---|---|
| 含炸 | .8250 | .7983 / .5639 / .5609 | .0928 / .2283 / .2163 | .3220 / 1.6019 / .7298 |
| 大炸 | .6000 | .5335 / .3476 / .3503 | .1922 / .2914 / .2764 | .5608 / 1.9787 / .9541 |

若重发均值 q̂ 来自 K 次条件独立 Bernoulli，Brier 对精确 q 多出 q(1−q)/K，样本修正减去 q̂(1−q̂)/(K−1)。修正后 Belief 减均匀的 Brier 差为 −.12296 [−.15357,−.09236]、−.08366 [−.10982,−.05749]。K=8 的 0/1 端点和 1e−6 截断会放大 LogLoss。排序、整体预测损失、条件校准是不同指标。Belief 平均预测减真值分别 −.02672 [−.05922,.00577]、−.06651 [−.11185,−.02117]。大炸平均低估，含炸在 [.6,.8) 桶 62 席平均 .711 对实际 .839，仅为探索。15–54 步不能代替手牌≤10张的残局。若以后用于采样，按真实模式与剩余手数检查可靠性和校准容差，再验 108 牌、历史可行、ESS 与配对收益。无须为固定参考 PPO 先做搜索。

## 3. 两模式四项验收

B/fee_sensitivity.json，固定 V4.6，2,000 副，净值为对称倍率假设下每人每局底注。单排 G +.02987 [−.01674,.07649]，初级 −.08575 [−.14554,−.02596]，中级 −.13575 [−.19554,−.07596]。双排 G +.10775 [.03860,.17690]，初级 +.03881 [−.04748,.12511]，中级 −.01119 [−.09748,.07511]。它们是旧 A100 与固定环境的绝对表现，不能代表新候选增量或平台盈利。B/fee_sensitivity.py:12–19,34–39,50–69 复用 741230500 组；800000000 组原 NPZ 缺失。2,550 只表示汇总来源列出的不同编号数，不能直接拼成一次独立终验。

- 单排主对比按副求 G(C,P;O)−G(A,P;O)，四轮换，冻结队友 P、双方对手 O、桶权重，预留未参与训练的组合。净豆取己方单账户，按同一副牌重新结算。
- 双排主对比为 G(C,C;O)−G(A,A;O)，对 A 直接镜像另报。净豆按两席分别结算后求均值并报告团队总额。混搭退化与交互 I=CC−CA−AC+AA 单列。只有对称、同质、零和、等权且轮换等变的特例才可化简；费用和封顶下另算。B/fee_sensitivity.json 的 .12456 [.03347,.21565] 是倍率毛额双减单。2,000 副原始点估计双减两倍单约 .048，协方差缺失时无法从边际区间推回所引区间。用现存 1,000 副 pair/solo 逐副独立复算简式 +.089 [−.04940,.22740]，协同未定。
- 两模式先各分配一小段工程与稳定性检查，交替执行到各自第 3、5、10 次实际更新，再给有希望者余量。每个新检查点用同一小批 Dev 同时评两个席位安排和两套净豆，迁移只作预警。复用冻结基线，避免先跑完 Dual 才看 Solo。FCP 需要异构队友训练证据。不能用 Dual 失败否决 Solo。
- 建议每模式预注册一项加权牌力和一项加权净豆增量，最终要求两项独立牌组配对区间下界均 >0，核心护栏下界 >−ε；若宣称盈利，再要求目标场绝对净值区间下界 >0。主指标上界 ≤0 或护栏上界 ≤−ε 为对应失败，区间跨界暂缓。模式可择优发布时控制多重性，多个必要条件全过可用交并检验。Dev 用于选型，封存集只能一次，净豆需另估方差。固定候选的结果不能代替跨训练种子复现。

## 4. 统计与路线

- 双侧 95% 区间下界 >0 的正向通过概率按已知标准差正态近似。n=ceil(((z.975+z.8)σ/δ)²)。δ=.08，σ=1.30/1.58/1.25 得 2073/3062/1917，δ=.10 对应 1327/1960/1227。diag3b 中强队友弱对手对比 SE=.1078，n=250，SD≈1.704，示例需约 3563 副。直接 H2H 方差不能替代对同一第三方的配对差方差。单排每副两模型各 4 局，缓存 A 可节省一半前向。2,000 副单一封存范围不足以支持所有目标。
- 若同时要求点估计 ≥b，概率为 Φ((δ−max(b,1.96SE))/SE)。δ=b=.08 时最多 50%，4,000 副也一样。σ=1.30、2073 副需 δ≈.10403 才达 80%。若要证明超过 b，应用区间下界 >b。500 副、σ=1.30、上界 <−.05，真差 −.10 时单次止损概率约 13.6%。只能筛严重崩溃。若多次作推断需序贯调整。
- 只读数据库 887 行，V5 初级 65 局 2 会话合计 +39,450，中级 24 局 1 会话 −129,410。play_mode 均为 autoplay，不能判定同伴权重。逐行记 N=SMG−F/B+R，S 为自身倍率，M 为对手平均倍率，R 为实际毛额与公式差。41+5 行残差非零，计入后闭合只能检查记账。中级 E[(M−1)G]=−.451128，协方差仅 −.342529。倍率试算 498/129 局各 15/4 会话，6 对 7.3 改变决策 89/22 局，V5 仅 8/3。全模型简单逐局区间 [−.0686,.2112]、[−.0655,.4919]。已扫样本不能冒充新留出。先按房间核对封顶、倍率、台费及残差，留出后续独立会话。历史无策略反应反事实只能做敏感性分析。
- δ=.20，σ=4.12/4.87，对固定已知常数需 3,331/4,654 局。等大独立两臂每臂 6,662/9,308，未含会话聚类。真实样本不足，无线上调整依据。
- diag3a_lineage_results.json 中 500 副 A100 对旧 PPO +.228 [.0985,.3575]，对 R4 base +.031 [−.0827,.1447]。未测从 A100 再训练的因果增益。P:1946–1952,2017–2058,2735–2743 区分采样温度和 T=1 参考 KL。τ=.005 的 20/30 次有效 EMA 后初值权重约 .905/.860。参考是否变化需实测分布距离。network.py:1369–1380、P:2144–2160 表明 Belief 预测进入策略，监督默认可更新共享编码器；其类别 KL 与炸弹 BCE 分开。
- 先比较同模式冻结 A 与固定参考 B，接受的是整包变化。若要把效果归给参考，另设相同训练、参考系数起止都为 0 的臂。若要比较 EMA，仅改 τ，从相同完整状态分叉，匹配实际更新/数据暴露，墙钟单报。比较局部解冻须规定是否更新 Belief 与共享层，整个 interaction + policy_head 共 10,062,561 参数。用最少筛选臂，过初筛后才追加一组独立训练种子。无显著差别允许按成本选择，不代表统计等价。
- 不重启大规模 CF-PI 或全盘搜索。PIMC 的 100 副区间跨零，延迟支持暂缓当前实现。live_3003 应先查实际可用时间和真值，缺开局暗牌标签时只能评估明确命名的可观测代理。

理论核对见 [PPO](https://arxiv.org/abs/1707.06347)、[GAE](https://arxiv.org/abs/1506.02438)、[概率校准](https://proceedings.mlr.press/v70/guo17a.html)、[FCP](https://arxiv.org/abs/2110.08176)、[深度强化学习区间估计](https://arxiv.org/abs/2108.13264)。这些论文支持方法选择，DanKS 的实际增益须由独立评测决定。

## 5. 复核记录

A100 PT SHA-256 为 28D5E670E076A22C4F215FDFE2E3E915534DB173EF2DD4931D8E8584E9EE9D5B。交付 ONNX 为 566091A9F2DFCF7D9BE817FD7ACFDC10A70516D1F889875AA1115EF6525AA095。原生扩展为 C294E95FE130524B25AAAB71EDAF2F4B9B43A56F4DD8D70CDB6F500D7BD0CD78。S 为 54217D0F8727D7DDCB0911A324E42EE3296C062D6B8959FAF338F2C23B88D5D7。P 为 1F44B72F439FACDC75B317A19D5D7B1B53C7F7F4BA2D79754415B89B6E672EDA。

以下只读复核命令从项目根目录执行。Python 使用 -B。验收环境使用 Windows、Python 3.12 和项目 torch 2.9.1+cu126。附录保留原始推理调用以便定位随机性差异，不要求重复已通过项目。未执行任何训练入口。

### 原生引擎、历史日志、经济与统计

```powershell
@'
import sys,numpy as np,json,sqlite3,statistics as st,math
from collections import Counter
from pathlib import Path
sys.path.insert(0,'build/native_v5')
import _danks_v5_cpp as c
def who(i):
 t=c.FastTable(512);t.reset_seeded(950000000+i,i%13,i%4,i%4);return t.first_player
print(Counter(who(i) for i in range(512)))
rng=np.random.default_rng(4132)
seats=Counter();changed=0
def get(t):
 s=t.current_seat
 x=np.empty(c.STATE_DIM,np.float32);h=np.empty((c.HISTORY_LEN,c.HISTORY_DIM),np.float32);a=np.empty((t.num_legal_actions,c.ACTION_DIM),np.float32);f=np.empty(c.FULL_STATE_DIM,np.float32)
 t.encode_public_state_into(s,x,h);t.encode_actions_into(s,a);t.encode_full_state_into(s,1,x,f)
 return x,h,a,f
for i in range(32):
 t=c.FastTable(512); t.reset_seeded(970050000+i,i%13,i%4,0)
 while not t.done:
  if t.step_count in [0,15,40,65,90] or (t.hands_54()[t.current_seat].sum()<=5 and t.num_legal_actions>1):
   s=t.current_seat;v=get(t);seats[s,t.num_legal_actions==1]+=1
   for k in range(3):
    w=t.clone();w.redeal_hidden_hands(s,int(rng.integers(1,2**61)))
    q=get(w);changed+=int(not np.array_equal(v[3],q[3]))
    assert all(np.array_equal(a,b) for a,b in zip(q[:3],v[:3]))
  t.step(int(rng.integers(t.num_legal_actions)))
print(seats,sum(seats.values()),changed)
logs=[json.loads(x) for x in Path('runs/v45_league_100k_eval/league_rl_metrics.jsonl').read_text().splitlines() if x]
sel=[x['oracle_ev_pre_mc'] for x in logs if .68 <= (x['oracle_ev'] or 0)<=.74 and x.get('oracle_ev_pre_mc')!=None]
print('logs',len(logs),len(sel),min(sel),max(sel),st.mean(sel),sum(x>=.45 for x in sel))
def load(k,w):return np.array([x[-1] for x in json.load(open('runs/bean_audit_v50/'+k+'.json'))['rows']]).reshape(1000,w).mean(1)
def ci(x):return x.mean(),x.mean()+np.array([-1,1])*1.96*x.std(ddof=1)/len(x)**.5
print(ci(load('pair',2)-2*load('solo',4)))
z=st.NormalDist();Z=z.inv_cdf(.975)+z.inv_cdf(.8)
for sd in [1.3,1.58,1.25,4.12,4.87]:
 print(sd,[(v, math.ceil((Z*sd/v)**2)) for v in [.08,.1,.2]],'ab per arm',math.ceil(2*(Z*sd/.2)**2))
wal=Path('D:/project/guance/local_data/data/guance.db-wal')
assert not wal.exists() or wal.stat().st_size==0
db=sqlite3.connect('file:D:/project/guance/local_data/data/guance.db?mode=ro&immutable=1',uri=True)
db.row_factory=sqlite3.Row
rows=list(db.execute("select * from matches where table_double_mults is not null and table_double_mults!='' and room_base_score>0 and grade_multiplier is not null"))
print(len(rows))
for room in [1000,4000]:
 for v5 in [False,True]:
  a=[r for r in rows if r['room_base_score']==room and (not v5 or r['model_id'].startswith('danks-v5'))]
  d=[];ms=[];os=[]
  for r in a:
   s=r['my_seat'];m=list(map(int,r['table_double_mults'].split(',')));M=(m[(s+1)%4]+m[s-1])/2;G=r['grade_multiplier']*(2*r['won']-1);N=r['net_bean_delta']/room;F=-r['room_ticket']/room;res=r['my_bean_delta']/room-m[s]*M*G
   d.append([G,(M-1)*G,(m[s]-1)*M*G,F,res,N]);ms.append(M)
   if r['opening_strength']!=None:os.append([r['opening_strength'],M*G])
  print(room,v5,len(a),[round(st.mean(z),6) for z in zip(*d)],'resNZ',sum(abs(z[-2])>1e-6 for z in d),'bad',sum(abs(sum(z[:-1])-z[-1])>1e-6 for z in d),'sd',st.stdev(z[-1] for z in d),'n_open',len(os))
  print('sessions',len(set(r['session_id'] for r in a if r['opening_strength']!=None)),'net',sum(r['net_bean_delta'] for r in a),'cov',np.cov(ms,np.array(d)[:,0],ddof=0)[0,1])
  print('6-7.3',sum(6<=o<7.30 for o,r in os),ci(np.array([r*(6<=o<7.30) for o,r in os])))
db.close()
'@ | python -B -
```

### 冻结权重 .70 / .85

```powershell
@'
import sys,numpy as np,torch
sys.path[:0]=['versions/v5','versions/v4','.']
from DanKS_v5.core.native_bridge import require_native_module
from DanKS_v5.model.network import DanKSv5Net,load_deploy_checkpoint
from DanKS_v5.rl.gpu_batch_runner import GPUBatchRunnerV5,SLOT_V5_CURRENT as C,SLOT_V46_CHAMP as O
from DanKS_v5.rl.csr_ops import segment_log_softmax,segment_gather_chosen
cpp=require_native_module()
torch.set_grad_enabled(False)
torch.manual_seed(14372)
dep,_=load_deploy_checkpoint('runs/v50_final_eval/r4_ckpts/r4_i03_a100_exact.pt',map_location='cpu')
net=DanKSv5Net(dep.config,deploy_only=False).cuda().eval()
mis,un=net.load_state_dict(dep.deploy_state_dict(),strict=False)
print(len(mis),un,all(x.startswith('oracle_critic.') for x in mis),net.config.use_belief_in_actor)
print({k:sum(p.numel() for p in getattr(net,k).parameters()) for k in ['interaction','policy_head','belief_head','oracle_critic']})
r=GPUBatchRunnerV5(model_config=net.config,initial_v5_slots={C:net},device='cuda',amp_dtype='bf16',v46_champ_ckpt='runs/v46_cf_pi_eval/v46_r2_iter03_best_cand.pt',seed=14372)
for T in [.7,.85]:
 specs=[]
 for i in range(24):
  m=[1,5,15][i//8]
  slots={1:[C,O,O,O],5:[C,O,C,O],15:[C,C,C,C]}[m]
  specs.append(dict(episode_id=i,seed=975000000+i,level_opt=i%13,fp_opt=i%4,seat_shift=0,partner_mode=int(m!=1),opponent_bucket=4 if m!=15 else 3,regime_id=1,record_seat_mask=m,seat_slot_id=slots,seat_temp=[T if x==C else .2 for x in slots]))
 with cpp.BatchedEnvPool(num_envs=24,num_threads=4,max_actions_per_batch=32768,max_steps_per_game=512) as pool:
  col=r.collect_rollout_batch(pool,specs,oracle_model=net,compute_gae=True,normalize_adv=True,normalize_adv_by_regime=True)
 b=col['buffer'];D=b.lengths>1;A=np.zeros(len(b));tr=0
 for sm in col['summaries']:
  i=int(sm['episode_id']);mask=specs[i]['record_seat_mask']
  for s in range(4):
   ix=np.where((b.episode_id==i)&(b.seat_id==s))[0]
   assert bool(len(ix))==bool(mask&(1<<s))
   if not len(ix):continue
   assert b.done[ix].sum()==1 and b.done[ix[-1]] and np.all(b.reward[ix[:-1]]==0)
   assert b.reward[ix[-1]]==sm['reward_norm'][s]
   tr+=1;ret=float(sm['reward_norm'][s])
   for j in ix[::-1]:
    A[j]=ret-float(b.old_value[j]);ret=.95*ret+.05*float(b.old_value[j])
 H=A.copy()
 for p in [0,1]:
  for o in [3,4]:
   ids=D&(b.partner_mode==p)&(b.opponent_bucket==o)
   if ids.any():H[ids]-=A[ids if ids.sum()>=256 else D&(b.partner_mode==p)].mean()
 H[~D]=0;H/=H[D].std()+1e-8
 print('T',T,'steps',len(b),'dec',D.sum(),'traj',tr,'max raw/ret/norm',abs(A-b.raw_advantages).max(),abs(A+b.old_value-b.returns).max(),abs(H-b.advantages).max())
 X,Y,U,F,J=[torch.as_tensor(z,device='cuda') for z in [b.state_feats,b.history,b.flat_actions,b.offsets,b.chosen_local_idx]]
 for bf in [True,False]:
  l=[]
  for i in range(0,len(b),128):
   j=min(i+128,len(b));a,e=int(b.offsets[i]),int(b.offsets[j]);f=F[i:j+1]-a
   with torch.autocast('cuda',enabled=bf,dtype=torch.bfloat16):
    out=net.forward_public(X[i:j],Y[i:j],U[a:e],f,return_belief=False,detach_v_pub=True)
   l.append(segment_gather_chosen(segment_log_softmax(out.flat_logits.float()/T,f),f,J[i:j]).cpu().numpy())
  err=np.abs(np.exp(np.concatenate(l)-b.old_logp)-1)
  print('bf',bf,'all p99/max/clip',np.percentile(err[D],99),err[D].max(),sum(err[D]>.2),'p99 by mode',[round(float(np.percentile(err[D&(b.episode_id//8==k)],99)),5) for k in range(3)])
r.close()
'@ | .\.venv_cuda\Scripts\python.exe -B -
```

### 冻结权重 .75 和 Gate-0D 同状态扩充

```powershell
@'
import sys,numpy as np,torch
sys.path[:0]=['versions/v5','versions/v4','.']
from DanKS_v5.core.native_bridge import require_native_module
from DanKS_v5.model.network import DanKSv5Net,load_deploy_checkpoint
from DanKS_v5.rl.gpu_batch_runner import GPUBatchRunnerV5,SLOT_V5_CURRENT as C,SLOT_V46_CHAMP as O
from DanKS_v5.rl.csr_ops import segment_log_softmax,segment_gather_chosen
cpp=require_native_module()
torch.set_grad_enabled(False)
torch.manual_seed(14372)
dep,_=load_deploy_checkpoint('runs/v50_final_eval/r4_ckpts/r4_i03_a100_exact.pt',map_location='cpu')
net=DanKSv5Net(dep.config,deploy_only=False).cuda().eval()
mis,un=net.load_state_dict(dep.deploy_state_dict(),strict=False)
print(len(mis),un,all(x.startswith('oracle_critic.') for x in mis),net.config.use_belief_in_actor)
print({k:sum(p.numel() for p in getattr(net,k).parameters()) for k in ['interaction','policy_head','belief_head','oracle_critic']})
r=GPUBatchRunnerV5(model_config=net.config,initial_v5_slots={C:net},device='cuda',amp_dtype='bf16',v46_champ_ckpt='runs/v46_cf_pi_eval/v46_r2_iter03_best_cand.pt',seed=14372)
for T in [.75]:
 specs=[]
 for i in range(24):
  m=[1,5,15][i//8]
  slots={1:[C,O,O,O],5:[C,O,C,O],15:[C,C,C,C]}[m]
  specs.append(dict(episode_id=i,seed=975001000+i,level_opt=i%13,fp_opt=i%4,seat_shift=0,partner_mode=int(m!=1),opponent_bucket=4 if m!=15 else 3,regime_id=1,record_seat_mask=m,seat_slot_id=slots,seat_temp=[T if x==C else .2 for x in slots]))
 with cpp.BatchedEnvPool(num_envs=24,num_threads=4,max_actions_per_batch=32768,max_steps_per_game=512) as pool:
  col=r.collect_rollout_batch(pool,specs,oracle_model=net,compute_gae=True,normalize_adv=True,normalize_adv_by_regime=True)
 b=col['buffer'];D=b.lengths>1;A=np.zeros(len(b));tr=0
 for sm in col['summaries']:
  i=int(sm['episode_id']);mask=specs[i]['record_seat_mask']
  for s in range(4):
   ix=np.where((b.episode_id==i)&(b.seat_id==s))[0]
   assert bool(len(ix))==bool(mask&(1<<s))
   if not len(ix):continue
   assert b.done[ix].sum()==1 and b.done[ix[-1]] and np.all(b.reward[ix[:-1]]==0)
   assert b.reward[ix[-1]]==sm['reward_norm'][s]
   tr+=1;ret=float(sm['reward_norm'][s])
   for j in ix[::-1]:
    A[j]=ret-float(b.old_value[j]);ret=.95*ret+.05*float(b.old_value[j])
 H=A.copy()
 for p in [0,1]:
  for o in [3,4]:
   ids=D&(b.partner_mode==p)&(b.opponent_bucket==o)
   if ids.any():H[ids]-=A[ids if ids.sum()>=256 else D&(b.partner_mode==p)].mean()
 H[~D]=0;H/=H[D].std()+1e-8
 print('T',T,'steps',len(b),'dec',D.sum(),'traj',tr,'max raw/ret/norm',abs(A-b.raw_advantages).max(),abs(A+b.old_value-b.returns).max(),abs(H-b.advantages).max())

 for bf in [True,False]:
  E=[];M=[]
  for mb in b.iter_action_budget_minibatches(max_action_tokens=8192,max_steps=128,shuffle=True,seed=14372,device='cuda'):
   with torch.autocast('cuda',enabled=bf,dtype=torch.bfloat16):
    out=net.forward_public(mb.state_feats,mb.history,mb.flat_actions,mb.offsets,return_belief=True,detach_v_pub=True)
   lp=segment_gather_chosen(segment_log_softmax(out.flat_logits.float()/T,mb.offsets),mb.offsets,mb.chosen_local_idx)
   E.extend((torch.exp(lp-mb.old_logp)-1).abs()[mb.decision_mask].cpu().tolist())
   M.extend(mb.episode_id[mb.decision_mask].cpu().tolist())
  print('bf',bf,len(E),np.percentile(E,99),max(E),[np.percentile(np.array(E)[np.array(M)//8==k],99) for k in range(3)])
r.close()
from DanKS_v5.core.schema import STATE_DIM,HISTORY_LEN,HISTORY_DIM,ACTION_DIM,BELIEF_SEATS,BELIEF_CATS,BELIEF_BOMB_DIM
device='cuda'
full_m=net
rng = np.random.default_rng(20261213)
tables = []
targets = []
for gidx in range(120):
    tg = cpp.FastTable(512)
    tg.reset_seeded(970000000 + gidx, gidx % 13, gidx % 4, 0)
    tables.append(tg)
    targets.append(int(rng.integers(15, 55)))
# Advance batched!
sv_b = np.empty((120, STATE_DIM), dtype=np.float32)
hm_b = np.empty((120, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
cur_step = [0] * 120
while True:
    idxs = [i for i in range(120) if (not tables[i].done) and cur_step[i] < targets[i]]
    if not idxs:
        break
    # Fast-skip n==1
    act_idxs = []
    for i in idxs:
        while (not tables[i].done) and cur_step[i] < targets[i] and tables[i].num_legal_actions == 1:
            tables[i].step(0); cur_step[i] += 1
        if (not tables[i].done) and cur_step[i] < targets[i]:
            act_idxs.append(i)
    if not act_idxs:
        break
    tot = sum(int(tables[i].num_legal_actions) for i in act_idxs)
    am = np.empty((tot, ACTION_DIM), dtype=np.float32)
    offs = np.zeros(len(act_idxs) + 1, dtype=np.int64)
    for bi, i in enumerate(act_idxs):
        s = int(tables[i].current_seat); na = int(tables[i].num_legal_actions)
        tables[i].encode_public_state_into(s, sv_b[bi], hm_b[bi])
        tables[i].encode_actions_into(s, am[offs[bi]:offs[bi]+na])
        offs[bi+1] = offs[bi] + na
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = full_m.forward_public(torch.from_numpy(sv_b[:len(act_idxs)]).to(device), torch.from_numpy(hm_b[:len(act_idxs)]).to(device), torch.from_numpy(am).to(device), torch.from_numpy(offs).to(device), return_belief=False, detach_v_pub=True)
    lg = out.flat_logits.float().cpu().numpy()
    for bi, i in enumerate(act_idxs):
        a0, a1 = int(offs[bi]), int(offs[bi+1])
        tables[i].step(int(np.argmax(lg[a0:a1])))
        cur_step[i] += 1

alive = [i for i in range(120) if not tables[i].done]
bd_buf = np.empty((BELIEF_SEATS, BELIEF_CATS), dtype=np.float32)
bm_buf = np.empty((BELIEF_CATS,), dtype=np.float32)
bb_buf = np.empty((BELIEF_BOMB_DIM,), dtype=np.float32)
tot = sum(int(tables[i].num_legal_actions) for i in alive)
am = np.empty((tot, ACTION_DIM), dtype=np.float32)
offs = np.zeros(len(alive) + 1, dtype=np.int64)
true_bbs = []
unif_bbs = []
for bi, i in enumerate(alive):
    tg = tables[i]; s = int(tg.current_seat); na = int(tg.num_legal_actions)
    tg.encode_public_state_into(s, sv_b[bi], hm_b[bi])
    tg.encode_actions_into(s, am[offs[bi]:offs[bi]+na])
    offs[bi+1] = offs[bi] + na
    tg.encode_belief_into(s, bd_buf, bm_buf, bb_buf)
    true_bbs.append(bb_buf.copy())
    usum = np.zeros(BELIEF_BOMB_DIM, dtype=np.float64)
    for w in range(8):
        tw = tg.clone()
        tw.redeal_hidden_hands(s, int(rng.integers(1, (1<<62)-1)))
        tw.encode_belief_into(s, bd_buf, bm_buf, bb_buf)
        usum += bb_buf
    unif_bbs.append(usum / 8.0)

with torch.inference_mode():
    out = full_m.forward_public(torch.from_numpy(sv_b[:len(alive)]).to(device), torch.from_numpy(hm_b[:len(alive)]).to(device), torch.from_numpy(am).to(device), torch.from_numpy(offs).to(device), return_belief=True, detach_v_pub=True)
pred_bbs = torch.sigmoid(out.belief_bomb_logits.float()).cpu().numpy()
true_bbs = np.array(true_bbs); unif_bbs = np.array(unif_bbs)

r2=np.random.default_rng(14372)
u256=[]
for i in alive:
 tg=tables[i];s=int(tg.current_seat);su=np.zeros(15)
 for j in range(256):
  w=tg.clone();w.redeal_hidden_hands(s,int(r2.integers(1,2**62-1)))
  w.encode_belief_into(s,bd_buf,bm_buf,bb_buf);su+=bb_buf
 u256.append(su/256)
def ci(x):
 x=x.reshape(len(alive),3).mean(1)
 return np.round([x.mean(),x.mean()-1.96*x.std(ddof=1)/len(x)**.5,x.mean()+1.96*x.std(ddof=1)/len(x)**.5],6)
for k in (0,6):
 y,p,u,q=[np.asarray(t,dtype=float)[:,k:k+3] for t in (true_bbs,pred_bbs,unif_bbs,u256)]
 print('label',k,len(y),'pos',y.mean(),'bias p',ci(p-y),'bias q',ci(q-y))
 for f in (p,u,q):
  g=np.clip(f,1e-6,1-1e-6)
  print('mean brier ll',g.mean(),((g-y)**2).mean(),-np.mean(y*np.log(g)+(1-y)*np.log(1-g)))
 print('brier diff p-q',ci((p-y)**2-(q-y)**2),'adjusted',ci((p-y)**2-(q-y)**2+q*(1-q)/255))
 for j in range(5):
  mask=(p>=j/5)&(p<(j+1)/5)
  if mask.any():print(j,mask.sum(),p[mask].mean(),y[mask].mean())
'@ | .\.venv_cuda\Scripts\python.exe -B -
```
