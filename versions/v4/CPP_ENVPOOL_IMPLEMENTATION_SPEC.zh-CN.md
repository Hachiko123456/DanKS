# DanKS v4 高性能架构重构详细方案：PyTorch 大脑 + C++20 四肢（实现与测试规范）

> **文档定位**：可直接用于工程排期、编码落地与测试验收的完整技术规范。  
> **适用范围**：`d:\project\DanKS`（重点改造 `versions/v4/`，保持 `guandan/engine/` 为只读黄金基准，零触碰 `versions/v1`–`v3`、`services/`）。  
> **核心理念**：参照业界顶级游戏 AI 与高速 RL 架构（KataGo、OpenSpiel、EnvPool、PufferLib），**大脑（网络结构、PPO 算法、策略调度、评估实验）100% 留在 Python + PyTorch**，**四肢（规则引擎、融合去重、牌桌状态机、特征编码、多线程向量化环境池）全部下沉为进程内 C++20 扩展**，并同步消除 GPU 推理/训练侧的小 Batch 饥饿、FP32 Eager、单核 CPU FableDan 与 CUDA 同步停顿。

---

## 一、现状基线与重构目标

### 1.1 当前实测基线（来自 `versions/v4/artifacts/phase1_cpu_gpu_benchmark.json`）

| 指标 | 当前实测 | 瓶颈定位 |
| --- | --- | --- |
| 单核 CPU 推理均值（8,172 真实回合） | `3.393 ms`（`moves 0.520` + `dedup 0.113` + `encode 0.374` + `nn 2.386`） | 前处理占 29.7%，PyTorch CPU NN 占 70.3% |
| 单核领出 P99 / 极端 27 张领出（3,226 动作） | `31.13 ms` / `51.40 ms` | `moves + dedup` 分别占 61% / 58.5% |
| RL Rollout GPU 批利用率（`shm_gpu`） | 16 进程 × 1 env 面对 7 模型槽，每槽 `B ≈ 2–6` | GPU 90%+ 算力空转，Pipe/SHM + 批末巨型 `pickle` 开销大 |
| 推理服务器执行模式（`shm_inference_server.py`） | FP32 Eager + 全量 `flat_logits` 拷回 CPU 采样 | 未用 BF16 / `torch.compile` / GPU 采样 |
| 20% FableDan 疫苗对局（`env_v4.py`） | 单核 CPU Python 编码 + 4 层 RoPE Transformer | 同步批次严重 straggler |
| 训练与考场（`network.py` / `ppo_trainer.py` / `eval_arena.py`） | `OracleCritic` 每步 2 次 `.any().item()` CUDA 同步；未使用 `fused` AdamW / `torch.compile` / Triton CSR；Tier-1 考场默认走 CPU | 训练流频繁停顿；加速后 CPU 考场会反客为主 |

### 1.2 重构硬性目标

| 场景 | 目标指标 | 相比现状提升 |
| --- | --- | :---: |
| 单核前处理（`moves + dedup + encode`） | 均值 **`< 0.06 ms`**；领出 P99 **`< 0.40 ms`**；极端 27 张领出 **`< 1.20 ms`** | **20× ~ 35×** |
| 8 核纯 C++ EnvPool 吞吐 | **`>= 150,000 steps/s`**（含自动跳过 `N==1` 与全特征编码） | **20× ~ 40×** |
| Colab L4 RL 稳态训练（严格同步 On-Policy） | **`120,000 ~ 200,000 games/hr`**（1M 局约 5–8 小时；Gate 3 硬验收红线保守设为 **`>= 100,000 GPH`**） | **5× ~ 9×** |
| Colab L4 RL 稳态训练（开启 1-step 异步双缓冲） | **`160,000 ~ 260,000 games/hr`**（1M 局约 4–6 小时） | **7× ~ 12×** |
| Phase 2 离线特征提取（`extract_csr_shards`） | 打满本地 NVMe 写带宽（分钟级完成全量提取） | **15× ~ 30×** |
| Tier-1 240 局在线考场（复用 EnvPool + GPU） | **`< 3 s`**（含 FableDan 镜像局） | **15× ~ 30×** |
| 线上单核 CPU 推理（可选 P4：纯 C++ + ORT/OpenVINO） | 均值 **`< 0.70 ms`**；领出 P99 **`< 4.0 ms`**；极端 **`< 6.0 ms`** | **5× ~ 12×** |

#### Colab L4 单卡 256 局端到端算力拆解（含全量 4-epoch PPO + 双 24 步 GRU + FableDan）

每 256 局约含 `33,000` 总步、`18,000` NN 步（约 `16,000` `v4` 步 + `2,000` 512-token FableDan 步）、`11,000` 录制步、`270,000` action tokens（总 Buffer 仅约 `~380 MB`，4 epochs 共 `44,000` 训练步 / `1.08M` tokens）：

| 阶段 | 实际计算负载 | 预计耗时（每 256 局） |
| --- | --- | :---: |
| A. C++ EnvPool（8–10 vCPU） | 33k 步规则+去重+特征编码 + FableDan 编码 + 轨迹回填 | `0.30 ~ 0.50 s` |
| B1. `v4` Rollout GPU 批推理 | ~16k 步分 7 槽动态分桶（~220–350 dispatch），24 步 GRU + CSR + GPU 采样 | `0.45 ~ 0.85 s` |
| B2. FableDan Rollout GPU 批推理 | 20% 疫苗对局 ~2k 步，4 层 RoPE Transformer（最长 512 token），~60–100 dispatch | `0.25 ~ 0.45 s` |
| C. Buffer 一次性上卡 + `OracleCritic` 回填 + `ref_model` 预计算 + GAE | `~380 MB` Buffer 一次性 DMA 上 L4 24 GB 显存（`~30 ms`，省掉 4-epoch 重复 PCIe 传输 `1.52 GB`）+ 11k 步单次 `OracleCritic`/`ref_log_probs` 预计算（省掉 75% `ref_model` 前向） | `0.30 ~ 0.50 s` |
| D. 4-epoch PPO 前后向 + 优化器 | ~36 个大 minibatch（`32k` tokens/mb，单 mb ~85 GFLOPs / ~250 MB 显存读写，显存内直接切片），每 mb 跑 `OracleCritic`(24 步 GRU + 1.64M) + `DanKSv4Net`(24 步 GRU + 2.53M) 前后向 + 3× fused AdamW + 步前单次 `all_finite` 同步 | `1.40 ~ 2.40 s`（若未做显存常驻与 `ref_log_probs` 缓存则约 `2.8 ~ 4.2 s`） |
| E. 摊销开销 | Tier-1 考场（每 10k 局 `< 3 s`）+ Checkpoint / Drive 同步 + 调度开销 | `0.40 ~ 0.80 s` |
| **严格同步 On-Policy 合计** | A + B1 + B2 + C + D + E | **`3.1 ~ 5.5 s`（稳态预期 `120k ~ 200k GPH`，Gate 3 保守红线 `>= 100k GPH`）** |
| **1-step 异步双缓冲合计（可选）** | A + B1 + B2 隐藏在 C + D 之后 | **`2.1 ~ 3.8 s`（稳态预期 `160k ~ 260k GPH`）** |

### 1.3 架构不可违背的红线
1. **算法与模型 100% 兼容**：不改变 `DanKS_v4/core/schema.py` 的特征语义与 `DanKSv4Net` 网络拓扑，既有 Phase 2 / Phase 2.5 / Phase 3 `.pt` Checkpoint 全部无缝加载。
2. **保留 Python 黄金基准（Golden Oracle）**：`guandan/engine/`、`DanKS_v4/core/canonical.py`、`DanKS_v4/core/features.py` 原样保留，既是无编译器环境的自动 fallback，也是长期自动化等价对拍测试的真值来源。
3. **隔离红线不变**：`versions/v4` 与 Colab L4 打包产物继续严格零 `versions/v3`、零 `NewRet`、零 `guance` 依赖；绝不将 `.so` / `.pyd` / `.onnx` 等二进制提交到 git 源码树（遵守 `tests/test_repository.py`）。

---

## 二、目录结构与文件改动总览

```text
d:\project\DanKS\
├── guandan\engine\                         # [只读保留] 纯 Python 规则黄金基准
└── versions\v4\
    ├── CPP_ENVPOOL_IMPLEMENTATION_SPEC.zh-CN.md  # 本文档
    ├── native\                             # [新增] C++20 核心引擎、特征编码、EnvPool
    │   ├── CMakeLists.txt                  # Windows MSVC + Linux g++/clang 统一构建
    │   ├── build_native.py                 # 一键构建 + 验证 + Drive 缓存脚本
    │   ├── generate_cpp_schema.py          # 从 core/schema.py 生成 schema_constants.hpp
    │   ├── include\danks_v4\
    │   │   ├── schema_constants.hpp        # 自动生成的常量、偏移、查找表与 schema SHA-256
    │   │   ├── card_repr.hpp               # 54 牌计数、13 阶统计、4x13 位掩码、牌型比较
    │   │   ├── move_gen.hpp                # 位运算合法动作生成 + 生成期窗口级同花保护去重
    │   │   ├── fast_table.hpp              # 轻量 4 席牌桌状态机、确定性发牌、接风与 1:2:4 结算
    │   │   ├── feature_encoder.hpp         # 就地写 state[506]/hist[24,35]/act[N,271]/full[598]/belief
    │   │   ├── fabledan_encoder.hpp        # FableDan 48-vocab token 与 80-dim 动作特征编码
    │   │   ├── rollout_storage.hpp         # 扁平 CSR 轨迹缓冲与终端奖励回填
    │   │   └── env_pool.hpp                # 无锁多线程 256-512 桌向量化池 + 按模型槽分桶
    │   ├── src\
    │   │   ├── move_gen.cpp
    │   │   ├── fast_table.cpp
    │   │   ├── feature_encoder.cpp
    │   │   ├── fabledan_encoder.cpp
    │   │   ├── rollout_storage.cpp
    │   │   ├── env_pool.cpp
    │   │   └── bindings.cpp                # pybind11 零拷贝 Buffer/Pointer 绑定
    │   └── tests_cpp\
    │       ├── CMakeLists.txt
    │       ├── test_move_gen_edges.cpp     # 规则与双癞子边界单元测试（GoogleTest/Catch2 或零依赖断言）
    │       └── test_env_pool_stress.cpp    # 多线程无死锁/Sanitizer 压力测试
    ├── DanKS_v4\
    │   ├── core\
    │   │   ├── schema.py                   # [微调] 导出 canonical schema hash 供 C++ 校验
    │   │   ├── native_bridge.py            # [新增] 加载 _danks_v4_cpp、校验 schema hash、处理 fallback
    │   │   ├── canonical.py                # [微调] 保留原实现，增加可选 fast_path 路由
    │   │   └── features.py                 # [微调] 保留原实现，增加可选 fast_path 路由
    │   ├── model\
    │   │   ├── network.py                  # [优化] 移除 forward 热路径 .any().item() 同步，支持 compile/动态 AMP
    │   │   └── fabledan_gpu.py             # [新增] Batched GPU 版 FableDan 4-block RoPE Transformer（L4 BF16 / T4 FP16 自适应）
    │   ├── rl\
    │   │   ├── csr_ops.py                  # [可选 P3-Opt] 仅当 Profiler >15% 门控触发时启用 CUDA Triton 融合 CSR 内核
    │   │   ├── gpu_batch_runner.py         # [新增] 进程内零 IPC 大 Batch 推理（BF16/FP16 自适应）+ GPU 采样引擎
    │   │   ├── rollout_collector.py        # [扩展] 新增 backend="cpp_envpool"，保留旧后端做对拍/回退
    │   │   ├── ppo_trainer.py              # [优化] torch.compile + fused AdamW + ref_log_probs 预计算 + 步前单次原子非有限检查
    │   │   ├── eval_arena.py               # [优化] Tier-1 在线考场复用 cpp_envpool + gpu_batch_runner
    │   │   └── train_rl_v4.py              # [微调] 新增 --backend cpp_envpool、--async-rollout 参数与预设
    │   ├── training\
    │   │   └── bc_dataset.py               # [优化] extract_csr_shards 接入 C++ 批量回放编码
    │   └── bench\
    │       └── bench_native_v4.py          # [新增] C++ 单步、EnvPool、GPU 批推理与端到端 RL 基准脚本
    ├── colab\
    │   ├── build_colab_l4_bundle.py        # [更新] 打包 versions/v4/native 源码（禁止二进制产物）
    │   └── generate_notebooks.py           # [更新] Colab 启动 Cell 自动 ninja 编译 .so 并缓存至 Drive
    ├── tests\
    │   ├── test_native_schema_sync.py      # [新增] L0: Schema 常量同步校验
    │   ├── test_native_parity.py           # [新增] L2: 真实牌谱 + 13 级牌 Fuzz 与 Python 100% 对拍
    │   ├── test_triton_csr_ops.py          # [新增/P3-Opt] L3: Triton CSR 前向+反向梯度数值对拍
    │   ├── test_native_envpool.py          # [新增] L4: 并发池稳定性、守恒、确定性与内存泄漏测试
    │   └── test_native_e2e_rl.py           # [新增] L5: 端到端 RL 收敛回归与性能门控测试
    └── deploy_cpp\                         # [新增/P4 可选] 纯 C++ 线上推理服务（libguandan_v4 + ORT/OpenVINO）
```

---

## 三、详细实现方案

### 3.1 Schema 单一真源与自动代码生成（`generate_cpp_schema.py`）

为防止 Python 与 C++ 的特征维度、偏移、查找表产生漂移，**禁止手抄任何偏移常量**。

- **机制**：编写 `versions/v4/native/generate_cpp_schema.py`，直接 `import DanKS_v4.core.schema as S`，自动生成 `versions/v4/native/include/danks_v4/schema_constants.hpp`，内含：
  - 全部标量常量：`CARD_DIM=54`、`NUM_LEVELS=13`、`ACTION_KIND_DIM=11`、`RANK_DIM=16`、`STATE_DIM=506`、`HISTORY_LEN=24`、`HISTORY_DIM=35`、`ACTION_DIM=271`、`FULL_STATE_DIM=598`、`BELIEF_SEATS=3`、`BELIEF_CATS=16`、`BELIEF_BOMB_DIM=6`、`BJ_CARD_IDX=52`、`RJ_CARD_IDX=53`、`HEART_SUIT_IDX=1` 以及所有 `STATE_OFFSET_*`、`ACTION_OFFSET_*`、`ACTION_COL_*`、`FULL_STATE_OFFSET_*`。
  - 全部 `constexpr` 查找表：
    - `LEVEL_PERMS[13][54]`、`LEVEL_INV_PERMS[13][54]`
    - `LEVEL_RANK_STRENGTH[13][16]`（`0..11` 普通点、`12` 级牌、`13` 小王、`14` 大王、`15` PASS）
    - `ACTION_NORM_STRENGTH_LUT[13][11][16]`
    - `IS_BOMB_KIND_LUT[11]`
    - `FLUSH_WINDOW_MASK[10]`（10 个 5 连续自然点位掩码：`(A,2,3,4,5)` 为 `(1<<12)|(1<<0)|(1<<1)|(1<<2)|(1<<3)` 直到 `(T,J,Q,K,A)` 为 `0x1F00`）
    - `BELIEF_CAT_LUT[13][54]`（每张牌映射到 `0..15` 类别，省去 `54×16` 浮点矩阵乘）
    - `ASCII_TOKEN_RANK[2][54]`（由 `generate_cpp_schema.py` 从 `schema.py` 的 `IDX_TO_CARD` / `NATURAL_RANKS` 自动排序生成全部 67 种保护/非保护 Token 排名 `1..67`，严格保证 10 点为 `"T"`，**严禁手写硬编码表**）
  - `constexpr const char* SCHEMA_SHA256 = "..."`：对上述所有常量与表做 SHA-256 哈希；模块加载时 `native_bridge.py` 强校验 C++ 与 Python 哈希一致，不一致立即抛 `RuntimeError`。

---

### 3.2 核心牌表示与位运算规则+融合去重引擎（`card_repr.hpp`, `move_gen.hpp/.cpp`）

#### 1) 零堆分配数据结构

```cpp
namespace danks_v4 {

// 严格对齐 schema.py:
// card_id 0..51 = suit * 13 + nat_rank (suit: S=0,H=1,C=2,D=3; nat_rank: 2=0..A=12)
// card_id 52 = BJ, 53 = RJ
struct HandState {
    uint8_t cnt[54]{};          // 每张物理牌张数 (0/1/2)
    uint8_t nat_rank_cnt[13]{}; // 不含红桃级牌癞子的自然点张数 (0..8)
    uint16_t suit_mask[4]{};    // 各花色非癞子自然点 13-bit 存在掩码 (H 花色排除级牌位)
    uint8_t wild_cnt = 0;       // 红桃级牌张数 (0..2)
    uint8_t bj_cnt = 0;         // 小王张数 (0..2)
    uint8_t rj_cnt = 0;         // 大王张数 (0..2)
    uint8_t total = 0;          // 总张数 (0..27)

    void rebuild_from_counts(uint8_t lvl_idx);
    void remove_cards(const uint8_t* cards, uint8_t n, uint8_t lvl_idx);
};

// 128-bit 无溢出规范排序键（67 种保护/非保护 Token 每项占 7 bit，10 张炸弹需 70 bit + 12 bit 头部 = 82 bit，
// 绝不可强塞进单个 uint64_t！使用 {hi, lo} 固定布局，无动态手牌张数限制且天然支持任意合成测试手牌）
struct CanonKey {
    uint64_t hi = 0;      // [63..60]=kind(4), [59..56]=rank(4), [55..52]=n_cards(4), [51..3]=tok[0..6](7x7=49), [2..0]=0
    uint64_t lo = 0;      // [63..57]=tok[7](7), [56..50]=tok[8](7), [49..43]=tok[9](7), [42..0]=0

    constexpr bool operator==(const CanonKey& o) const noexcept = default;
    constexpr auto operator<=>(const CanonKey& o) const noexcept = default;
};

// 固定 40 字节 POD，完全栈上分配，零 std::vector / std::string
struct alignas(8) CompactAction {
    CanonKey canon_key;   // 128-bit 精确对齐 canonical.py 的 ASCII token 字典序（PASS 为 {0, 0}）
    uint64_t tiebreak;    // 60-bit 无溢出代表选择键：sum_{k=0}^{n-1} (uint64_t(cards[k]) << (54 - 6 * k))
    uint8_t kind;         // 0..10 (ACTION_KINDS)
    uint8_t rank;         // 0..15 (ALL_RANKS，自然点数或 BJ=13/RJ=14/PASS=15)
    uint8_t n_cards;      // 0..10
    uint8_t cards[10];    // 已按 S<H<C<D (即 card_id 升序 0..53) 排好序的物理牌 ID
    uint8_t _pad[3];
};

// 常驻 EnvSlot / FastTable 的单个连续 std::vector（初始化预 reserve(4096)，clear() 不释放容量）：
// - 正常对局全程零堆分配（实测最大 2353）；
// - 内存 100% 连续，可直接 std::sort + 原地线性去重，彻底避免分段数组无法排序与固定上限越界问题。
struct ActionList {
    static constexpr size_t INITIAL_RESERVE = 4096;
    std::vector<CompactAction> items;

    ActionList() { items.reserve(INITIAL_RESERVE); }
    inline void clear() noexcept { items.clear(); }
    inline void push(const CompactAction& a) { items.push_back(a); }
    inline int size() const noexcept { return static_cast<int>(items.size()); }
    inline const CompactAction& operator[](int i) const noexcept { return items[static_cast<size_t>(i)]; }
};

} // namespace danks_v4
```

#### 2) 窗口级同花保护掩码（< 50 ns）

```cpp
// 精确复刻 canonical.py::compute_protected_cards(hand_cards, level)
inline uint64_t compute_protected_mask(const HandState& h, uint8_t lvl_idx) {
    if (h.total < 5) return 0ULL;
    const int min_nonwild = 5 - static_cast<int>(h.wild_cnt);
    uint64_t prot = 0ULL;
    for (int s = 0; s < 4; ++s) {
        uint16_t sm = h.suit_mask[s]; // 已不含 H{level}
        if (std::popcount(sm) < min_nonwild) continue;
        uint16_t suit_prot = 0;
        for (int w = 0; w < 10; ++w) {
            uint16_t ov = sm & FLUSH_WINDOW_MASK[w];
            if (std::popcount(ov) + static_cast<int>(h.wild_cnt) >= 5) {
                suit_prot |= ov;
            }
        }
        prot |= (static_cast<uint64_t>(suit_prot) << (s * 13));
    }
    return prot;
}
```

#### 3) 融合去重与 100% 规则边界对齐清单

在枚举每个牌型时，**直接在生成阶段按 `protected_mask` 合并未受保护花色**减少冗余枚举，然后将候选写入预 `reserve(4096)` 的连续 `ActionList::items`，直接执行 **`std::sort`（按 `(canon_key, tiebreak)` 升序）+ 单趟原地线性去重**（同 `canon_key` 保留首项即最小 `tiebreak`），一次排序同时完成精准去重与规范输出排序（**严禁使用固定 8192 槽位的开放寻址哈希表**，防止极端合成手牌满槽死循环；若未来改用哈希去重也必须按负载因子 `> 0.5` 动态扩容）：

> **关键边界校验清单（逐条对应 `guandan/engine/python_rules.py` 与 `canonical.py`）**：
> 1. **牌型比较规则 (`can_beat`)**：
>    - 炸弹家族层级键：
>      - `FourKings` → `(100, 0, 0)`
>      - `Bomb`（`size >= 6`）→ `(80 + min(size, 8), size, level_strength(rank))`（注：`python_rules.py:554` 写 `min(size, 8)` 而 `features.py:237` 写 `min(size, 10)`，但因第二项 `size` 参与字典序比较，两者对 4–10 张所有炸弹给出 **100% 完全等价的全序**）
>      - `StraightFlush` → `(70, 0, nat_rank_idx)`（自然点序：`5` 最小，`A` 最大）
>      - `Bomb`（`size == 5`）→ `(60, 5, level_strength(rank))`
>      - `Bomb`（`size == 4`）→ `(50, 4, level_strength(rank))`
>    - 非炸弹同牌型同张数：
>      - 序列牌型（`Straight`, `StraightPair`, `StraightTriple`）：比较**自然高点** `nat_rank_idx`（`A-2-3-4-5` 高点为 `5` 即 `nat_idx=3`，`T-J-Q-K-A` 高点为 `A` 即 `nat_idx=12`）。
>      - 非序列牌型（`Single`, `Pair`, `Triple`, `TriplePlus`）：比较**级牌强度** `LEVEL_RANK_STRENGTH[lvl_idx][rank]`（普通 `2..A` 去掉级牌排 `0..11`，级牌 `12`，`BJ=13`，`RJ=14`）。
> 2. **纯癞子组牌与规范化（`_canonicalize_action`）**：
>    - 纯癞子对 `Pair`（2 张 `H{level}`）合法，主点归为 `lvl_idx`；
>    - 含癞子顺子/三连对/钢板：调用 `_sequence_value_from_counts` 同构逻辑求最高合法序列终点（例如 `4,5,6,7 + wild` 规范化为高点 `8` 而非 `7`；`J,Q,K,A + wild` 规范化为 `A`）；
>    - `Straight` 排除 `_is_plain_straight_flush_interpretation`：若非癞子牌全部同花色（且非空），该组合只能算 `StraightFlush`，不加入 `Straight`；
>    - `TriplePlus`（三带二）：
>      - 允许三张普通牌 + `2 BJ` 或 `2 RJ`（禁止 `1 BJ + 1 RJ`，禁止用癞子配大小王）；
>      - 若两普通点各 2 张 + 1 张癞子，按 `LEVEL_RANK_STRENGTH` 较大点数做三张主点（精确复刻 `python_rules.py:472`）；
>    - `Pair` 大小王：仅 `2 BJ` 或 `2 RJ`，不允许用癞子配单王；
>    - `FourKings`：必须 `2 BJ + 2 RJ` 共 4 张王。
> 3. **规范键与 Tie-Break 精确无溢出打包公式**：
>    - `PASS` 恒为 `CanonKey{0, 0}`、`tiebreak = 0`，永远排在 index 0；
>    - **67 种 Token ASCII 排名表（禁止手写）**：54 张保护牌/王牌（`"BJ","RJ","C2".."SA"`）+ 13 张非保护普通点（`"2".."A"`，10 点为 `"T"`）共 **67 种**唯一字符串 token，**完全由 `generate_cpp_schema.py` 从 `schema.py` 自动排序生成 `ASCII_TOKEN_RANK[2][54] ∈ [1, 67]`**（`0` 保留给未使用的尾部空槽；`StraightFlush` 恒用保护态即物理牌自身 ASCII 排名，其余牌型仅对 `H{level}` / `BJ` / `RJ` / `protected_mask` 命中牌保留花色）。
>    - **128-bit `CanonKey` 打包（严格防 8–10 张炸弹溢出）**：对动作内 `n_cards` 个 `tok_rank` 升序排列得到 `t[0..n-1]`（其余槽补 `0`）：
>      - `hi = (uint64_t(kind) << 60) | (uint64_t(rank) << 56) | (uint64_t(n_cards) << 52) | (uint64_t(t[0]) << 45) | ... | (uint64_t(t[6]) << 3)`（共 61 bit，无溢出）；
>      - `lo = (uint64_t(t[7]) << 57) | (uint64_t(t[8]) << 50) | (uint64_t(t[9]) << 43)`（共 21 bit，无溢出）；
>      - 因 `n_cards` 位于高位且同类动作 `n_cards` 相同，`CanonKey` 字典序比较与 `canonical.py` 的 `(kind_idx, rank_idx, len, sorted_token_tuple)` 输出顺序 **100% 严格同构**（注：若未来追求极致压缩，也可实现 `canonical.py` 的每手动态 39-bit 压码，但仅限 `<=27` 张手牌；默认采用 128-bit `CanonKey` 更简洁且零溢出风险）。
>    - **60-bit `tiebreak` 精确打包**：将动作内 `n_cards` 张物理牌按 `card_id ∈ [0, 53]`（天然满足 `S < H < C < D < BJ < RJ`）升序排列为 `c[0..n-1]`，每个 `card_id` 占 6 bit，MSB-first 压入单个 `uint64_t`：
>      - `tiebreak = Σ_{k=0}^{n-1} (uint64_t(c[k]) << (54 - 6 * k))`（`k=0..9` 恰好占 60 bit ≤ 64 bit，无溢出；同等价类内取最小 `tiebreak` 即为精确字典序代表）。

---

### 3.3 轻量 4 席状态机 `FastTable`（`fast_table.hpp/.cpp`）

- **状态字段**：
  ```cpp
  struct TrickSnapshot {
      uint8_t kind = 0;         // 0=PASS / Lead
      uint8_t rank = 15;        // PASS_RANK_IDX
      uint8_t size = 0;
      uint8_t cards[10]{};
      int8_t greater_pos = -1;
      bool is_free_lead = true;
  };

  struct CompactHistoryEvent {
      uint8_t abs_seat;
      uint8_t kind;
      uint8_t rank;             // 已规范化 rank_idx (0..15)
      uint8_t size;
      uint8_t is_free_lead;
      // 顺带保存出牌用于 FableDan token 增量编码
      uint8_t cards[10];
      uint8_t n_cards;
  };

  struct FastTable {
      uint8_t lvl_idx = 0;
      uint8_t current_seat = 0;
      uint16_t step_count = 0;
      uint16_t max_steps = 512;
      bool done = false;

      HandState hands[4];
      uint8_t played_by_seat[4][54]{};
      TrickSnapshot trick;
      uint8_t finish_order[4]{};
      uint8_t finish_count = 0;

      // 定长历史缓冲（合法 108 张牌局理论上限 < 432 步；写入前强制检查 history_len < HISTORY_CAP）
      static constexpr uint16_t HISTORY_CAP = 512;
      CompactHistoryEvent history[HISTORY_CAP];
      uint16_t history_len = 0;

      // 结算结果
      int8_t winner_team = -1;
      int8_t rank_inc = 0;
      int8_t bean_mult[4]{};
      float reward_norm[4]{};

      // 当前步缓存合法规范动作
      ActionList legal_actions;

      void reset_from_hands(uint8_t lvl, uint8_t first_player, const uint8_t dealt_hands[4][27]);
      void reset_seeded(uint64_t seed, int8_t lvl_opt, int8_t fp_opt, uint8_t seat_shift);
      void step(int action_idx);
  };
  ```
- **核心流转精确复刻 `guandan/engine/table.py`**：
  - **发牌确定性**：当 `reset_from_hands` 由 Python `generate_deterministic_deal` 或镜像评估传入时直接加载；当 C++ 自主批量训练 `reset_seeded` 时，用 SplitMix64/PCG64 做 Fisher-Yates 洗牌并支持 `seat_shift ∈ {0,1,2,3}` 顺时针轮转，确保镜像配对一致且通过 `sum(hands[s].cnt[c]) == 2` 守恒断言。
  - **接风（Jiefeng）逻辑**：当玩家选 `PASS` 时精确复刻 `table.py:569` `_lead_passes_after_pass_chain`：
    - 若 `(c_pos + 1) % 4 == g_pos && hands[g_pos].total == 0` 或 `(c_pos + 2) % 4 == g_pos && hands[g_pos].total == 0 && hands[(c_pos + 1) % 4].total == 0`，则领出权跳至 `(g_pos + 2) % 4`（已出完大牌者的队友），清空 `trick`，`is_free_lead = true`。
    - 否则顺时针找下一个 `hands[p].total > 0` 的座位：若回到 `g_pos` 则清桌面自由领出，否则跟牌。
  - **完局与 `1:2:4` 结算及 `max_steps` 异常护栏**：每当某座位出完最后一张牌，记入 `finish_order[finish_count++]`；若其队友 `(seat + 2) % 4` 已在 `finish_order` 中，则按顺时针补入剩余未出完座位，`done = true`，按头游/二游/三游/末游名次精确写入 `bean_mult`（双上 `±4`、1-3 名 `±2`、1-4 名 `±1`）及 `reward_norm = bean_mult / 4.0f`。写入历史前强制守卫 `if (history_len < HISTORY_CAP)`；若未完局且 `step_count >= max_steps`（默认 512），**严格与 `env_v4.py:586-590` 保持一致抛出异常 / 置错误码终止（绝不静默返回 `reward=0.0`）**——因为合法 108 张牌局数学上限 `< 432` 步，触发 512 步必为规则死循环 Bug，必须立刻暴露。

---

### 3.4 C++20 就地特征编码器（`feature_encoder.hpp/.cpp`）

所有编码函数**绝不分配堆内存**，直接写入调用方提供的 `float*` 连续缓冲区（可直接指向 PyTorch Pinned Tensor）：

1. **`encode_public_state(const FastTable& t, uint8_t seat, float* out_state_506, float* out_hist_24x35)`**：
   - 严格按 `schema_constants.hpp` 偏移写入 `my_hand_nat/lvl`、`unseen_nat/lvl`（`2 - hand - total_played`）、`played_others [3×54]`、桌面当前牌/牌型/强度/大小/`is_free_lead`/`last_player_rel`、`public_counts_rel/27`、`low_counts [0..4]`、`level_oh`、`my_wild/2`、`total_played/108`、`hand_size/27`。
   - `history [24, 35]`：仅扫描 `t.history` 最后 `min(24, history_len)` 条，右对齐写入行偏移 `24 - len`。
2. **`encode_actions_batch(const FastTable& t, uint8_t seat, float* out_act_Nx271)`**：
   - 先对当前 `hands[seat]` 一次性预计算 `before` 统计：`nat4_before`, `nat5p_before`, `fk_before`, `feasible_sf_before`, `natural_sf_before`, `has_rank_bomb_before_mask`（13-bit 掩码）。
   - 对每条 `CompactAction a`（`i = 0 .. N-1`）：
     - 先 `memcpy` 预设好的基线模板（`after_nat/lvl` 直接从 `my_hand` 拷贝，仅对 `a.cards[0..n-1]` 的最多 10 个位置做 `-0.5f` 减法，且同时给 `played_nat/lvl` 做 `+0.5f` —— **O(10) 代替 O(54×4) 全数组减法！**）。
     - 炸弹变化与拆炸弹统计：只检查 `a.cards` 涉及的点数（最多 6 个 rank），增量更新 `nat4_after / nat5p_after / broken_natural_bombs`（100% 复刻 `features.py:624-639` 逻辑，含炸弹完整打出不算拆炸弹、拆四大天王算拆炸弹）。
     - 同花顺窗口变化：仅对 `a.cards` 导致某张牌归零（`after_cnt == 0`）的花色，按位清除 `suit_mask[s]` 对应 bit，用 `std::popcount` 重算该花色 10 个窗口（若 `a` 不含改变存在性的牌或不含非癞子牌，直接复用 `before` 值！），彻底消灭 `[N, 54] @ [54, 40]` 矩阵乘法。
     - 写入 `kind_oh`, `rank_lvl_oh`, `norm_strength`, `card_count*0.125`, `wilds_used*0.5`, `is_pass`, `is_bomb_family`, `is_finishing`, 剩余张数匹配特征与桌面上下文特征。
3. **`encode_privileged_full_state(const FastTable& t, uint8_t seat, uint8_t partner_mode, const float* state_506, float* out_full_598)`**：
   - 顺时针相对顺序 `[self, next, partner, prev]` 写入 4 席 `nat/lvl`（432 维）、每席 9 维统计（36 维）、`partner_mode`（2 维），尾部 128 维直接 `memcpy(out + 470, state_506 + 378, 128 * sizeof(float))`。
4. **`encode_belief_targets(const FastTable& t, uint8_t seat, float* out_dist_3x16, float* out_mask_16, float* out_bombs_6)`**：
   - 使用 `BELIEF_CAT_LUT[lvl_idx][c]` 查表累加隐藏 3 席的 16 维计数，严格复刻守恒归一化与 `has_bomb = has_rank_bomb | has_fk | has_sf`。

---

### 3.5 FableDan C++ 编码器 + Batched GPU 推理（消灭 20% 疫苗短板）

1. **C++ 编码器（`fabledan_encoder.hpp/.cpp`）**：
   - 严格对齐 `external/fabledan/encode.py`（163 行）：
     - `tokenize`：直接遍历 `FastTable.history`，生成 `int32_t tokens[512]`（`BOS=1, LEVEL=2+lv, PLAYER=15+rel, TYPE=19+mtype, RANK=32+r`），超 512 截断为 `toks[0..1] + tail[510]`。
     - `hand_action_features`：输出 `float feats[N_unique, 80]`，在 C++ 内部直接用 FNV-1a/xxHash 对 80 维特征行去重，同步输出 `unique_to_canon_idx` 映射（既省去 5–10× 冗余 MLP 计算，又省去原来 Python `feats.tobytes()` 字典去重）。
   - **已核验无非保护花色依赖（审计 `external/fabledan/encode.py:78-112` 与 `cards.py`）**：FableDan 的 80 维特征（手牌 15 点计数、癞子数、手牌数、4 席剩余/完牌、级牌、动作类型、15 点 `claim_ranks` 计数、张数、所用癞子数、`move.key`、桌面领出信息）及 48 词表 `tokenize` **100% 仅依赖点数与是否红桃级牌 `H{level}`，对一切非癞子花色零依赖**。因此直接作用在 `FastTable.legal_actions`（保留了 `H{level}` 与全部受保护同花窗口）上时，**去重后的所有唯一 80 维特征向量集合与 `raw_legal_actions` 严格完全一致**。
   - **细微 Tie-Break 说明**：当两个同花色/异花色动作拥有完全相同的 Q 值时，原 `V4FableDanAgent` 按 `raw_legal_actions` 下标取先，规范动作集按 `S < H < C < D` 序取先，极少数局面下可能改变 FableDan 自身后续花色结构；因此 L2 需额外跑 500 局镜像自测验证两者强度无统计差异（`p > 0.05`），且测试接口保留传入 raw 列表做逐项对拍的能力。
2. **Batched GPU 模型（`DanKS_v4/model/fabledan_gpu.py`）**：
   - 将现有 `_FastTorchFableModel` 升级为支持任意 batch `B` 的 `BatchedTorchFableModel(nn.Module)`：
     - 输入：`tokens [B, T_max]`、`seq_lens [B]`、`flat_feats [total_U, 80]`、`offsets [B + 1]`。
     - **动态精度适配（严禁硬编码 `bfloat16`）**：通过统一工具 `select_amp_dtype(device)` 按 GPU 算力自动选择——`compute_capability >= (8, 0)`（L4 `sm_89`、A100 `sm_80`、RTX 3050 Ti `sm_86`）使用 **`bfloat16`**；`(7, 0) <= cc < (8, 0)`（Colab T4 `sm_75`、V100 `sm_70`）自动使用 **`float16`**（RMSNorm / RoPE / Softmax / Q 采样内部强制 `float32` 累加防溢出）；CPU 使用 `float32`。
     - 4 层 RoPE Transformer 批量前向，通过 `attn_mask`（causal + key padding mask）一次算出 `[B, D]`，按 `last_pos = seq_lens - 1` 取出每局上下文 `ctx [B, D]`。
     - 通过 `seg_ids` 广播 `ctx[seg_ids]` 与 `hand_mlp(flat_feats)` 拼接，一次性通过 `q_head` 得到 `flat_q [total_U]`。
     - 在 GPU 上执行按 `(kind, rank, size)` 语义去重后的 Top-3 Boltzmann 采样，仅回传 `chosen_idx [B]`。

---

### 3.6 进程内无锁多线程 `VectorizedEnvPool`（`env_pool.hpp/.cpp`, `bindings.cpp`）

#### 1) 生命周期与并发架构
- 单个 `VectorizedEnvPool` 实例在 Python 主进程中持有：
  - `num_envs` 个 `EnvSlot`（**严格同步模式下 `num_envs = min(256, games_per_update)`**，不盲目开 512 导致半数空槽；仅当 `games_per_update >= 512`、异步双缓冲或大考场时启用 512 桌），每桌持 1 个 `FastTable` + 对应 `EpisodeSpec` + 独立录制轨迹临时区。
  - `num_threads` 个常驻 C++ 工作线程（Colab L4 默认 `min(cpu_count - 1, 10)`，本地 Windows 默认 `min(cpu_count - 2, 8)`），线程执行环境推演与编码时**完全不碰 Python 对象、完全释放 GIL**。
  - 预分配的 **Model-Bucketed Staging Buffers**：按 `model_slot_id`（`0=v4_current, 1=v4_hco_avg, 2=v4_hco_winner, 3..6=pfsp_0..3, 7=fabledan`）维护就绪队列。

#### 2) 单桌推演状态机（全在 C++ 线程内完成）

```text
收到 (env_id, chosen_idx, logp):
  1. 若上一步为录制位，写入 (chosen_idx, logp) 到该桌录制轨迹
  2. table.step(chosen_idx)
  3. while (!table.done):
       seat = table.current_seat
       policy = spec.seat_policies[seat]
       n = table.legal_actions.size
       if (n == 1):
           // N==1 硬短路！零 GPU / 零 Python 往返
           if (is_recorded(seat)):
               就地编码 state/hist/act(N=1)/full/belief 写入该桌轨迹，chosen=0, logp=0.0
           table.step(0)
           continue
       else:
           // N > 1: 就地编码到槽位暂存区，把 env_id 推入对应 model_slot_id 就绪队列并退出循环等待推理
           encode_for_inference(table, policy)
           enqueue_ready(policy.slot_id, env_id)
           return
  4. // table.done == true:
     回填该桌所有录制轨迹的终局奖励 reward_norm[seat] 与 done=true
     原子追加该局轨迹到全局 RolloutStorage（以及 summary 统计）
     若任务队列仍有待跑 EpisodeSpec，立即原地 reset 下一局并跳回步骤 3；否则标记 env 空闲
```

#### 3) pybind11 暴露接口契约（`bindings.cpp`）

> **ABI 硬红线（严禁依赖 `libtorch`）**：`bindings.cpp` **只能 `#include <pybind11/pybind11.h>` 与 `<pybind11/numpy.h>`**，通过 `pinned_tensor.numpy()` 的零拷贝 NumPy C-ABI 视图传递指针，并在入口强校验 `c_style`（C 连续）、`ndim`、`shape`、`dtype`。**严禁 `#include <torch/extension.h>` 或链接 `libtorch`**，彻底杜绝 Windows MinGW GCC（Itanium ABI）与 MSVC 预编译 PyTorch（MSVC C++ ABI）冲突！

```python
# 1. 单步/调试/对拍接口（P1 交付，全部通过 pybind11::array_t 零拷贝传参）
actions_meta, cards_flat, card_offsets = cpp.generate_canonical_actions(
    hand_54_u8, level_idx, is_free_lead, trick_kind, trick_rank, trick_size
)
cpp.encode_public_state_into(table_handle, seat, state_out_506, hist_out_24x35)
cpp.encode_actions_into(table_handle, seat, actions_out_Nx271)
cpp.encode_full_state_into(table_handle, seat, partner_mode, state_506, full_out_598)
cpp.encode_belief_into(table_handle, seat, dist_3x16, mask_16, bombs_6)

# 2. 向量化环境池接口（P2 交付，通过 pinned_tensor.numpy() 零拷贝写 PyTorch Pinned Tensor）
pool = cpp.VectorizedEnvPool(num_envs=256, num_threads=8, max_actions_per_batch=65536)
pool.start_episodes(episode_specs_struct_array)  # 一次性提交 256 局任务

# 每次收集达到动态阈值或全活跃桌均就绪的模型桶，直接写入预分配 Pinned Tensor
# 零空等 / 防尾批与 PFSP 4 槽饥饿调度规则：
#   C++ 内部维护原子计数 `in_flight_envs`（正在线程内步进/编码的桌数）与 `slot_active_games[slot_id]`（未完局中挂载该槽的并发局数）
#   注意占空比：在 2v2 对局中每个 PFSP 槽仅占 2/4 席，平均并发等待桌数约为 `slot_active_games[s] * 0.5`（而非 0.75，0.75 会拖慢自博弈局！）
#   满足以下任一条件即立刻 Flush（0 us 额外等待），绝不空等 max_wait_us：
#     1) 某槽等待数 >= min(min_batch, max(1, int(slot_active_games[slot_id] * 0.50)))  -> 按真实 2/4 席占空比触发，防 PFSP 4 槽拖尾！
#     2) in_flight_envs == 0 且所有槽合计等待桌数 > 0  -> 所有活跃桌已全部停在推理队列，继续等绝不会有新请求，立刻取当前最大非空桶（或整轮依次 flush）！
#     3) 任一非空槽队首等待时长 >= max_wait_us（按每桶独立超时，防止冷门槽被高频 `v4_current` 持续饿死）
# 容量防写爆护栏（严格防越界 + 零截断）：
#   打包每桌前强校验 `batch_actions + env.n_actions <= pinned_actions.shape[0]`（且 `<= max_actions_per_batch`）；
#   若已装入 >=1 桌且下一桌会超容，则本批立即停止打包（剩余桌留待下一批）；
#   若首桌单独即超过当前 buffer 容量（仅可能出现在人为小容量单测），返回 `overflow_required_n > 0` 信号由 Python 扩容临时 Pinned Tensor 后重试，绝不越界写内存、绝不截断动作！
# 重要并发安全护栏（消除 Pinned Memory H2D DMA 数据竞争）：
#   Python 侧发起 tensor.to(device, non_blocking=True) 后，严禁在 GPU DMA 拷贝完成前把同一套 pinned_* 传回 C++ 覆写！
#   必须采用 Ping-Pong 双套 Pinned Buffer（buf[0], buf[1]）+ 每套绑定一个 torch.cuda.Event：
#     - 本轮向 buf[cur] 写入前先执行 h2d_done_event[cur].synchronize()（等待上一轮对 buf[cur] 的 H2D 拷贝完成，GPU 推理仍在并行）
#     - H2D 拷贝提交后立刻在当前 CUDA stream 上执行 h2d_done_event[cur].record()，然后 cur ^= 1 切到另一套 Buffer
h2d_done_event[cur].synchronize()
req = pool.poll_next_bucket(
    pinned_state[cur].numpy(), pinned_hist[cur].numpy(), pinned_actions[cur].numpy(), pinned_offsets[cur].numpy(),
    pinned_fable_tokens[cur].numpy(), pinned_fable_lens[cur].numpy(), pinned_fable_feats[cur].numpy(), pinned_fable_offsets[cur].numpy(),
    min_batch=64, max_wait_us=300,
)
# ... non_blocking=True H2D copy -> h2d_done_event[cur].record() -> cur ^= 1 -> GPU 推理与采样 ...
pool.submit_actions(req.env_ids, chosen_idx_i32_cpu, logp_f32_cpu)

# 256 局全部结束后，零拷贝导出连续 NumPy 视图直接构建 CSRRolloutBuffer
packed_arrays, summaries = pool.drain_completed_rollout()
```

---

### 3.7 PyTorch 大脑侧极致化（P0 + P3 + P4）

1. **进程内批量 GPU 推理引擎（`DanKS_v4/rl/gpu_batch_runner.py`）**：
   - 持有全部 `deploy_only=True` 的 `v4` 模型槽 + 1 个 `BatchedTorchFableModel`，通过统一 `select_amp_dtype(device)` 自动适配 **`bfloat16`（`cc >= 8.0`，L4 / A100 / 3050 Ti）** 或 **`float16`（`7.0 <= cc < 8.0`，Colab T4 `sm_75`）**，严禁硬编码 `bfloat16`。
   - **审慎使用 `torch.compile`（实测驱动，不盲信且严禁未分桶 CUDA Graphs）**：
     - **严禁**对未分桶变长 CSR + 7 模型槽直接开 `mode="reduce-overhead"`（CUDAGraphTrees 会因 `total_N` 变化频繁重捕获抖动或显存暴涨）。
     - P3 首先消除 `network.py` / `csr_ops.py` 内的 Dynamo graph break（例如 `output_size=int(total_n)`、`int(state_vec.shape[0])`，用 `TORCH_LOGS=graph_breaks` 验零断裂），再在 L4 上实测对比 **Eager** vs **`torch.compile(mode="default", dynamic=True)`**（因为 2.38M 模型含 cuDNN `nn.GRU`，`mode="default"` 不一定总快于 Eager，按实测择优开关）。
     - 若 L4 实测 Rollout 推理仍受限于小模型 CPU kernel launch 延迟，再在推理热路径启用「**4–6 档固定分桶 Padding**（如 `(B, total_N)` 贴齐离散档位，多余行填 dummy segment 并在采样时屏蔽）+ **显式 `torch.cuda.CUDAGraph`**」，直接消除 ~40 次/batch 的小算子发射开销。
   - 推理后**直接在 GPU 上采样**（默认使用原生 PyTorch GPU `segment_sample` 在 `float32` 下完成 log_softmax 与采样；仅在启用可选 P3-Opt Triton 核时切换 Triton 采样），仅把 `[B]` 的 `int32` 动作索引和 `float32` `logp` 拷回 CPU（每 batch 仅 ~1 KB，告别全量 `flat_logits` 回拷）。
   - 权重热更新：PPO 更新完后**同进程原地 `dst.copy_(src)`**，耗时 `< 0.2 ms`（零 SHM 打包/解包）。

2. **Triton 融合 CSR 算子（`DanKS_v4/rl/csr_ops.py` —— 降级为 P3-Opt，Profiler 实测门控）**：
   - **默认不作为 P3 必选项**：原生 PyTorch `csr_ops.py`（CUDA `index_add` + `scatter_reduce(amax)` + 向量化 log_softmax）已具备精确的并列最大值梯度均分与跨 L4/T4 稳定性；手写 `segment_max` Triton 自定义反向核存在隐蔽梯度 Bug 与 `sm_75` 兼容风险。
   - **启用门控**：仅当 P0/P3 落地后通过 `torch.profiler` 实测原生 PyTorch `csr_ops` 占 L4 GPU 训练+推理总耗时 **`> 15%`** 时，才立项开发并开启以下 3 个 fp32 规约融合内核：
     - `triton_segment_reduce_mean_max(x, offsets)`（单次读 `x` 产出 `pool_mean` / `pool_max`，含精确并列最大值平分梯度反向核）；
     - `triton_segment_log_softmax_entropy(logits, offsets)`（2-pass 稳健算出 `log_probs / entropy / norm_entropy`，严格处理 `N==1` 输出 `0.0`）；
     - `triton_segment_sample_mixed_temp(logits, offsets, temps, rng_seed)`（GPU 寄存器内完成温度缩放 + Philox Gumbel-Max 采样）。
   - CPU、未达门控或设置 `DANKS_V4_DISABLE_TRITON=1` 时默认走原生 PyTorch 实现。

3. **PPO 训练与网络消除同步停顿（`network.py` & `ppo_trainer.py`）**：
   - `PrivilegedOracleCritic.forward`（`network.py:729-742`）：将每步触发 2 次 CUDA 同步的 `.any().item()` 范围检查改为 `if self.debug_checks:`（训练默认 `False`，单元测试显式开启 `True`）。
   - **Buffer 一次性常驻 GPU 显存（消除 4-epoch 重复 PCIe 传输 `1.52 GB`）**：单批 256 局 `CSRRolloutBuffer` 仅约 `~380 MB`（占 L4 24 GB 显存的 1.6%）。当前 `iter_action_budget_minibatches` 每 epoch 都在 CPU 切片并重复 H2D 拷贝（4 epoch 合计 `1.52 GB`）。改为当 GPU 可用显存充裕（如 `>= 10 GB`）时，在 `update()` 入口一次性把整批 Buffer 搬上 GPU，4 个 epoch 直接在显存内切片（低显存卡自动回退原 CPU 流式切片）。
   - **`ref_model` 前向预计算缓存（强制 `float32`，白捡 75% `ref_model` 加速）**：当前 `ppo_trainer.py:1755` 在 4 个 PPO epoch 内对同一批冻结的 `ref_model` 重复做 4 次完整前向（含 24 步 GRU）。改为在每次 `update()` 入口（紧随 `OracleCritic` 回填）**一次性在 `float32` 下计算并缓存 `ref_log_probs`**（256 局 `270k` tokens 存 `float32` 仅占 **`~1.08 MB`** / L4 24 GB 的 0.0045%）。**严禁压成 `float16/bf16`**（会引入 `~1e-2` 截断噪声，破坏 Wave 5 锁死的 `z == z_ref => KL < 1e-7` 零偏置硬契约！），并在单元测试中强制保留 `z == z_ref => KL < 1e-7` 断言。
   - 优化器：CUDA 设备上默认对 `actor_optimizer` / `v_pub_optimizer` / `critic_optimizer` 启用 `torch.optim.AdamW(..., fused=True)`；训练前向按 `select_amp_dtype(device)`（`torch.cuda.is_bf16_supported(including_emulation=False)` 或 `cc >= (8, 0)`）选择 `bfloat16` 或 T4 `float16 + GradScaler`，并实测对比 `torch.compile(..., mode="default", dynamic=True)` 与 Eager 择优启用。
   - Minibatch 放大：Colab L4 预设下将 `max_action_tokens` 从 `16,384` 提升至 `32,768`（可配 `65,536`）、`max_steps_per_minibatch` 从 `512` 提升至 `1,024`，减少小 kernel launch 次数。
   - **严格保留每 Minibatch 步前非有限检查原子性（含 T4 FP16 `GradScaler` 语义区分）**：
     - **严禁**把非有限检查推迟到 epoch 末尾（一旦 minibatch 1 出现 `NaN` 进入 `optimizer.step()`，权重与 AdamW 一/二阶动量会被永久污染，破坏三层保护契约！）。
     - 正确做法：消除原 `ppo_trainer.py` 单 minibatch 18+ 次分散 `.item()` 停顿（日志标量先在 GPU 累加），仅在 `optimizer.step()` 前执行极简同步：
       - **BF16 / FP32（无 `GradScaler`）**：将 Layer 2（outputs/losses）与 Layer 3（grad_norms）合并为 **1 个 GPU 标量 `all_finite`**，在 `opt.step()` 前执行 **1 次** `if not bool(all_finite.item()): _abort_non_finite(...)`；
       - **T4 FP16（启用 `GradScaler`）**：Layer 2（outputs/losses 有限）必须与 Layer 3（`GradScaler` unscaled grad 溢出）**分开判定**，避免正常的 FP16 动态缩放溢出被误判为 Watchdog `halt`（由 `GradScaler` 正常跳过该步并下调 scale，仅连续超限或 Layer 2 非有限才触发 `_abort_non_finite`）。

4. **Tier-1 在线考场与 Phase 2 数据提取同步接入**：
   - `eval_arena.py::run_tier1_online_eval`：直接复用训练进程已有的 `VectorizedEnvPool` + `gpu_batch_runner`（仅换入镜像 `EpisodeSpec` 列表）。**严禁硬编码温度 `1.0`**，必须严格读取配置中的 `0.0`（评估座位）与 `hco_avg_temperature`（Wave 5 Rev 2 锁定为 `0.70`，与训练一致），确保新旧后端考场统计口径 100% 可比；240 局考场 `< 3 秒` 完赛。
   - `bc_dataset.py::extract_csr_shards`：使用 C++ 多线程批量回放函数一次把 `tencent_room_train.jsonl` / `kscb_clean.jsonl.gz` 转为 CSR 二进制 shard，仍保留 `canonical_miss_count == 0` 硬断言。

5. **P4 可选极致项**：
   - **1-step 双缓冲异步流水线**：`RolloutCollector` 维护双 `RolloutStorage`（A/B）与后台 C++ 采集驱动线程，GPU 执行第 `t` 批 PPO 反向传播的同时，C++ 线程池预备第 `t+1` 批前段环境步进（注意：严格同步 On-Policy 默认开启，`--async-rollout` 作为可选加速开关，需在日志显式记录 `policy_lag=1`）。
   - **纯 C++ 线上部署（`versions/v4/deploy_cpp/`）**：导出 `DanKSv4Net(deploy_only=True)` 为动态 `N` ONNX 模型（支持 FP32 与静态/动态 INT8 校准），与 `libguandan_v4` 链接成零 Python 独立 C++ 推理库/二进制，支持 ONNX Runtime / OpenVINO CPU 后端。

---

### 3.8 跨平台零 CMake 硬依赖构建与 Colab L4 打包方案（已适配本机实测环境）

> **本机 Windows 实测工具链**：已检测到 `C:\mingw11.2.0\bin\g++.exe`（MinGW-W64 `x86_64-ucrt-posix-seh` **GCC 11.2.0**，UCRT ABI 与 CPython 3.12 完全兼容）、`C:\mingw11.2.0\bin\ninja.exe`、`.venv_cuda` 内置 `pybind11 3.1.0`；未安装 Visual Studio / `cl` / `cmake`。

#### `versions/v4/native/build_native.py`（主构建入口，零 CMake 依赖，纯 `pybind11/numpy.h` 无 `libtorch`）
- **编译产物目录硬守卫（保护 `tests/test_repository.py` 与源码树洁净）**：
  - `build_native.py` 生成的**全部二进制产物（`.pyd` / `.so` / `.exe` / `.o` / `.a`）必须统一输出至仓库根目录 `<repo_root>/build/native_v4/`**（天然命中 `tests/test_repository.py` 的 `IGNORED_DIRECTORIES = {"build", ...}` 与 `.gitignore`），**严禁写入 `versions/v4/` 源码树**！
  - `DanKS_v4/core/native_bridge.py` 按优先级加载：`DANKS_V4_NATIVE_DIR` 环境变量 → `<repo_root>/build/native_v4/`（仅当以 wheel 安装进 `site-packages` 时才查同目录）。
- **编译与自包含链接配置（已在本机 `g++ 11.2.0` + `objdump -p` 实测验证）**：
  - **Windows 本机（MinGW-W64 UCRT `g++ 11.2.0`）**：
    - 编译：`-O3 -march=native -std=c++20 -fno-math-errno -DNDEBUG -I<py_inc> -I<pybind11_inc>`
    - **自包含 `.pyd` 链接（防 Python 3.12 `ImportError: DLL load failed`）**：实测仅写 `-Wl,-Bstatic -lwinpthread -Wl,-Bdynamic` 仍会动态导入 `libwinpthread-1.dll`；必须使用已验证的完整归档链接参数：
      `-shared -static-libgcc -static-libstdc++ -L<py_libs> -lpython312 -Wl,-Bstatic,--whole-archive -lwinpthread -Wl,--no-whole-archive,-Bdynamic -o <repo_root>/build/native_v4/_danks_v4_cpp.cp312-win_amd64.pyd`
      （`objdump -p` 实测仅依赖 `KERNEL32.dll` + Windows UCRT `api-ms-win-crt-*.dll`，零 MinGW DLL 依赖）。
    - C++ 原生测试二进制（`test_move_gen_edges.exe`、`test_env_pool_stress.exe`）：输出至 `build/native_v4/` 并加 **`-static`** 完全静态链接。
    - `build_native.py --verify` 必须在**清空 MinGW `PATH` 项的干净子进程**中执行 `import _danks_v4_cpp` 验证加载成功！
  - **Linux / Colab L4（`g++` / `clang++`）**：
    - 编译：`-O3 -march=native -std=c++20 -fPIC -flto -fno-math-errno -DNDEBUG`；链接 `-shared -flto -o <repo_root>/build/native_v4/_danks_v4_cpp.cpython-312-x86_64-linux-gnu.so`（8–12 秒完成）。
    - 支持 `--sanitize asan|tsan --run-cpp-tests` 直接编译并运行 Linux ASan/UBSan/TSan 测试二进制（输出到 `build/native_v4_asan/`、`build/native_v4_tsan/`）。
  - **Windows MSVC（若其他机器有 `cl.exe`）**：自动回退 `cl /O2 /Oi /Ot /GL /arch:AVX2 /std:c++20 /EHsc /DNDEBUG`。
- **GCC 11.2 可移植 C++20 语法约束**：严禁使用 GCC 13 才支持的特性（如 `<format>`、`std::print`），严格限定在 GCC 11.2 / Clang / MSVC 全支持的 C++20 子集（`<bit>` `std::popcount`、`<=>`、`<cstdint>`、`<array>`、`<vector>`、`<atomic>`、`<thread>`、`<algorithm>`、`<cstring>`、`<stdexcept>`、`<cstdio>`）。
- `CMakeLists.txt` 仍同步保留为可选辅助构建文件（供 IDE / 外部 CI 使用），不作为强依赖。

#### Colab L4 打包与自动编译
1. `versions/v4/colab/build_colab_l4_bundle.py` & `versions/v4/tests/test_colab_bundle.py`：
   - 新增打包规则：收集 `versions/v4/native/**` 中后缀属于 `{".hpp", ".h", ".cpp", ".txt", ".py"}` 的纯文本源码文件；同步更新 `test_colab_bundle.py` 断言 native 源码已纳入清单且 `.so/.pyd/.exe/.o` 仍被严格拦截。
   - 继续在 `FORBIDDEN_ENTRY_PATTERNS` 禁止 `.so` / `.pyd` / `.exe` / `.o` / `.obj` / `build/` 混入 zip。
2. `versions/v4/colab/generate_notebooks.py`：
   - 解压 zip 后自动运行 `python versions/v4/native/build_native.py --cache-dir /content/drive/MyDrive/danks_v4/native_cache`（产物落盘 `/content/work/build/native_v4/` 并可导出 `DANKS_V4_NATIVE_DIR`）：
     - 根据 `(native 源码 SHA-256, Python minor 版本, CPU arch)` 计算缓存键；
     - 命中缓存直接复制 `.so`（`< 0.5 秒`），未命中则并行 `g++` 现场编译（约 `8–12 秒`）并写回缓存。

---

## 四、六层金字塔测试与验收方案

所有测试遵循**“先 100% 数值等价，再并发压力，最后才看性能与 RL 收敛”**的铁律。

### L0：Schema 同步与仓库卫生测试（每次提交必跑）
- **文件**：`versions/v4/tests/test_native_schema_sync.py` + 既有 `tests/test_repository.py`
- **测试内容**：
  1. 运行 `generate_cpp_schema.py --check`，断言仓库内 `schema_constants.hpp` 与 `DanKS_v4/core/schema.py` **逐字节一致**（零漂移）。
  2. 导入 `native_bridge`，断言 C++ 内嵌 `SCHEMA_SHA256 == schema.SCHEMA_SHA256`。
  3. 验证 `DANKS_V4_DISABLE_CPP=1` 环境变量能强制回退纯 Python 路径且全部测试照常通过。
  4. 运行 `pytest tests/test_repository.py versions/v4/tests/test_colab_bundle.py`，确保 `versions/v4/` 源码树零 `.pyd/.so/.exe/.o` 二进制污染（所有编译产物均在 `build/native_v4/`）、无禁词、Colab zip 清单校验通过，且在剥离 MinGW `PATH` 的子进程中可干净 `import _danks_v4_cpp`。

### L1：C++ 原生边界单测与内存/并发 Sanitizer 检查
- **文件**：`versions/v4/native/tests_cpp/test_move_gen_edges.cpp`、`test_env_pool_stress.cpp`
- **手工构造 50+ 高危规则边界用例**：
  1. **双红桃癞子组合**：0/1/2 张 `H{level}` 分别作为纯癞子对、纯癞子三张、4/5/6/7/8/9/10 张炸弹、顺子补缺、同花顺补缺、钢板补缺、三连对补缺；
  2. **序列高点规范化**：`A-2-3-4-5`（高点 `5`）vs `2-3-4-5-6`（高点 `6`）vs `T-J-Q-K-A`（高点 `A`）；`4,5,6,7 + H{level}` 规范为高点 `8`；
  3. **顺子与同花顺排斥**：全同花 4 张 + 1 癞子只能出 `StraightFlush`，绝不能重复出现在 `Straight` 中；
  4. **三带二边界**：三张 + 2 小王 / 2 大王（合法）、三张 + 1 小王 + 1 大王（非法）、两普通对 + 1 癞子（按 `LEVEL_RANK_STRENGTH` 取大点做三张主点，特别测试级牌对 + A 对 + 癞子）；
  5. **王炸与炸弹序**：`FourKings > 8炸 > 7炸 > 6炸 > StraightFlush > 5炸 > 4炸` 全两两组合矩阵；
  6. **接风与结算**：3 种双下/单下/小胜结算、头游出完后队友接风（连续 2 PASS 与 3 PASS 边界）、108 张守恒。
- **Sanitizer 构建命令（Linux / Colab / WSL 必跑，统一走零 CMake `build_native.py`）**：
  ```bash
  # 内存越界 / 泄漏 / 未定义行为检测（输出至 build/native_v4_asan/）
  python versions/v4/native/build_native.py --sanitize asan --run-cpp-tests

  # 多线程 EnvPool 数据竞争检测（输出至 build/native_v4_tsan/）
  python versions/v4/native/build_native.py --sanitize tsan --run-cpp-tests --stress-games 5000 --stress-threads 8
  ```
- **通过标准**：所有断言通过，ASan / UBSan / TSan 报告 **0 error / 0 warning / 0 leak**。

### L2：Python Golden Oracle 100% 等价对拍测试（核心验收门控）
- **文件**：`versions/v4/tests/test_native_parity.py`
- **4 项强制对拍**：
  1. **真实牌谱全量对拍**（`tencent_room_train.jsonl` 前 200 局 + `tencent_room_val.jsonl` 全量 + `canary_9_cases.json`）：
     - 每一步将手牌与桌面状态分别送入 Python（`Moves` + `deduplicate_legal_actions`）和 C++（`generate_canonical_actions`）：
       - 断言 `len(cpp_actions) == len(py_actions)`；
       - 断言每一索引 `i` 的 `(kind, rank, cards)` **完全逐项相等**（连输出顺序都 100% 一致！）。
     - 每一步比对 5 组特征张量（`state_vec [506]`、`history [24,35]`、`action_mat [N,271]`、`full_state [598]`、`belief_dist/mask/bombs`）：
       - 断言 `np.max(np.abs(cpp - py)) < 1e-5` 且无 `NaN/Inf`。
  2. **全 13 级牌随机 Fuzz 对拍（13,000 局 ≈ 160 万步）**：
     - 对 `level ∈ {'2','3',...,'A'}` 各运行 1,000 局镜像随机对局（同 seed 同动作序列驱动 Python `V4GuandanEnv` 与 C++ `FastTable`）：
       - 每步比对 `current_seat`、`legal_actions` 全列表、每 10 步抽查全特征矩阵；
       - 每局结束比对 `finish_order`、`ranks_by_seat`、`winner_team`、`bean_mult`、`reward_norm` **100% 一致**。
  3. **FableDan 编码对拍（500 随机局面 + 极端领出局面）**：
     - 比对 C++ `fabledan_encoder` 与 `external/fabledan/encode.py`：
       - `tokens` 列表 **逐元素 100% 相等**；
       - 80 维动作特征矩阵 `max_abs_diff < 1e-6`。
  4. **Batched GPU FableDan 模型对拍（覆盖 BF16 与 T4 FP16）**：
     - 在 200 真实局面下比对 `BatchedTorchFableModel` vs `_FastTorchFableModel`：
       - FP32 下 `q_values` `max_abs_diff < 1e-4`；
       - BF16 / FP16 下 `argmax` 动作一致率 `>= 99.5%`，平均绝对 Q 差 `< 5e-3`，零 `NaN/Inf`；
     - 额外运行 500 局镜像自测验证 `BatchedTorchFableModel(canonical)` vs 原 `V4FableDanAgent(raw)` 胜率无统计偏差（`p > 0.05`，覆盖 Q 值并列花色 tie-break 细微差异）。

### L3（P3-Opt 按需）：Triton CSR 算子前向与反向（Autograd）对拍测试
- **文件**：`versions/v4/tests/test_triton_csr_ops.py`
- **测试用例**：
  - 覆盖 6 类压力形状：`N == 1` 全段、混合极端段长 `[1, 2, 2353, 1, 15, 819]`、超大 batch `B = 512`、空 batch `B = 0`、极端 logits（`±80.0` 防上溢/下溢）、刻意构造的并列最大值（验证梯度均分语义）。
- **断言标准**：
  - 前向 `segment_mean / segment_max / segment_log_softmax / segment_entropy / segment_norm_entropy` 与原 `csr_ops.py`：FP32 `atol=1e-5`，**FP16（T4 `sm_75`）`atol=5e-3`（且 `±80` 极端 logits 零溢出）**，BF16 `atol=1e-2`；
  - 对 `loss = (out * random_weight).sum(); loss.backward()` 的输入 `x.grad` 与原 PyTorch 实现：FP32 `atol=1e-4`，**FP16 `atol=1e-2`**，BF16 `atol=2e-2`；
  - `segment_sample_mixed_temp`：验证 `temperature=0` 精确等于 `segment_argmax`，`temperature>0` 在 100,000 次蒙特卡洛采样下经验频率与 `softmax(logits/T)` 的 TV 距离 `< 0.01`，且 `N==1` 严格返回 `idx=0, logp=0.0`。

### L4：EnvPool 并发稳定性、确定性与零泄漏测试
- **文件**：`versions/v4/tests/test_native_envpool.py`
- **测试内容**：
  1. **100,000 局高并发压力测试**（`num_envs=256, num_threads=8`，混合 wild / self-play / fabledan 策略，每 1,000 局热更新一次权重）：
     - 断言全程无死锁、无异常、108 张牌守恒 100% 通过、0 个 `N==1` 请求进入推理队列；
     - 记录每 10k 局进程 RSS 内存，后半程 50k 局 RSS 增长 `< 32 MB`（无内存泄漏）。
  2. **确定性与镜像对称性测试**：
     - 同一 seed 跑两次 greedy 评估，结果 `finish_order` 与 `bean_mult` 100% 复现；
     - `seat_shift=0` 与 `seat_shift=1` 的起手牌严格按顺时针移位 1 席，且互换策略后胜负完全对称。
  3. **Buffer 统计口径与离线提取逐样本对拍**：
     - 比对 `cpp_envpool` 产出的 `CSRRolloutBuffer` 与原 `RolloutCollector` 的 `decision_mask`、`partner_mode`、`opponent_bucket`、`wild_traj_ratio`、GAE `advantages / returns` 分布完全一致；
     - **`extract_csr_shards` 逐样本对拍**：同一份真实牌谱经 C++ vs 原 Python `bc_dataset.py` 提取，断言 `state_feats`、`history`、`flat_actions`、`offsets`、`target_idx`、`belief_dist/mask/bombs` 逐样本 `max_abs_diff < 1e-5` 且 `canonical_miss_count == 0`。
  4. **容量满载边界与异常析构安全退出测试**：
     - **`max_actions_per_batch` 满载截断测试**：人为将 `max_actions_per_batch` 调小（如 `4096` 或 `500`）压测多桌大领出，验证多桌超容时安全拆批、单桌超容时触发无损 `overflow_required_n` 扩容重试，零越界写内存、零动作截断；
     - **异常析构安全退出测试**：在 `pool` 运行中途主动抛出 Python 异常、未 `drain` 即触发 `__exit__` / `del pool` / GC，验证 C++ 析构正确发送停止信号并 `join` 全部工作线程，无死锁、无 `std::terminate`、无悬空指针崩溃。

### L5：端到端 RL 收敛回归与性能基准门控
- **文件**：`versions/v4/tests/test_native_e2e_rl.py` + `versions/v4/DanKS_v4/bench/bench_native_v4.py`
- **1) 采样精度、Tier-1 考场与短程 RL 回归**：
  - **原生 PyTorch GPU 采样 `logp` 精确对拍**：与原 CPU `_sample_group_mixed_temperatures` 在相同 `logits / offsets / temperature` 下逐项比对 `logp`（`max_abs_diff < 1e-6`）及 `temperature=0` 精确同索引；
  - **Tier-1 考场 240 局新旧后端对拍**：
    - 同精度同设备（FP32 CPU `cpp_envpool` vs 原 Python 后端，全席 `temp=0.0`、`v4` 对阵）：240 局**逐局胜负与豆数 100% 一致**（仅在极端 `|logit_1 - logit_2| < 1e-5` 浮点并列处记录告警，不误判）；
    - GPU BF16/FP16 新后端 vs 原 CPU FP32 后端（含 `hco_avg_temperature=0.70` 与 FableDan）：240 局镜像配对统计等价（`win_rate` / `bean_ev` 95% Paired Bootstrap CI 覆盖 0 差异，`p > 0.05`；**不做跨 BF16/FP32 的逐局硬相等断言**，避免低精度舍入翻转临界 `argmax` 导致假失败）。
  - **短程 RL 同源收敛回归**：使用相同初始 BC 权重与配置，分别用旧 `shm_gpu` 与新 `cpp_envpool` 跑 10–20 个 updates，校验所有 Watchdog 门控指标正常（无 NaN/Inf、`is_finite=True`、`norm_entropy ∈ [0.15, 0.85]`、`oracle_ev_pre` 单调上升曲线吻合、`ref_kl` 与 `clip_frac` 量级一致）。
- **2) 性能基准硬门控（`bench_native_v4.py`）**：
  - **Gate 1（单核前处理）**：100 真实腾讯局（8,172 回合）`moves+dedup+encode` 均值 `< 0.06 ms`，领出 P99 `< 0.40 ms`，极端 27 张 `< 1.20 ms`。
  - **Gate 2（EnvPool 吞吐）**：8 核无 NN 纯推演 `>= 150,000 steps/s`。
  - **Gate 3（Colab L4 端到端 RL）**：`phase25_l4_50k` 配置（含 20% FableDan + `ref_model` + OracleCritic + 4-epoch PPO）严格同步稳态吞吐 **`>= 100,000 games/hr`**（预期区间 `120,000 ~ 200,000 GPH`；开启可选 1-step 异步双缓冲预期 `160,000 ~ 260,000 GPH`），GPU 利用率 `> 80%`；同时验证在 T4 (`sm_75`, `float16 + GradScaler`) 上无精度报错与误触发 Watchdog `halt`。
  - **Gate 4（Tier-1 在线考场）**：240 局镜像考场耗时 `< 3.0 s`。
  - **Gate 5（P4 线上部署，如启用）**：纯 C++ + ORT/OpenVINO 单核均值 `< 0.70 ms`、领出 P99 `< 4.0 ms`；2,000 局镜像对战原 PyTorch FP32 模型，95% Paired Bootstrap CI 包含 `0.50`（胜率无显著衰减）。

---

## 五、定制执行路线：零浪费直达完整 C++ 方案（P0 → P4）

既然目标已明确锁定为**完整 C++20 方案（L4 跑 500k 局 2.5–4.2 小时，1M 局 5–8 小时）**，执行路线专门裁掉了会被淘汰的过渡代码（**彻底跳过改造旧 16 进程 `SHMInferenceServer` 批量协议**），确保**每一阶段写下的每一行代码都在最终架构中 100% 永久保留**。

### 5.1 路线总览（总计约 3–4 周，分 4 个必选阶段 + 1 个可选冲刺阶段）

| 阶段 | 工期 | 核心产出 | 完成后立即拿到的结果 |
| --- | :---: | --- | --- |
| **P0：PyTorch 大脑侧地基**（100% 永久复用） | **1–1.5 天** | `select_amp_dtype` + PPO Buffer 显存常驻 + `float32` `ref_log_probs` 缓存 + `fused` AdamW + 去 `.item()` 同步 & 步前单次 `all_finite` + `fabledan_gpu.py` + Tier-1 `hco_avg_temperature` 对齐 | PPO 更新立刻快 2×–3×，为后续 C++ EnvPool 提前扫清全部 GPU/精度/FableDan 瓶颈，**0 行废弃代码** |
| **P1：C++20 核心单步引擎** | **6–8 天** | `generate_cpp_schema.py` + `card_repr`（128-bit `CanonKey` / 60-bit `tiebreak` / `ActionList` 溢出兜底）+ `move_gen` + `fast_table` + `feature_encoder` + 本机 MinGW UCRT `build_native.py` | 13,000 局全级牌 + 200 真实牌谱 **100% 逐项等价对拍**；单核前处理 `1.01 ms → < 0.06 ms` |
| **P2：C++20 进程内多线程 EnvPool** | **4–5 天** | `fabledan_encoder` + `rollout_storage` + `env_pool`（256 桌并发、自动吃掉 `N==1`、50% 占空比防 PFSP 饥饿、Ping-Pong 双套 Pinned Buffer）+ 接入 Phase 2 提特征 | 8 核纯环境 **`>= 150,000 steps/s`**；10 万局压测 0 死锁/0 泄漏；Phase 2 提特征快 **15×–30×** |
| **P3：全链路合龙 + Colab L4 一键包** | **5–7 天** | `gpu_batch_runner.py`（Ping-Pong `cuda.Event` + 原生 GPU 采样 + `torch.compile` 实测择优）+ `backend="cpp_envpool"` + Tier-1 考场复用 + Colab 源码包 10 秒自动编译缓存 | **Colab L4 严格同步 120k–200k GPH（500k 局 2.5–4.2 小时，Gate 3 硬线 ≥ 100k）**；Tier-1 240 局 **`< 3 s`**；L4/T4 双卡全仓测试通过 |
| **P4（按需选配）：极限冲刺 & 线上部署** | **3–5 天** | ① `--async-rollout` 1-step 双缓冲异步流水线；② `deploy_cpp/` 纯 C++ + ORT/OpenVINO（FP32/INT8） | ① 500k 局压到 **2–3 小时**（160k–260k GPH）；② 线上单核推理 **`< 0.7 ms`**、P99 **`< 4 ms`** |

---

### 阶段 P0（1–1.5 天）：PyTorch 大脑侧地基（零过渡代码）
- **开发任务**：
  1. 新增统一精度工具 `select_amp_dtype(device)`（`cc >= 8.0` 用 `bfloat16`，T4 `sm_75` 用 `float16 + GradScaler`，CPU 用 `float32`）。
  2. 升级 `ppo_trainer.py` & `network.py`：
     - 256 局 Buffer（~380 MB）在可用显存 `>= 10 GB` 时一次性常驻 GPU（省 1.52 GB PCIe 拷贝）；
     - `ref_log_probs` 每 update 入口一次性 **`float32` 预计算缓存**（单测强制验证 `z == z_ref => KL < 1e-7`）；
     - `AdamW(fused=True)` + 去掉 `PrivilegedOracleCritic.forward` 热路径 `.any().item()` 同步 + 合并步前单次原子 `all_finite` 检查（区分 T4 `GradScaler` Layer 2 / Layer 3）；
     - L4 预设 `max_action_tokens=32768`, `max_steps_per_minibatch=1024`。
  3. 实现 `DanKS_v4/model/fabledan_gpu.py`（Batched GPU FableDan 4 层 RoPE Transformer，支持 BF16/FP16 自适应，完成 L2 数值对拍）。
  4. 核查并锁定 `eval_arena.py` 严格使用配置中的 `hco_avg_temperature`（不硬编码 `1.0`）。
- **P0 必补 4 项自动化单测（新增 `versions/v4/tests/test_p0_gpu_foundation.py`）**：
  1. `select_amp_dtype` + T4 FP16 `GradScaler` 原子性单测：注入 Layer 2 `loss=NaN` 必触发 `_abort_non_finite` 且 0 权重/动量污染；注入 Layer 3 `GradScaler` 溢出必正常跳过并下调 scale、不误触发 Watchdog `halt`；
  2. GPU 常驻 Buffer 等价单测：同 seed 下 `gpu_resident=True` 与原 CPU 流式切片产出的 minibatch、loss、更新后权重 `max_abs_diff < 1e-5`（含低显存回退分支）；
  3. `float32` `ref_log_probs` 预计算缓存等价与零偏置单测：对比原 4-epoch 现算 `max_abs_diff < 1e-6`，且硬断言 **`z == z_ref => ref_kl < 1e-7`**；
  4. `BatchedTorchFableModel` 对拍与 `eval_arena` 温度透传单测：FP32 `< 1e-4`、BF16/FP16 Top-1 `>= 99.5%` 零 NaN，以及校验 `run_tier1_online_eval` 严格透传 `hco_avg_temperature=0.70`。
- **验收命令**：
  ```powershell
  $env:PYTHONPATH = 'd:\project\DanKS\versions\v4;d:\project\DanKS'
  pytest versions\v4\tests\test_p0_gpu_foundation.py versions\v4\tests\test_phase1_model.py versions\v4\tests\test_phase1_ppo_trainer.py versions\v4\tests\test_phase25_rl_pipeline.py -v
  ```

### 阶段 P1（6–8 天）：C++20 核心单步引擎 + 100% 黄金对拍
- **开发任务**：
  1. 实现 `generate_cpp_schema.py` → 自动生成 `schema_constants.hpp`（含 67-token `ASCII_TOKEN_RANK[2][54]` 与 SHA-256 指纹）。
  2. 实现 `card_repr.hpp`（128-bit `CanonKey`、60-bit `tiebreak`、常驻预 `reserve(4096)` 连续 `ActionList`）、`move_gen.hpp/.cpp`（位运算规则 + 窗口级同花保护融合去重 + 排序线性去重）、`fast_table.hpp/.cpp`（`history_len < 512` 守卫 + 超步数抛异常对齐 `env_v4.py`）、`feature_encoder.hpp/.cpp`。
  3. 实现纯 `pybind11/numpy.h`（严禁 `libtorch`）的 `bindings.cpp` 单步接口、`build_native.py`（输出统一至 `build/native_v4/`、Windows MinGW `--whole-archive -lwinpthread` 自包含链接与无 MinGW PATH 验证）、`native_bridge.py`（优先从 `DANKS_V4_NATIVE_DIR` / `build/native_v4/` 加载，自动校验 Schema SHA-256 与 `DANKS_V4_DISABLE_CPP=1` 回退）。
  4. 编写并跑通 L0 + L1（50+ 边界 C++ 单测，含 8–10 张炸弹防溢出 & 大规模合成动作集测试）+ L2（200 局真实腾讯牌谱 + 13 级牌 13,000 局 ≈ 160 万步 **100% 逐项等价对拍**）。
- **验收命令**：
  ```powershell
  $env:PYTHONPATH = 'd:\project\DanKS\versions\v4;d:\project\DanKS'
  python versions\v4\native\generate_cpp_schema.py --check
  python versions\v4\native\build_native.py --verify --run-cpp-tests
  pytest versions\v4\tests\test_native_schema_sync.py versions\v4\tests\test_native_parity.py tests\test_repository.py -v
  ```

### 阶段 P2（4–5 天）：进程内多线程 EnvPool + FableDan C++ 编码 + Phase 2 提速
- **开发任务**：
  1. 实现 `fabledan_encoder.hpp/.cpp`（48-vocab token + 80-dim 唯一特征去重）、`rollout_storage.hpp/.cpp`、`env_pool.hpp/.cpp`（严格同步下 `num_envs = min(256, games_per_update)`、释放 GIL、内置 `N==1` 短路、`in_flight_envs == 0` 零空等 Flush + 50% 占空比防 PFSP 4 槽饥饿 + 桶级超时 + `batch_actions + env.n_actions <= max_actions_per_batch` 防写爆护栏）。
  2. 扩展 `bindings.cpp`（纯 `pybind11/numpy.h`）暴露 `VectorizedEnvPool` 零拷贝 Ping-Pong 双套 Pinned Tensor 接口与异常安全析构。
  3. 接入 `bc_dataset.py::extract_csr_shards` 多线程离线提取。
  4. 编写并跑通 L1（Linux `build_native.py --sanitize tsan` 0 race）+ L2（FableDan C++ 编码对拍 + 500 局镜像强度校验）+ L4（`test_native_envpool.py`：8 核 `>= 150k steps/s`、10 万局压测、`extract_csr_shards` 逐样本对拍、`max_actions_per_batch` 满载拆批/扩容、异常析构安全退出）。
- **验收命令**：
  ```powershell
  pytest versions\v4\tests\test_native_envpool.py versions\v4\tests\test_phase2_supervised.py -v
  python versions\v4\DanKS_v4\bench\bench_native_v4.py --part envpool
  ```

### 阶段 P3（5–7 天）：进程内 GPU 推理合龙 + EnvPool 接入 PPO/Tier-1 + Colab 一键包
- **开发任务**：
  1. 实现 `gpu_batch_runner.py`（Ping-Pong Pinned Buffer + `torch.cuda.Event` 同步、复用 P0 的 `fabledan_gpu.py` 与 `select_amp_dtype`、原生 PyTorch GPU 采样、原地 `< 0.2 ms` 权重热更；清理 Dynamo graph breaks 后实测对比 `torch.compile(mode="default", dynamic=True)` 与 Eager 择优开关）。
  2. 在 `rollout_collector.py` 新增 `backend="cpp_envpool"`（保留旧后端作回退与对照），升级 `eval_arena.py` Tier-1 考场与 `train_rl_v4.py` 预设。
  3. 更新 `build_colab_l4_bundle.py`、`test_colab_bundle.py` 与 `generate_notebooks.py`，重建并校验 Colab zip，在 Colab L4（及 T4 冒烟）跑完跨平台联调与全量 50k 验证。
  4. 跑通 L5（含原生 GPU 采样 `logp < 1e-6`、Tier-1 240 局 FP32 逐局对拍 & GPU BF16/FP16 镜像统计等价、Gate 3 `>= 100,000 GPH`、T4 `float16 + GradScaler`、三层非有限原子性与 `z == z_ref => KL < 1e-7`）+ 全仓库回归测试。
- **P3-Opt（Profiler 门控可选项，不阻塞 P3 交付）**：
  - 仅当 P3 落地后 `torch.profiler` 实测原生 PyTorch `csr_ops` 占 L4 GPU 总耗时 **`> 15%`** 时，才开发 `csr_ops.py` 3 个自定义 Triton 融合内核并跑通 L3；
  - 仅当 Rollout GPU 发射延迟成为主要占比时，才在推理热路径加「4–6 档固定分桶 Padding + 显式 `CUDAGraph`」。
- **验收命令**：
  ```powershell
  pytest versions\v4\tests\test_native_e2e_rl.py -v
  pytest tests\ versions\v4\tests\ -v
  python versions\v4\colab\build_colab_l4_bundle.py --verify
  ```

### 阶段 P4（3–5 天，按需选配）：1-step 异步双缓冲 & 线上纯 C++ 部署
- **开发任务**：
  1. `RolloutCollector` 增加 `--async-rollout` 双缓冲开关，在 Colab L4 上对比同步 vs 1-step 异步的吞吐（冲 `160k–260k GPH` / 500k 局 2–3 小时）与 50k 局胜率曲线。
  2. 新增 `versions/v4/deploy_cpp/`，导出动态 `N` ONNX 模型并集成 ONNX Runtime / OpenVINO（FP32 + INT8），完成单核 `< 0.7 ms` 延迟压测与 2,000 局镜像强度验收。

---

## 六、上线与回滚安全策略

1. **三层开关随时回退**：
   - 环境变量 `DANKS_V4_DISABLE_CPP=1`：全局禁用 C++ 扩展，100% 回到纯 Python 路径。
   - 训练参数 `--backend cpp_envpool | shm_gpu | cpu_workers`：无需改代码即可回退旧多进程采集。
   - Triton 开关 `DANKS_V4_DISABLE_TRITON=1`：遇到驱动/编译器异常时瞬间退回原生 PyTorch CSR 算子。
2. **长期回归护栏**：在 CI 与 Colab Notebook 启动验收 Cell 中，每次训练前自动跑 50 局快速 C++ vs Python 抽样对拍（耗时 `< 0.5 秒`），确保线上跑的每一轮 500k–1M 局强化学习绝对建立在 100% 正确的规则与特征之上。
