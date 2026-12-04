# Lc0 源码审计：中国象棋引擎（做法 B）的设计参考

- 审计对象：LeelaChessZero/lc0，commit `fd41ee6b`（2026-11-23）
- 审计目的：确定做法 B（Rust 从零实现、架构参照 Lc0）中，哪些设计可以直接借鉴，哪些必须针对中国象棋重新设计。
- 许可边界：Lc0 采用 GPL-3。本项目**只借鉴算法和参数数值，不复制代码**。Rust 实现按算法描述独立编写。

## 1. 结论摘要

| 模块 | 结论 | 理由 |
|---|---|---|
| PUCT 选点公式、cpuct 增长、FPU reduction | **直接借鉴**（数值作为初始值，之后按象棋重新调参） | 这部分与棋种无关，Lc0 积累了多年调参 |
| 批量收集、碰撞（collision）处理、乱序评估 | **借鉴思想**，实现时先做简化版 | 这是 GPU 吞吐的关键；完整版很复杂 |
| NN 缓存（memcache，以局面哈希为键） | **直接借鉴** | 与棋种无关 |
| WDL 价值头、moves-left 头（MLH） | **借鉴** | 象棋和棋率高，WDL 尤其重要 |
| 注意力策略头（Q·K 得到 from×to 的 logits） | **借鉴，而且非常契合** | 象棋 90×90 = 8100，正好等于 v1 动作编码 `v1_8100_from_to` |
| 训练数据记录格式（V6TrainingData） | **借鉴字段设计**，格式自定 | root/best/played 的 q、d、m 等字段很有用 |
| **重复局面在搜索树内的处理** | **不能照搬，必须重新设计** | Lc0 把二次重复当成和棋终局；象棋长将、长捉判负，照搬会让引擎学会"长将求和" |
| 残局库（Syzygy）、易位、吃过路兵、50 回合规则 | 不用 | 国际象棋专有 |
| 输入编码（112 平面）、1858 策略映射 | 不用，按象棋重新设计 | 国际象棋专有 |
| DAG 搜索（`dag_classic`，转置合并） | **暂不采用** | 象棋重复判定依赖路径，转置合并后节点价值不再唯一；先用经典树 |

## 2. 可以直接借鉴的部分（附 Lc0 默认值）

来源：`src/search/classic/params.cc`、`src/search/classic/search.cc`。

### 2.1 PUCT 与 cpuct

```
cpuct(N) = cpuct_init + cpuct_factor * log((N + cpuct_base) / cpuct_base)
score(child) = Q(child) + cpuct(N_parent) * P(child) * sqrt(max(N_children_visits, 1)) / (1 + N_started(child))
```

- 默认值：`cpuct_init = 1.745`、`cpuct_base = 38739`、`cpuct_factor = 3.894`（根节点与非根节点相同）。
- `N_started` 包含正在评估中的访问（in-flight，即虚拟损失），这是并行批量搜索不重复选同一条路径的基础。

### 2.2 FPU（未访问子节点的初始 Q）

```
fpu = -Q(parent) - fpu_value * sqrt(visited_policy_mass)
```

- 默认：`fpu_strategy = reduction`，`fpu_value = 0.330`；根节点 `fpu_value = 1.0`。
- 含义：已访问子节点的先验质量越高，未访问子节点的初始估值压得越低。

### 2.3 批量与碰撞

- 每次收集一个 minibatch 的叶节点，一起送 GPU 推理。
- 碰撞（多个选点路径落到同一个待评估叶子）的上限：`max_collision_events = 917`、`max_collision_visits = 80000`，后者随访问数缩放。
- 默认开启 `out_of_order_eval`：命中缓存或终局的叶子不必等整个批次返回，立即回传结果。
- **我们的简化起步方案**：单搜索线程 + 固定批大小 + 虚拟损失 + 碰撞即放弃该路径。性能剖析确认瓶颈后再补全。

### 2.4 其他可借鉴的参数和机制

- 温度、温度截止步数：自对弈和数据生成时使用，对局时为 0。
- Draw score、contempt、WDL 校准：可以作为后期"风险偏好"类风格旋钮的实现基础。
- MLH 参数（`moves_left_max_effect = 0.0345` 等）：用剩余步数打破平局，例如优势时缩短对局。

### 2.5 推理后端接口

- `BackendAttributes` 包含 `has_wdl`、`has_mlh`、建议批大小、最大批大小。
- `EvalResult` 返回 `q, d, m, p[]`。
- Rust 实现中定义同构的 trait，由 `ort`（ONNX Runtime，CUDA / TensorRT 执行提供者）实现。

### 2.6 训练数据字段（参考 `V6TrainingData`）

值得保留的字段：

- 策略目标（搜索访问分布）；
- `root_q/d/m`（根节点搜索估值）、`best_q/d/m`（最佳着法估值）、`played_q/d/m`（实际走的着法估值）；
- `result_q/d`（对局结果）、`plies_left`（MLH 目标）；
- `orig_q/d/m`（原网络估值，用于价值修复）。

我们额外需要：数据来源（皮卡鱼标注或自对弈）、皮卡鱼搜索深度或节点数、`rules_version`，以及 AGENTS.md 规定的四个版本字段。

## 3. 必须针对中国象棋重新设计的部分

### 3.1 重复局面（最关键）

- Lc0 的做法（`search.cc` 约 1948–1960 行）：局面出现重复即视为和棋终局，并开启 `TwoFoldDraws` 选项（二次重复就判和）。
- 象棋规则：长将判负、长捉判负，其余重复才判和。如果照搬 Lc0，搜索会把"长将"估成和棋：劣势方会主动长将，训练数据里的长将局面也会被错误地标注为和棋。
- **方案**：搜索树里使用与皮卡鱼 `rule_judge` 同语义的判定，而这套逻辑已在本仓库 rules v2 中移植并经过交叉验证（见第 4 节）：
  - 根节点之后的二次重复，就做长将、长捉判定，参照皮卡鱼的 `ply > i` 分支；
  - 包含根节点之前历史的局面，三次重复才判定。
- 后果：节点价值依赖到达路径，所以**不采用 DAG 转置合并**；NN 缓存只缓存网络输出，不缓存终局判定结果。

### 3.2 棋盘与走法生成

- Lc0 的 `src/chess/` 基于 64 位位棋盘，国际象棋专有。
- Rust 实现：90 格棋盘，可以用 mailbox，或者 128 位位棋盘（`u128`）。
- 正确性：与皮卡鱼做 perft 对照，并以本仓库 Python 规则引擎作为参考实现。

### 3.3 输入编码

- Lc0：112 个平面 = 8 步历史 × 13 个平面，加 8 个辅助平面。
- 中国象棋需要新版本的 `observation_encoding_version`，建议：
  - N 步历史 × 14 种棋子平面；
  - 重复计数平面；
  - 辅助平面：行棋方、rule60 计数（归一化）、双方的 check10 计数。
- v1 的 15 平面编码保持不变；新编码使用新的版本号。

### 3.4 策略头

- Lc0 的注意力策略头为 64×64 的 Q·K，再经 `attention_policy_map` 映射到 1858 个着法。
- 中国象棋：90×90 的 Q·K 直接得到 8100 个 logits，正好对应 `v1_8100_from_to`，**不需要映射表**。动作编码可以保持 v1 不变。

## 4. 规则 v2 的移植与验证（本次同步完成）

- 实现：`alphacchess/rules_v2.py`，移植自皮卡鱼的 `rule_judge`、`detect_chases`、`chased`、`chase_legal`、`update_blockers`，以及 `do_move` 中的 rule60 / check10 计数。语义与皮卡鱼在根节点（`ply == 0`）调用 `rule_judge` 时一致。
- 新规则版本：`rules_version = v2_pikafish_compat`，现为默认；`v1_python_rules` 仍可通过 `XiangqiGame(rules_version=...)` 选用。
- 交叉验证：`scripts/crosscheck_rules_vs_pikafish.py`，结果见本文档末尾的"验证记录"。

## 5. 做法 B 的 Rust 模块划分（建议）

| crate | 内容 | 参照 |
|---|---|---|
| `xq-core` | 棋盘、走法生成、走子与撤销、Zobrist 哈希、规则判定（rules v2 的 Rust 版）、perft、PyO3 绑定 | 皮卡鱼规则、本仓库 Python 参考实现 |
| `xq-nn` | 编码器（v2 输入）、`ort` 后端、批处理、NN 缓存 | Lc0 的 backend、memcache |
| `xq-search` | 经典 MCTS 树、PUCT / FPU / cpuct、虚拟损失、批量收集、象棋重复判定、时间管理 | Lc0 的 classic search |
| `xq-uci` | UCI 协议、对局入口 | Lc0 engine_loop |
| （Python）`training/` | 皮卡鱼标注数据、蒸馏训练、ONNX 导出、自对弈强化 | Lc0 的 V6 数据字段 |

## 验证记录（2026-12-04）

参照引擎：皮卡鱼 commit `9a3bab4f`（2026-12-02），使用官方网络，本地编译。

| 运行 | 内容 | 结果 |
|---|---|---|
| `--seed 1 --positions 300 --perft2-every 25 --cycles 300 --prefer-check 0.8` | 300 个随机局面的合法着法集合（其中 12 个做 perft(2)）；300 个循环共 1769 步的判定 | **0 不一致**。判定分布：重复和 168、长将 18、rule60 和 12；有 1 例"我方未判定、引擎给出 cp 0"，无法区分是真实估值为 0 还是规则差异，记为存疑 |
| `--seed 2 --cycles 200 --prefer-check 0.1 --prefer-chase 0.9` | 偏向长捉的 200 个循环，共 1369 步 | **0 不一致**。重复和 132、长捉 16、长将 3、rule60 和 19 |
| 手工用例（`tests/test_rules_v2.py`） | 长将、普通重复、长捉 | 与皮卡鱼一致 |

未覆盖的部分：

- 子力不足判和：只有单元测试，随机局面很少出现这类残局，没有用引擎验证；
- check10（rule60 计数中连续将军超过 10 次的特殊处理）：按源码逐行移植，没有构造专门的验证用例。
