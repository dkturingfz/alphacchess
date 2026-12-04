# xq-core v0.1 验证记录（2026-12-04）

对照对象：

- Python 参照实现：`XiangqiState` + `rules_v2`（规则版本 `v2_pikafish_compat`），已经与皮卡鱼做过交叉验证，见 `docs/lc0_audit.md`。
- 皮卡鱼：commit `9a3bab4f`，本地编译。

## 验收标准与结果

| # | 验收标准（见 `rust/README.md`） | 结果 |
|---|---|---|
| 1 | 初始局面 perft 与皮卡鱼一致，直到深度 5 | 通过：perft(5) = 133,312,995（Rust 与皮卡鱼相同） |
| 2 | 随机局面 perft(3) 与皮卡鱼一致 | 通过：60 个随机局面，0 不一致 |
| 3 | 每一步之后，合法着法列表（含顺序）、FEN、rule60 计数、是否终局、终局原因、胜负结果都与 Python 参照实现一致 | 通过：见下表，0 不一致 |
| 4 | Python 绑定测试 | 通过：`tests/test_xq_core_bindings.py` 共 7 项 |

逐步对照（`scripts/crosscheck_rust_core.py`）：

| 运行 | 内容 | 对照步数 | 不一致 |
|---|---|---|---|
| `--seed 3 --games 150 --max-plies 300 --cycles 300 --prefer-check 0.5 --prefer-chase 0.6 --perft-positions 60 --perft-depth 3` | 150 局随机对局，加 300 个重复循环 | 40,438 + 1,874 | 0 |
| `--seed 4 --games 0 --cycles 250 --prefer-check 0.1 --prefer-chase 0.95` | 偏向长捉的循环 | 1,691 | 0 |
| `--seed 5 --games 0 --cycles 200 --prefer-check 0.2 --prefer-chase 0.9`（对长将、长捉结果过采样） | 偏向长将、长捉的循环 | 1,403 | 0 |

三次运行中，循环最终判定结果累计：长将 19、长捉 18、重复判和 516、rule60 判和 47。

其他检查：

- Rust 测试（`make rust-test`）：perft(1..4)、三个手工规则用例、rule60、子力不足判和、撤销着法、FEN 往返，全部通过。
- Python 全量测试：76 项通过，1 项跳过（需设置 `PIKAFISH_PATH` 才运行的引擎测试）。

## 性能基线（本容器 4 核，仅作量级参考）

- 合法着法生成：Python 参照实现 1.14 ms/局面，Rust 0.004 ms/局面，约 **287 倍**。
- perft：约 3,500 万到 3,700 万节点/秒，单线程。perft(5) 在 Rust 中耗时 3.6 秒，皮卡鱼 1.2 秒（皮卡鱼用位棋盘，并在叶节点批量计数）。

目前用的是简单的 mailbox 棋盘，每次判断着法合法都要做"试走 + 检查是否被将军"。在搜索性能剖析确认这里是瓶颈之前，不做优化（AGENTS 第 7 条）。

## 未覆盖的部分

- 子力不足判和：只有单元测试，没有在随机对局中大量出现。
- check10 规则：Rust 与 Python 的移植一致；但 Python 参照本身对这条规则也没有专门的引擎验证。
- 搜索树内的重复判定（皮卡鱼 `ply > i` 分支）已在 `xq-search` v0.1 中实现，见下节；但这一分支目前只有单元测试，还没有和皮卡鱼的搜索结果做过对照。

## xq-search v0.1：单线程 MCTS + 随机网络端到端（2026-12-04）

整条链路：`xq-core` 局面 → `v1_15planes` 编码 → `xq-nn` 随机 MLP（批量评估）→ `xq-search` PUCT MCTS（树内规则判定）→ 自对弈 → JSONL 棋谱（带版本元数据）。

| # | 验收标准 | 结果 |
|---|---|---|
| 1 | 能找到一步杀；任意 minibatch 大小下根节点访问计数精确（包括收集批次时遇到终局叶子） | 通过（`finds_mate_in_one`、`visit_accounting_is_exact`、`visit_budget_exact_with_terminals_and_batches`） |
| 2 | 树内长将按皮卡鱼语义判定：整个循环在树内时第 2 次出现即判将方负；跨过根节点的 2 次重复不算终局 | 通过（`xq-core` 的 `two_fold_judged_only_inside_search_tree` 测试逐 ply 验证 ply ≤ 4 不判、ply ≥ 5 判长将负；`xq-search` 的 `in_tree_perpetual_check_is_judged`、`root_two_fold_is_not_terminal`） |
| 3 | 随机网络自对弈能下到终局；棋谱用 Python 参照实现重放，终局判定一致 | 通过：20 局，2,543 ply，每一步局面、着法合法性、访问数总和、最终原因和胜负与参照实现全部一致（重复判和 11 局，无着可走 9 局） |
| 4 | `observation_tensor` 与 Python 参照实现一致 | 通过：`tests/test_xq_core_bindings.py::test_observation_tensor_matches_python_reference` |

20 局自对弈中，搜索树内遇到的终局叶子：无着可走 632 次，重复判和 496 次。随机网络的棋里没有出现长将、长捉，这部分由上面的定向测试覆盖。

Python 全量测试：77 项通过，1 项跳过（需要 `PIKAFISH_PATH`）。

### 性能基线（本容器，单线程，仅作量级参考）

| 评估器 | playouts/秒 | 说明 |
|---|---|---|
| `uniform`（不算网络） | 约 209,000 | 只有搜索本身的开销：选择、每个叶子都从根局面克隆并重走着法、树内规则判定、扩展 |
| `random_mlp(hidden=32)` | 约 9,500 | 时间主要花在 CPU 上的 MLP（8100×32 的策略层） |

真实网络放到 GPU 上之后，瓶颈会在网络推理，单线程搜索开销暂时不是问题。多线程、树复用、Dirichlet 噪声、WDL/MLH 头等，要等性能剖析之后再做（AGENTS 第 7 条）。

## xq-uci v0.1：与皮卡鱼对局（2026-12-04）

- `xq-uci`：UCI 引擎前端，着法和 FEN 格式与皮卡鱼一致。搜索跑在工作线程里，搜索期间也能响应 `stop` 和 `isready`。
- `scripts/match_uci.py` + `alphacchess/uci_match.py`：两个 UCI 引擎对局，由我们的规则核心当裁判，规则为 `v2_pikafish_compat`。

| # | 验收标准 | 结果 |
|---|---|---|
| 1 | UCI 握手；`position` 支持 `startpos`、`fen` 和 `moves`；`go` 支持 `nodes`、`movetime`、`infinite`，以及 `stop`；返回合法着法；能找到一步杀；终局局面返回 `bestmove (none)` | 通过（`cargo test -p xq-uci`，4 项） |
| 2 | 能和皮卡鱼完整对局；非法着法判负；裁判判"无着可走"的终局，皮卡鱼在该局面也给不出着法 | 通过（`tests/test_uci_match.py`，5 项） |

开发用对局（不是里程碑 benchmark）：xq-uci 用随机网络，每步 800 次模拟；皮卡鱼 `depth 1`。10 个随机开局，每个开局双方各执红黑一次，共 20 局。结果是 1 胜 0 和 19 负，这在预期之中，因为网络还没训练。

- 19 局输在被将死，对局长度 9 到 70 步（ply）。每局终局局面皮卡鱼的 `bestmove` 都是 `(none)`。
- 唯一一胜是皮卡鱼长将判负，Python 参照实现给出同样结论。皮卡鱼自己在 depth 10 时把它在那一步走的着法评为 `mate -1`，会避开；depth 1 时看不到第 3 次重复。也就是说，裁判结论与皮卡鱼自身的规则一致，这一胜只是因为皮卡鱼搜索太浅。

用的皮卡鱼版本：`Pikafish dev-20261202-9a3bab4f`，Threads 1，Hash 16。

## xq-nn v0.2：ONNX Runtime 后端（2026-12-04）

- `OnnxEvaluator`（cargo feature `onnx`，`ort` 2.0.0-rc.15）：ONNX Runtime 的共享库在运行时加载，支持 CPU、CUDA、TensorRT（FP16 或 FP32）三种后端。超过批大小的输入会分块送入。
- 模型约定见 `docs/nn_model_contract.md`。加载模型时检查其中的编码版本，不一致就拒绝加载。
- `xq-uci` 用 `--features onnx` 编译后可以加载 ONNX 模型；自对弈示例也加了 `--evaluator onnx`。

| # | 验收标准 | 结果 |
|---|---|---|
| 1 | Rust（编码 + ort）的输出与 Python onnxruntime（参照编码）一致：12 个局面，批大小 5（会触发分块），`wdl` 和 `value` 两种输出头 | 通过：policy 最大误差 < 1e-4，估值误差 < 1e-5（ONNX Runtime 1.29，CPU） |
| 2 | 元数据中编码版本不一致的模型被拒绝 | 通过 |
| 3 | 搜索能跑在 ONNX 评估器上；xq-uci 在 CPU 后端出着合法；请求 CUDA 但运行时不支持时明确报错，不会退回 CPU | 通过 |

尚未验证：CUDA 和 TensorRT 后端都没有在真实 GPU 上跑过（本容器没有 GPU，并且按你的要求暂不在本机测试）。
