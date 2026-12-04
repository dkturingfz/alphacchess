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
- 搜索树内的重复判定（皮卡鱼 `ply > i` 分支）尚未实现，属于 `xq-search` 阶段的工作。
