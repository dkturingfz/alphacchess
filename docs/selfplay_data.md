# 自我对弈数据（`selfplay_v1`）

自我对弈方案的第一阶段 S0（`docs/selfplay_plan.md`）。主链路的一部分，不依赖皮卡鱼。

- 对局由 Rust 程序 `xq-selfplay`（`rust/xq-selfplay`）下。
- 分片和 manifest 由 `scripts/gen_selfplay_data.py` 写。
- 格式定义和校验在 `alphacchess/selfplay_data.py`。

## 生成

编译：

```bash
make xq-selfplay
```

等价于 `cd rust && cargo build --release -p xq-selfplay --features onnx`。

生成（第四轮蒸馏模型、CUDA）：

```bash
python scripts/gen_selfplay_data.py --out data/selfplay/run1 --games 1000 --seed 1 \
    --weights runs/distill_v4_pooled_20x256/train/xq_20x256_1c279dfad80b_s300000.onnx --backend cuda
```

ONNX Runtime 库从 `--ort-lib` 或 `ORT_DYLIB_PATH` 取，和 xq-uci 一样，GPU 要用 onnxruntime-gpu 的库。

中断后原样加 `--resume` 重跑。要求配置、种子和网络都和原来一致；已下完的对局保留，缺的对局补下。

不需要显卡的冒烟测试（CPU 随机网络）：

```bash
make selfplay-data-smoke
```

## 怎么下棋

一个进程同时下 `--parallel` 盘，每盘有自己的搜索树：

1. 每一轮，每盘棋的搜索收集至多 `game_minibatch` 个叶子；
2. 所有叶子凑成一批送进网络，超过 `--nn-batch` 时分块；
3. 结果交还各自的搜索树。

全程单线程，所以结果可以复现。每盘棋只取决于它的编号、种子，以及网络对它自己局面的输出，和同批里有哪些别的对局无关。用 CPU 随机网络时逐位一致，有测试保证；GPU 上不同批次的浮点结果可能有极小差异。

每一步：

- **模拟次数随机化**（KataGo 的 playout cap randomization）：
  - 以概率 `full_prob` 做完整搜索：`visits` 次模拟，根节点加 Dirichlet 噪声。这个局面记为训练样本。
  - 否则做快速搜索：`fast_visits` 次模拟，不加噪声，不记录。
- **选着**：前 `temp_plies` 个半回合按访问数的 `1/temp` 次方抽样，之后走访问最多的着法。
- **搜索树复用**：走完一步后保留所选着法的子树，已有的访问数计入下一步的预算。
  - 子树里缓存的重复局面终局结论会作废，下次访问时重新判定。原因是根节点前移后，原本在树内闭合的循环可能变成跨过根节点，需要多出现一次才算数。
  - 结论只会消失，不会凭空出现。有测试覆盖。
- **对局规则**：不认输；走到 `max_plies` 判和，原因记为 `max_plies`；终局由 `xq-core` 判定，规则是 `v2_pikafish_compat`。

### 生成参数（`SelfplayConfig`，其哈希写入 manifest）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `visits` | 800 | 完整搜索的模拟次数 |
| `fast_visits` | 160 | 快速搜索的模拟次数 |
| `full_prob` | 0.25 | 一步用完整搜索的概率 |
| `noise_alpha` / `noise_eps` | 0.3 / 0.25 | 根节点 Dirichlet 噪声，只加在完整搜索上 |
| `temp` / `temp_plies` | 1.0 / 20 | 开局抽样温度和抽样步数 |
| `max_plies` | 300 | 到达即判和 |
| `tree_reuse` | 1 | 复用搜索树 |
| `game_minibatch` | 8 | 每盘棋每轮收集的叶子数 |

搜索的其他参数（cpuct、FPU、策略温度）用 Lc0 的默认值，记录在 manifest 的 `engine.config` 里。

`--parallel`（同时下几盘）、`--nn-batch`（网络批大小上限）、后端和库路径只影响速度，不算数据语义。

## 文件格式

```
<out>/manifest.json             版本元数据、生成配置及其哈希、网络身份（ONNX 文件 sha256）、种子、
                                局数、局面数、终局原因统计、引擎头信息、分片列表
<out>/positions-NNNNN.jsonl.gz  完整搜索的局面；第一行是 {"_header": {...}}
<out>/games-NNNNN.jsonl.gz      完整对局；第一行同上
```

每局先写局面、后写对局记录，两者带同一个 `run_token`。没有对局记录的局面（进程在两者之间被杀）应当忽略，这局在续跑时会重下。

### 局面记录

| 字段 | 含义 |
|---|---|
| `game_id`, `ply` | 所在对局，以及该局面之前已经走了几步 |
| `fen` | `<棋盘> <走子方> - - <rule60> <回合数>` |
| `stm`, `rule60`, `in_check`, `legal_count` | 走子方、rule60 计数、是否被将军、合法着法数 |
| `rep_count`, `window_has_repeat` | 和蒸馏数据相同：当前局面在上次吃子以来的窗口里之前出现过的次数；窗口里是否有任何重复 |
| `root_visits` | 根节点访问数，包含复用的部分 |
| `children` | 被访问过的着法：`[action, visits, q, prior]`。`q` 是走子方视角的平均值，`prior` 是加了噪声后的先验 |
| `root_q` | 搜索后的根节点估值（走子方视角，−1 到 1） |
| `orig_q` | 网络对根节点的原始估值（走子方视角） |
| `best`, `played` | 访问最多的着法，以及实际走的着法（ICCS）；抽样阶段两者可能不同 |
| `result_red`, `game_reason`, `game_plies` | 这局的结果（红方视角 +1 / 0 / −1）、终局原因、总步数 |

### 对局记录

`game_id`、`seed`（这局的随机种子）、`start_fen`、`moves`（ICCS 着法列表）、`full`（每步是否完整搜索，字符串 `1`/`0`）、`result_red`、`reason`、`plies`、`positions`、`nn_evals`、`elapsed_s`。

训练目标（策略取访问分布，价值混合对局结果和 `root_q`）在读取时计算，属于 S2。

## 测试（`tests/test_selfplay_data.py`，CPU 随机网络）

- 记录符合 `selfplay_v1`；每个局面里访问过的着法和实际走的着法都合法。
- 用 Python 参考规则重放每一局，终局原因和结果一致。
- 结果可复现，而且和同时下几盘无关：`--parallel 6` 和 `--parallel 1` 结果相同。
- 先下 3 局再 `--resume` 到 6 局，结果和一次下完 6 局完全相同。
- 配置或种子不同时拒绝续跑。

Rust 端（`rust/xq-search/tests/search.rs`）：

- 复用搜索树后访问计数准确；
- 树内缓存的长将判决在根节点前移后会被重新判定（故意去掉修复时，这个测试会失败）；
- 加噪声后先验仍然是概率分布。

另外做过一次较大的核对：随机网络 120 局、13149 个局面，没有非法着法。重放核对 120 局的终局判定，和 Python 参考实现全部一致，终局原因包括将死、重复判和、子力不足。

## 实测吞吐（RTX 5070 Ti，第四轮 20x256 网络，CUDA FP32，默认生成参数）

| `--parallel` / `game_minibatch` / `--nn-batch` | 步/秒 | 推理/秒 | 平均批大小 | GPU 占用 |
|---|---|---|---|---|
| 128 / 8 / 2048 | 25 | 5740 | 约 1000 | — |
| 128 / 8 / 256 | 23 | 5930 | 约 1000（分块 256） | 87% |
| **64 / 4 / 256** | **27** | 5830 | 253 | 87% |
| 256 / 4 / 256 | 20 | 5900 | 约 1000（分块 256） | 89% |

- 最好的一档约 **27 步/秒，相当于每小时约 9.7 万步**。其中四分之一是完整搜索，即每小时约 2.4 万个训练局面。
- 作为对比，原来每局一个 xq-uci 进程、每步 800 次模拟，只有 4.8 步/秒。
- 显卡已经接近跑满，每秒约 5900 次推理。这比 Python 里单独测的纯推理上限（批 256 时约 9600 次/秒）低，原因留给 S1 分析。
- 离方案里的目标（约 80 步/秒、2.5 万次推理/秒）还差约 3 倍，接下来靠 S1 解决：性能剖析、FP16 / TensorRT、NN 缓存。
