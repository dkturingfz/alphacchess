# 一键流程：皮卡鱼蒸馏数据 → 训练 → 对皮卡鱼评测（`scripts/pipeline.py`）

一条命令依次跑完五个阶段：

| 阶段 | 做什么 | 产物（都在 `<root>/<配置名>/` 下） |
|---|---|---|
| preflight | 检查 PyTorch、CUDA、bf16、onnx、onnxruntime、xq_core、皮卡鱼、ONNX Runtime 库、xq-uci（没有就用 cargo 编译）；用一个测试模型试跑评测后端；测皮卡鱼标注速度，估算生成耗时、数据大小和磁盘空间 | `preflight.json` |
| generate | `gen_distill_data.py` 生成蒸馏数据（docs/distill_data.md） | `data/` |
| train | `train_distill.py` 训练，结束时导出 ONNX（docs/train_distill.md） | `train/` |
| eval | `match_uci.py` 让 xq-uci 加载模型，对配置里的每档皮卡鱼各下一组对局 | `eval/` |
| report | 汇总数据、训练指标和对局结果 | `report.json`、`report.md` |

全过程的输出都写进 `pipeline.log`。

## 配置

配置文件放在 `configs/` 下，纳入版本管理，只写语义，不写本机路径：

- `configs/pipeline_smoke.json`：冒烟测试。40 局、`4x32` 网络、300 步、CPU 评测、2 对局对 depth 1。本容器上约 40 秒跑完。
- `configs/pipeline_distill_v1.json`：第一轮正式训练。
  - 15 万局，标注预算 `nodes 20000`，MultiPV 8；约 2300 万个局面，按实测每局面约 100 字节算，gzip 后约 2.3 GB。
  - `10x128` 网络，10 万步，批大小 1024。
  - 评测：每步 800 次模拟，TensorRT 后端，对 depth 1、3、5 和 `nodes 20000` 各 50 对（100 局，交换先后手）。

- `configs/pipeline_distill_v2.json`：第二轮的数据，seed 2，设置同 v1（在另一台机器上生成）。
- `configs/pipeline_distill_data_s3.json`：备用数据，seed 3，只跑生成阶段。
- `configs/pipeline_distill_v2_pooled.json`：第二轮训练。用 v1 和 v2 两批数据合起来（30 万局，约 5100 万个局面）训练 `15x192` 网络 15 万步，然后评测。

### 用其他运行的数据训练（`data_from`）

配置里不写 `generate`，改写 `"data_from": ["运行名1", "运行名2", ...]`，训练就读取这些运行的 `data/`（都在同一个 `--root` 下）。生成阶段自动跳过。训练前会检查：

- 每批数据都已生成完（manifest 为 `complete`，局数等于请求的局数），分片齐全；
- 各批的生成设置相同（`generation_config_hash` 一致），否则不能混用；
- 各批的随机种子不同，否则对局完全重复。

报告里会列出每批数据的局数、种子和生成它的机器。

运行目录和配置一一对应：目录里保存了配置的哈希，换了配置内容却沿用同一个 `name` 时，脚本会拒绝运行，避免两版数据混在一起。要改参数，就复制一份配置并改 `name`。

本机路径从命令行或环境变量传入：

| 参数 | 环境变量 | 说明 |
|---|---|---|
| `--pikafish` | `PIKAFISH_PATH` | 皮卡鱼可执行文件（老师兼对手） |
| `--ort-lib` | `ORT_DYLIB_PATH` | xq-uci 用的 ONNX Runtime 库。用 GPU 必须给 GPU 版；不给时退回 onnxruntime Python 包自带的 CPU 版库，并打出警告 |
| `--xq-uci` | | 默认 `rust/target/release/xq-uci`。没有、或编译时没带 ONNX 支持时，自动执行 `cargo build --release -p xq-uci --features onnx` |
| `--device` | | 训练设备：`auto`（默认，有 CUDA 就用）、`cuda`、`cpu` |
| `--backend` | | 覆盖配置里的评测后端：`cpu`、`cuda`、`tensorrt`、`tensorrt-fp32` |
| `--workers` | | 生成数据的并行进程数，默认 CPU 核数减 1 |
| `--eval-concurrency` | | 评测时同时下几盘棋，默认 4。每盘各开一个 xq-uci 和一个皮卡鱼进程；只影响速度，不影响结果 |
| `--stages` | | 只跑部分阶段，例如 `--stages eval,report` |
| `--force-eval` | | 已有的对局报告也重新下 |

## 评测并行

评测时一盘棋只会断续地用到显卡（每步 800 次模拟分十几批送进网络），一次只下一盘时显卡大部分时间在等。`--eval-concurrency N` 同时下 N 盘，每盘有自己的一对引擎进程：

- 开局在开赛前一次性抽好，报告按对局编号排序。由于搜索按节点数或深度限制，结果和逐盘下完全一致（有测试保证），N 只是执行细节，不写进配置。
- 每个 CUDA 后端的 xq-uci 进程占几百 MB 显存，长时间对局后可能涨到约 1.5 GB，N 不要超过显存允许的数量。
- 实测（RTX 5070 Ti，15x192 网络，每步 800 次模拟，对 depth 3 的 16 局）：

  | N | 用时 | 每秒步数 | 显卡占用 | 显存 |
  |---|---|---|---|---|
  | 1 | 485 秒 | 5.3 | 33% | 3.5 GB |
  | 4 | 183 秒 | 14.0（2.6 倍） | 87% | 4.6 GB |
  | 8 | 158 秒 | 16.2（3.1 倍） | 87% | 6.2 GB |

  N=4 时显卡已接近跑满，所以默认取 4；显存充足时可以用 8 再快一点。三种 N 下的 16 局结果完全相同。
- `match_uci.py` 也有同样的参数 `--concurrency`，默认 1。

## 中断与续跑

任何时候按 Ctrl-C 都可以，之后**原样再执行同一条命令**即可：

- **数据**：已下完的对局都保留，manifest 记为 `interrupted`，续跑只补下缺的局。被打断的那几局可能留下了局面，但它们没有对局记录，加载器会忽略；这几局会在续跑时重下。每局写完立即刷盘；就算进程被强杀、分片文件被截断，已写完的部分照样能读。
- **训练**：从 `latest.pt` 继续（每 `ckpt_every` 步存一次）。最终 ONNX 已存在时，训练阶段直接跳过。
- **评测**：报告已存在的对局组跳过。

如果某个阶段出错，日志末尾会写 `STOPPED: <原因>`；解决后重跑同一条命令即可。

## 分机器运行

生成、训练、评测可以放在不同机器上按顺序完成，各用 `--stages` 只跑自己那一段。preflight 只检查选中阶段需要的东西：

| 机器 | 命令 | 需要 | 不需要 |
|---|---|---|---|
| A：生成（CPU 多核） | `--stages generate` | 皮卡鱼、Python；建议装 xq_core | PyTorch、Rust、xq-uci、显卡 |
| B：训练（显卡） | `--stages train` | PyTorch、numpy、onnx；建议装 xq_core | 皮卡鱼、Rust、xq-uci、onnxruntime |
| C：评测 | `--stages eval,report` | 皮卡鱼、xq-uci（或 Rust 自动编译）、onnxruntime（用 GPU 时装 onnxruntime-gpu） | PyTorch |

三台机器上的仓库要是同一个提交，用的是同一份配置文件。运行目录里存了配置哈希，配置内容不一致会被拒绝。下面以 `runs/<name>/` 表示运行目录（`<name>` 是配置里的 `name`）。

每一步之后要拷贝的文件：

1. **A → B**：整个 `runs/<name>/data/` 目录（正式一轮约 2.5 GB）。
2. **B → C**：
   - `runs/<name>/train/` 下的 `xq_*_s<steps>.onnx`、`train_log.jsonl` 和 `run.json`。检查点（`*.pt`）不用拷。
   - `runs/<name>/data/manifest.json`，只要这一个文件，用于报告里的数据统计。
3. **可选**：把 `runs/<name>/preflight-generate.json`（来自 A）和 `preflight-train.json`（来自 B）也拷到 C。这样报告会写明每个阶段在哪台机器、用什么硬件跑的。

每个阶段开始前都会检查上一步的产物：

- **训练**：数据要么不存在，要么没生成完（manifest 不是 `complete`，或局数不对），要么 manifest 列出的分片缺失（拷贝不完整）——任一情况都会 `STOPPED` 并说明原因，不会拿残缺数据去训练。
- **评测**：找不到导出的 ONNX 模型时，会提示要拷哪些文件。

中断续跑的规则和单机时一样：在出问题的那台机器上，原样重跑同一条命令即可。

## 在你的机器上（RTX 5060 12GB，16 核）

一次性准备：

```bash
# PyTorch：RTX 50 系（Blackwell）需要 CUDA 12.8 或更新的版本
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

```bash
# onnxruntime-gpu 自带支持 CUDA 和 TensorRT 的运行库
pip install numpy onnx onnxruntime-gpu
```

```bash
# xq_core Python 扩展（规则判定和局面编码的快速实现）
make rust-python
```

```bash
# 打印 onnxruntime 运行库的路径，作为 --ort-lib 的值
python scripts/ort_dylib_path.py
```

装的是 `onnxruntime-gpu` 时，不给 `--ort-lib` 也会自动用它的库，上面这一步可以省略。xq-uci 是独立进程，PyTorch 自带的 CUDA 库它用不上，所以 CUDA 12 运行库和 cuDNN 9 必须能被系统找到：Linux 上通过 `LD_LIBRARY_PATH`，Windows 上通过 `PATH`。找不到时，preflight 日志里会出现缺少 `libcudnn` 之类的报错。

TensorRT 后端还需要本机装好 TensorRT 运行库（pip 包 `tensorrt-cu12`，或 NVIDIA 官方安装包），而且能被找到。preflight 会先用测试模型试跑：TensorRT 不可用时，日志会写出 ONNX Runtime 给出的具体原因，评测自动退回 `cpu`。想用 GPU 但不想装 TensorRT，就加 `--backend cuda`。

先跑冒烟测试，确认整条链路在你机器上通：

```bash
python scripts/pipeline.py --config configs/pipeline_smoke.json --pikafish <皮卡鱼路径> --ort-lib <上面打印的路径>
```

再跑正式一轮：

```bash
python scripts/pipeline.py --config configs/pipeline_distill_v1.json --pikafish <皮卡鱼路径> --ort-lib <上面打印的路径>
```

正式一轮的生成阶段最耗时。preflight 实测皮卡鱼的标注速度后，会在日志里给出 `estimated_generate_hours`（生成预计耗时）。如果估计太长，就复制一份配置，把 `games` 调小或把 `label_go` 降到 `nodes 10000`，并改 `name`。生成和训练都要跑很久，建议放在 `tmux` / `screen` 里运行（Windows 上就开一个单独的终端窗口），断了随时续跑。

Windows 注意：

- 皮卡鱼路径写到 `.exe`。
- `--ort-lib` 指向 `onnxruntime.dll`。
- Ctrl-C 之后，数据生成子进程会自己停下，并把 manifest 写完整。

## 报告怎么看

`report.md` 示例：

```
- data: 150000 games, 23400000 positions (complete), teacher Pikafish ...
- train: step 100000; last val KL ..., val top-1 ...
| vs Pikafish | games | W-D-L | score | Elo (95%) |
| depth 1 | 100 | ... |
```

- **val KL / val top-1**：在验证集上与老师策略的差距。验证 KL 开始回升，说明数据不够、开始过拟合。
- **对局结果**：只是开发阶段的对局，不是里程碑基准，因为基准必须用 `docs/benchmark_protocol.md` 里带版本的配置。Elo 是相对该档皮卡鱼的差值；分数接近 0 或 1 时，置信区间会很宽。

## 测试

`tests/test_pipeline.py`：

- 始终运行：配置能否解析；`data_from` 配置的合法性，以及数据缺失、未生成完、生成设置不同、种子重复时被拒绝；非法阶段被拒绝；缺少皮卡鱼时给出清楚的 STOPPED 信息；同名运行换了配置会被拒绝；各阶段只检查自己的依赖；没有皮卡鱼的机器上单跑训练时，数据缺失、未生成完、分片不全都会被拒绝。
- 设置了 `PIKAFISH_PATH` 时还会运行：
  - 完整跑一遍缩小版冒烟流程（12 局、60 步、1 对局），检查报告和版本元数据；再跑一次同一条命令，确认生成、训练和评测三个阶段都被跳过。
  - 先跑两个只生成数据的小运行（不同种子），再用 `data_from` 合起来训练并出报告。
  - 模拟三台机器（三个独立目录），只拷贝上面列出的文件，依次跑生成、训练（不设皮卡鱼）、评测加报告，检查报告里三台机器的记录。

数据生成被打断后的处理（孤立局面被忽略、截断的分片照样能读），在 `tests/test_distill.py` 中测试。
