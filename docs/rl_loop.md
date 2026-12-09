# 自我对弈强化学习闭环（S3，`scripts/rl_loop.py`）

自我对弈方案的第四阶段 S3（`docs/selfplay_plan.md` 第 4 节）。主链路的一部分；皮卡鱼只用于可选的基准对局。

## 用法

```bash
# 冒烟：先跑 configs/pipeline_smoke.json 得到起点网络，然后几分钟跑完两代
python scripts/rl_loop.py --config configs/rl_smoke.json --backend cuda

# 第一次正式运行（S4）
export LD_LIBRARY_PATH=$HOME/.local/trt10/tensorrt_libs:$(ls -d .venv/lib/python3.12/site-packages/nvidia/*/lib | tr '\n' ':')
python scripts/rl_loop.py --config configs/rl_v1.json --backend tensorrt \
    --pikafish Pikafish.2026-09-06/pikafish-bmi2
```

- **中断后**：原样重跑同一条命令。已完成的步骤都会复用，包括完整的数据、导出的模型和对局报告；做了一半的会续上。
- **只跑前几代**：`--max-generations N` 跑到第 N 代就停。
- **配置改了**：配置内容变了就不能接着原来的运行目录跑，要改名或换 `--root`。

## 每一代

| 步骤 | 做什么 | 产物 |
|---|---|---|
| 自我对弈 | 当前最好的网络下 `selfplay.games` 局，种子为 `selfplay.seed + 代号` | `data/gNNN/` |
| 训练 | 从上一代的候选检查点继续训练（第 1 代从起点检查点开始）；数据是回放窗口内的自我对弈数据，加上 `distill_data_from` 的蒸馏数据 | `gens/gNNN/train/`（候选网络） |
| 升级判定 | 候选网络对当前最好的网络，下 `gate.pairs` 对开局，开局种子为 `gate.seed + 代号`；得分 ≥ `gate.promote_score` 则升级 | `gens/gNNN/gate.json` |
| 基准 | 每 `benchmark.every` 代（以及最后一代），当前最好的网络对皮卡鱼各档；没有皮卡鱼时跳过 | `gens/gNNN/bench_*.json` |
| 报告 | 每代结束时更新 | `state.json`、`report.json`、`report.md` |

两点设计：

- **训练是连续的**：不管候选网络有没有升级，下一代都从它接着训练，这和 AlphaGo Zero 相同。
- **自我对弈只用最好的网络**：升级判定只决定由谁来下下一代的自我对弈。

续跑的规则：

- **每一代用哪个网络下棋**：在这一代开始时就固定下来，记在 `state.json` 里。
- **中断后**：会续上的包括自我对弈（`--resume`）、训练（`--resume`），以及缺失的对局报告；升级判定由报告文件重新得出。
- **`state.json` 丢了也没关系**：靠磁盘上的产物能重建出同样的结果，已核对过。

## 配置

`configs/rl_v1.json`：第一次正式运行。

| 部分 | 内容 |
|---|---|
| `start.run` | 起点：`runs/<run>/train/latest.pt` 和它导出的 ONNX。这里是第四轮 `distill_v4_pooled_20x256` |
| `distill_data_from` | 混入的蒸馏数据：`runs/<run>/data`，必须完整。这里是 `distill_data_s4`（2560 万个局面） |
| `generations` | 20 |
| `selfplay` | 每代 1 万局，参数见 `docs/selfplay_data.md`；`game_minibatch` 4 |
| `train` | 20x256，2500 步 × 1024，学习率 2e-4，预热 100 步，每批 20% 蒸馏数据，回放窗口 200 万个局面（约 6 代），开启策略修剪，`root_q` 权重 0.25 |
| `gate` | 100 对（200 局），每步 800 次模拟，随机开局 4 步，得分 ≥ 55% 升级 |
| `benchmark` | 每 3 代，对皮卡鱼 depth 7 和 nodes 5000 各 50 对，设置和第四轮评测相同 |

**每代训练多少步**：每代约有 31 万个可用的新局面：1 万局 × 145 步 × 25% 完整搜索，再去掉约 15% 被过滤的。

- 每批 1024 个局面，其中 80% 是自我对弈，即每步约 820 个。
- 训练 2500 步，新局面平均各被采样约 6～7 次。这个数和回放窗口大小无关。

**和方案的出入**：`selfplay_plan.md` 原先按每代 150 万个局面估算，要训练 9000 步。实测每局约 145 步、只记录四分之一，所以每代只需约 2500 步。

和执行有关、不影响结果的参数从命令行给出：

| 参数 | 默认 | 含义 |
|---|---|---|
| `--backend` | cuda | 自我对弈、升级判定和基准用的推理后端；推荐 `tensorrt` |
| `--device` | auto | 训练设备 |
| `--parallel` / `--pipeline` | 256 / 2 | 自我对弈同时下几盘、分几组 |
| `--concurrency` | 3 | 对局同时下几盘，每盘一对引擎进程 |
| `--ort-lib` / `ORT_DYLIB_PATH` | Python 包里的库 | ONNX Runtime |
| `--pikafish` / `PIKAFISH_PATH` | 无 | 有就做基准，没有就跳过 |

## 预计用时（RTX 5070 Ti，`rl_v1`）

| 步骤 | 用时 |
|---|---|
| 自我对弈 1 万局（TensorRT，256 盘） | 约 3.5 小时，另加每个新网络第一次构建 TensorRT 引擎的 1～2 分钟 |
| 训练 2500 步 | 约 15 分钟 |
| 升级判定 200 局 | 约 1 小时 |
| 基准（每 3 代一次，200 局） | 约 1 小时 |

合计每代约 5 小时，每天约 5 代，20 代约 4 天。

## 实测：`rl_smoke` 跑两代

起点是 pipeline smoke 的 4x32 网络，用 CUDA 后端和皮卡鱼 depth 1 做基准，全程 67 秒：

- **第 1 代**：24 局，1746 个局面；升级判定 1-2-1，得分 0.5，达到 smoke 配置的阈值 0.5，升级。
- **第 2 代**：24 局，1648 个局面；训练数据包括两代的自我对弈；升级判定 1-1-2，得分 0.375，不升级，最好的网络仍是第 1 代。
- **基准**：第 2 代对皮卡鱼 depth 1 下了 2 局，全输。这个 4x32 小网络很弱，这里只是验证流程能走通。

原样重跑时，所有步骤都复用已有结果，1 秒结束。

## 测试

`tests/test_rl_loop.py` 在 CPU 上用很小的网络跑两代：

- **配置检查和升级阈值**。
- **升级时**：下一代由新网络来自我对弈；第 2 代从第 1 代的候选网络继续训练，数据包括两代的自我对弈。
- **不升级时**：最好的网络保持起点不变，训练仍然连续进行。
- **没有皮卡鱼时**：基准跳过，不算失败。
- **重跑和中断**：
  - 原样重跑什么都不做；
  - 模拟在第 2 代升级判定时中断，只会重下升级判定的对局；
  - 配置改了会拒绝继续。
