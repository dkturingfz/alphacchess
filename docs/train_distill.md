# 训练端：在皮卡鱼蒸馏数据上训练网络（`distill_train_v1`）

同一套训练代码也能读取自我对弈数据，并和蒸馏数据混合训练，见 docs/selfplay_training.md。

## 一条龙

一键脚本见 docs/pipeline.md（`python scripts/pipeline.py --config configs/pipeline_smoke.json --pikafish <路径>`）。以下是分步手动执行的做法。

```bash
# 1. 生成数据（docs/distill_data.md）
python scripts/gen_distill_data.py --out data/distill/run1 --games 20000 --workers 16
# 2. 训练，结束时自动导出 ONNX
python scripts/train_distill.py --data data/distill/run1 --out runs/d1 --net 10x128 \
    --steps 100000 --batch-size 1024 --device cuda --loader-workers 8
# 3. 引擎加载（xq-uci 需用 --features onnx 编译）
#    setoption name Evaluator value onnx
#    setoption name WeightsFile value runs/d1/<checkpoint_id>.onnx
#    setoption name Backend value tensorrt
# 4. 对皮卡鱼
python scripts/match_uci.py --a-option Evaluator=onnx --a-option WeightsFile=runs/d1/<id>.onnx \
    --a-option Backend=tensorrt --a-option MiniBatch=256 --a-go "nodes 800" --b-go "depth 1"
```

中断后加 `--resume`（其余参数必须相同）继续训练。单独导出某个检查点：`python scripts/export_onnx.py --ckpt runs/d1/ckpt-50000.pt --out net.onnx`。导出后会用 onnxruntime 和 PyTorch 的输出做对照。

## 网络（`alphacchess/xqnet.py`）

- **输入**：15 个 `v1_15planes` 平面，内部再加一个全 1 平面（让卷积能感知棋盘边缘）。
- **主干**：带 SE 的残差块，用 `--net <块数>x<通道数>` 指定，例如 `6x64`、`10x128`、`15x192`。SE 输出缩放和偏置两个量，与 Lc0 相同。
- **策略头**（注意力式，取自 Lc0 的做法）：
  - 每个格子算一个"起点"向量 q 和一个"终点"向量 k，两两点积得到 [90, 90] 矩阵。
  - 展平后的下标正好是 `v1_8100_from_to` 的 `from × 90 + to`，格子编号为 `row × 9 + col`，与编码器一致。
  - 这样不需要 90×C → 8100 的大全连接层，参数少；起点和终点之间的关系也是直接建模的。
- **估值头**：1×1 卷积 → 全连接 → 走子方视角的 WDL logits。

## 损失与优化

- **策略**：只在合法着法上做 log-softmax（非法着法屏蔽掉），与软目标求交叉熵。日志同时报告 KL，即交叉熵减去目标分布的熵。
- **估值**：WDL 软目标的交叉熵。总损失 = 策略 + `value_weight` × 估值。
- **优化器**：AdamW（只对权重矩阵做 weight decay），线性 warm-up 之后余弦衰减到 `lr_final_frac` × lr，梯度裁剪 10。
- **精度**：CUDA 上用 bf16 autocast，CPU 上用 fp32；损失一律用 fp32 计算。
- **验证集**：按对局划分（`val_permille`），同一局的局面不会同时出现在训练集和验证集。
- **日志指标**：策略交叉熵和 KL、估值交叉熵、与老师最佳着法的 top-1 一致率、估值均方误差（W−L）。

## 产物与版本

| 文件 | 内容 |
|---|---|
| `run.json` | 版本元数据、网络配置、训练配置、数据集身份（生成配置哈希、种子、老师），以及由它们算出的 `run_hash` |
| `train_log.jsonl` | 每次日志和评估的指标 |
| `ckpt-<step>.pt`、`latest.pt` | 模型参数、优化器状态，加上 `run.json` 的全部内容和 `checkpoint_id` = `xq_<net>_<run_hash>_s<step>` |
| `<checkpoint_id>.onnx` | 按 `docs/nn_model_contract.md` 导出，元数据含四个版本字段、`checkpoint_id`、网络配置和数据集身份 |

## 在你的机器（RTX 5060）上

- 需要支持 Blackwell 的 PyTorch CUDA 版本（cu128 或更新）。在这个容器里只用 CPU 版 PyTorch 验证过。
- 建议起点：`--net 10x128 --batch-size 1024 --loader-workers 8`。数据加载单进程约 1 万样本/秒（本容器实测），多个 worker 可以线性叠加。
- 显存：10×128 网络、批大小 1024、bf16，远低于 12 GB。

## 已知限制 / 待办

- `torch.onnx.export(dynamo=False)` 在 torch 2.15 里已被标记为弃用，目前仍能用。以后要换成 dynamo 导出器，再用 `export_onnx.py` 里的对照检查确认输出一致。
- 还没做学习率搜索、SWA、强化学习阶段（自对弈 + 训练），这些按阶段规划推进。

## 本容器上的小规模验证（CPU，2026-12-04）

- **数据**：300 局，标注预算 `nodes 8000`，共 46,920 个局面，过滤后剩 39,835 个。
- **训练**：网络 `6x64`（86 万参数），批大小 256，2000 步，CPU 上约 1,050 样本/秒。

| 步数 | 训练 KL | 训练 top-1 | 验证 KL | 验证 top-1 | 验证估值 MSE |
|---|---|---|---|---|---|
| 500 | 1.18 | 21% | **1.27** | 17% | 0.44 |
| 1000 | 0.96 | 27% | 1.32 | 18% | **0.27** |
| 2000 | 0.62 | 35% | 1.55 | 18% | 0.30 |

- **明显过拟合**：数据只有 300 局，同一局内的局面高度相关。训练指标一路变好，验证 KL 从第 500 步起就变差，验证 top-1 停在 18% 左右。正式训练需要大得多的数据，按 docs/distill_data.md 的估算是千万级局面。
- **对局检验**（取第 1000 步的检查点，每步 400 次模拟）：
  - 对随机网络：20 胜 0 和 0 负，说明网络确实学到了东西。
  - 对皮卡鱼 depth 1：0 胜 0 和 20 负。这么小的数据和网络，这个结果在预期之中。
- **整条链路已经通过**：皮卡鱼生成数据 → PyTorch 训练 → ONNX 导出（与 PyTorch 最大偏差 4.8e-6）→ xq-uci 加载并对局。
