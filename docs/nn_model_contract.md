# 网络模型约定（ONNX，v1）

Rust 引擎（`xq-nn` 的 `OnnxEvaluator`、`xq-uci`、自对弈）加载的 ONNX 模型必须满足以下约定。训练端（PyTorch 等）导出时用同样的名字和形状。

## 输入

| 名称 | 类型 | 形状 | 含义 |
|---|---|---|---|
| `planes` | float32 | `[N, 15, 10, 9]` | `v1_15planes` 编码，与 `XiangqiState.observation_tensor()` 和 `xq_core` 的 `encode_v1_15planes` 完全相同。N（批大小）是动态维度 |

## 输出

| 名称 | 类型 | 形状 | 含义 |
|---|---|---|---|
| `policy_logits` | float32 | `[N, 8100]` | `v1_8100_from_to` 着法的 logits，不屏蔽非法着法。屏蔽和 softmax（含温度）由搜索负责 |
| `wdl` | float32 | `[N, 3]` | 走子方视角的 胜/和/负 logits，引擎取 softmax 后用 `W − L` 作为估值 |
| 或 `value` | float32 | `[N, 1]` | 走子方视角的估值，范围 [-1, 1]（tanh） |

如果 `wdl` 和 `value` 同时存在，使用 `wdl`。以后增加剩余步数（MLH）等输出时，加新的输出名，不改已有的输出。

## 元数据（ONNX `metadata_props`）

| 键 | 是否必需 | 说明 |
|---|---|---|
| `action_encoding_version` | 必需 | 必须是 `v1_8100_from_to`，否则引擎拒绝加载 |
| `observation_encoding_version` | 必需 | 必须是 `v1_15planes`，否则引擎拒绝加载 |
| `rules_version` | 建议 | 训练数据对应的规则版本，例如 `v2_pikafish_compat` |
| `dataset_schema_version` | 建议 | 训练数据的格式版本 |
| `checkpoint_id` | 建议 | 引擎名和对局记录里用它标识这个模型 |

## 运行时

- ONNX Runtime 的共享库在运行时加载，按以下顺序查找：
  1. `OrtLibrary` 选项（UCI）；
  2. 环境变量 `ORT_DYLIB_PATH`。
- 编译时既不下载也不链接 ONNX Runtime。
- 后端：
  - `cpu`；
  - `cuda`；
  - `tensorrt`（FP16）；
  - `tensorrt-fp32`。
- TensorRT 使用一个优化配置：批大小最小 1，常用值和最大值都等于 `MiniBatch`。
- TensorRT 引擎缓存在 `TrtCacheDir`；第一次为某个模型和批大小构建时要几分钟。
- 请求 CUDA 或 TensorRT 而运行时不支持时，会直接报错，不会悄悄退回 CPU。

## 参考与测试

- `scripts/make_test_onnx_model.py` 生成符合约定的小型测试模型（`wdl` 和 `value` 两种输出头各一个，外加一个元数据错误的模型），并用 Python 的 onnxruntime 算出期望输出。
- `make onnx-test` 跑 Rust 端的对照测试：Rust 编码加 ONNX Runtime 的输出必须与 Python 一致，元数据错误的模型必须被拒绝，搜索能跑在 ONNX 评估器上。
