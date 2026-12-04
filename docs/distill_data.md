# 蒸馏数据：用皮卡鱼当老师（`pikafish_distill_v1`）

皮卡鱼在这里只是数据来源，属于可选组件（AGENTS 第 3 条）：主链路（规则、搜索、自对弈、训练）不依赖它。

## 生成

```bash
export PIKAFISH_PATH=/path/to/pikafish
python scripts/gen_distill_data.py --out data/distill/run1 --games 20000 --workers 16
# 中断后继续（配置、种子和老师必须与原来一致）：
python scripts/gen_distill_data.py --out data/distill/run1 --games 20000 --workers 16 --resume
```

每个 worker 独占一个单线程皮卡鱼进程（Threads=1、Hash=64、UCI_ShowWDL=true），以整局为单位工作。

每局的流程：
1. 先走 `opening_random_plies` 步均匀随机着法，增加开局多样性。
2. 之后由皮卡鱼自对弈：
   - 前 `sample_plies` 步在 MultiPV 着法中抽样。抽样权重是期望得分 `E = W + D/2` 按 `sample_tau` 做 softmax；比最佳着法差超过 `sample_max_drop` 的着法排除在外。
   - 之后都走最佳着法。
3. 每个局面以概率 `label_fraction` 被选中标注。标注用 `label_go` 和 MultiPV `label_multipv` 搜索，下一步着法也从这次搜索里出。所以 `label_fraction = 1` 时，每个局面只搜索一次。
4. 没被选中的局面用较便宜的 `play_go` 搜索来走棋。

由我们的规则核心当裁判（规则 `v2_pikafish_compat`）。走到 `max_plies` 时判和，原因记为 `max_plies`。

### 生成参数（`DistillConfig`，其哈希写入 manifest）

| 参数 | 默认值 |
|---|---|
| `label_go` | `nodes 20000` |
| `label_multipv` | 8 |
| `label_fraction` | 1.0 |
| `play_go` | `nodes 5000` |
| `opening_random_plies` | 2 |
| `sample_plies` | 20 |
| `sample_multipv` | 4 |
| `sample_tau` | 0.08 |
| `sample_max_drop` | 0.15 |
| `max_plies` | 300 |
| `hash_mb` | 64 |

## 文件格式

```
<out>/manifest.json            版本元数据、生成配置及其哈希、老师身份（引擎名 + 可执行文件 sha256）、
                               种子、局数、局面数、终局原因统计、出错记录、分片列表
<out>/positions-NNNNN.jsonl.gz 标注局面；第一行是 {"_header": {...版本元数据...}}
<out>/games-NNNNN.jsonl.gz     完整对局；第一行同上
```

### 局面记录

| 字段 | 含义 |
|---|---|
| `game_id`, `ply` | 所在对局，以及该局面之前已经走了几步 |
| `fen` | `<棋盘> <走子方> - - <rule60> <回合数>` |
| `stm`, `rule60`, `in_check`, `legal_count` | 走子方、rule60 计数、是否被将军、合法着法数 |
| `rep_count` | 当前局面在"上次吃子以来"的窗口里之前出现过的次数 |
| `window_has_repeat` | 窗口里是否出现过任何重复局面 |
| `bestmove`, `played` | 老师的最佳着法，以及实际走的着法（抽样阶段两者可能不同） |
| `multipv[]` | 每个候选着法一项：`move`（ICCS）、`action`（v1_8100）、`score_type`（cp 或 mate）、`score`、`wdl`（老师的千分比胜/和/负）、`depth`、`bound`。分数和 wdl 都是走子方视角，按 MultiPV 序号排列 |
| `nodes` | 老师本次搜索的节点数 |
| `result_red`, `game_reason`, `game_plies` | 这局的结果（红方视角：+1、0、−1）、终局原因、总步数 |

### 对局记录

`game_id`、`seed`、`start_fen`、`moves`（ICCS 着法列表）、`result_red`、`reason`。有了对局记录，任何局面都能连同历史一起还原；以后如果改用带历史的编码，不需要重新生成数据。

## 训练目标（`alphacchess/distill_loader.py`，在读取时计算）

数据里只存老师的原始输出，训练目标在读取时计算，所以换校准方法不用重新生成数据。

- **策略**：p_i ∝ exp((E_i − E_best) / `policy_tau`)，只在 MultiPV 列出的着法上有值。默认 `policy_tau = 0.05`。
- **估值（走子方 WDL）**：`(1 − result_weight) · 老师的 wdl + result_weight · 对局结果`，默认 `result_weight = 0.25`。以 `max_plies` 结束的对局，结果是人为判的和，所以只用老师的 wdl。
- **过滤**：`v1_15planes` 编码里既没有走子历史，也没有 rule60 计数，但老师的分数受两者影响，这类局面的标签对网络来说互相矛盾。默认丢弃：
  - `rule60 > 80` 的局面；
  - `window_has_repeat` 为真的局面。

  这两个阈值都可以调。
- **批数据格式**：
  - `planes` [B,15,10,9]
  - `policy` [B,8100]
  - `wdl` [B,3]
  - `legal_mask` [B,8100]

注意：皮卡鱼自带的 WDL 很绝对（实测 `cp 337` 对应 `1000 0 0`）。现在按原样使用，以后可以从自对弈结果拟合一条自己的"分数→胜率"曲线替换它。

## 实测（本容器 4 核，默认参数，8 局）

- 1,452 个局面，用时 7.9 秒，相当于每个 worker 约 22 ms 一个局面（同一局内置换表持续有效），约 66 万局面/小时。
- 按 16 个 worker 线性外推约 260 万局面/小时；实际取决于你的 CPU 和超线程情况。
- 老师平均搜索深度 11.6，平均 7.6 个 MultiPV 着法。
- 默认过滤保留 82%：13% 因窗口内有重复被丢弃，4.5% 因 rule60 被丢弃。
- 8 局的终局原因：将死或无着可走 4 局、重复判和 2 局、rule60 判和 1 局、到达 `max_plies` 1 局。所有局面平均的 WDL 目标约为 0.23 / 0.54 / 0.23，皮卡鱼自对弈和棋偏多。
