# Rust core

Cargo workspace for the native engine (做法 B: Rust, Lc0-style architecture; see
`docs/lc0_audit.md`). Python stays the correctness reference (`alphacchess/xiangqi_game.py`
+ `alphacchess/rules_v2.py`), which is itself cross-checked against Pikafish.

| crate | status | contents |
|---|---|---|
| `xq-core` | v0.1 | board, move generation, make/unmake, Zobrist keys, rules v2 (perpetual check/chase, repetition, rule 60, insufficient material) incl. search-time (`ply`-aware) judgement, `v1_15planes` encoder, perft, PyO3 bindings |
| `xq-nn` | v0.2 | `Evaluator` trait (batched policy logits over 8100 actions + side-to-move value); `UniformEvaluator`; `RandomMlp` (seeded stand-in); `OnnxEvaluator` (feature `onnx`: ONNX Runtime loaded at run time, CPU / CUDA / TensorRT) |
| `xq-search` | v0.1 | single-threaded PUCT MCTS (Lc0 defaults), minibatch gathering with collisions, in-tree rule judgement, self-play example |
| `xq-uci` | v0.1 | UCI engine binary (Pikafish dialect: `position startpos/fen ... moves`, ICCS-style moves; `go nodes/movetime/wtime.../infinite`, `stop`); options `Visits`, `Evaluator`, `Seed`, `Hidden`, `MiniBatch`, and with feature `onnx`: `WeightsFile`, `Backend`, `GpuId`, `TrtCacheDir`, `OrtLibrary` |

## Build and test

```bash
make rust-test        # cargo test (+ perft(4) in release)
make rust-python      # build + install the extension -> `import xq_core`
make crosscheck-rust  # Rust vs Python reference in lockstep (+ perft vs Pikafish if PIKAFISH_PATH is set)
make selfplay-smoke   # random net -> MCTS -> self-play games -> rust/target/selfplay_smoke.jsonl
make xq-uci           # UCI engine -> rust/target/release/xq-uci
make match-pikafish   # xq-uci vs Pikafish (PIKAFISH_PATH), scripts/match_uci.py
```

Perft from the command line:

```bash
cargo run --release --example perft -- 5
```

Self-play with a random network:

```bash
cargo run --release -p xq-search --example selfplay -- --games 3 --visits 200 --out games.jsonl
```

Each JSONL line is one game: version metadata (`action_encoding_version`,
`observation_encoding_version`, `dataset_schema_version`, `rules_version`), evaluator name,
seed, result and reason, and per ply the FEN, the move played, root Q, the root visit
distribution `[[action, visits], ...]` and the terminal verdicts met inside the tree.

## Python API (`xq_core.Position`)

Names follow `XiangqiState`: `Position(fen=None, rules_version="v2_pikafish_compat")`,
`legal_actions()` (sorted `v1_8100_from_to` ids), `apply_action(a)`, `undo()`,
`current_player()` (+1 Red / -1 Black), `is_terminal()`, `terminal_reason()`, `returns()`,
`to_fen()`, `rule60`, `in_check()`, `key()`, `game_ply()`, `perft(depth)`,
`observation_tensor()` (15×10×9, same as the reference).

FEN accepts the optional Pikafish/UCI fields `<board> <side> - - <rule60> <fullmove>`.

## Conventions

- Square `sq = row * 9 + col`, row 0 = Black's back rank (top of FEN), as in the Python reference.
- Action id `from * 90 + to` (`v1_8100_from_to`); ICCS move strings use files a–i, ranks 0–9 from Red's side.
- `Position::outcome()` / `rule_judgement()` = game-level judgement (Pikafish `rule_judge` at
  `ply == 0`: third occurrence). `outcome_at_ply(ply)` is the search-time judgement: a cycle
  lying entirely below the search root (`ply > cycle length`) is judged at the second
  occurrence, a non-draw 2-fold verdict only on a clean cycle (see `docs/lc0_audit.md` §3.1).

## Search (xq-search v0.1)

- PUCT: `Q + cpuct(N)·P·sqrt(max(N_children,1)) / (1 + n + n_in_flight)`,
  `cpuct(N) = 1.745 + 3.894·ln((N + 38739)/38739)`; FPU reduction 0.330 (also at the root);
  policy softmax temperature 1.359 (Lc0 defaults, all in `SearchParams`).
- Leaves are gathered into minibatches with in-flight counts; a collision ends the batch.
  Terminal leaves are backed up immediately without network evaluation.
- Plain tree, no transposition DAG (a Xiangqi verdict depends on the path). Lc0's
  "two-fold = draw" shortcut is not used. No tree reuse yet (TODO: re-judge cached
  repetition verdicts when the root moves).
- Not yet: multithreading, Dirichlet noise, WDL/MLH heads, smart pruning, time management.

## ONNX backend (GPU)

Model contract: `docs/nn_model_contract.md` (input `planes` [N,15,10,9]; outputs
`policy_logits` [N,8100] and `wdl` [N,3] or `value` [N,1]; encoding versions in the model
metadata are checked at load time).

```bash
make onnx-test        # parity vs onnxruntime-Python on generated test models (CPU)
make xq-uci-onnx      # xq-uci with the ONNX backend
```

ONNX Runtime is loaded at run time from `ORT_DYLIB_PATH` (or the `OrtLibrary` option);
nothing is downloaded or linked at build time. UCI usage:

```
setoption name Evaluator value onnx
setoption name WeightsFile value /path/net.onnx
setoption name Backend value tensorrt        # cpu | cuda | tensorrt | tensorrt-fp32
setoption name MiniBatch value 256
isready                                      # the network is loaded here
```

GPU setup (not yet tested on a real GPU, only the CPU path is verified):
- an ONNX Runtime **GPU** release for CUDA 12 (Windows `onnxruntime.dll` / Linux
  `libonnxruntime.so`), with matching CUDA 12.x and cuDNN 9 for `cuda`, plus TensorRT 10.x
  for `tensorrt`; the ONNX Runtime release notes list the exact versions;
- RTX 50xx (Blackwell) needs CUDA ≥ 12.8 and TensorRT ≥ 10.8. Whether the prebuilt
  ONNX Runtime CUDA kernels cover this GPU must be checked on the machine; TensorRT builds
  its engines for the installed GPU;
- a requested GPU backend that cannot be created is an error, never a silent CPU fallback.

## Playing Pikafish

`scripts/match_uci.py` plays two UCI engines against each other (default: xq-uci vs
`$PIKAFISH_PATH`), each seeded random opening twice with colours swapped, and refereed by
our rules core (`xq_core`, or `--referee python`). Benchmark-v1 semantics: no resignation,
no adjudication, `--max-plies` -> draw; illegal move or crash -> loss. Output: JSON report
with version metadata, engine names, go limits, options, seed, W/D/L, Elo estimate and
(with `--out`) every game.

```bash
python scripts/match_uci.py --pairs 10 --a-go "nodes 800" --b-go "depth 1" --out match.json
```

This is a development tool. Milestone strength claims still go through a versioned
benchmark config (`docs/benchmark_protocol.md`); `configs/benchmark_pikafish_v1.yaml` is
UCCI/depth-only and would need a new version for xq-uci (visit budget for our side).

Pikafish has no Elo-limiting option; its strength is limited with `go depth` / `go nodes`.

## Acceptance criteria

xq-core v0.1:
1. perft from the start position equals Pikafish to depth 5 (133,312,995).
2. perft(3) equals Pikafish on random positions.
3. Legal action lists, FEN, rule60 counter, terminal flag / reason / returns equal the Python
   reference after every ply of random games and of check/chase-biased repetition cycles.
4. Python binding tests pass (`tests/test_xq_core_bindings.py`), incl. `observation_tensor` parity.

xq-search v0.1:
1. Finds a forced mate in one; root visit accounting is exact for every minibatch size,
   including when terminal leaves are hit while a batch is gathered.
2. In-tree perpetual check is judged with Pikafish semantics (checker loses at the 2nd
   occurrence inside the tree; a 2-fold crossing the root is not terminal).
3. A full self-play game with the random network runs to a terminal verdict; game records
   replayed through the Python reference give the same final verdict.

xq-uci v0.1:
1. UCI handshake, `position startpos|fen ... moves`, `go nodes|movetime|infinite` + `stop`,
   legal best move, mate found, `bestmove (none)` on a terminal root (`cargo test -p xq-uci`).
2. Matches against Pikafish run end to end; an illegal move loses; when the referee ends a
   game by checkmate, Pikafish also has no move (`tests/test_uci_match.py`).

Results of the validation runs are recorded in `docs/xq_core_validation.md`.
