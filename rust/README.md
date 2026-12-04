# Rust core

Cargo workspace for the native engine (做法 B: Rust, Lc0-style architecture; see
`docs/lc0_audit.md`). Python stays the correctness reference (`alphacchess/xiangqi_game.py`
+ `alphacchess/rules_v2.py`), which is itself cross-checked against Pikafish.

| crate | status | contents |
|---|---|---|
| `xq-core` | v0.1 | board, move generation, make/unmake, Zobrist keys, rules v2 (perpetual check/chase, repetition, rule 60, insufficient material), perft, PyO3 bindings |
| `xq-nn`, `xq-search`, `xq-uci` | planned | see `docs/lc0_audit.md` §5 |

## Build and test

```bash
make rust-test        # cargo test (+ perft(4) in release)
make rust-python      # maturin develop --release -> `import xq_core`
make crosscheck-rust  # Rust vs Python reference in lockstep (+ perft vs Pikafish if PIKAFISH_PATH is set)
```

Perft from the command line:

```bash
cargo run --release --example perft -- 5
```

## Python API (`xq_core.Position`)

Names follow `XiangqiState`: `Position(fen=None, rules_version="v2_pikafish_compat")`,
`legal_actions()` (sorted `v1_8100_from_to` ids), `apply_action(a)`, `undo()`,
`current_player()` (+1 Red / -1 Black), `is_terminal()`, `terminal_reason()`, `returns()`,
`to_fen()`, `rule60`, `in_check()`, `key()`, `game_ply()`, `perft(depth)`.

FEN accepts the optional Pikafish/UCI fields `<board> <side> - - <rule60> <fullmove>`.

## Conventions

- Square `sq = row * 9 + col`, row 0 = Black's back rank (top of FEN), as in the Python reference.
- Action id `from * 90 + to` (`v1_8100_from_to`); ICCS move strings use files a–i, ranks 0–9 from Red's side.
- Rule judgement semantics = Pikafish `rule_judge` at the root (`ply == 0`). Search-time
  (in-tree) judgement will need the `ply > i` branch as well; see `docs/lc0_audit.md` §3.1.

## Acceptance criteria (xq-core v0.1)

1. perft from the start position equals Pikafish to depth 5 (133,312,995).
2. perft(3) equals Pikafish on random positions.
3. Legal action lists, FEN, rule60 counter, terminal flag / reason / returns equal the Python
   reference after every ply of random games and of check/chase-biased repetition cycles.
4. Python binding tests pass (`tests/test_xq_core_bindings.py`).

Results of the validation run are recorded in `docs/xq_core_validation.md`.
