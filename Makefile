.PHONY: validate validate-fen-assets

validate: validate-fen-assets

validate-fen-assets:
	python scripts/check_fen_assets.py

.PHONY: rl-smoke rust-test rust-python crosscheck-rust selfplay-smoke xq-selfplay selfplay-data-smoke xq-uci match-pikafish onnx-test xq-uci-onnx distill-smoke train-smoke pipeline-smoke

# Rust core: unit/integration tests (incl. perft(4) in release)
rust-test:
	cd rust && cargo test && cargo test --release -- --ignored

# Build and install the xq_core Python extension into the current environment
rust-python:
	cd rust/xq-core && (maturin develop --release || \
		(maturin build --release -o ../target/wheels && pip install --force-reinstall ../target/wheels/xq_core-*.whl))

# Differential test Rust core vs Python reference (+ perft vs Pikafish if PIKAFISH_PATH is set)
crosscheck-rust:
	python scripts/crosscheck_rust_core.py --speed

# End-to-end smoke: random network -> MCTS (in-tree rule judgement) -> self-play JSONL
selfplay-smoke:
	cd rust && cargo run --release -p xq-search --example selfplay -- --games 2 --visits 200 --out target/selfplay_smoke.jsonl

# Self-play generator (batched, many games per process) -> rust/target/release/xq-selfplay
xq-selfplay:
	cd rust && cargo build --release -p xq-selfplay --features onnx

# Self-play data smoke run with the CPU random network (no GPU / Pikafish); docs/selfplay_data.md
selfplay-data-smoke: xq-selfplay
	python scripts/gen_selfplay_data.py --out rust/target/selfplay_data_smoke --overwrite --games 8 --parallel 4 \
		--evaluator random_mlp --visits 64 --fast-visits 16 --max-plies 120 --progress-every 0

# UCI engine binary -> rust/target/release/xq-uci
xq-uci:
	cd rust && cargo build --release -p xq-uci

# Development match vs Pikafish (needs PIKAFISH_PATH); not a milestone benchmark
match-pikafish: xq-uci
	python scripts/match_uci.py --pairs 5 --a-go "nodes 800" --b-go "depth 1"

# ONNX backend parity tests (needs: pip install onnx onnxruntime). ORT_DYLIB_PATH defaults to
# the library shipped in the onnxruntime Python package.
ORT_DYLIB_PATH ?= $(shell python scripts/ort_dylib_path.py 2>/dev/null)
onnx-test:
	python scripts/make_test_onnx_model.py --out rust/target/onnx_test
	cd rust && ORT_DYLIB_PATH="$(ORT_DYLIB_PATH)" cargo test -p xq-nn --features onnx

# Distillation data smoke run with Pikafish as teacher (needs PIKAFISH_PATH); see docs/distill_data.md
distill-smoke:
	python scripts/gen_distill_data.py --out rust/target/distill_smoke --overwrite --games 4 --workers 2 --max-plies 80
	python -c "from alphacchess.distill_loader import DistillDataset as D; print(D('rust/target/distill_smoke').stats())"

# Training smoke: distill-smoke data -> tiny net -> checkpoint + ONNX (needs torch, onnx)
train-smoke: distill-smoke
	python scripts/train_distill.py --data rust/target/distill_smoke --out rust/target/train_smoke_$$(date +%s) --net 2x16 \
		--steps 40 --batch-size 32 --warmup-steps 5 --log-every 10 --eval-every 20 --ckpt-every 20 --val-permille 250 --loader-workers 0

# UCI engine with the ONNX backend
xq-uci-onnx:
	cd rust && cargo build --release -p xq-uci --features onnx

# One-click pipeline smoke run (needs PIKAFISH_PATH, torch, onnx, onnxruntime); see docs/pipeline.md
pipeline-smoke:
	python scripts/pipeline.py --config configs/pipeline_smoke.json --root rust/target/pipeline_runs

# Self-play RL loop, two tiny generations (docs/rl_loop.md); needs the start network in runs/smoke:
#   python scripts/pipeline.py --config configs/pipeline_smoke.json --pikafish <path>
rl-smoke:
	python scripts/rl_loop.py --config configs/rl_smoke.json --backend cpu --device cpu --parallel 24
