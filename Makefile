.PHONY: validate validate-fen-assets

validate: validate-fen-assets

validate-fen-assets:
	python scripts/check_fen_assets.py

.PHONY: rust-test rust-python crosscheck-rust selfplay-smoke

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
