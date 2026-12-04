//! End-to-end smoke run: random network -> batched evaluation -> MCTS (with in-tree rule
//! judgement) -> self-play game -> JSONL game record with version metadata.
//!
//! cargo run --release -p xq-search --example selfplay -- [--games N] [--visits V]
//!     [--max-plies P] [--seed S] [--hidden H] [--batch B] [--temp-plies T] [--out FILE]
//!     [--evaluator random_mlp|uniform|onnx] [--model FILE.onnx] [--backend cpu|cuda|tensorrt]
//!
//! `--evaluator onnx` needs `--features onnx` and ORT_DYLIB_PATH.

use std::io::Write;
use std::time::Instant;

use xq_core::{
    decode_action, move_to_iccs, Position, RulesVersion, ACTION_ENCODING_V1,
    OBSERVATION_ENCODING_V1,
};
use xq_nn::{Evaluator, RandomMlp, UniformEvaluator};
use xq_search::{pick_move, Rng, Search, SearchParams};

fn arg<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[cfg(feature = "onnx")]
fn onnx_evaluator(args: &[String], batch: usize) -> Box<dyn Evaluator> {
    use xq_nn::onnx::{Backend, OnnxConfig, OnnxEvaluator};
    let model: String = arg(args, "--model", String::new());
    let backend: String = arg(args, "--backend", "cpu".to_string());
    let backend = Backend::parse(
        &backend,
        arg(args, "--gpu", 0),
        std::path::Path::new("trt_cache"),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let cfg = OnnxConfig {
        model: model.into(),
        backend,
        batch_size: batch,
        threads: 0,
        dylib_path: None,
    };
    Box::new(OnnxEvaluator::new(cfg).unwrap_or_else(|e| panic!("{e}")))
}

#[cfg(not(feature = "onnx"))]
fn onnx_evaluator(_: &[String], _: usize) -> Box<dyn Evaluator> {
    panic!("built without ONNX support: add --features onnx")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let games: usize = arg(&args, "--games", 1);
    let visits: u32 = arg(&args, "--visits", 200);
    let max_plies: usize = arg(&args, "--max-plies", 300);
    let seed: u64 = arg(&args, "--seed", 0);
    let hidden: usize = arg(&args, "--hidden", 32);
    let batch: usize = arg(&args, "--batch", 16);
    let temp_plies: usize = arg(&args, "--temp-plies", 30);
    let out: String = arg(&args, "--out", String::new());

    let rules = RulesVersion::V2;
    let evaluator: String = arg(&args, "--evaluator", "random_mlp".to_string());
    let mut net: Box<dyn Evaluator> = match evaluator.as_str() {
        "uniform" => Box::new(UniformEvaluator),
        "random_mlp" => Box::new(RandomMlp::new(seed, hidden, batch)),
        "onnx" => onnx_evaluator(&args, batch),
        other => panic!("unknown --evaluator {other}"),
    };
    let params = SearchParams::default();
    let mut rng = Rng::new(seed ^ 0x5EED);
    let mut sink: Option<std::fs::File> =
        (!out.is_empty()).then(|| std::fs::File::create(&out).expect("cannot create --out file"));

    let (mut tot_playouts, mut tot_evals, mut tot_secs) = (0u64, 0u64, 0f64);
    for g in 0..games {
        let mut pos = Position::startpos(rules);
        let mut plies_json = Vec::new();
        let t_game = Instant::now();
        while pos.outcome().is_none() && pos.game_ply() < max_plies {
            let r = Search::new(&pos, params.clone()).run(net.as_mut(), visits);
            tot_playouts += r.stats.playouts as u64;
            tot_evals += r.stats.nn_evals;
            tot_secs += r.stats.elapsed_s;
            let temp = if pos.game_ply() < temp_plies {
                1.0
            } else {
                0.0
            };
            let a = pick_move(&r, temp, &mut rng).expect("non-terminal root has a move");
            let (f, t) = decode_action(a);
            let visits_json: Vec<String> = r
                .children
                .iter()
                .filter(|c| c.visits > 0)
                .map(|c| format!("[{},{}]", c.action, c.visits))
                .collect();
            let terminals: Vec<String> = r
                .stats
                .terminal_visits
                .iter()
                .map(|(k, v)| format!("\"{k}\":{v}"))
                .collect();
            plies_json.push(format!(
                "{{\"fen\":\"{}\",\"move\":\"{}\",\"action\":{},\"root_q\":{:.4},\"visits\":[{}],\"tree_terminals\":{{{}}}}}",
                pos.to_fen(),
                move_to_iccs(f, t),
                a,
                r.root_q,
                visits_json.join(","),
                terminals.join(",")
            ));
            pos.make_move(f, t);
        }
        let (winner, reason) = match pos.outcome() {
            Some(o) => (o.winner, o.reason.as_str()),
            None => (0, "max_plies"), // benchmark-v1 style: max_moves_result = draw
        };
        let game_secs = t_game.elapsed().as_secs_f64();
        eprintln!(
            "game {g}: {} plies, winner {winner:+}, reason {reason}, {:.1}s",
            pos.game_ply(),
            game_secs
        );
        if let Some(f) = sink.as_mut() {
            writeln!(
                f,
                "{{\"game\":{g},\"action_encoding_version\":\"{ACTION_ENCODING_V1}\",\"observation_encoding_version\":\"{OBSERVATION_ENCODING_V1}\",\"dataset_schema_version\":\"v1\",\"rules_version\":\"{}\",\"evaluator\":\"{}\",\"visits\":{visits},\"seed\":{seed},\"winner\":{winner},\"reason\":\"{reason}\",\"plies\":[{}]}}",
                rules.as_str(),
                net.name(),
                plies_json.join(",")
            )
            .unwrap();
        }
    }
    println!(
        "{{\"games\":{games},\"visits_per_move\":{visits},\"evaluator\":\"{}\",\"playouts\":{tot_playouts},\"nn_evals\":{tot_evals},\"search_seconds\":{:.3},\"playouts_per_s\":{:.0}}}",
        net.name(),
        tot_secs,
        tot_playouts as f64 / tot_secs.max(1e-9)
    );
}
