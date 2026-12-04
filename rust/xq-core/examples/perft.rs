//! `cargo run --release --example perft -- <depth> [fen]`
use std::time::Instant;
use xq_core::{Position, RulesVersion, START_FEN};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let depth: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(4);
    let fen = if args.len() > 2 {
        args[2..].join(" ")
    } else {
        START_FEN.to_string()
    };
    let mut p = Position::from_fen(&fen, RulesVersion::V2).expect("fen");
    let t = Instant::now();
    let n = p.perft(depth);
    let dt = t.elapsed().as_secs_f64();
    println!(
        "perft({depth}) = {n}  [{dt:.2}s, {:.1} Mnps]",
        n as f64 / dt / 1e6
    );
}
