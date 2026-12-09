//! xq-selfplay: self-play game generator (docs/selfplay_data.md).
//!
//! One process plays many games at once. Every game owns its own search tree. Games are dealt
//! round-robin into `--pipeline` groups; each round, every unfinished search of a group
//! contributes up to `--game-minibatch` leaves, the group's leaves go to the network in one
//! batch (on an evaluator thread), and the results are handed back to their trees. While the
//! network works on one group, the main thread serves the others. All searching happens on
//! the main thread, so a run is reproducible: a game depends only on its id, the seed and the
//! network outputs for its own positions (not on grouping or on which games share a batch).
//! `--nn-batch` defaults to one group's full batch (parallel / pipeline * game_minibatch); on
//! GPU every network run uses that shape (docs/selfplay_profile.md).
//!
//! Per move (AlphaZero / KataGo style):
//! * playout cap randomisation: with probability `--full-prob` a full search of `--visits`
//!   playouts (with Dirichlet noise at the root), recorded as a training position; otherwise a
//!   fast search of `--fast-visits` playouts without noise, not recorded;
//! * the move is sampled from visits^(1/`--temp`) for the first `--temp-plies` plies, then the
//!   most visited move is played;
//! * the chosen subtree is kept for the next move (`--tree-reuse 1`); total root visits count
//!   toward the next budget.
//! No resignation; `--max-plies` reached = draw (`max_plies`). Game endings are judged by
//! xq-core (rules v2_pikafish_compat).
//!
//! Output (stdout, JSON lines): first `{"_engine": {...}}`, then one
//! `{"game": {...}, "positions": [...]}` per finished game, in completion order. Progress goes
//! to stderr. `scripts/gen_selfplay_data.py` turns this into shards with a manifest.
//!
//!   xq-selfplay --evaluator onnx --weights net.onnx --backend tensorrt --parallel 256 \
//!       --game-minibatch 4 --seed 1 --games 100
//!   xq-selfplay --evaluator random_mlp --ids-file ids.txt ...     (game ids, one per line)

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::{self, BufRead, Write};
use std::sync::mpsc;
use std::time::Instant;

use serde_json::{json, Value};
use xq_core::{
    decode_action, move_to_iccs, Position, RulesVersion, ACTION_ENCODING_V1, NUM_ACTIONS,
    OBSERVATION_ENCODING_V1,
};
use xq_nn::{Evaluator, FlatEval, RandomMlp, UniformEvaluator};
use xq_search::{pick_move, PendingLeaf, Rng, Search, SearchParams, SearchResult};

const SELFPLAY_SCHEMA_VERSION: &str = "selfplay_v1";

struct Args(HashMap<String, String>);

impl Args {
    fn parse() -> Result<Args, String> {
        let raw: Vec<String> = std::env::args().skip(1).collect();
        let mut m = HashMap::new();
        let mut i = 0;
        while i < raw.len() {
            let k = raw[i]
                .strip_prefix("--")
                .ok_or_else(|| format!("unexpected argument {}", raw[i]))?;
            let v = raw
                .get(i + 1)
                .ok_or_else(|| format!("--{k} needs a value"))?;
            m.insert(k.to_string(), v.clone());
            i += 2;
        }
        Ok(Args(m))
    }
    fn get<T: std::str::FromStr>(&mut self, k: &str, default: T) -> Result<T, String> {
        match self.0.remove(k) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| format!("bad value for --{k}: {v}")),
        }
    }
    fn str(&mut self, k: &str, default: &str) -> String {
        self.0.remove(k).unwrap_or_else(|| default.to_string())
    }
}

/// Everything that shapes the games (recorded in the engine header).
#[derive(Clone, Debug)]
struct Config {
    seed: u64,
    visits: u32,
    fast_visits: u32,
    full_prob: f64,
    noise_alpha: f64,
    noise_eps: f32,
    temp: f32,
    temp_plies: usize,
    max_plies: usize,
    tree_reuse: bool,
    game_minibatch: usize,
    params: SearchParams,
}

impl Config {
    fn to_json(&self) -> Value {
        let p = &self.params;
        json!({
            "visits": self.visits, "fast_visits": self.fast_visits, "full_prob": self.full_prob,
            "noise_alpha": self.noise_alpha, "noise_eps": self.noise_eps, "temp": self.temp,
            "temp_plies": self.temp_plies, "max_plies": self.max_plies,
            "tree_reuse": self.tree_reuse, "game_minibatch": self.game_minibatch,
            "cpuct_init": p.cpuct_init, "cpuct_base": p.cpuct_base, "cpuct_factor": p.cpuct_factor,
            "fpu_reduction": p.fpu_reduction, "policy_softmax_temp": p.policy_softmax_temp,
            "max_collisions": p.max_collisions,
        })
    }
}

/// Per-game RNG seed from the run seed and the game id (splitmix-style mixing).
fn game_seed(seed: u64, id: u64) -> u64 {
    let mut r = Rng::new(seed ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    r.next_u64()
}

fn normal(rng: &mut Rng) -> f64 {
    let u1 = 1.0 - rng.next_f64(); // (0, 1]
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Gamma(alpha, 1) by Marsaglia-Tsang (boosted for alpha < 1).
fn gamma(alpha: f64, rng: &mut Rng) -> f64 {
    if alpha < 1.0 {
        let u = 1.0 - rng.next_f64();
        return gamma(alpha + 1.0, rng) * u.powf(1.0 / alpha);
    }
    let d = alpha - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = normal(rng);
        let v = (1.0 + c * x).powi(3);
        if v <= 0.0 {
            continue;
        }
        let u = 1.0 - rng.next_f64();
        if u < 1.0 - 0.0331 * x.powi(4) || u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

fn dirichlet(n: usize, alpha: f64, rng: &mut Rng) -> Vec<f32> {
    let g: Vec<f64> = (0..n).map(|_| gamma(alpha, rng)).collect();
    let s: f64 = g.iter().sum();
    if s <= 0.0 || !s.is_finite() {
        return vec![1.0 / n as f32; n];
    }
    g.iter().map(|x| (x / s) as f32).collect()
}

fn iccs(a: u16) -> String {
    let (f, t) = decode_action(a);
    move_to_iccs(f, t)
}

fn round4(x: f32) -> f64 {
    ((x as f64) * 1e4).round() / 1e4
}

/// Repetition facts over the window since the last capture (same as the distillation data).
fn repetition_fields(pos: &Position) -> (usize, bool) {
    let h = pos.history();
    let start = h.iter().rposition(|s| s.rule60 == 0).unwrap_or(0);
    let window: Vec<u64> = h[start..].iter().map(|s| s.key).collect();
    let cur = *window.last().expect("current state");
    let rep_count = window.iter().filter(|&&k| k == cur).count() - 1;
    let mut seen = window.clone();
    seen.sort_unstable();
    seen.dedup();
    (rep_count, seen.len() < window.len())
}

struct Game {
    id: u64,
    seed: u64,
    rng: Rng,
    search: Search,
    moves: Vec<String>,
    full_flags: String,
    records: Vec<Value>,
    /// Current move: full search?
    full: bool,
    target: u32,
    noise_pending: bool,
    nn_evals: u64,
    t0: Instant,
}

impl Game {
    fn new(id: u64, cfg: &Config) -> Game {
        let seed = game_seed(cfg.seed, id);
        let root = Position::startpos(RulesVersion::V2);
        let mut g = Game {
            id,
            seed,
            rng: Rng::new(seed),
            search: Search::new(&root, cfg.params.clone()),
            moves: Vec::new(),
            full_flags: String::new(),
            records: Vec::new(),
            full: false,
            target: 0,
            noise_pending: false,
            nn_evals: 0,
            t0: Instant::now(),
        };
        g.start_move(cfg);
        g
    }

    fn pos(&self) -> &Position {
        self.search.root_position()
    }

    fn start_move(&mut self, cfg: &Config) {
        self.full = cfg.full_prob >= 1.0 || self.rng.next_f64() < cfg.full_prob;
        self.target = if self.full { cfg.visits } else { cfg.fast_visits }.max(1);
        self.noise_pending = self.full && cfg.noise_eps > 0.0;
        self.maybe_add_noise(cfg);
    }

    /// Dirichlet noise goes on the root priors once the root is expanded (right away for a
    /// reused tree, after the first evaluation for a fresh one).
    fn maybe_add_noise(&mut self, cfg: &Config) {
        let n = self.search.root_children();
        if self.noise_pending && n > 0 {
            let noise = dirichlet(n, cfg.noise_alpha, &mut self.rng);
            self.search.add_root_noise(&noise, cfg.noise_eps);
            self.noise_pending = false;
        }
    }

    /// Game over (red-view result, reason), judged at the current root.
    fn finished(&self, cfg: &Config) -> Option<(i8, &'static str)> {
        if let Some(o) = self.pos().outcome() {
            return Some((o.winner, o.reason.as_str()));
        }
        if self.moves.len() >= cfg.max_plies {
            return Some((0, "max_plies"));
        }
        None
    }

    /// The search for this move is done: record it (full searches), pick and play the move.
    /// Returns the finished game's JSON line when the game is over.
    fn finish_move(&mut self, cfg: &Config) -> Option<Value> {
        let r: SearchResult = self.search.snapshot();
        self.nn_evals += r.stats.nn_evals;
        let ply = self.moves.len();
        let temp = if ply < cfg.temp_plies { cfg.temp } else { 0.0 };
        let Some(played) = pick_move(&r, temp, &mut self.rng) else {
            panic!(
                "game {} ply {}: search found no move (root visits {}, children {}, terminal visits {:?}); fen {} moves {}",
                self.id,
                ply,
                r.stats.playouts,
                r.children.len(),
                r.stats.terminal_visits,
                self.pos().to_fen(),
                self.moves.join(" ")
            )
        };
        if self.full {
            let pos = self.pos();
            let (rep_count, window_has_repeat) = repetition_fields(pos);
            let children: Vec<Value> = r
                .children
                .iter()
                .filter(|c| c.visits > 0)
                .map(|c| json!([c.action, c.visits, round4(c.q), round4(c.prior)]))
                .collect();
            self.records.push(json!({
                "game_id": self.id,
                "ply": ply,
                "fen": format!("{} - - {} {}", pos.to_fen(), pos.rule60(), ply / 2 + 1),
                "stm": if pos.side_to_move().sign() > 0 { "w" } else { "b" },
                "rule60": pos.rule60(),
                "in_check": pos.in_check(),
                "rep_count": rep_count,
                "window_has_repeat": window_has_repeat,
                "legal_count": r.children.len(),
                "root_visits": r.stats.playouts,
                "children": children,
                "root_q": round4(r.root_q),
                "orig_q": r.root_orig_q.map(round4),
                "best": r.best_action.map(iccs),
                "played": iccs(played),
            }));
        }
        self.moves.push(iccs(played));
        self.full_flags.push(if self.full { '1' } else { '0' });
        if cfg.tree_reuse {
            self.search.advance(played);
        } else {
            let mut p = self.pos().clone();
            let (f, t) = decode_action(played);
            p.make_move(f, t);
            self.search = Search::new(&p, cfg.params.clone());
        }
        if let Some((winner, reason)) = self.finished(cfg) {
            return Some(self.to_line(winner, reason));
        }
        self.start_move(cfg);
        None
    }

    fn to_line(&mut self, winner: i8, reason: &str) -> Value {
        let plies = self.moves.len();
        for r in &mut self.records {
            r["result_red"] = json!(winner);
            r["game_reason"] = json!(reason);
            r["game_plies"] = json!(plies);
        }
        json!({
            "game": {
                "game_id": self.id,
                "seed": self.seed,
                "start_fen": xq_core::START_FEN,
                "moves": self.moves,
                "full": self.full_flags,
                "result_red": winner,
                "reason": reason,
                "plies": plies,
                "positions": self.records.len(),
                "nn_evals": self.nn_evals,
                "elapsed_s": (self.t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
            },
            "positions": std::mem::take(&mut self.records),
        })
    }
}

fn make_evaluator(a: &mut Args, batch: usize, seed: u64) -> Result<Box<dyn Evaluator + Send>, String> {
    let kind = a.str("evaluator", "onnx");
    match kind.as_str() {
        "uniform" => Ok(Box::new(UniformEvaluator)),
        "random_mlp" => {
            let hidden = a.get("hidden", 32usize)?;
            Ok(Box::new(RandomMlp::new(seed, hidden, batch)))
        }
        "onnx" => make_onnx(a, batch),
        other => Err(format!("unknown --evaluator {other}")),
    }
}

#[cfg(feature = "onnx")]
fn make_onnx(a: &mut Args, batch: usize) -> Result<Box<dyn Evaluator + Send>, String> {
    use xq_nn::onnx::{Backend, OnnxConfig, OnnxEvaluator};
    let weights = a.str("weights", "");
    if weights.is_empty() {
        return Err("--evaluator onnx needs --weights".into());
    }
    let gpu = a.get("gpu", 0i32)?;
    let trt_cache = a.str("trt-cache", "trt_cache");
    let backend = Backend::parse(&a.str("backend", "cuda"), gpu, std::path::Path::new(&trt_cache))?;
    let ort = a.str("ort-lib", "");
    let fixed_shape = backend.is_gpu();
    let ev = OnnxEvaluator::new(OnnxConfig {
        model: weights.into(),
        backend,
        batch_size: batch,
        threads: a.get("threads", 0usize)?,
        dylib_path: (!ort.is_empty()).then(|| ort.into()),
        fixed_shape,
    })?;
    Ok(Box::new(ev))
}

#[cfg(not(feature = "onnx"))]
fn make_onnx(_: &mut Args, _: usize) -> Result<Box<dyn Evaluator + Send>, String> {
    Err("this build has no ONNX support (cargo build --release -p xq-selfplay --features onnx)".into())
}

fn read_ids(path: &str) -> Result<Vec<u64>, String> {
    let f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut ids = Vec::new();
    for line in io::BufReader::new(f).lines() {
        let line = line.map_err(|e| e.to_string())?;
        let t = line.trim();
        if !t.is_empty() {
            ids.push(t.parse().map_err(|_| format!("bad game id {t}"))?);
        }
    }
    Ok(ids)
}

fn run() -> Result<(), String> {
    let mut a = Args::parse()?;
    let d = SearchParams::default();
    let cfg = Config {
        seed: a.get("seed", 0u64)?,
        visits: a.get("visits", 800u32)?,
        fast_visits: a.get("fast-visits", 160u32)?,
        full_prob: a.get("full-prob", 0.25f64)?,
        noise_alpha: a.get("noise-alpha", 0.3f64)?,
        noise_eps: a.get("noise-eps", 0.25f32)?,
        temp: a.get("temp", 1.0f32)?,
        temp_plies: a.get("temp-plies", 20usize)?,
        max_plies: a.get("max-plies", 300usize)?,
        tree_reuse: a.get("tree-reuse", 1u8)? != 0,
        game_minibatch: a.get("game-minibatch", 8usize)?.max(1),
        params: SearchParams {
            cpuct_init: a.get("cpuct-init", d.cpuct_init)?,
            cpuct_base: a.get("cpuct-base", d.cpuct_base)?,
            cpuct_factor: a.get("cpuct-factor", d.cpuct_factor)?,
            fpu_reduction: a.get("fpu-reduction", d.fpu_reduction)?,
            policy_softmax_temp: a.get("policy-softmax-temp", d.policy_softmax_temp)?,
            minibatch_size: 0,
            max_collisions: a.get("max-collisions", d.max_collisions)?,
        },
    };
    let parallel = a.get("parallel", 128usize)?.max(1);
    let pipeline = a.get("pipeline", 2usize)?.clamp(1, parallel);
    // default: one group's full batch (every game sends game_minibatch leaves)
    let nn_batch = a
        .get("nn-batch", parallel.div_ceil(pipeline) * cfg.game_minibatch)?
        .max(1);
    let progress_s = a.get("progress-every", 30f64)?;
    let ids: Vec<u64> = match a.0.remove("ids-file") {
        Some(p) => read_ids(&p)?,
        None => {
            let first = a.get("first-id", 0u64)?;
            let n = a.get("games", 1u64)?;
            (first..first + n).collect()
        }
    };
    let mut ev = make_evaluator(&mut a, nn_batch, cfg.seed)?;
    if !a.0.is_empty() {
        let mut k: Vec<_> = a.0.keys().cloned().collect();
        k.sort();
        return Err(format!("unknown arguments: {}", k.join(", ")));
    }

    let mut so = io::stdout().lock();
    let header = json!({"_engine": {
        "name": format!("xq-selfplay {}", env!("CARGO_PKG_VERSION")),
        "evaluator": ev.name(),
        "selfplay_schema_version": SELFPLAY_SCHEMA_VERSION,
        "action_encoding_version": ACTION_ENCODING_V1,
        "observation_encoding_version": OBSERVATION_ENCODING_V1,
        "rules_version": RulesVersion::V2.as_str(),
        "seed": cfg.seed,
        "config": cfg.to_json(),
        "parallel": parallel,
        "pipeline": pipeline,
        "nn_batch": nn_batch,
    }});
    writeln!(so, "{header}").map_err(|e| e.to_string())?;
    so.flush().map_err(|e| e.to_string())?;

    let mut queue: VecDeque<u64> = ids.into();
    // games are dealt round-robin into `pipeline` groups; while the network evaluates one
    // group's batch (on its own thread), the search works on the others
    let mut groups: Vec<Vec<Game>> = (0..pipeline).map(|_| Vec::new()).collect();
    for k in 0..parallel {
        match queue.pop_front() {
            Some(id) => groups[k % pipeline].push(Game::new(id, &cfg)),
            None => break,
        }
    }
    let t0 = Instant::now();
    let mut last_report = Instant::now();
    let (mut done_games, mut done_positions, mut moves, mut evals, mut batches) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut reasons: BTreeMap<String, u64> = BTreeMap::new();
    // cumulative seconds on the main thread: gather (incl. finishing moves / writing games),
    // waiting for the network, apply
    let mut prof = [0.0f64; 3];
    let (req_tx, req_rx) = mpsc::channel::<Vec<Position>>();
    let (res_tx, res_rx) = mpsc::channel::<(FlatEval, Option<String>)>();
    let ev_profile = std::thread::scope(|sc| -> Result<Option<String>, String> {
        let worker = sc.spawn(move || {
            for batch in req_rx {
                let refs: Vec<&Position> = batch.iter().collect();
                let outs = ev.evaluate_flat(&refs);
                if res_tx.send((outs, ev.profile())).is_err() {
                    break;
                }
            }
            ev.profile()
        });
        // groups with a batch at the network, oldest first, with the leaves to apply
        let mut in_flight: VecDeque<(usize, Vec<(usize, Vec<PendingLeaf>)>)> = VecDeque::new();
        loop {
            let tg = Instant::now();
            for gi in 0..pipeline {
                if in_flight.iter().any(|(g, _)| *g == gi) {
                    continue;
                }
                let slots = &mut groups[gi];
                // gather leaves from every game; games whose search is complete play their move
                let mut pending: Vec<(usize, Vec<PendingLeaf>)> = Vec::new();
                let mut i = 0;
                while i < slots.len() {
                    let g = &mut slots[i];
                    let leaves = g.search.gather(cfg.game_minibatch, g.target);
                    if !leaves.is_empty() {
                        pending.push((i, leaves));
                        i += 1;
                        continue;
                    }
                    moves += 1;
                    if let Some(line) = g.finish_move(&cfg) {
                        done_games += 1;
                        done_positions += line["positions"].as_array().map_or(0, |p| p.len()) as u64;
                        *reasons
                            .entry(line["game"]["reason"].as_str().unwrap_or("?").to_string())
                            .or_insert(0) += 1;
                        writeln!(so, "{line}").map_err(|e| e.to_string())?;
                        so.flush().map_err(|e| e.to_string())?;
                        match queue.pop_front() {
                            Some(id) => slots[i] = Game::new(id, &cfg),
                            None => {
                                slots.remove(i);
                                // the removed slot's successors shift down: fix indices already taken
                                for p in pending.iter_mut() {
                                    if p.0 > i {
                                        p.0 -= 1;
                                    }
                                }
                            }
                        }
                    }
                    // re-visit slot i: a new move (or a new game) starts gathering in this round
                }
                // a group with no leaves has no games left
                if !pending.is_empty() {
                    let batch: Vec<Position> = pending
                        .iter()
                        .flat_map(|(_, ls)| ls.iter().map(|l| l.pos.clone()))
                        .collect();
                    evals += batch.len() as u64;
                    batches += 1;
                    req_tx.send(batch).map_err(|_| "evaluator thread stopped")?;
                    in_flight.push_back((gi, pending));
                }
            }
            let te = Instant::now();
            let Some((gi, pending)) = in_flight.pop_front() else {
                break;
            };
            let (outs, ev_prof) = res_rx.recv().map_err(|_| "evaluator thread failed")?;
            let ta = Instant::now();
            let mut k = 0;
            for (slot, leaves) in &pending {
                let g = &mut groups[gi][*slot];
                let r = k..k + leaves.len();
                g.search.apply_flat(
                    leaves,
                    &outs.policy[r.start * NUM_ACTIONS..r.end * NUM_ACTIONS],
                    &outs.value[r],
                );
                k += leaves.len();
                g.maybe_add_noise(&cfg);
            }
            prof[0] += (te - tg).as_secs_f64();
            prof[1] += (ta - te).as_secs_f64();
            prof[2] += ta.elapsed().as_secs_f64();
            if progress_s > 0.0 && last_report.elapsed().as_secs_f64() >= progress_s {
                last_report = Instant::now();
                let s = t0.elapsed().as_secs_f64();
                eprintln!(
                    "[{:>7.0}s] games {} positions {} moves {} ({:.1}/s) nn evals {:.0}/s avg batch {:.0} active {} {:?}",
                    s, done_games, done_positions, moves, moves as f64 / s, evals as f64 / s,
                    evals as f64 / batches.max(1) as f64, groups.iter().map(Vec::len).sum::<usize>(), reasons
                );
                eprintln!(
                    "  main thread: gather {:.1}s wait {:.1}s apply {:.1}s | {}",
                    prof[0], prof[1], prof[2], ev_prof.unwrap_or_default()
                );
            }
        }
        drop(req_tx);
        worker.join().map_err(|_| "evaluator thread panicked".to_string())
    })?;
    let s = t0.elapsed().as_secs_f64();
    eprintln!(
        "done: games {} positions {} moves {} in {:.1}s ({:.1} moves/s, {:.0} nn evals/s, avg batch {:.0}) {:?}",
        done_games, done_positions, moves, s, moves as f64 / s.max(1e-9), evals as f64 / s.max(1e-9),
        evals as f64 / batches.max(1) as f64, reasons
    );
    eprintln!(
        "main thread: gather {:.1}s wait {:.1}s apply {:.1}s | {}",
        prof[0], prof[1], prof[2], ev_profile.unwrap_or_default()
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("xq-selfplay: {e}");
        std::process::exit(2);
    }
}
