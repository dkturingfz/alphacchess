//! UCI engine front end (Pikafish dialect: `position startpos|fen <fen> [moves ...]`,
//! ICCS-style moves such as `h2e2`, `go nodes|movetime|wtime/btime/winc/binc|infinite`).
//!
//! Options:
//!   Visits     default playouts per move when `go` gives no limit (also caps timed searches)
//!   Evaluator  random_mlp | uniform | onnx (onnx needs the `onnx` cargo feature)
//!   Seed, Hidden              random_mlp parameters
//!   MiniBatch                 search minibatch = network batch size
//!   WeightsFile               ONNX model (docs/nn_model_contract.md)
//!   Backend                   cpu | cuda | tensorrt | tensorrt-fp32
//!   GpuId, TrtCacheDir, OrtLibrary (ONNX Runtime shared library; default $ORT_DYLIB_PATH)
//!
//! The evaluator is (re)built lazily at `isready` / `go` after options change; a failure is
//! reported as `info string error: ...` and `go` then answers `bestmove (none)`.
//!
//! The search runs on one long-lived worker thread so `stop` and `isready` are answered while
//! searching. It must be the same thread every time: ONNX Runtime's CUDA provider keeps a
//! per-thread context (~10 MB of GPU memory) for every thread that ever ran the session, so a
//! new thread per `go` exhausts GPU memory after a few thousand moves. If a search panics (e.g.
//! inference fails), the worker survives: it answers `info string error: ...` and
//! `bestmove (none)`, and the evaluator is rebuilt at the next `go`.

use std::io::{self, BufRead, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use xq_core::{decode_action, iccs_to_move, move_to_iccs, Position, RulesVersion, START_FEN};
use xq_nn::{Evaluator, RandomMlp, UniformEvaluator};
use xq_search::{Limits, Search, SearchParams, SearchResult};

const NAME: &str = concat!("xq-uci ", env!("CARGO_PKG_VERSION"));

struct Options {
    visits: u32,
    evaluator: String,
    seed: u64,
    hidden: usize,
    minibatch: usize,
    weights: String,
    backend: String,
    gpu: i32,
    trt_cache: String,
    ort_library: String,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            visits: 800,
            evaluator: "random_mlp".into(),
            seed: 0,
            hidden: 32,
            minibatch: 16,
            weights: String::new(),
            backend: "cpu".into(),
            gpu: 0,
            trt_cache: "trt_cache".into(),
            ort_library: String::new(),
        }
    }
}

type SharedEval = Arc<Mutex<Box<dyn Evaluator + Send>>>;

/// One `go` for the search worker.
struct Job {
    root: Position,
    go: GoLimits,
    params: SearchParams,
    ev: SharedEval,
    stop: Arc<AtomicBool>,
}

/// The single search thread (see the module docs for why it is never replaced).
struct Worker {
    jobs: mpsc::Sender<Job>,
    done: mpsc::Receiver<()>,
    busy: bool,
    /// Set when a search panicked: the evaluator is rebuilt before the next search.
    failed: Arc<AtomicBool>,
}

impl Worker {
    fn spawn() -> Worker {
        let (jobs, rx) = mpsc::channel::<Job>();
        let (done_tx, done) = mpsc::channel();
        let failed = Arc::new(AtomicBool::new(false));
        let failed2 = failed.clone();
        std::thread::Builder::new()
            .name("search".into())
            .spawn(move || {
                for job in rx {
                    if let Err(e) = catch_unwind(AssertUnwindSafe(|| search(&job))) {
                        let msg = e
                            .downcast_ref::<String>()
                            .map(String::as_str)
                            .or_else(|| e.downcast_ref::<&str>().copied())
                            .unwrap_or("unknown panic");
                        out(&format!("info string error: search failed: {}", msg.replace('\n', " ")));
                        out("bestmove (none)");
                        failed2.store(true, Ordering::SeqCst);
                    }
                    if done_tx.send(()).is_err() {
                        break;
                    }
                }
            })
            .expect("cannot start the search thread");
        Worker {
            jobs,
            done,
            busy: false,
            failed,
        }
    }

    fn start(&mut self, job: Job) {
        self.wait();
        self.jobs.send(job).expect("search thread is gone");
        self.busy = true;
    }

    /// Block until the running search (if any) has printed its bestmove.
    fn wait(&mut self) {
        if self.busy {
            let _ = self.done.recv();
            self.busy = false;
        }
    }
}

fn search(job: &Job) {
    let root = &job.root;
    if root.outcome().is_some() || root.legal_actions().is_empty() {
        out("info string root position is terminal");
        out("bestmove (none)");
        return;
    }
    let deadline = job.go.movetime.map(|d| Instant::now() + d);
    let limits = Limits {
        visits: job.go.visits,
        deadline,
        stop: Some(&job.stop),
    };
    let mut ev = job.ev.lock().unwrap_or_else(|p| p.into_inner());
    let r = Search::new(root, job.params.clone()).run_limited(ev.as_mut(), &limits);
    report(&r);
    match r.best_action {
        Some(a) => out(&format!("bestmove {}", iccs(a))),
        None => out("bestmove (none)"),
    }
}

fn make_evaluator(o: &Options) -> Result<Box<dyn Evaluator + Send>, String> {
    match o.evaluator.as_str() {
        "random_mlp" => Ok(Box::new(RandomMlp::new(o.seed, o.hidden, o.minibatch))),
        "uniform" => Ok(Box::new(UniformEvaluator)),
        "onnx" => make_onnx(o),
        other => Err(format!("unknown Evaluator {other}")),
    }
}

#[cfg(feature = "onnx")]
fn make_onnx(o: &Options) -> Result<Box<dyn Evaluator + Send>, String> {
    use xq_nn::onnx::{Backend, OnnxConfig, OnnxEvaluator};
    if o.weights.is_empty() {
        return Err("Evaluator onnx needs WeightsFile".into());
    }
    let backend = Backend::parse(&o.backend, o.gpu, std::path::Path::new(&o.trt_cache))?;
    let fixed_shape = backend.is_gpu();
    let ev = OnnxEvaluator::new(OnnxConfig {
        model: o.weights.clone().into(),
        backend,
        batch_size: o.minibatch,
        threads: 0,
        dylib_path: (!o.ort_library.is_empty()).then(|| o.ort_library.clone().into()),
        fixed_shape,
    })?;
    for (k, v) in &ev.metadata {
        out(&format!("info string model {k} = {v}"));
    }
    Ok(Box::new(ev))
}

#[cfg(not(feature = "onnx"))]
fn make_onnx(_: &Options) -> Result<Box<dyn Evaluator + Send>, String> {
    Err("this build has no ONNX support (cargo build --release -p xq-uci --features onnx)".into())
}

fn out(line: &str) {
    let mut so = io::stdout().lock();
    let _ = writeln!(so, "{line}");
    let _ = so.flush();
}

/// Lc0's Q -> centipawn mapping.
fn q_to_cp(q: f32) -> i32 {
    (90.0 * (1.563_754_2 * q.clamp(-0.999, 0.999)).tan()).round() as i32
}

fn iccs(a: u16) -> String {
    let (f, t) = decode_action(a);
    move_to_iccs(f, t)
}

/// `position startpos|fen <fen...> [moves m1 m2 ...]`
fn parse_position(args: &[&str]) -> Result<Position, String> {
    let moves_at = args
        .iter()
        .position(|&t| t == "moves")
        .unwrap_or(args.len());
    let mut pos = match args.first() {
        Some(&"startpos") => Position::from_fen(START_FEN, RulesVersion::V2)?,
        Some(&"fen") => Position::from_fen(&args[1..moves_at].join(" "), RulesVersion::V2)?,
        _ => return Err("position: expected startpos or fen".into()),
    };
    for m in args.iter().skip(moves_at + 1) {
        let (f, t) = iccs_to_move(m).ok_or_else(|| format!("bad move {m}"))?;
        if !pos.is_legal(f, t) {
            return Err(format!("illegal move {m} in position command"));
        }
        pos.make_move(f, t);
    }
    Ok(pos)
}

struct GoLimits {
    visits: Option<u32>,
    movetime: Option<Duration>,
    infinite: bool,
}

fn parse_go(args: &[&str], pos: &Position, default_visits: u32) -> GoLimits {
    let mut g = GoLimits {
        visits: None,
        movetime: None,
        infinite: false,
    };
    let (mut wtime, mut btime, mut winc, mut binc, mut movestogo) = (None, None, 0u64, 0u64, None);
    let mut it = args.iter();
    let num = |v: Option<&&str>| v.and_then(|s| s.parse::<u64>().ok());
    while let Some(&k) = it.next() {
        match k {
            "nodes" => g.visits = num(it.next()).map(|n| n.clamp(1, u32::MAX as u64 - 1) as u32),
            "movetime" => g.movetime = num(it.next()).map(Duration::from_millis),
            "wtime" => wtime = num(it.next()),
            "btime" => btime = num(it.next()),
            "winc" => winc = num(it.next()).unwrap_or(0),
            "binc" => binc = num(it.next()).unwrap_or(0),
            "movestogo" => movestogo = num(it.next()),
            "infinite" => g.infinite = true,
            "depth" | "mate" => {
                it.next(); // not meaningful for MCTS: fall back to the default visit budget
            }
            _ => {}
        }
    }
    let red = pos.side_to_move() == xq_core::Color::Red;
    let (time, inc) = if red { (wtime, winc) } else { (btime, binc) };
    if g.movetime.is_none() {
        if let Some(t) = time {
            // Simple time management: an even share of the remaining time plus most of the
            // increment, minus a safety margin.
            let share = t / movestogo.unwrap_or(30).max(1) + inc * 3 / 4;
            let ms = share.min(t.saturating_sub(50)).max(10);
            g.movetime = Some(Duration::from_millis(ms));
        }
    }
    if g.visits.is_none() && g.movetime.is_none() && !g.infinite {
        g.visits = Some(default_visits);
    }
    g
}

fn report(r: &SearchResult) {
    let s = &r.stats;
    let ms = (s.elapsed_s * 1000.0) as u64;
    let nps = (s.playouts as f64 / s.elapsed_s.max(1e-9)) as u64;
    let pv: Vec<String> = r.pv.iter().map(|&a| iccs(a)).collect();
    out(&format!(
        "info depth {} seldepth {} score cp {} nodes {} nps {} time {} pv {}",
        r.pv.len().max(1),
        s.max_depth,
        q_to_cp(r.root_q),
        s.playouts,
        nps,
        ms,
        pv.join(" ")
    ));
}

fn main() {
    let mut opts = Options::default();
    let mut evaluator: Option<SharedEval> = None;
    let mut eval_dirty = true;
    // Build the evaluator if options changed since the last build.
    let ensure = |opts: &Options, ev: &mut Option<SharedEval>, dirty: &mut bool| {
        if *dirty {
            *dirty = false;
            *ev = None; // release the old session (e.g. its GPU memory) before building a new one
            *ev = match make_evaluator(opts) {
                Ok(e) => {
                    out(&format!("info string evaluator {}", e.name()));
                    Some(Arc::new(Mutex::new(e)))
                }
                Err(e) => {
                    out(&format!("info string error: {e}"));
                    None
                }
            };
        }
    };
    let mut pos = Position::startpos(RulesVersion::V2);
    let stop = Arc::new(AtomicBool::new(false));
    let mut worker = Worker::spawn();

    for line in io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let toks: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = toks.first() else { continue };
        match cmd {
            "uci" => {
                out(&format!("id name {NAME}"));
                out("id author alphacchess");
                out(&format!(
                    "option name Visits type spin default {} min 1 max 100000000",
                    opts.visits
                ));
                out("option name Evaluator type combo default random_mlp var random_mlp var uniform");
                out("option name Seed type spin default 0 min 0 max 2147483647");
                out("option name Hidden type spin default 32 min 1 max 4096");
                out("option name MiniBatch type spin default 16 min 1 max 4096");
                out("option name WeightsFile type string default <empty>");
                out("option name Backend type combo default cpu var cpu var cuda var tensorrt var tensorrt-fp32");
                out("option name GpuId type spin default 0 min 0 max 64");
                out("option name TrtCacheDir type string default trt_cache");
                out("option name OrtLibrary type string default <empty>");
                out("uciok");
            }
            "isready" => {
                if !worker.busy {
                    ensure(&opts, &mut evaluator, &mut eval_dirty);
                }
                out("readyok");
            }
            "setoption" => {
                // setoption name <id> value <x>
                let name_at = toks.iter().position(|&t| t == "name");
                let value_at = toks.iter().position(|&t| t == "value");
                if let (Some(n), Some(v)) = (name_at, value_at) {
                    let name = toks[n + 1..v].join(" ").to_ascii_lowercase();
                    let value = toks[v + 1..].join(" ");
                    let ok = match name.as_str() {
                        "visits" => value.parse().map(|x| opts.visits = x).is_ok(),
                        "evaluator" => {
                            opts.evaluator = value.clone();
                            true
                        }
                        "seed" => value.parse().map(|x| opts.seed = x).is_ok(),
                        "hidden" => value.parse().map(|x| opts.hidden = x).is_ok(),
                        "minibatch" => value.parse().map(|x| opts.minibatch = x).is_ok(),
                        "weightsfile" => {
                            opts.weights = if value == "<empty>" {
                                String::new()
                            } else {
                                value.clone()
                            };
                            true
                        }
                        "backend" => {
                            opts.backend = value.clone();
                            true
                        }
                        "gpuid" => value.parse().map(|x| opts.gpu = x).is_ok(),
                        "trtcachedir" => {
                            opts.trt_cache = value.clone();
                            true
                        }
                        "ortlibrary" => {
                            opts.ort_library = if value == "<empty>" {
                                String::new()
                            } else {
                                value.clone()
                            };
                            true
                        }
                        _ => {
                            out(&format!("info string unknown option {name}"));
                            false
                        }
                    };
                    if ok && name != "visits" {
                        eval_dirty = true;
                    }
                }
            }
            "ucinewgame" => {
                worker.wait();
                pos = Position::startpos(RulesVersion::V2);
            }
            "position" => {
                worker.wait();
                match parse_position(&toks[1..]) {
                    Ok(p) => pos = p,
                    Err(e) => out(&format!("info string error: {e}")),
                }
            }
            "go" => {
                worker.wait();
                if worker.failed.swap(false, Ordering::SeqCst) {
                    out("info string rebuilding the evaluator after a failed search");
                    eval_dirty = true;
                }
                ensure(&opts, &mut evaluator, &mut eval_dirty);
                let Some(ev_shared) = evaluator.clone() else {
                    out("info string error: no evaluator (see the earlier error)");
                    out("bestmove (none)");
                    continue;
                };
                let g = parse_go(&toks[1..], &pos, opts.visits);
                stop.store(false, Ordering::Relaxed);
                let params = SearchParams {
                    minibatch_size: opts.minibatch,
                    ..SearchParams::default()
                };
                worker.start(Job {
                    root: pos.clone(),
                    go: g,
                    params,
                    ev: ev_shared,
                    stop: stop.clone(),
                });
            }
            "stop" => {
                stop.store(true, Ordering::Relaxed);
                worker.wait();
            }
            "quit" => {
                stop.store(true, Ordering::Relaxed);
                worker.wait();
                break;
            }
            "d" => out(&format!("info string fen {}", pos.to_fen())),
            _ => out(&format!("info string unknown command {cmd}")),
        }
    }
    stop.store(true, Ordering::Relaxed);
    worker.wait();
}
