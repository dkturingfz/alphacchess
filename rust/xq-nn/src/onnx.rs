//! ONNX Runtime evaluator (feature `onnx`).
//!
//! The ONNX Runtime shared library is loaded at run time: `OnnxConfig::dylib_path`, else the
//! `ORT_DYLIB_PATH` environment variable (e.g. `libonnxruntime.so` / `onnxruntime.dll` from
//! an ONNX Runtime GPU release). Nothing is downloaded or linked at build time.
//!
//! Model contract (`docs/nn_model_contract.md`):
//! * input  `planes`        f32 `[N, 15, 10, 9]` (`v1_15planes`, dynamic N)
//! * output `policy_logits` f32 `[N, 8100]` (`v1_8100_from_to`, unmasked logits)
//! * output `wdl` f32 `[N, 3]` logits (win/draw/loss for the side to move), or
//!   `value` f32 `[N, 1]` in [-1, 1] for the side to move
//! * metadata `action_encoding_version` / `observation_encoding_version` must match ours.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ort::environment::Environment;

use ort::ep::{ExecutionProviderDispatch, TensorRT, CPU, CUDA};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;

use crate::{EvalOutput, Evaluator, FlatEval};
use xq_core::{Position, ACTION_ENCODING_V1, NUM_ACTIONS, OBSERVATION_ENCODING_V1, OBS_V1_LEN};

pub const INPUT_NAME: &str = "planes";
pub const POLICY_NAME: &str = "policy_logits";
pub const WDL_NAME: &str = "wdl";
pub const VALUE_NAME: &str = "value";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Cuda {
        device: i32,
    },
    /// TensorRT (falls back to CUDA, then CPU, for unsupported nodes). Engines are cached in
    /// `cache_dir`; the first session build for a model / batch size takes minutes.
    TensorRt {
        device: i32,
        fp16: bool,
        cache_dir: PathBuf,
    },
}

impl Backend {
    pub fn parse(s: &str, device: i32, cache_dir: &Path) -> Result<Backend, String> {
        match s {
            "cpu" => Ok(Backend::Cpu),
            "cuda" => Ok(Backend::Cuda { device }),
            "tensorrt" => Ok(Backend::TensorRt {
                device,
                fp16: true,
                cache_dir: cache_dir.into(),
            }),
            "tensorrt-fp32" => Ok(Backend::TensorRt {
                device,
                fp16: false,
                cache_dir: cache_dir.into(),
            }),
            o => Err(format!(
                "unknown backend {o} (cpu | cuda | tensorrt | tensorrt-fp32)"
            )),
        }
    }
    pub fn is_gpu(&self) -> bool {
        !matches!(self, Backend::Cpu)
    }
    fn name(&self) -> &'static str {
        match self {
            Backend::Cpu => "cpu",
            Backend::Cuda { .. } => "cuda",
            Backend::TensorRt { fp16: true, .. } => "tensorrt",
            Backend::TensorRt { fp16: false, .. } => "tensorrt-fp32",
        }
    }
}

#[derive(Clone, Debug)]
pub struct OnnxConfig {
    pub model: PathBuf,
    pub backend: Backend,
    /// Largest batch the search sends (also the TensorRT optimisation profile maximum).
    pub batch_size: usize,
    /// CPU intra-op threads (0 = ONNX Runtime default).
    pub threads: usize,
    /// ONNX Runtime shared library; `None` = `ORT_DYLIB_PATH`.
    pub dylib_path: Option<PathBuf>,
    /// Always run `batch_size` rows (short batches padded with empty planes). Use on GPU:
    /// ONNX Runtime's CUDA path re-plans (~35 ms for a 20x256 net) whenever the input shape
    /// changes, which costs far more than the padding. Rows are independent, so results are
    /// the same either way. `Backend::is_gpu()` is the usual setting.
    pub fixed_shape: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ValueHead {
    Wdl,
    Value,
}

pub struct OnnxEvaluator {
    session: Session,
    cfg: OnnxConfig,
    value_head: ValueHead,
    /// Model metadata (`checkpoint_id`, `rules_version`, ...), recorded by callers.
    pub metadata: Vec<(String, String)>,
    buf: Vec<f32>,
    /// Cumulative seconds: encode, session.run, output extraction.
    times: [f64; 3],
    calls: u64,
}

/// One ONNX Runtime environment per process (the shared library can be loaded only once).
fn environment(dylib: Option<&Path>) -> Result<&'static Environment, String> {
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        let path = dylib
            .map(Path::to_path_buf)
            .or_else(|| std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from))
            .ok_or("ONNX Runtime library not given: set ORT_DYLIB_PATH")?;
        ort::init_from(&path)
            .map_err(|e| format!("cannot load ONNX Runtime from {}: {e}", path.display()))?
            .with_name("xq")
            .build()
            .map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(|e| e.clone())
}

fn providers(backend: &Backend, batch: usize) -> Vec<ExecutionProviderDispatch> {
    let shape = |n: usize| format!("{INPUT_NAME}:{n}x15x10x9");
    // ONNX Runtime names cached engines by graph only: a different batch profile would
    // rebuild (minutes) and overwrite the engine, so each batch size gets its own directory
    let engine_dir = |dir: &PathBuf| {
        let d = dir.join(format!("batch{batch}"));
        // best effort: if it cannot be created, TensorRT reports the cache error itself
        let _ = std::fs::create_dir_all(&d);
        d
    };
    match backend {
        Backend::Cpu => vec![CPU::default().build()],
        Backend::Cuda { device } => vec![CUDA::default()
            .with_device_id(*device)
            .build()
            .error_on_failure()],
        Backend::TensorRt {
            device,
            fp16,
            cache_dir,
        } => vec![
            TensorRT::default()
                .with_device_id(*device)
                .with_fp16(*fp16)
                .with_engine_cache(true)
                .with_engine_cache_path(engine_dir(cache_dir).display())
                .with_timing_cache(true)
                .with_timing_cache_path(engine_dir(cache_dir).display())
                .with_profile_min_shapes(shape(1))
                .with_profile_opt_shapes(shape(batch))
                .with_profile_max_shapes(shape(batch))
                .build()
                .error_on_failure(),
            CUDA::default().with_device_id(*device).build(),
        ],
    }
}

impl OnnxEvaluator {
    pub fn new(cfg: OnnxConfig) -> Result<OnnxEvaluator, String> {
        let env = environment(cfg.dylib_path.as_deref())?;
        let e = |e: ort::Error| e.to_string();
        let mut b = Session::builder(env)
            .map_err(e)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|x| x.to_string())?;
        if cfg.threads > 0 {
            b = b
                .with_intra_threads(cfg.threads)
                .map_err(|x| x.to_string())?;
        }
        b = b
            .with_execution_providers(providers(&cfg.backend, cfg.batch_size.max(1)))
            .map_err(|x| format!("execution provider {}: {x}", cfg.backend.name()))?;
        let session = b
            .commit_from_file(&cfg.model)
            .map_err(|x| format!("loading {}: {x}", cfg.model.display()))?;

        let input_ok = session.inputs().iter().any(|i| i.name() == INPUT_NAME);
        let outs: Vec<&str> = session.outputs().iter().map(|o| o.name()).collect();
        if !input_ok || !outs.contains(&POLICY_NAME) {
            return Err(format!("model must have input `{INPUT_NAME}` and output `{POLICY_NAME}` (outputs: {outs:?})"));
        }
        let value_head = if outs.contains(&WDL_NAME) {
            ValueHead::Wdl
        } else if outs.contains(&VALUE_NAME) {
            ValueHead::Value
        } else {
            return Err(format!(
                "model needs a `{WDL_NAME}` or `{VALUE_NAME}` output (outputs: {outs:?})"
            ));
        };

        let md = session.metadata().map_err(e)?;
        let keys = md.custom_keys().map_err(e)?;
        let metadata: Vec<(String, String)> = keys
            .into_iter()
            .filter_map(|k| md.custom(&k).map(|v| (k, v)))
            .collect();
        drop(md);
        let get = |k: &str| {
            metadata
                .iter()
                .find(|(kk, _)| kk == k)
                .map(|(_, v)| v.as_str())
        };
        for (key, want) in [
            ("action_encoding_version", ACTION_ENCODING_V1),
            ("observation_encoding_version", OBSERVATION_ENCODING_V1),
        ] {
            match get(key) {
                Some(v) if v == want => {}
                Some(v) => return Err(format!("model {key} = {v}, engine expects {want}")),
                None => return Err(format!("model metadata lacks {key} (expected {want})")),
            }
        }
        let batch = cfg.batch_size.max(1);
        Ok(OnnxEvaluator {
            session,
            cfg,
            value_head,
            metadata,
            buf: vec![0.0; batch * OBS_V1_LEN],
            times: [0.0; 3],
            calls: 0,
        })
    }

    /// Evaluate `chunk` (at most `batch_size` positions), appending to `out`.
    fn run_chunk(&mut self, chunk: &[&Position], out: &mut FlatEval) -> Result<(), String> {
        let n = chunk.len();
        let rows = if self.cfg.fixed_shape {
            n.max(self.cfg.batch_size.max(1))
        } else {
            n
        };
        let t0 = std::time::Instant::now();
        let mut data = std::mem::take(&mut self.buf);
        data.clear();
        data.resize(rows * OBS_V1_LEN, 0.0);
        for (i, p) in chunk.iter().enumerate() {
            p.encode_v1_15planes(&mut data[i * OBS_V1_LEN..(i + 1) * OBS_V1_LEN]);
        }
        let input =
            Tensor::from_array(([rows, 15usize, 10, 9], data)).map_err(|e| e.to_string())?;
        let t1 = std::time::Instant::now();
        let outputs = self
            .session
            .run(ort::inputs![INPUT_NAME => input])
            .map_err(|e| e.to_string())?;
        let t2 = std::time::Instant::now();
        let (_, policy) = outputs[POLICY_NAME]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        if policy.len() != rows * NUM_ACTIONS {
            return Err(format!(
                "policy output has {} values, expected {}",
                policy.len(),
                rows * NUM_ACTIONS
            ));
        }
        out.policy.extend_from_slice(&policy[..n * NUM_ACTIONS]);
        match self.value_head {
            ValueHead::Value => {
                let (_, v) = outputs[VALUE_NAME]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?;
                if v.len() != rows {
                    return Err(format!("value output has {} values, expected {rows}", v.len()));
                }
                out.value.extend(v[..n].iter().map(|x| x.clamp(-1.0, 1.0)));
            }
            ValueHead::Wdl => {
                let (_, w) = outputs[WDL_NAME]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?;
                if w.len() != 3 * rows {
                    return Err(format!(
                        "wdl output has {} values, expected {}",
                        w.len(),
                        3 * rows
                    ));
                }
                out.value.extend(w[..3 * n].chunks(3).map(|l| {
                    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let e: Vec<f32> = l.iter().map(|x| (x - m).exp()).collect();
                    (e[0] - e[2]) / (e[0] + e[1] + e[2])
                }));
            }
        }
        let t3 = std::time::Instant::now();
        self.times[0] += (t1 - t0).as_secs_f64();
        self.times[1] += (t2 - t1).as_secs_f64();
        self.times[2] += (t3 - t2).as_secs_f64();
        self.calls += 1;
        Ok(())
    }

    /// Evaluate into flat buffers, reporting runtime errors instead of panicking.
    pub fn try_evaluate_flat(&mut self, batch: &[&Position]) -> Result<FlatEval, String> {
        let max = self.cfg.batch_size.max(1);
        let mut out = FlatEval {
            policy: Vec::with_capacity(batch.len() * NUM_ACTIONS),
            value: Vec::with_capacity(batch.len()),
        };
        for chunk in batch.chunks(max) {
            self.run_chunk(chunk, &mut out)?;
        }
        Ok(out)
    }

    /// Evaluate, reporting runtime errors instead of panicking.
    pub fn try_evaluate(&mut self, batch: &[&Position]) -> Result<Vec<EvalOutput>, String> {
        self.try_evaluate_flat(batch).map(FlatEval::into_outputs)
    }
}

impl Evaluator for OnnxEvaluator {
    fn evaluate(&mut self, batch: &[&Position]) -> Vec<EvalOutput> {
        self.try_evaluate(batch)
            .unwrap_or_else(|e| panic!("ONNX evaluation failed: {e}"))
    }
    fn evaluate_flat(&mut self, batch: &[&Position]) -> FlatEval {
        self.try_evaluate_flat(batch)
            .unwrap_or_else(|e| panic!("ONNX evaluation failed: {e}"))
    }
    fn preferred_batch_size(&self) -> usize {
        self.cfg.batch_size.max(1)
    }
    fn name(&self) -> String {
        let id = self
            .metadata
            .iter()
            .find(|(k, _)| k == "checkpoint_id")
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| {
                self.cfg
                    .model
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default()
            });
        format!("onnx({id},{})", self.cfg.backend.name())
    }
    fn profile(&self) -> Option<String> {
        Some(format!(
            "onnx runs {} encode {:.1}s run {:.1}s extract {:.1}s",
            self.calls, self.times[0], self.times[1], self.times[2]
        ))
    }
}
