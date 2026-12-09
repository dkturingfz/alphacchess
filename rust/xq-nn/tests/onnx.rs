//! ONNX backend parity: Rust (encoder + ONNX Runtime via `ort`) must reproduce the outputs
//! that onnxruntime-Python computes on the Python reference encoding.
//!
//! Needs `ORT_DYLIB_PATH` and the fixtures from
//! `python scripts/make_test_onnx_model.py --out rust/target/onnx_test`
//! (or `XQ_ONNX_TEST_DIR`); skipped otherwise. Run: `make onnx-test`.
#![cfg(feature = "onnx")]

use std::path::PathBuf;

use xq_core::{Position, RulesVersion};
use xq_nn::onnx::{Backend, OnnxConfig, OnnxEvaluator};
use xq_nn::Evaluator;

fn fixtures() -> Option<PathBuf> {
    let dir = std::env::var_os("XQ_ONNX_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/onnx_test"));
    if std::env::var_os("ORT_DYLIB_PATH").is_none() || !dir.join("expected.json").exists() {
        eprintln!("skipping ONNX tests: ORT_DYLIB_PATH or fixtures missing");
        return None;
    }
    Some(dir)
}

fn cfg(model: PathBuf, batch: usize) -> OnnxConfig {
    OnnxConfig {
        model,
        backend: Backend::Cpu,
        batch_size: batch,
        threads: 1,
        dylib_path: None,
        fixed_shape: false,
    }
}

#[test]
fn onnx_outputs_match_python_onnxruntime() {
    let Some(dir) = fixtures() else { return };
    let exp: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
    let fens: Vec<String> = exp["fens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f.as_str().unwrap().to_string())
        .collect();
    let positions: Vec<Position> = fens
        .iter()
        .map(|f| Position::from_fen(f, RulesVersion::V2).unwrap())
        .collect();
    let refs: Vec<&Position> = positions.iter().collect();
    // fixed_shape pads the last chunk (2 of 5 rows): the padding must not change the results
    for (fixed_shape, (model, want)) in [false, true]
        .into_iter()
        .flat_map(|f| exp["models"].as_object().unwrap().iter().map(move |m| (f, m)))
    {
        // batch 5 < 12 positions: exercises chunking
        let mut ev = OnnxEvaluator::new(OnnxConfig {
            fixed_shape,
            ..cfg(dir.join(model), 5)
        })
        .unwrap();
        assert!(ev.name().contains("test_"), "{}", ev.name());
        let got = ev.evaluate(&refs);
        assert_eq!(got.len(), fens.len());
        for (i, g) in got.iter().enumerate() {
            let pol = want["policy_logits"][i].as_array().unwrap();
            let max_diff = pol
                .iter()
                .zip(&g.policy_logits)
                .map(|(a, b)| (a.as_f64().unwrap() as f32 - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "{model} pos {i}: policy diff {max_diff}");
            let v = want["value"][i].as_f64().unwrap() as f32;
            assert!(
                (v - g.value).abs() < 1e-5,
                "{model} pos {i}: value {v} vs {}",
                g.value
            );
        }
    }
}

#[test]
fn wrong_encoding_metadata_is_refused() {
    let Some(dir) = fixtures() else { return };
    let err = OnnxEvaluator::new(cfg(dir.join("test_bad_metadata.onnx"), 4))
        .err()
        .expect("must refuse");
    assert!(err.contains("action_encoding_version"), "{err}");
}

#[test]
fn search_runs_on_onnx_evaluator() {
    let Some(dir) = fixtures() else { return };
    let mut ev = OnnxEvaluator::new(cfg(dir.join("test_wdl.onnx"), 16)).unwrap();
    let p = Position::startpos(RulesVersion::V2);
    let r = xq_search::search(&p, &mut ev, &xq_search::SearchParams::default(), 200);
    assert_eq!(r.stats.playouts, 200);
    assert!(r.best_action.is_some());
}
