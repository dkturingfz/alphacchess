//! PyO3 bindings: `xq_core.Position`, mirroring the Python `XiangqiState` API names.

use crate::position::{decode_action, encode_action, Position, RulesVersion};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass(name = "Position", module = "xq_core")]
#[derive(Clone)]
struct PyPosition {
    inner: Position,
}

fn parse_rules(rules_version: &str) -> PyResult<RulesVersion> {
    RulesVersion::parse(rules_version).ok_or_else(|| {
        PyValueError::new_err(format!("Unsupported rules_version {rules_version:?}"))
    })
}

#[pymethods]
impl PyPosition {
    #[new]
    #[pyo3(signature = (fen=None, rules_version="v2_pikafish_compat"))]
    fn new(fen: Option<&str>, rules_version: &str) -> PyResult<Self> {
        let rules = parse_rules(rules_version)?;
        let inner = Position::from_fen(fen.unwrap_or(crate::START_FEN), rules)
            .map_err(PyValueError::new_err)?;
        Ok(PyPosition { inner })
    }

    fn to_fen(&self) -> String {
        self.inner.to_fen()
    }
    #[getter]
    fn rules_version(&self) -> &'static str {
        self.inner.rules().as_str()
    }
    /// +1 Red, -1 Black (Python reference convention).
    fn current_player(&self) -> i8 {
        self.inner.side_to_move().sign()
    }
    #[getter]
    fn rule60(&self) -> u16 {
        self.inner.rule60()
    }
    fn in_check(&self) -> bool {
        self.inner.in_check()
    }
    fn key(&self) -> u64 {
        self.inner.key()
    }
    fn game_ply(&self) -> usize {
        self.inner.game_ply()
    }
    fn legal_actions(&self) -> Vec<u16> {
        self.inner.legal_actions()
    }
    fn apply_action(&mut self, action: u16) -> PyResult<()> {
        if action >= 8100 {
            return Err(PyValueError::new_err(format!("Illegal action {action}")));
        }
        let (f, t) = decode_action(action);
        if !self.inner.is_legal(f, t) {
            return Err(PyValueError::new_err(format!("Illegal action {action}")));
        }
        self.inner.make_move(f, t);
        Ok(())
    }
    fn undo(&mut self) {
        self.inner.unmake_move();
    }
    fn is_terminal(&self) -> bool {
        self.inner.outcome().is_some()
    }
    fn terminal_reason(&self) -> &'static str {
        self.inner.outcome().map_or("none", |o| o.reason.as_str())
    }
    /// [red, black] returns, as in the Python reference.
    fn returns(&self) -> Vec<f64> {
        match self.inner.outcome() {
            Some(o) if o.winner > 0 => vec![1.0, -1.0],
            Some(o) if o.winner < 0 => vec![-1.0, 1.0],
            _ => vec![0.0, 0.0],
        }
    }
    /// `v1_15planes` observation as nested lists [15][10][9] of ints, like the Python reference.
    fn observation_tensor(&self) -> Vec<Vec<Vec<i32>>> {
        let mut buf = vec![0.0f32; crate::OBS_V1_LEN];
        self.inner.encode_v1_15planes(&mut buf);
        (0..crate::OBS_V1_PLANES)
            .map(|pl| {
                (0..10)
                    .map(|r| (0..9).map(|c| buf[pl * 90 + r * 9 + c] as i32).collect())
                    .collect()
            })
            .collect()
    }
    fn perft(&mut self, depth: u32) -> u64 {
        self.inner.perft(depth)
    }
    fn clone(&self) -> Self {
        self.clone_inner()
    }
    fn __repr__(&self) -> String {
        format!(
            "Position('{}', rules_version='{}')",
            self.inner.to_fen(),
            self.inner.rules().as_str()
        )
    }
}

impl PyPosition {
    fn clone_inner(&self) -> Self {
        PyPosition {
            inner: self.inner.clone(),
        }
    }
}

#[pyfunction]
fn encode(from_sq: u8, to_sq: u8) -> u16 {
    encode_action(from_sq, to_sq)
}

#[pymodule]
fn xq_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPosition>()?;
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    m.add("START_FEN", crate::START_FEN)?;
    Ok(())
}
