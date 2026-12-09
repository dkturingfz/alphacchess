//! Evaluator interface between the search and a policy/value network.
//!
//! The search hands a batch of positions to an [`Evaluator`] and gets back, per position,
//! policy logits over the 8100 `v1_8100_from_to` actions and a value in [-1, 1] from the
//! side to move's point of view. Masking to legal moves and softmax are the search's job.
//!
//! Implementations here:
//! * [`UniformEvaluator`] - all logits 0, value 0 (pure search, tests)
//! * [`RandomMlp`] - seeded, untrained MLP over the `v1_15planes` encoding; stands in for
//!   a real network so the whole chain (encode -> batch eval -> search) runs end to end.
//!
//! The ONNX Runtime backend (`ort`, CUDA / TensorRT) will implement the same trait.

use xq_core::{Position, NUM_ACTIONS, OBS_V1_LEN};

#[cfg(feature = "onnx")]
pub mod onnx;

#[derive(Clone, Debug)]
pub struct EvalOutput {
    /// Logits over all 8100 actions (only legal ones are used by the search).
    pub policy_logits: Vec<f32>,
    /// Expected outcome for the side to move, in [-1, 1].
    pub value: f32,
}

/// A batch of evaluations in two flat buffers (one copy out of the network instead of one
/// allocation per position): row `i` has logits `policy[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]`
/// and value `value[i]`.
#[derive(Clone, Debug, Default)]
pub struct FlatEval {
    pub policy: Vec<f32>,
    pub value: Vec<f32>,
}

impl FlatEval {
    pub fn len(&self) -> usize {
        self.value.len()
    }
    pub fn is_empty(&self) -> bool {
        self.value.is_empty()
    }
    pub fn from_outputs(outs: Vec<EvalOutput>) -> FlatEval {
        let mut f = FlatEval {
            policy: Vec::with_capacity(outs.len() * NUM_ACTIONS),
            value: Vec::with_capacity(outs.len()),
        };
        for o in outs {
            assert_eq!(o.policy_logits.len(), NUM_ACTIONS);
            f.policy.extend_from_slice(&o.policy_logits);
            f.value.push(o.value);
        }
        f
    }
    pub fn into_outputs(self) -> Vec<EvalOutput> {
        self.policy
            .chunks_exact(NUM_ACTIONS)
            .zip(self.value)
            .map(|(p, value)| EvalOutput {
                policy_logits: p.to_vec(),
                value,
            })
            .collect()
    }
}

pub trait Evaluator {
    /// Evaluate a batch of positions (same order in the output).
    fn evaluate(&mut self, batch: &[&Position]) -> Vec<EvalOutput>;
    /// Same as [`Evaluator::evaluate`], in flat buffers.
    fn evaluate_flat(&mut self, batch: &[&Position]) -> FlatEval {
        FlatEval::from_outputs(self.evaluate(batch))
    }
    /// Preferred batch size (the search may send fewer).
    fn preferred_batch_size(&self) -> usize {
        1
    }
    /// Short identifier recorded in search metadata.
    fn name(&self) -> String;
    /// Cumulative timing breakdown (for profiling), if the evaluator keeps one.
    fn profile(&self) -> Option<String> {
        None
    }
}

/// Uniform policy, zero value.
#[derive(Default)]
pub struct UniformEvaluator;

impl Evaluator for UniformEvaluator {
    fn evaluate(&mut self, batch: &[&Position]) -> Vec<EvalOutput> {
        batch
            .iter()
            .map(|_| EvalOutput {
                policy_logits: vec![0.0; NUM_ACTIONS],
                value: 0.0,
            })
            .collect()
    }
    fn name(&self) -> String {
        "uniform".into()
    }
}

/// Deterministic pseudo-random number generator (splitmix64) for weight init.
struct SplitMix(u64);
impl SplitMix {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [-1, 1).
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Untrained two-layer MLP: 1350 inputs -> `hidden` ReLU -> (8100 policy logits, tanh value).
pub struct RandomMlp {
    hidden: usize,
    w1: Vec<f32>, // hidden x OBS_V1_LEN
    b1: Vec<f32>,
    wp: Vec<f32>, // NUM_ACTIONS x hidden
    bp: Vec<f32>,
    wv: Vec<f32>, // hidden
    bv: f32,
    seed: u64,
    batch_size: usize,
    buf: Vec<f32>,
}

impl RandomMlp {
    pub fn new(seed: u64, hidden: usize, batch_size: usize) -> RandomMlp {
        let mut rng = SplitMix(seed ^ 0xA076_1D64_78BD_642F);
        let s1 = 1.0 / (OBS_V1_LEN as f32).sqrt();
        let s2 = 1.0 / (hidden as f32).sqrt();
        let mut gen =
            |n: usize, scale: f32| (0..n).map(|_| rng.next_f32() * scale).collect::<Vec<f32>>();
        let w1 = gen(hidden * OBS_V1_LEN, s1);
        let b1 = gen(hidden, 0.1);
        let wp = gen(NUM_ACTIONS * hidden, s2);
        let bp = gen(NUM_ACTIONS, 0.1);
        let wv = gen(hidden, s2);
        let bv = 0.0;
        RandomMlp {
            hidden,
            w1,
            b1,
            wp,
            bp,
            wv,
            bv,
            seed,
            batch_size: batch_size.max(1),
            buf: vec![0.0; OBS_V1_LEN],
        }
    }

    fn forward(&mut self, pos: &Position) -> EvalOutput {
        pos.encode_v1_15planes(&mut self.buf);
        let mut h = self.b1.clone();
        for (j, hj) in h.iter_mut().enumerate() {
            let row = &self.w1[j * OBS_V1_LEN..(j + 1) * OBS_V1_LEN];
            let mut acc = 0.0f32;
            for (x, w) in self.buf.iter().zip(row) {
                if *x != 0.0 {
                    acc += x * w;
                }
            }
            *hj = (*hj + acc).max(0.0);
        }
        let mut logits = self.bp.clone();
        for (a, l) in logits.iter_mut().enumerate() {
            let row = &self.wp[a * self.hidden..(a + 1) * self.hidden];
            *l += row.iter().zip(&h).map(|(w, x)| w * x).sum::<f32>();
        }
        let v = self.bv + self.wv.iter().zip(&h).map(|(w, x)| w * x).sum::<f32>();
        EvalOutput {
            policy_logits: logits,
            value: v.tanh(),
        }
    }
}

impl Evaluator for RandomMlp {
    fn evaluate(&mut self, batch: &[&Position]) -> Vec<EvalOutput> {
        batch.iter().map(|p| self.forward(p)).collect()
    }
    fn preferred_batch_size(&self) -> usize {
        self.batch_size
    }
    fn name(&self) -> String {
        format!("random_mlp(seed={},hidden={})", self.seed, self.hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xq_core::RulesVersion;

    #[test]
    fn random_mlp_is_deterministic_and_bounded() {
        let p = Position::startpos(RulesVersion::V2);
        let a = RandomMlp::new(7, 32, 8).evaluate(&[&p]);
        let b = RandomMlp::new(7, 32, 8).evaluate(&[&p]);
        assert_eq!(a[0].policy_logits, b[0].policy_logits);
        assert_eq!(a[0].value, b[0].value);
        assert!(a[0].value.abs() <= 1.0);
        assert_eq!(a[0].policy_logits.len(), NUM_ACTIONS);
        let c = RandomMlp::new(8, 32, 8).evaluate(&[&p]);
        assert_ne!(a[0].policy_logits, c[0].policy_logits);
    }
}
