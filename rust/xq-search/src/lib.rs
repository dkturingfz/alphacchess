//! Single-threaded PUCT Monte Carlo tree search, modelled on Lc0's search
//! (see `docs/lc0_audit.md`), adapted to Xiangqi rules.
//!
//! * Selection: `Q + U`, `U = cpuct(N) * P * sqrt(max(children_visits, 1)) / (1 + n + n_in_flight)`
//!   with Lc0's growing `cpuct(N) = init + factor * ln((N + base) / base)`, and the FPU
//!   reduction strategy for unvisited children (`fpu = -Q(parent) - r * sqrt(visited_policy)`).
//! * Minibatches: leaves are gathered with in-flight counts until the batch is full or a
//!   collision (selecting a leaf already waiting for evaluation) occurs, then evaluated
//!   together by the [`Evaluator`].
//! * Terminal detection: every new leaf is judged with `Position::outcome_at_ply(depth)`,
//!   i.e. Pikafish's search-time rule judgement: repetitions whose whole cycle lies inside
//!   the tree are judged at the second occurrence (perpetual check / chase / draw), cycles
//!   crossing the root need the third occurrence like the game itself. Lc0's
//!   "two-fold = draw" shortcut is NOT used: it is wrong for Xiangqi.
//! * The tree is a plain tree (no transposition DAG), because the Xiangqi verdict of a
//!   position depends on its path. A terminal verdict is cached in its node, which is valid
//!   since a node's depth and path never change while the root stays put. When the root
//!   moves ([`Search::advance`], tree reuse in self-play), cached verdicts are dropped and
//!   re-judged on the next visit: a repetition cycle that lay inside the tree may now cross
//!   the root, which needs one more occurrence (a verdict can vanish, never appear).
//! * Step API for self-play: [`Search::gather`] collects up to N leaves, the caller evaluates
//!   them (possibly batched with other games' leaves) and hands the outputs to
//!   [`Search::apply`]. [`Search::run_limited`] is the same loop with its own evaluator.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use xq_core::{decode_action, Position, Reason, NUM_ACTIONS};
use xq_nn::{EvalOutput, Evaluator};

#[derive(Clone, Debug)]
pub struct SearchParams {
    pub cpuct_init: f32,
    pub cpuct_base: f32,
    pub cpuct_factor: f32,
    /// FPU reduction for unvisited children (Lc0 `--fpu-value` with strategy `reduction`).
    pub fpu_reduction: f32,
    /// Policy softmax temperature (Lc0 `--policy-softmax-temp`).
    pub policy_softmax_temp: f32,
    /// Leaves gathered per evaluator call (0 = evaluator's preferred batch size).
    pub minibatch_size: usize,
    /// Collisions tolerated while gathering one minibatch before it is sent early.
    pub max_collisions: usize,
}

impl Default for SearchParams {
    fn default() -> Self {
        // Lc0 defaults (v0.31).
        SearchParams {
            cpuct_init: 1.745,
            cpuct_base: 38739.0,
            cpuct_factor: 3.894,
            fpu_reduction: 0.330,
            policy_softmax_temp: 1.359,
            minibatch_size: 0,
            max_collisions: 1,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
enum NodeState {
    Unexpanded,
    Expanded,
    /// Terminal; value from the point of view of the side that moved INTO the node.
    Terminal(f32, Reason),
}

#[derive(Clone, Debug)]
struct Node {
    parent: u32,
    action: u16,
    prior: f32,
    /// Completed visits.
    n: u32,
    n_in_flight: u32,
    /// Sum of values from the point of view of the side that moved INTO this node.
    w: f64,
    /// Raw network value for the side to move at this node (NaN until expanded).
    orig_q: f32,
    first_child: u32,
    num_children: u16,
    state: NodeState,
}

const NO_PARENT: u32 = u32::MAX;

impl Node {
    fn new(parent: u32, action: u16, prior: f32) -> Node {
        Node {
            parent,
            action,
            prior,
            n: 0,
            n_in_flight: 0,
            w: 0.0,
            orig_q: f32::NAN,
            first_child: 0,
            num_children: 0,
            state: NodeState::Unexpanded,
        }
    }
    fn q(&self) -> f32 {
        if self.n == 0 {
            0.0
        } else {
            (self.w / self.n as f64) as f32
        }
    }
}

#[derive(Clone, Debug)]
pub struct ChildStats {
    pub action: u16,
    pub prior: f32,
    pub visits: u32,
    /// Mean value for the side to move at the root.
    pub q: f32,
}

#[derive(Clone, Debug, Default)]
pub struct SearchStats {
    /// Completed playouts (root visits).
    pub playouts: u32,
    pub nodes: usize,
    pub nn_evals: u64,
    pub batches: u64,
    pub collisions: u64,
    /// Terminal leaves met during the search, by reason (each terminal visit counted).
    pub terminal_visits: BTreeMap<&'static str, u64>,
    pub max_depth: usize,
    pub elapsed_s: f64,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    /// Most visited root move (ties: higher prior). `None` if the root is terminal.
    pub best_action: Option<u16>,
    /// Root value for the side to move (evaluator's view, refined by search).
    pub root_q: f32,
    /// Raw network value of the root for the side to move (`None` if never evaluated).
    pub root_orig_q: Option<f32>,
    pub children: Vec<ChildStats>,
    /// Principal variation: most-visited path from the root.
    pub pv: Vec<u16>,
    pub stats: SearchStats,
}

/// When to stop a search. The search stops at the first limit reached; checks of the
/// deadline and the stop flag happen between minibatches.
#[derive(Default)]
pub struct Limits<'a> {
    /// Root playouts (`None` = unbounded; then a deadline or stop flag is required).
    pub visits: Option<u32>,
    pub deadline: Option<Instant>,
    pub stop: Option<&'a AtomicBool>,
}

/// One search tree rooted at a position (its game history is kept for rule judgement).
pub struct Search {
    params: SearchParams,
    root_pos: Position,
    nodes: Vec<Node>,
    stats: SearchStats,
}

/// A leaf waiting for evaluation (from [`Search::gather`]).
pub struct PendingLeaf {
    node: u32,
    pub pos: Position,
}

impl Search {
    pub fn new(root: &Position, params: SearchParams) -> Search {
        Search {
            params,
            root_pos: root.clone(),
            nodes: vec![Node::new(NO_PARENT, 0, 1.0)],
            stats: SearchStats::default(),
        }
    }

    fn cpuct(&self, n: u32) -> f32 {
        let p = &self.params;
        p.cpuct_init + p.cpuct_factor * ((n as f32 + p.cpuct_base) / p.cpuct_base).ln()
    }

    fn children(&self, idx: u32) -> std::ops::Range<usize> {
        let nd = &self.nodes[idx as usize];
        nd.first_child as usize..nd.first_child as usize + nd.num_children as usize
    }

    /// PUCT child selection at an expanded node.
    fn select_child(&self, idx: u32) -> u32 {
        let nd = &self.nodes[idx as usize];
        let children_visits = nd.n.saturating_sub(1).max(1) as f32;
        let cpuct_sqrt = self.cpuct(nd.n) * children_visits.sqrt();
        let range = self.children(idx);
        let visited_policy: f32 = self.nodes[range.clone()]
            .iter()
            .filter(|c| c.n > 0)
            .map(|c| c.prior)
            .sum();
        // Parent Q from the point of view of the side to move at `idx`.
        let parent_q = if idx == 0 {
            self.root_q_estimate()
        } else {
            -nd.q()
        };
        let fpu = parent_q - self.params.fpu_reduction * visited_policy.sqrt();
        let mut best = range.start;
        let mut best_score = f32::NEG_INFINITY;
        for ci in range {
            let c = &self.nodes[ci];
            let q = if c.n > 0 { c.q() } else { fpu };
            let u = cpuct_sqrt * c.prior / (1.0 + (c.n + c.n_in_flight) as f32);
            let s = q + u;
            if s > best_score {
                best_score = s;
                best = ci;
            }
        }
        best as u32
    }

    /// Root value for the side to move at the root.
    fn root_q_estimate(&self) -> f32 {
        // Root w is stored from the (virtual) mover-into-root's view, like every node.
        -self.nodes[0].q()
    }

    /// Descend from the root to a leaf, adding in-flight counts on the way.
    /// Returns the leaf node index, its depth and the action path.
    fn select_leaf(&mut self, path: &mut Vec<u16>) -> (u32, usize) {
        path.clear();
        let mut idx = 0u32;
        loop {
            self.nodes[idx as usize].n_in_flight += 1;
            match self.nodes[idx as usize].state {
                NodeState::Expanded => {
                    idx = self.select_child(idx);
                    path.push(self.nodes[idx as usize].action);
                }
                _ => return (idx, path.len()),
            }
        }
    }

    fn cancel_in_flight(&mut self, mut idx: u32) {
        while idx != NO_PARENT {
            self.nodes[idx as usize].n_in_flight -= 1;
            idx = self.nodes[idx as usize].parent;
        }
    }

    /// Back up `v` (point of view of the side that moved into `idx`) to the root.
    fn backup(&mut self, mut idx: u32, mut v: f32) {
        while idx != NO_PARENT {
            let nd = &mut self.nodes[idx as usize];
            nd.n_in_flight -= 1;
            nd.n += 1;
            nd.w += v as f64;
            v = -v;
            idx = nd.parent;
        }
        self.stats.playouts = self.nodes[0].n;
    }

    fn position_at(&self, path: &[u16]) -> Position {
        let mut pos = self.root_pos.clone();
        for &a in path {
            let (f, t) = decode_action(a);
            pos.make_move(f, t);
        }
        pos
    }

    /// Expand `idx` with the evaluator's policy; returns the value for the side that moved
    /// into the node.
    fn expand(&mut self, idx: u32, pos: &Position, logits: &[f32], value: f32) -> f32 {
        debug_assert_eq!(logits.len(), NUM_ACTIONS);
        let actions = pos.legal_actions();
        debug_assert!(!actions.is_empty(), "non-terminal leaf without legal moves");
        let inv_t = 1.0 / self.params.policy_softmax_temp;
        let max_l = actions
            .iter()
            .map(|&a| logits[a as usize])
            .fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = actions
            .iter()
            .map(|&a| ((logits[a as usize] - max_l) * inv_t).exp())
            .collect();
        let sum: f32 = exps.iter().sum();
        let first = self.nodes.len() as u32;
        for (&a, e) in actions.iter().zip(exps) {
            self.nodes.push(Node::new(idx, a, e / sum));
        }
        let nd = &mut self.nodes[idx as usize];
        nd.orig_q = value;
        nd.first_child = first;
        nd.num_children = actions.len() as u16;
        nd.state = NodeState::Expanded;
        -value
    }

    /// Run until the root has `visits` completed playouts.
    pub fn run(&mut self, evaluator: &mut dyn Evaluator, visits: u32) -> SearchResult {
        self.run_limited(
            evaluator,
            &Limits {
                visits: Some(visits),
                ..Limits::default()
            },
        )
    }

    /// Search until a limit in `limits` is reached.
    pub fn run_limited(&mut self, evaluator: &mut dyn Evaluator, limits: &Limits) -> SearchResult {
        assert!(
            limits.visits.is_some() || limits.deadline.is_some() || limits.stop.is_some(),
            "unbounded search"
        );
        let visits = limits.visits.unwrap_or(u32::MAX - 1);
        let t0 = Instant::now();
        if self.root_pos.outcome().is_some() {
            return self.result(t0);
        }
        let batch_size = match self.params.minibatch_size {
            0 => evaluator.preferred_batch_size().max(1),
            n => n,
        };
        while self.nodes[0].n < visits {
            // Always finish at least the root evaluation so a best move exists.
            if self.nodes[0].n > 1 {
                if limits.stop.is_some_and(|f| f.load(Ordering::Relaxed)) {
                    break;
                }
                if limits.deadline.is_some_and(|d| Instant::now() >= d) {
                    break;
                }
            }
            let leaves = self.gather(batch_size, visits);
            if leaves.is_empty() {
                continue;
            }
            let batch: Vec<&Position> = leaves.iter().map(|l| &l.pos).collect();
            let outs = evaluator.evaluate(&batch);
            self.apply(&leaves, &outs);
        }
        self.result(t0)
    }

    /// Collect up to `max_leaves` leaves needing evaluation, stopping early so the root
    /// ends with exactly `visits` playouts. Terminal leaves are backed up on the spot. An
    /// empty result means the root has reached `visits` (or is itself terminal and has
    /// been visited `visits` times).
    pub fn gather(&mut self, max_leaves: usize, visits: u32) -> Vec<PendingLeaf> {
        let mut leaves: Vec<PendingLeaf> = Vec::new();
        let mut path = Vec::new();
        let mut collisions = 0;
        // Pending leaves count toward the budget, so the root ends with exactly `visits`.
        while leaves.len() < max_leaves.max(1)
            && (self.nodes[0].n as usize + leaves.len()) < visits as usize
        {
            let (idx, depth) = self.select_leaf(&mut path);
            self.stats.max_depth = self.stats.max_depth.max(depth);
            if let NodeState::Terminal(v, reason) = self.nodes[idx as usize].state {
                *self
                    .stats
                    .terminal_visits
                    .entry(reason.as_str())
                    .or_insert(0) += 1;
                self.backup(idx, v);
                continue;
            }
            if self.nodes[idx as usize].n_in_flight > 1 {
                // Leaf already waiting for evaluation in this batch.
                self.cancel_in_flight(idx);
                self.stats.collisions += 1;
                collisions += 1;
                // (A pending leaf is always in `leaves`, so the batch is non-empty here.)
                if collisions > self.params.max_collisions {
                    break;
                }
                continue;
            }
            let pos = self.position_at(&path);
            if let Some(o) = pos.outcome_at_ply(depth) {
                // Value for the side that moved into the leaf (= opposite of side to move).
                let v = -(o.winner as f32) * pos.side_to_move().sign() as f32;
                self.nodes[idx as usize].state = NodeState::Terminal(v, o.reason);
                *self
                    .stats
                    .terminal_visits
                    .entry(o.reason.as_str())
                    .or_insert(0) += 1;
                self.backup(idx, v);
                continue;
            }
            leaves.push(PendingLeaf { node: idx, pos });
        }
        leaves
    }

    /// Expand and back up `leaves` (from the last [`Search::gather`]) with their
    /// evaluations, in the same order.
    pub fn apply(&mut self, leaves: &[PendingLeaf], outs: &[EvalOutput]) {
        assert_eq!(
            outs.len(),
            leaves.len(),
            "evaluator returned a wrong batch size"
        );
        self.stats.nn_evals += leaves.len() as u64;
        self.stats.batches += 1;
        for (leaf, out) in leaves.iter().zip(outs) {
            let v = self.expand(
                leaf.node,
                &leaf.pos,
                &out.policy_logits,
                out.value.clamp(-1.0, 1.0),
            );
            self.backup(leaf.node, v);
        }
    }

    /// [`Search::apply`] with evaluations in flat buffers: leaf `i` has logits
    /// `policy[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]` and value `values[i]`.
    pub fn apply_flat(&mut self, leaves: &[PendingLeaf], policy: &[f32], values: &[f32]) {
        assert!(
            values.len() == leaves.len() && policy.len() == leaves.len() * NUM_ACTIONS,
            "evaluator returned a wrong batch size"
        );
        self.stats.nn_evals += leaves.len() as u64;
        self.stats.batches += 1;
        for ((leaf, logits), value) in leaves
            .iter()
            .zip(policy.chunks_exact(NUM_ACTIONS))
            .zip(values)
        {
            let v = self.expand(leaf.node, &leaf.pos, logits, value.clamp(-1.0, 1.0));
            self.backup(leaf.node, v);
        }
    }

    /// Completed playouts at the root.
    pub fn root_visits(&self) -> u32 {
        self.nodes[0].n
    }

    /// The position at the root (with its game history).
    pub fn root_position(&self) -> &Position {
        &self.root_pos
    }

    /// Number of root children once the root is expanded (0 before).
    pub fn root_children(&self) -> usize {
        match self.nodes[0].state {
            NodeState::Expanded => self.nodes[0].num_children as usize,
            _ => 0,
        }
    }

    /// Mix `noise` (one value per root child, in child order, summing to 1) into the root
    /// priors: `p = (1 - eps) * p + eps * noise` (AlphaZero Dirichlet exploration noise).
    pub fn add_root_noise(&mut self, noise: &[f32], eps: f32) {
        let range = self.children(0);
        assert_eq!(noise.len(), range.len(), "one noise value per root child");
        for (ci, &x) in range.zip(noise) {
            let c = &mut self.nodes[ci];
            c.prior = (1.0 - eps) * c.prior + eps * x;
        }
    }

    /// Play `action` from the root and keep its subtree as the new tree (tree reuse).
    /// Cached terminal verdicts in the kept subtree are dropped and re-judged on their
    /// next visit (see the module notes); visit counts and values are kept.
    pub fn advance(&mut self, action: u16) {
        assert!(
            self.nodes.iter().all(|n| n.n_in_flight == 0),
            "advance with leaves in flight"
        );
        let child = self
            .children(0)
            .find(|&ci| self.nodes[ci].action == action);
        let mut kept = Vec::new();
        // kept nodes whose cached terminal verdict is dropped (see below)
        let mut rejudge: Vec<u32> = Vec::new();
        if let Some(c) = child {
            let mut root = self.nodes[c].clone();
            root.parent = NO_PARENT;
            root.action = 0;
            root.prior = 1.0;
            kept.push(root);
            let mut queue = std::collections::VecDeque::from([(c as u32, 0u32)]);
            while let Some((old, new)) = queue.pop_front() {
                let o = &self.nodes[old as usize];
                match o.state {
                    NodeState::Expanded => {
                        let first = kept.len() as u32;
                        for ci in self.children(old) {
                            let mut n = self.nodes[ci].clone();
                            n.parent = new;
                            kept.push(n);
                            queue.push_back((ci as u32, first + (ci - o.first_child as usize) as u32));
                        }
                        kept[new as usize].first_child = first;
                    }
                    // A repetition verdict depends on the path from the root, which is about
                    // to change (a cycle may now cross the root): judge the node again.
                    NodeState::Terminal(..) => {
                        kept[new as usize].state = NodeState::Unexpanded;
                        rejudge.push(new);
                    }
                    NodeState::Unexpanded => {}
                }
            }
            // The visits that went to a dropped verdict leave the tree with it: otherwise an
            // unexpanded node could carry visits (as the new root: a search budget already
            // spent with no children to choose from) and its ancestors would count values
            // that no longer hold.
            for &k in &rejudge {
                let (n, w) = (kept[k as usize].n, kept[k as usize].w);
                kept[k as usize].n = 0;
                kept[k as usize].w = 0.0;
                // the parent saw -w, the grandparent +w, ...
                let mut sw = -w;
                let mut p = kept[k as usize].parent;
                while p != NO_PARENT {
                    let nd = &mut kept[p as usize];
                    nd.n -= n;
                    nd.w -= sw;
                    sw = -sw;
                    p = nd.parent;
                }
            }
        } else {
            kept.push(Node::new(NO_PARENT, 0, 1.0));
        }
        let (f, t) = decode_action(action);
        self.root_pos.make_move(f, t);
        self.nodes = kept;
        self.stats = SearchStats::default();
    }

    /// Current result without searching further.
    pub fn snapshot(&mut self) -> SearchResult {
        self.result(Instant::now())
    }

    fn pv(&self) -> Vec<u16> {
        let mut pv = Vec::new();
        let mut idx = 0u32;
        loop {
            let best = self
                .children(idx)
                .filter(|&ci| self.nodes[ci].n > 0)
                .max_by(|&a, &b| {
                    let (x, y) = (&self.nodes[a], &self.nodes[b]);
                    x.n.cmp(&y.n).then(x.prior.total_cmp(&y.prior))
                });
            match best {
                Some(ci) => {
                    pv.push(self.nodes[ci].action);
                    idx = ci as u32;
                }
                None => return pv,
            }
        }
    }

    fn result(&mut self, t0: Instant) -> SearchResult {
        self.stats.nodes = self.nodes.len();
        self.stats.elapsed_s += t0.elapsed().as_secs_f64();
        let children: Vec<ChildStats> = self
            .children(0)
            .map(|ci| {
                let c = &self.nodes[ci];
                ChildStats {
                    action: c.action,
                    prior: c.prior,
                    visits: c.n,
                    q: c.q(),
                }
            })
            .collect();
        let best_action = children
            .iter()
            .max_by(|a, b| a.visits.cmp(&b.visits).then(a.prior.total_cmp(&b.prior)))
            .map(|c| c.action);
        let pv = self.pv();
        SearchResult {
            best_action,
            pv,
            root_q: self.root_q_estimate(),
            root_orig_q: Some(self.nodes[0].orig_q).filter(|q| !q.is_nan()),
            children,
            stats: self.stats.clone(),
        }
    }
}

/// Convenience: build a tree at `root` and search `visits` playouts.
pub fn search(
    root: &Position,
    evaluator: &mut dyn Evaluator,
    params: &SearchParams,
    visits: u32,
) -> SearchResult {
    Search::new(root, params.clone()).run(evaluator, visits)
}

/// Small deterministic RNG (splitmix64) for move sampling in self-play.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Choose the move to play: `temperature == 0` -> best move, otherwise sample from
/// visits^(1/temperature).
pub fn pick_move(result: &SearchResult, temperature: f32, rng: &mut Rng) -> Option<u16> {
    if temperature <= 0.0 || result.children.is_empty() {
        return result.best_action;
    }
    let weights: Vec<f64> = result
        .children
        .iter()
        .map(|c| (c.visits as f64).powf(1.0 / temperature as f64))
        .collect();
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        return result.best_action;
    }
    let mut r = rng.next_f64() * total;
    for (c, w) in result.children.iter().zip(&weights) {
        if r < *w {
            return Some(c.action);
        }
        r -= w;
    }
    result.best_action
}
